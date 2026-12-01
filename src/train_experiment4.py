
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "parkinsons_updrs.data"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

TARGETS = ["motor_UPDRS", "total_UPDRS"]
CUTOFFS = [0.60, 0.70, 0.80]


def evaluate(y_true, predictions):
    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "R2": float(r2_score(y_true, predictions))
    }


def create_model(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", estimator)
    ])


def main():
    df = pd.read_csv(DATA_PATH, sep=",")
    df.columns = df.columns.str.strip()

    df = df.dropna(
        subset=TARGETS + ["subject#", "test_time"]
    ).copy()

    # Exclude test_time and subject# from model inputs.
    feature_columns = [
        col for col in df.select_dtypes(include="number").columns
        if col not in TARGETS + ["subject#", "test_time"]
    ]

    X = df[feature_columns]

    results = {
        "dataset_rows": len(df),
        "participants": int(df["subject#"].nunique()),
        "features": feature_columns,
        "validation_method": "Chronological within-participant holdout",
        "cutoffs": {}
    }

    for cutoff in CUTOFFS:
        train_indices = []
        test_indices = []

        for _, participant in df.groupby("subject#"):
            participant = participant.sort_values("test_time")

            split_index = int(len(participant) * cutoff)

            train_indices.extend(
                participant.index[:split_index]
            )
            test_indices.extend(
                participant.index[split_index:]
            )

        X_train = X.loc[train_indices]
        X_test = X.loc[test_indices]

        cutoff_results = {}

        print(f"\n{'=' * 50}")
        print(f"TRAINING CUTOFF: {cutoff * 100:.0f}%")
        print("=" * 50)

        for target in TARGETS:
            y_train = df.loc[train_indices, target]
            y_test = df.loc[test_indices, target]

            model = create_model(
                ExtraTreesRegressor(
                    n_estimators=300,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1
                )
            )

            baseline = create_model(
                DummyRegressor(strategy="mean")
            )

            model.fit(X_train, y_train)
            baseline.fit(X_train, y_train)

            predictions = model.predict(X_test)
            baseline_predictions = baseline.predict(X_test)

            cutoff_results[target] = {
                "extra_trees": evaluate(y_test, predictions),
                "baseline": evaluate(y_test, baseline_predictions)
            }

            print(f"\n{target}")
            print("Extra Trees:", cutoff_results[target]["extra_trees"])
            print("Baseline:", cutoff_results[target]["baseline"])

        results["cutoffs"][str(cutoff)] = cutoff_results

    output = REPORTS / "experiment4_metrics.json"

    output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()
