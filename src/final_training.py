
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "parkinsons_updrs.data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

TARGETS = ["motor_UPDRS", "total_UPDRS"]
CUTOFF = 0.70


def evaluate(y_true, predictions):
    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "R2": float(r2_score(y_true, predictions))
    }


def main():
    df = pd.read_csv(DATA_PATH, sep=",")
    df.columns = df.columns.str.strip()

    df = df.dropna(
        subset=TARGETS + ["subject#", "test_time"]
    ).copy()

    # Exclude subject ID, target values and test time from features.
    feature_columns = [
        col for col in df.select_dtypes(include="number").columns
        if col not in TARGETS + ["subject#", "test_time"]
    ]

    X = df[feature_columns]

    train_indices = []
    test_indices = []

    # Chronological split for every participant.
    for _, participant in df.groupby("subject#"):
        participant = participant.sort_values("test_time")
        split_index = int(len(participant) * CUTOFF)

        train_indices.extend(participant.index[:split_index])
        test_indices.extend(participant.index[split_index:])

    X_train = X.loc[train_indices]
    X_test = X.loc[test_indices]

    results = {
        "training_cutoff": CUTOFF,
        "participants": int(df["subject#"].nunique()),
        "training_records": len(train_indices),
        "testing_records": len(test_indices),
        "features": feature_columns,
        "targets": {}
    }

    for target in TARGETS:
        y_train = df.loc[train_indices, target]
        y_test = df.loc[test_indices, target]

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", ExtraTreesRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ))
        ])

        baseline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", DummyRegressor(strategy="mean"))
        ])

        model.fit(X_train, y_train)
        baseline.fit(X_train, y_train)

        predictions = model.predict(X_test)
        baseline_predictions = baseline.predict(X_test)

        model_metrics = evaluate(y_test, predictions)
        baseline_metrics = evaluate(y_test, baseline_predictions)

        results["targets"][target] = {
            "extra_trees": model_metrics,
            "baseline": baseline_metrics
        }

        # Save trained model and feature names.
        joblib.dump(
            {
                "model": model,
                "features": feature_columns,
                "target": target
            },
            MODEL_DIR / f"{target}_final.joblib"
        )

        # Save actual and predicted values.
        prediction_df = pd.DataFrame({
            "actual": y_test.values,
            "predicted": predictions,
            "error": y_test.values - predictions
        })

        prediction_df.to_csv(
            REPORT_DIR / f"{target}_predictions.csv",
            index=False
        )

        # Actual vs predicted chart.
        plt.figure(figsize=(7, 6))
        plt.scatter(y_test, predictions, alpha=0.5)

        low = min(y_test.min(), predictions.min())
        high = max(y_test.max(), predictions.max())

        plt.plot([low, high], [low, high], "r--")
        plt.xlabel("Actual UPDRS")
        plt.ylabel("Predicted UPDRS")
        plt.title(f"Final Model: {target}")
        plt.tight_layout()

        plt.savefig(
            REPORT_DIR / f"{target}_final_predictions.png",
            dpi=150
        )
        plt.close()

        print(f"\n{target}")
        print("Extra Trees:", model_metrics)
        print("Baseline:", baseline_metrics)

    output = REPORT_DIR / "final_evaluation.json"

    output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print("\nFinal models saved to:", MODEL_DIR)
    print("Evaluation saved to:", output)
    print("Prediction reports saved to:", REPORT_DIR)


if __name__ == "__main__":
    main()
