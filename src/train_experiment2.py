
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "parkinsons_updrs.data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

TARGETS = ["motor_UPDRS", "total_UPDRS"]


def load_data():
    df = pd.read_csv(DATA_PATH, sep=",")
    df.columns = [c.strip() for c in df.columns]
    return df


def evaluate(y_true, predictions):
    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "R2": float(r2_score(y_true, predictions))
    }


def main():
    df = load_data().dropna(subset=TARGETS + ["subject#"]).copy()

    groups = df["subject#"]
    X = df.drop(columns=TARGETS + ["subject#"])
    X = X.select_dtypes(include="number")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, df[TARGETS], groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    models = {
        "dummy": DummyRegressor(strategy="mean"),

        "extra_trees": ExtraTreesRegressor(
            n_estimators=500,
            max_features=0.8,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "random_forest": RandomForestRegressor(
            n_estimators=500,
            max_features=0.8,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=3,
            loss="huber",
            random_state=42
        )
    }

    results = {
        "dataset_rows": len(df),
        "feature_count": X.shape[1],
        "train_participants": groups.iloc[train_idx].nunique(),
        "test_participants": groups.iloc[test_idx].nunique(),
        "split_method": "GroupShuffleSplit",
        "targets": {}
    }

    for target in TARGETS:
        y = df[target]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        results["targets"][target] = {}

        print(f"\n{'=' * 50}")
        print(f"TARGET: {target}")
        print("=" * 50)

        for name, estimator in models.items():
            pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("regressor", estimator)
            ])

            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            scores = evaluate(y_test, predictions)
            results["targets"][target][name] = scores

            print(f"\n{name}: {scores}")

    output = REPORT_DIR / "experiment2_metrics.json"
    output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()
