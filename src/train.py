from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "parkinsons_updrs.data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

TARGETS = ["motor_UPDRS", "total_UPDRS"]

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Download UCI Parkinsons Telemonitoring and put "
            "parkinsons_updrs.data inside the data folder."
        )
    df = pd.read_csv(DATA_PATH, sep=",")
    df.columns = [c.strip() for c in df.columns]
    required = {"subject#", *TARGETS}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df

def regression_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }

def main():
    df = load_data().dropna(subset=TARGETS + ["subject#"]).copy()

    # Participant ID is only used for grouping; it is excluded from features.
    groups = df["subject#"]
    X = df.drop(columns=TARGETS + ["subject#"])
    X = X.select_dtypes(include="number")
    if X.empty:
        raise ValueError("No numeric input features found in the dataset.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, df[TARGETS], groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]

    results = {
        "dataset_rows": int(len(df)),
        "feature_count": int(X.shape[1]),
        "train_participants": int(groups.iloc[train_idx].nunique()),
        "test_participants": int(groups.iloc[test_idx].nunique()),
        "targets": {},
        "split_method": "GroupShuffleSplit by subject# (80/20 approximately)",
    }

    for target in TARGETS:
        y = df[target]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", ExtraTreesRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )),
        ])
        baseline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", DummyRegressor(strategy="mean")),
        ])

        model.fit(X_train, y_train)
        baseline.fit(X_train, y_train)
        predictions = model.predict(X_test)
        baseline_predictions = baseline.predict(X_test)

        results["targets"][target] = {
            "extra_trees": regression_metrics(y_test, predictions),
            "mean_baseline": regression_metrics(y_test, baseline_predictions),
        }
        joblib.dump(
            {"model": model, "features": X.columns.tolist(), "target": target},
            MODEL_DIR / f"{target}_extra_trees.joblib"
        )

        print(f"\n{target}")
        print("Extra Trees:", results["targets"][target]["extra_trees"])
        print("Mean baseline:", results["targets"][target]["mean_baseline"])

    output = REPORT_DIR / "evaluation_metrics.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation metrics to: {output}")
    print(f"Saved trained models to: {MODEL_DIR}")

if __name__ == "__main__":
    main()
