
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "parkinsons_updrs.data"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

TARGETS = ["motor_UPDRS", "total_UPDRS"]


def evaluate(y_true, pred):
    return {
        "MAE": float(mean_absolute_error(y_true, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, pred))),
        "R2": float(r2_score(y_true, pred))
    }


def make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])


def run_experiment(df, X, train_idx, test_idx, scenario):
    results = {}

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    for target in TARGETS:
        y = df[target]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        model = make_model()
        baseline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyRegressor(strategy="mean"))
        ])

        model.fit(X_train, y_train)
        baseline.fit(X_train, y_train)

        results[target] = {
            "extra_trees": evaluate(y_test, model.predict(X_test)),
            "baseline": evaluate(y_test, baseline.predict(X_test))
        }

    print(f"\n{scenario}")
    print(json.dumps(results, indent=2))
    return results


def main():
    df = pd.read_csv(DATA)
    df = df.dropna(subset=TARGETS + ["subject#"]).copy()

    X = df.drop(columns=TARGETS + ["subject#"])
    X = X.select_dtypes(include="number")

    # Scenario A: completely unseen participants
    groups = df["subject#"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, df[TARGETS], groups=groups)
    )

    unseen_results = run_experiment(
        df, X, train_idx, test_idx, "UNSEEN PARTICIPANTS"
    )

    # Scenario B: earlier recordings predict later recordings
    train_parts = []
    test_parts = []

    for _, participant_data in df.groupby("subject#"):
        participant_data = participant_data.sort_values("test_time")
        split = int(len(participant_data) * 0.8)

        train_parts.extend(participant_data.index[:split])
        test_parts.extend(participant_data.index[split:])

    time_train = np.array(train_parts)
    time_test = np.array(test_parts)

    time_results = run_experiment(
        df, X, time_train, time_test, "FUTURE RECORDINGS"
    )

    output = {
        "unseen_participants": unseen_results,
        "future_recordings": time_results
    }

    path = REPORTS / "experiment3_metrics.json"
    path.write_text(json.dumps(output, indent=2))

    print(f"\nResults saved to: {path}")


if __name__ == "__main__":
    main()
