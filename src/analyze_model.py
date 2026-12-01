
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "parkinsons_updrs.data"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

TARGETS = ["motor_UPDRS", "total_UPDRS"]


def main():
    df = pd.read_csv(DATA_PATH, sep=",")
    df.columns = df.columns.str.strip()

    feature_columns = [
        col for col in df.select_dtypes(include="number").columns
        if col not in TARGETS + ["subject#", "test_time"]
    ]

    X = df[feature_columns]
    results = {}

    for target in TARGETS:
        y = df[target]

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", ExtraTreesRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ))
        ])

        model.fit(X, y)
        predictions = model.predict(X)

        mae = mean_absolute_error(y, predictions)
        rmse = np.sqrt(mean_squared_error(y, predictions))
        r2 = r2_score(y, predictions)

        importance = model.named_steps[
            "regressor"
        ].feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_columns,
            "Importance": importance
        }).sort_values("Importance", ascending=False)

        importance_df.to_csv(
            REPORTS / f"{target}_feature_importance.csv",
            index=False
        )

        plt.figure(figsize=(10, 7))
        sns.barplot(
            data=importance_df.head(10),
            x="Importance",
            y="Feature"
        )
        plt.title(f"Top 10 Features - {target}")
        plt.tight_layout()
        plt.savefig(
            REPORTS / f"{target}_feature_importance.png",
            dpi=150
        )
        plt.close()

        plt.figure(figsize=(7, 6))
        plt.scatter(y, predictions, alpha=0.35)
        low = min(y.min(), predictions.min())
        high = max(y.max(), predictions.max())
        plt.plot([low, high], [low, high], "r--")
        plt.xlabel("Actual UPDRS")
        plt.ylabel("Predicted UPDRS")
        plt.title(f"Actual vs Predicted - {target}")
        plt.tight_layout()
        plt.savefig(
            REPORTS / f"{target}_actual_vs_predicted.png",
            dpi=150
        )
        plt.close()

        residuals = y - predictions

        plt.figure(figsize=(8, 5))
        sns.histplot(residuals, kde=True)
        plt.xlabel("Prediction Error")
        plt.title(f"Residual Distribution - {target}")
        plt.tight_layout()
        plt.savefig(
            REPORTS / f"{target}_residuals.png",
            dpi=150
        )
        plt.close()

        results[target] = {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
            "top_features": importance_df.head(10).to_dict(
                orient="records"
            )
        }

        print(f"\n{target}")
        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("R2:", round(r2, 4))
        print("\nTop features:")
        print(importance_df.head(10).to_string(index=False))

    output = REPORTS / "model_analysis.json"
    output.write_text(json.dumps(results, indent=2))

    print(f"\nAnalysis saved to: {REPORTS}")


if __name__ == "__main__":
    main()
