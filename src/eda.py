from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "parkinsons_updrs.data"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Download UCI Parkinsons Telemonitoring and place "
            "parkinsons_updrs.data in the data folder."
        )
    df = pd.read_csv(DATA_PATH, sep=",")
    df.columns = [c.strip() for c in df.columns]
    return df

def main():
    df = load_data()
    print("\nDataset shape:", df.shape)
    print("\nColumns:\n", df.columns.tolist())
    print("\nMissing values:\n", df.isna().sum())
    print("\nSummary:\n", df.describe().round(2).to_string())

    for target in ["motor_UPDRS", "total_UPDRS"]:
        if target in df:
            plt.figure(figsize=(8, 5))
            sns.histplot(df[target], kde=True)
            plt.title(f"Distribution of {target}")
            plt.tight_layout()
            plt.savefig(REPORTS / f"{target}_distribution.png", dpi=150)
            plt.close()

    numeric = df.select_dtypes(include="number").drop(
        columns=["subject#"], errors="ignore"
    )
    plt.figure(figsize=(13, 10))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0)
    plt.title("Feature and target correlation")
    plt.tight_layout()
    plt.savefig(REPORTS / "correlation_heatmap.png", dpi=150)
    plt.close()
    print(f"\nEDA charts saved to: {REPORTS}")

if __name__ == "__main__":
    main()
