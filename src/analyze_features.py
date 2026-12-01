
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "parkinsons_updrs.data"

df = pd.read_csv(DATA, sep=",")

targets = ["motor_UPDRS", "total_UPDRS"]

features = df.drop(
    columns=["subject#", *targets]
).select_dtypes(include="number")

print("\nDATASET INFORMATION")
print("Rows:", len(df))
print("Participants:", df["subject#"].nunique())
print("Features:", len(features.columns))

print("\nTARGET CORRELATIONS")
correlations = pd.concat(
    [features, df[targets]], axis=1
).corr()[targets]

print(correlations.sort_values(
    "motor_UPDRS", ascending=False
).round(3))

print("\nPARTICIPANT-LEVEL TARGET VARIATION")
print(
    df.groupby("subject#")[targets]
    .mean()
    .describe()
    .round(2)
)

print("\nPARTICIPANT-LEVEL TARGET MEANS")
print(
    df.groupby("subject#")[targets]
    .mean()
    .round(2).to_string()
)
