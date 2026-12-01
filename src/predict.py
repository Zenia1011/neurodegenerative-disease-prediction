
from pathlib import Path
import argparse
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"


def predict(input_file):
    input_path = Path(input_file)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    data = pd.read_csv(input_path)

    motor_bundle = joblib.load(MODEL_DIR / "motor_UPDRS_final.joblib")
    total_bundle = joblib.load(MODEL_DIR / "total_UPDRS_final.joblib")

    motor_model = motor_bundle["model"]
    total_model = total_bundle["model"]

    motor_features = motor_bundle["features"]
    total_features = total_bundle["features"]

    required = set(motor_features + total_features)
    missing = required - set(data.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    motor_predictions = motor_model.predict(data[motor_features])
    total_predictions = total_model.predict(data[total_features])

    results = pd.DataFrame({
        "Predicted_motor_UPDRS": motor_predictions,
        "Predicted_total_UPDRS": total_predictions
    })

    REPORT_DIR.mkdir(exist_ok=True)
    output_path = REPORT_DIR / "new_predictions.csv"
    results.to_csv(output_path, index=False)

    print("\nPrediction Results:")
    print(results.to_string(index=False))
    print(f"\nSaved predictions to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict UPDRS scores from voice features."
    )
    parser.add_argument("--input", required=True, help="Input CSV path")
    args = parser.parse_args()

    predict(args.input)

