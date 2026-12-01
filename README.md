# Neurodegenerative Disease Prediction – Parkinson's UPDRS Score Estimation

A Python machine learning project that uses voice-measurement and demographic features to estimate motor and total UPDRS scores using the UCI Parkinson's Telemonitoring dataset.

## Project Overview

This project explores machine learning regression techniques to estimate two clinical measurements:

- **motor_UPDRS:** Motor examination score.
- **total_UPDRS:** Total UPDRS score.

The project includes exploratory data analysis, feature analysis, model experimentation, chronological validation, model evaluation, and a prediction script.

> **Important:** This is an educational machine learning project. It does not diagnose Parkinson's disease or predict future disease progression.

## Dataset

**Source:** [UCI Parkinson's Telemonitoring Dataset](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring)

- 5,875 voice recordings
- 42 participants
- 22 original columns
- Demographic and voice-measurement features

The dataset contains repeated recordings for each participant.

Place the downloaded `parkinsons_updrs.data` file inside the `data/` directory.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Machine Learning Approach

The project follows these steps:

1. Data loading and preprocessing
2. Exploratory Data Analysis (EDA)
3. Feature correlation and analysis
4. Comparison of regression algorithms
5. Chronological participant-wise validation
6. Model evaluation using MAE, RMSE and R²
7. Model serialization and prediction

### Models Explored

- Dummy Regressor
- Extra Trees Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

The final models use Extra Trees Regression.

## Final Model Results

The final evaluation used a chronological split within each participant: the first 70% of recordings for training and the remaining 30% for testing.

| Metric | motor_UPDRS | total_UPDRS |
|---|---:|---:|
| MAE | 3.03 | 3.85 |
| RMSE | 3.90 | 4.84 |
| R² | 0.778 | 0.804 |

The final models performed better than the mean-prediction baseline on this test split.

These results measure estimation of scores associated with the supplied recording features, not forecasting future clinical scores.

## Project Structure

```text
neurodegenerative_disease_prediction/
│
├── data/
│   ├── prediction_input_template.csv
│   └── parkinsons_updrs.data       # Download separately
│
├── models/
│   └──                             # Generated model files
│
├── reports/
│   ├── final_evaluation.json
│   ├── experiment1_metrics.json
│   ├── experiment2_metrics.json
│   ├── experiment3_metrics.json
│   ├── experiment4_metrics.json
│   ├── model_analysis.json
│   └── evaluation plots and feature reports
│
├── src/
│   ├── eda.py
│   ├── analyze_features.py
│   ├── analyze_model.py
│   ├── train.py
│   ├── train_experiment1.py
│   ├── train_experiment2.py
│   ├── train_experiment3.py
│   ├── train_experiment4.py
│   ├── final_training.py
│   └── predict.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd neurodegenerative_disease_prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Linux or WSL:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the UCI Parkinson's Telemonitoring dataset and place `parkinsons_updrs.data` in the `data/` directory.

## Running the Project

### Exploratory Data Analysis

```bash
python src/eda.py
```

### Train and evaluate the final models

```bash
python src/final_training.py
```

The final training script saves trained models and evaluation reports.

### Generate predictions

After training the models, prepare a CSV containing all 18 required input features.

Use the provided template:

`data/prediction_input_template.csv`

Then run:

```bash
python src/predict.py --input data/your_input.csv
```

Predictions for motor and total UPDRS scores are saved to:

`reports/new_predictions.csv`

The trained model files are generated locally and are not included in the GitHub repository by default.

## Key Findings

- Age was among the strongest features in the exploratory and in-sample feature-importance analyses.
- Participant-wise validation produced more challenging results than validation using recordings from participants represented in training.
- Chronological evaluation within participants produced better results than the unseen-participant evaluation.
- Extra Trees performed better than the mean baseline in the final chronological evaluation.

Feature importance indicates model reliance, not causation.

## Limitations

- The dataset contains only 42 participants.
- Results may not generalize to other populations or recording conditions.
- The chronological evaluation estimates scores from features of the same recording; it is not a future disease-progression forecast.
- The project is not intended for clinical diagnosis, treatment, or medical decision-making.

## Future Improvements

- Hyperparameter optimization
- More robust cross-validation
- External dataset validation
- Model explainability
- Interactive prediction interface

## Author

Developed as a Python machine learning project for learning and portfolio demonstration.
