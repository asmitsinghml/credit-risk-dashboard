import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "interim"
    / "behavioral"
    / "variable_selection"
    / "final_woe_variables.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "interim"
    / "behavioral"
    / "logistic_model"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Performance_Default"

RANDOM_STATE = 42
TEST_SIZE = 0.30

print("BEHAVIORAL INDIVIDUAL - LOGISTIC REGRESSION")

df = pd.read_csv(INPUT_FILE)

print(f"\nDataset shape: {df.shape}")

print("\nTarget distribution:")
print(df[TARGET].value_counts())

actual_default_rate = df[TARGET].mean()

print(f"\nActual default rate: {actual_default_rate:.6f}")

feature_columns = [
    col for col in df.columns
    if col != TARGET
]

X = df[feature_columns].copy()
y = df[TARGET].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"\nTrain shape: {X_train.shape}")
print(f"Test shape: {X_test.shape}")

print(f"\nTrain default rate: {y_train.mean():.6f}")
print(f"Test default rate: {y_test.mean():.6f}")

model = LogisticRegression(
    max_iter=2000,
    solver="lbfgs"
)

model.fit(X_train, y_train)

train_probability = model.predict_proba(X_train)[:, 1]
test_probability = model.predict_proba(X_test)[:, 1]

train_prediction = (
    train_probability >= 0.50
).astype(int)

test_prediction = (
    test_probability >= 0.50
).astype(int)

train_auc = roc_auc_score(
    y_train,
    train_probability
)

test_auc = roc_auc_score(
    y_test,
    test_probability
)

print("\nMODEL PERFORMANCE")

print(f"Train AUC: {train_auc:.6f}")
print(f"Test AUC: {test_auc:.6f}")

print("\nPREDICTED PD CHECK")

print(f"Actual overall default rate: {actual_default_rate:.6f}")
print(f"Mean train predicted PD: {train_probability.mean():.6f}")
print(f"Mean test predicted PD: {test_probability.mean():.6f}")

print(
    f"Train PD / Actual DR ratio: "
    f"{train_probability.mean() / y_train.mean():.4f}"
)

print(
    f"Test PD / Actual DR ratio: "
    f"{test_probability.mean() / y_test.mean():.4f}"
)

print("\nTest Confusion Matrix:")
print(
    confusion_matrix(
        y_test,
        test_prediction
    )
)

print("\nTest Classification Report:")
print(
    classification_report(
        y_test,
        test_prediction,
        zero_division=0
    )
)

coefficient_df = pd.DataFrame({
    "Feature": feature_columns,
    "Coefficient": model.coef_[0]
})

coefficient_df["Odds_Ratio"] = np.exp(
    coefficient_df["Coefficient"]
)

coefficient_df["Absolute_Coefficient"] = (
    coefficient_df["Coefficient"].abs()
)

coefficient_df = coefficient_df.sort_values(
    "Absolute_Coefficient",
    ascending=False
)

coefficient_file = (
    OUTPUT_DIR
    / "logistic_coefficients.csv"
)

coefficient_df.to_csv(
    coefficient_file,
    index=False
)

test_results = X_test.copy()

test_results[TARGET] = y_test.values

test_results["Predicted_PD"] = test_probability

test_results["Predicted_Class"] = test_prediction

test_results_file = (
    OUTPUT_DIR
    / "test_predictions.csv"
)

test_results.to_csv(
    test_results_file,
    index=False
)

train_results = X_train.copy()

train_results[TARGET] = y_train.values

train_results["Predicted_PD"] = train_probability

train_results["Predicted_Class"] = train_prediction

train_results_file = (
    OUTPUT_DIR
    / "train_predictions.csv"
)

train_results.to_csv(
    train_results_file,
    index=False
)

metrics_df = pd.DataFrame({
    "Metric": [
        "Train AUC",
        "Test AUC",
        "Actual Default Rate",
        "Mean Train Predicted PD",
        "Mean Test Predicted PD",
        "Train PD / Actual DR",
        "Test PD / Actual DR",
        "Number of Variables",
        "Train Observations",
        "Test Observations"
    ],
    "Value": [
        train_auc,
        test_auc,
        actual_default_rate,
        train_probability.mean(),
        test_probability.mean(),
        train_probability.mean() / y_train.mean(),
        test_probability.mean() / y_test.mean(),
        len(feature_columns),
        len(X_train),
        len(X_test)
    ]
})

metrics_file = (
    OUTPUT_DIR
    / "model_metrics.csv"
)

metrics_df.to_csv(
    metrics_file,
    index=False
)

model_file = (
    OUTPUT_DIR
    / "behavioral_logistic_model.pkl"
)

joblib.dump(
    model,
    model_file
)

feature_file = (
    OUTPUT_DIR
    / "model_features.pkl"
)

joblib.dump(
    feature_columns,
    feature_file
)

print("\nCOEFFICIENTS")

print(
    coefficient_df[
        [
            "Feature",
            "Coefficient",
            "Odds_Ratio"
        ]
    ].to_string(index=False)
)

print("\nLOGISTIC REGRESSION COMPLETE")

print(f"\nModel saved: {model_file}")
print(f"Coefficients: {coefficient_file}")
print(f"Test predictions: {test_results_file}")
print(f"Train predictions: {train_results_file}")
print(f"Metrics: {metrics_file}")
print(f"Features: {feature_file}")