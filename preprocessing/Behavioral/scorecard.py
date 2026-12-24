import pandas as pd
import numpy as np
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "interim"
    / "behavioral"
    / "variable_selection"
    / "final_woe_variables.csv"
)

MODEL_FILE = (
    BASE_DIR
    / "data"
    / "interim"
    / "behavioral"
    / "logistic_model"
    / "behavioral_logistic_model.pkl"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "interim"
    / "behavioral"
    / "scorecard"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Performance_Default"

BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20

print("BEHAVIORAL INDIVIDUAL - SCORECARD")

df = pd.read_csv(INPUT_FILE)

print(f"\nDataset shape: {df.shape}")

model = joblib.load(MODEL_FILE)

feature_columns = [
    col
    for col in df.columns
    if col != TARGET
]

X = df[feature_columns].copy()

y = df[TARGET].copy()

print(f"\nNumber of model variables: {len(feature_columns)}")

print("\nGenerating Logistic PD...")

logistic_pd = model.predict_proba(X)[:, 1]

logistic_pd = np.clip(
    logistic_pd,
    0.000001,
    0.999999
)

df["Logistic_PD"] = logistic_pd

print(
    f"Minimum Logistic PD: {df['Logistic_PD'].min():.6f}"
)

print(
    f"Maximum Logistic PD: {df['Logistic_PD'].max():.6f}"
)

print(
    f"Mean Logistic PD: {df['Logistic_PD'].mean():.6f}"
)

print("\nCalculating credit score...")

odds = (
    (1 - df["Logistic_PD"])
    / df["Logistic_PD"]
)

df["Score"] = (
    BASE_SCORE
    + (PDO / np.log(2))
    * np.log(odds / BASE_ODDS)
)

df["Score"] = df["Score"].round(0).astype(int)

print(
    f"Minimum Score: {df['Score'].min()}"
)

print(
    f"Maximum Score: {df['Score'].max()}"
)

def assign_grade(score):
    if score >= 750:
        return "A"
    elif score >= 700:
        return "B"
    elif score >= 650:
        return "C"
    elif score >= 600:
        return "D"
    elif score >= 550:
        return "E"
    elif score >= 500:
        return "F"
    else:
        return "G"

df["Rating_Grade"] = df["Score"].apply(
    assign_grade
)

print("\nRating grade distribution:")

print(
    df["Rating_Grade"].value_counts(
        sort=False
    )
)

grade_order = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G"
]

grade_summary = (
    df.groupby(
        "Rating_Grade",
        observed=False
    )
    .agg(
        Observations=(TARGET, "count"),
        Defaults=(TARGET, "sum"),
        Average_Logistic_PD=("Logistic_PD", "mean"),
        Average_Score=("Score", "mean")
    )
    .reindex(grade_order)
    .reset_index()
)

grade_summary["Observed_Default_Rate"] = (
    grade_summary["Defaults"]
    / grade_summary["Observations"]
)

grade_summary["Observed_Default_Rate"] = (
    grade_summary["Observed_Default_Rate"]
    .fillna(0)
)

print("\nGRADE-LEVEL SUMMARY")

print(
    grade_summary.to_string(
        index=False
    )
)

scorecard_output = (
    OUTPUT_DIR
    / "behavioral_scorecard_dataset.csv"
)

grade_output = (
    OUTPUT_DIR
    / "rating_grade_summary.csv"
)

df[
    feature_columns
    + [
        TARGET,
        "Logistic_PD",
        "Score",
        "Rating_Grade"
    ]
].to_csv(
    scorecard_output,
    index=False
)

grade_summary.to_csv(
    grade_output,
    index=False
)

scaling_parameters = pd.DataFrame({
    "Parameter": [
        "Base Score",
        "Base Odds",
        "PDO"
    ],
    "Value": [
        BASE_SCORE,
        BASE_ODDS,
        PDO
    ]
})

parameters_output = (
    OUTPUT_DIR
    / "score_scaling_parameters.csv"
)

scaling_parameters.to_csv(
    parameters_output,
    index=False
)

scorecard_model = {
    "model": model,
    "features": feature_columns,
    "base_score": BASE_SCORE,
    "base_odds": BASE_ODDS,
    "pdo": PDO,
    "grade_cutoffs": {
        "A": 750,
        "B": 700,
        "C": 650,
        "D": 600,
        "E": 550,
        "F": 500,
        "G": 0
    }
}

model_output = (
    OUTPUT_DIR
    / "behavioral_scorecard.pkl"
)

joblib.dump(
    scorecard_model,
    model_output
)

print("\nSCORECARD COMPLETE")

print("\nFiles created:")

print(scorecard_output)
print(grade_output)
print(parameters_output)
print(model_output)

print("\nNext step: PD Calibration")