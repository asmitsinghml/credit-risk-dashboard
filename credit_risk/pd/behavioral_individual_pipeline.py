import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "data" / "interim" / "behavioral"

MODEL_FILE = os.path.join(
    BASE_DIR,
    "logistic_model",
    "behavioral_logistic_model.pkl"
)

WOE_FILE = os.path.join(
    BASE_DIR,
    "woe_binning",
    "woe_transformed_dataset.csv"
)

SCORECARD_FILE = os.path.join(
    BASE_DIR,
    "scorecard",
    "behavioral_scorecard_dataset.csv"
)

MOC_FILE = os.path.join(
    BASE_DIR,
    "moc",
    "behavioral_moc_pd.csv"
)

BASEL_FILE = os.path.join(
    BASE_DIR,
    "basel",
    "basel_capital_dataset.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "individual_pipeline"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


print("Loading Behavioral Individual pipeline...")

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(
        f"Model not found: {MODEL_FILE}"
    )

if not os.path.exists(WOE_FILE):
    raise FileNotFoundError(
        f"WOE dataset not found: {WOE_FILE}"
    )

if not os.path.exists(SCORECARD_FILE):
    raise FileNotFoundError(
        f"Scorecard dataset not found: {SCORECARD_FILE}"
    )

if not os.path.exists(MOC_FILE):
    raise FileNotFoundError(
        f"MoC dataset not found: {MOC_FILE}"
    )

if not os.path.exists(BASEL_FILE):
    raise FileNotFoundError(
        f"Basel dataset not found: {BASEL_FILE}"
    )


print("Loading model...")

model = joblib.load(MODEL_FILE)

print("Model loaded successfully.")


print("\nLoading WOE transformed data...")

woe_df = pd.read_csv(WOE_FILE)

print(
    f"WOE dataset shape: {woe_df.shape}"
)


print("\nLoading scorecard data...")

scorecard_df = pd.read_csv(
    SCORECARD_FILE
)

print(
    f"Scorecard dataset shape: "
    f"{scorecard_df.shape}"
)


print("\nLoading MoC data...")

moc_df = pd.read_csv(MOC_FILE)

print(
    f"MoC dataset shape: {moc_df.shape}"
)


print("\nLoading Basel data...")

basel_df = pd.read_csv(BASEL_FILE)

print(
    f"Basel dataset shape: "
    f"{basel_df.shape}"
)


required_scorecard_columns = [
    "Score",
    "Rating_Grade",
    "Logistic_PD"
]

required_moc_columns = [
    "Final_PD",
    "MoC_Add_On",
    "MoC_Adjusted_PD"
]

required_basel_columns = [
    "Rating_Grade",
    "K",
    "Risk_Weight"
]


for column in required_scorecard_columns:

    if column not in scorecard_df.columns:
        raise ValueError(
            f"Scorecard column missing: {column}"
        )


for column in required_moc_columns:

    if column not in moc_df.columns:
        raise ValueError(
            f"MoC column missing: {column}"
        )


for column in required_basel_columns:

    if column not in basel_df.columns:
        raise ValueError(
            f"Basel column missing: {column}"
        )


print("\nBuilding rating grade mapping...")

grade_mapping = (
    scorecard_df[
        [
            "Score",
            "Rating_Grade"
        ]
    ]
    .drop_duplicates()
)

grade_mapping = (
    grade_mapping
    .sort_values("Score")
)


print(
    f"Rating mapping rows: "
    f"{len(grade_mapping)}"
)


print("\nBuilding MoC mapping...")

moc_mapping = (
    moc_df[
        [
            "Rating_Grade",
            "Final_PD",
            "MoC_Add_On",
            "MoC_Adjusted_PD"
        ]
    ]
    .drop_duplicates(
        subset=["Rating_Grade"]
    )
)


print(
    f"MoC grade mappings: "
    f"{len(moc_mapping)}"
)


print("\nBuilding Basel mapping...")

basel_mapping = (
    basel_df[
        [
            "Rating_Grade",
            "K",
            "Risk_Weight"
        ]
    ]
    .drop_duplicates(
        subset=["Rating_Grade"]
    )
)


print(
    f"Basel grade mappings: "
    f"{len(basel_mapping)}"
)


print("\nCreating pipeline reference dataset...")

pipeline_df = (
    moc_mapping
    .merge(
        basel_mapping,
        on="Rating_Grade",
        how="left"
    )
)


pipeline_df["Capital_Ratio"] = 0.115

pipeline_df["Working_LGD"] = 0.28

pipeline_df["Expected_Loss_per_EAD"] = (
    pipeline_df["MoC_Adjusted_PD"]
    * pipeline_df["Working_LGD"]
)


pipeline_df["Capital_per_EAD"] = (
    pipeline_df["Risk_Weight"]
    * pipeline_df["Capital_Ratio"]
)


pipeline_df = pipeline_df.sort_values(
    "MoC_Adjusted_PD"
)


print("\nFinal Behavioral Individual Grade Pipeline")

print(
    pipeline_df[
        [
            "Rating_Grade",
            "Final_PD",
            "MoC_Add_On",
            "MoC_Adjusted_PD",
            "K",
            "Risk_Weight",
            "Expected_Loss_per_EAD",
            "Capital_per_EAD"
        ]
    ].to_string(index=False)
)


pipeline_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "behavioral_individual_pipeline_mapping.csv"
    ),
    index=False
)


parameters = pd.DataFrame({
    "Parameter": [
        "Model",
        "PD Type",
        "MoC",
        "Asset Correlation",
        "Working LGD",
        "Working Capital Ratio",
        "Basel Approach"
    ],
    "Value": [
        "Behavioral Logistic Regression",
        "Calibrated PD + MoC",
        "Category C working implementation",
        "0.15",
        "0.28",
        "0.115",
        "Simplified FIRB-style"
    ]
})


parameters.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "behavioral_individual_pipeline_parameters.csv"
    ),
    index=False
)


print("\nCreating pipeline summary...")

summary = pd.DataFrame({
    "Stage": [
        "Logistic Model",
        "Scorecard",
        "Calibration",
        "MoC",
        "Basel Capital"
    ],
    "Status": [
        "Completed",
        "Completed",
        "Completed",
        "Completed",
        "Completed"
    ],
    "Output": [
        MODEL_FILE,
        SCORECARD_FILE,
        MOC_FILE,
        MOC_FILE,
        BASEL_FILE
    ]
})


summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "behavioral_individual_pipeline_summary.csv"
    ),
    index=False
)


print("\nBehavioral Individual pipeline integration completed.")

print(
    f"Output folder: {OUTPUT_DIR}"
)