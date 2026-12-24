import os
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "interim" / "behavioral" / "master" / "behavioral_model_development_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "interim" / "behavioral" / "woe_binning"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "behavioral_woe_rules.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

selected_variables = [
    "MOB",
    "time",
    "state_orig_time",
    "mat_time",
    "interest_rate_time",
    "LTV_time",
    "FICO_orig_time",
    "balance_orig_time",
    "Interest_Rate_orig_time",
    "Liquidity_Trigger",
    "LTV_orig_time"
]

target = "Performance_Default"

print(f"Dataset shape: {df.shape}")

rows = []

for variable in selected_variables:

    if variable not in df.columns:
        print(f"Skipping missing variable: {variable}")
        continue

    series = df[variable]

    if pd.api.types.is_numeric_dtype(series):

        non_missing = series.dropna()

        if len(non_missing) == 0:
            continue

        quantiles = np.linspace(0, 1, 11)

        bins = np.unique(
            non_missing.quantile(quantiles).values
        )

        if len(bins) < 2:
            continue

        for i in range(len(bins) - 1):

            lower = bins[i]
            upper = bins[i + 1]

            rows.append({
                "Variable": variable,
                "Type": "numeric",
                "Bin_Number": i + 1,
                "Lower": lower,
                "Upper": upper,
                "Category": "",
                "WOE": np.nan
            })

        rows.append({
            "Variable": variable,
            "Type": "numeric",
            "Bin_Number": 999,
            "Lower": np.nan,
            "Upper": np.nan,
            "Category": "MISSING",
            "WOE": np.nan
        })

    else:

        categories = (
            series
            .dropna()
            .astype(str)
            .unique()
        )

        for i, category in enumerate(categories, 1):

            rows.append({
                "Variable": variable,
                "Type": "categorical",
                "Bin_Number": i,
                "Lower": np.nan,
                "Upper": np.nan,
                "Category": str(category),
                "WOE": np.nan
            })

        rows.append({
            "Variable": variable,
            "Type": "categorical",
            "Bin_Number": 999,
            "Lower": np.nan,
            "Upper": np.nan,
            "Category": "MISSING",
            "WOE": np.nan
        })


rules = pd.DataFrame(rows)

rules.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nWOE rules created successfully.")

print(f"Variables: {len(selected_variables)}")
print(f"Rule rows: {len(rules)}")
print(f"Output: {OUTPUT_FILE}")