import pandas as pd
import numpy as np
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "interim"
    / "behavioral"
    / "master"
    / "behavioral_model_development_dataset.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "interim"
    / "behavioral"
    / "woe_binning"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Settings
TARGET = "Performance_Default"
N_BINS = 10
EPSILON = 0.000001

# Load dataset
print("BEHAVIORAL INDIVIDUAL - WOE / BINNING / IV")

df = pd.read_csv(INPUT_FILE)

print(f"\nDataset shape: {df.shape}")
print(f"Unique loans: {df['id'].nunique():,}")

print("\nTarget distribution:")
print(df[TARGET].value_counts())

print(f"\nDefault rate: {df[TARGET].mean():.6f}")

# Columns that should not be used as model features
remove_columns = [
    "id",
    "id_index",
    "Snapshot",
    "Performance",
    "last_time",
    "Performance_Start",
    "Performance_End",
    "Performance_Available",
    "Performance_Default",
    "default_time",
    "payoff_time",
    "status_time",
    "MOB_APC",
    "MOB_squared_APC",
    "Period",
    "hpi_time_APC",
    "gdp_time_APC",
    "uer_time_APC",
    "rate_time_APC",
    "interest_rate_time_APC",
    "balance_time_APC",
    "balance_orig_time_APC",
    "LTV_time_APC",
    "Equity",
    "CEP",
]

features = [
    col for col in df.columns
    if col not in remove_columns
]

print(f"\nNumber of features for WOE/IV: {len(features)}")


def calculate_woe_iv(data, feature, target, bins):
    temp = pd.DataFrame({
        "bin": bins,
        "target": data[target]
    })

    grouped = temp.groupby(
        "bin",
        dropna=False,
        observed=False
    ).agg(
        Total=("target", "count"),
        Defaults=("target", "sum")
    )

    grouped["Non_Defaults"] = (
        grouped["Total"] - grouped["Defaults"]
    )

    total_defaults = grouped["Defaults"].sum()
    total_non_defaults = grouped["Non_Defaults"].sum()

    grouped["Dist_Default"] = (
        grouped["Defaults"] + EPSILON
    ) / (
        total_defaults + EPSILON * len(grouped)
    )

    grouped["Dist_Non_Default"] = (
        grouped["Non_Defaults"] + EPSILON
    ) / (
        total_non_defaults + EPSILON * len(grouped)
    )

    grouped["WOE"] = np.log(
        grouped["Dist_Non_Default"]
        / grouped["Dist_Default"]
    )

    grouped["IV"] = (
        grouped["Dist_Non_Default"]
        - grouped["Dist_Default"]
    ) * grouped["WOE"]

    grouped = grouped.reset_index()

    total_iv = grouped["IV"].sum()

    grouped["Feature"] = feature

    return grouped, total_iv


def iv_strength(iv):
    if iv < 0.02:
        return "Very Weak"
    elif iv < 0.10:
        return "Weak"
    elif iv < 0.30:
        return "Medium"
    elif iv < 0.50:
        return "Strong"
    else:
        return "Suspicious / Very Strong"


iv_results = []
all_binning_results = []
woe_data = pd.DataFrame(index=df.index)

for feature in features:

    print(f"Processing: {feature}")

    series = df[feature]

    if pd.api.types.is_numeric_dtype(series):

        try:
            non_missing = series.dropna()

            if non_missing.nunique() >= 5:

                quantile_bins = pd.qcut(
                    non_missing,
                    q=N_BINS,
                    duplicates="drop"
                )

                bins = pd.Series(
                    index=non_missing.index,
                    data=quantile_bins.astype(str)
                )

                bins = bins.reindex(df.index)

            else:
                bins = series.astype(str)

        except Exception:
            bins = series.astype(str)

        bins = bins.fillna("MISSING")

    else:
        bins = series.astype(str).fillna("MISSING")

    bin_table, total_iv = calculate_woe_iv(
        df,
        feature,
        TARGET,
        bins
    )

    iv_results.append({
        "Feature": feature,
        "IV": total_iv,
        "Number_of_Bins": len(bin_table)
    })

    all_binning_results.append(bin_table)

    woe_mapping = bin_table.set_index("bin")["WOE"]

    woe_values = bins.map(woe_mapping)

    woe_data[feature + "_WOE"] = woe_values


# Create IV summary
iv_summary = pd.DataFrame(iv_results)

iv_summary = iv_summary.sort_values(
    by="IV",
    ascending=False
).reset_index(drop=True)

iv_summary["IV_Strength"] = (
    iv_summary["IV"].apply(iv_strength)
)

# Combine binning results
binning_summary = pd.concat(
    all_binning_results,
    ignore_index=True
)

# Save outputs
iv_file = OUTPUT_DIR / "iv_summary.csv"
binning_file = OUTPUT_DIR / "woe_binning_details.csv"
woe_file = OUTPUT_DIR / "woe_transformed_dataset.csv"

iv_summary.to_csv(
    iv_file,
    index=False
)

binning_summary.to_csv(
    binning_file,
    index=False
)

woe_data[TARGET] = df[TARGET].values

woe_data.to_csv(
    woe_file,
    index=False
)

# Print IV results
print("\nIV SUMMARY")

print(
    iv_summary[
        [
            "Feature",
            "IV",
            "Number_of_Bins",
            "IV_Strength"
        ]
    ].to_string(index=False)
)

useful_features = iv_summary[
    iv_summary["IV"] >= 0.02
]

print("\nFEATURES WITH IV >= 0.02")

if len(useful_features) == 0:
    print("No feature has IV >= 0.02")
else:
    print(
        useful_features[
            [
                "Feature",
                "IV",
                "IV_Strength"
            ]
        ].to_string(index=False)
    )

print("\nWOE / BINNING / IV COMPLETE")

print(f"Total features processed: {len(features)}")
print(f"Features IV >= 0.02: {len(useful_features)}")

print("\nFiles created:")
print(f"1. {iv_file}")
print(f"2. {binning_file}")
print(f"3. {woe_file}")

print("\nNext step: Variable selection + Logistic Regression")