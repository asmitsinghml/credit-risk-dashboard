import pandas as pd
import numpy as np
from pathlib import Path

# PATHS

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
    / "feature_selection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# LOAD DATA

print("=" * 70)
print("BEHAVIORAL INDIVIDUAL - FEATURE SELECTION")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"\nInput dataset shape: {df.shape}")
print(f"Unique loans: {df['id'].nunique():,}")

# TARGET

TARGET = "Performance_Default"

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

print("\nTarget distribution:")
print(df[TARGET].value_counts(dropna=False))

print("\nTarget rate:")
print(df[TARGET].mean())

# REMOVE TECHNICAL / DUPLICATE / TARGET-RELATED COLUMNS

remove_columns = [
    # Identifier
    "id",
    "id_index",

    # Snapshot / target construction
    "Snapshot",
    "Performance",
    "last_time",
    "Performance_Start",
    "Performance_End",
    "Performance_Available",
    

    # Default / payoff information
    "default_time",
    "payoff_time",
    "status_time",

    # Duplicate APC columns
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

    # Derived duplicate / technical columns
    "Equity",
    "CEP",
]


# Only remove columns that actually exist
remove_columns = [c for c in remove_columns if c in df.columns]

candidate_df = df.drop(columns=remove_columns)

print("\nColumns removed:")
for col in remove_columns:
    print(f"  - {col}")

print(f"\nCandidate feature count: {candidate_df.shape[1]}")

# BASIC FEATURE INFORMATION

feature_info = pd.DataFrame({
    "Feature": candidate_df.columns,
    "Data_Type": candidate_df.dtypes.astype(str).values,
    "Missing_Count": candidate_df.isna().sum().values,
    "Missing_Percentage": (
        candidate_df.isna().mean().values * 100
    ),
    "Unique_Values": candidate_df.nunique(dropna=True).values
})

feature_info = feature_info.sort_values(
    by="Missing_Percentage",
    ascending=False
)

print("\nFeature information:")
print(feature_info.to_string(index=False))

# HIGH MISSING VALUE CHECK

MISSING_THRESHOLD = 30

high_missing = feature_info[
    feature_info["Missing_Percentage"] > MISSING_THRESHOLD
]

print("\n" + "=" * 70)
print(f"FEATURES WITH > {MISSING_THRESHOLD}% MISSING")
print("=" * 70)

if len(high_missing) == 0:
    print("None")
else:
    print(
        high_missing[
            ["Feature", "Missing_Count", "Missing_Percentage"]
        ].to_string(index=False)
    )

# CONSTANT / NEAR CONSTANT CHECK

constant_features = feature_info[
    feature_info["Unique_Values"] <= 1
]

print("\n" + "=" * 70)
print("CONSTANT FEATURES")
print("=" * 70)

if len(constant_features) == 0:
    print("None")
else:
    print(constant_features["Feature"].tolist())

# NUMERIC CORRELATION CHECK

numeric_features = candidate_df.select_dtypes(
    include=[np.number]
).columns.tolist()

if len(numeric_features) > 1:

    corr_matrix = candidate_df[numeric_features].corr()

    corr_pairs = []

    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):

            feature_1 = corr_matrix.columns[i]
            feature_2 = corr_matrix.columns[j]

            correlation = corr_matrix.iloc[i, j]

            if pd.notna(correlation):
                corr_pairs.append({
                    "Feature_1": feature_1,
                    "Feature_2": feature_2,
                    "Correlation": correlation,
                    "Absolute_Correlation": abs(correlation)
                })

    correlation_df = pd.DataFrame(corr_pairs)

    correlation_df = correlation_df.sort_values(
        by="Absolute_Correlation",
        ascending=False
    )

else:

    correlation_df = pd.DataFrame(
        columns=[
            "Feature_1",
            "Feature_2",
            "Correlation",
            "Absolute_Correlation"
        ]
    )


print("\n" + "=" * 70)
print("HIGH CORRELATION PAIRS | |Correlation| >= 0.70")
print("=" * 70)

high_corr = correlation_df[
    correlation_df["Absolute_Correlation"] >= 0.70
]

if len(high_corr) == 0:
    print("None")
else:
    print(
        high_corr[
            [
                "Feature_1",
                "Feature_2",
                "Correlation"
            ]
        ].to_string(index=False)
    )

# UNIVARIATE DEFAULT RATE BY FEATURE

univariate_results = []

for feature in candidate_df.columns:

    temp = pd.DataFrame({
        "feature": candidate_df[feature],
        "target": df[TARGET]
    })

    # Numeric feature
    if pd.api.types.is_numeric_dtype(temp["feature"]):

        try:
            temp["bin"] = pd.qcut(
                temp["feature"],
                q=10,
                duplicates="drop"
            )

            grouped = temp.groupby(
                "bin",
                observed=False
            )

            for bin_value, group in grouped:

                if len(group) == 0:
                    continue

                univariate_results.append({
                    "Feature": feature,
                    "Bin": str(bin_value),
                    "Count": len(group),
                    "Default_Count": int(group["target"].sum()),
                    "Default_Rate": group["target"].mean()
                })

        except Exception:

            univariate_results.append({
                "Feature": feature,
                "Bin": "Unable to bin",
                "Count": len(temp),
                "Default_Count": int(temp["target"].sum()),
                "Default_Rate": temp["target"].mean()
            })

    # Categorical feature
    else:

        grouped = temp.groupby(
            "feature",
            dropna=False
        )

        for category, group in grouped:

            if len(group) == 0:
                continue

            univariate_results.append({
                "Feature": feature,
                "Bin": str(category),
                "Count": len(group),
                "Default_Count": int(group["target"].sum()),
                "Default_Rate": group["target"].mean()
            })


univariate_df = pd.DataFrame(univariate_results)

# SAVE OUTPUTS

feature_info_file = OUTPUT_DIR / "feature_information.csv"
correlation_file = OUTPUT_DIR / "correlation_analysis.csv"
univariate_file = OUTPUT_DIR / "univariate_analysis.csv"
candidate_file = OUTPUT_DIR / "candidate_features.csv"

feature_info.to_csv(
    feature_info_file,
    index=False
)

correlation_df.to_csv(
    correlation_file,
    index=False
)

univariate_df.to_csv(
    univariate_file,
    index=False
)

candidate_df.to_csv(
    candidate_file,
    index=False
)

# FINAL SUMMARY
print("\n" + "=" * 70)
print("FEATURE SELECTION COMPLETE")
print("=" * 70)

print(f"Input rows       : {len(df):,}")
print(f"Candidate features: {len(candidate_df.columns)}")
print(f"High missing      : {len(high_missing)}")
print(f"Constant features : {len(constant_features)}")
print(f"High correlation pairs: {len(high_corr)}")

print("\nFiles created:")

print(f"1. {feature_info_file}")
print(f"2. {correlation_file}")
print(f"3. {univariate_file}")
print(f"4. {candidate_file}")

print("\nNext step: WOE + Binning + IV")