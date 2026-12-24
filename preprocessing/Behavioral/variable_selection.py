import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

IV_FILE = (
    BASE_DIR
    / "data"
    / "interim"
    / "behavioral"
    / "woe_binning"
    / "iv_summary.csv"
)

WOE_FILE = (
    BASE_DIR
    / "data"
    / "interim"
    / "behavioral"
    / "woe_binning"
    / "woe_transformed_dataset.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "interim"
    / "behavioral"
    / "variable_selection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IV_THRESHOLD = 0.02
CORRELATION_THRESHOLD = 0.70

print("BEHAVIORAL INDIVIDUAL - VARIABLE SELECTION")

iv_df = pd.read_csv(IV_FILE)
woe_df = pd.read_csv(WOE_FILE)

print(f"\nWOE dataset shape: {woe_df.shape}")

iv_df = iv_df[
    iv_df["IV"] >= IV_THRESHOLD
].copy()

iv_df = iv_df.sort_values(
    "IV",
    ascending=False
).reset_index(drop=True)

print(f"\nVariables with IV >= {IV_THRESHOLD}: {len(iv_df)}")

candidate_features = iv_df["Feature"].tolist()

print("\nIV-selected variables:")

for feature in candidate_features:
    iv_value = iv_df.loc[
        iv_df["Feature"] == feature,
        "IV"
    ].iloc[0]

    print(f"{feature}: {iv_value:.6f}")

woe_features = [
    feature + "_WOE"
    for feature in candidate_features
    if feature + "_WOE" in woe_df.columns
]

corr_data = woe_df[woe_features].copy()

correlation_matrix = corr_data.corr()

correlation_pairs = []

for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):

        feature_1 = correlation_matrix.columns[i]
        feature_2 = correlation_matrix.columns[j]

        correlation = correlation_matrix.iloc[i, j]

        if pd.notna(correlation):

            correlation_pairs.append({
                "Feature_1": feature_1.replace("_WOE", ""),
                "Feature_2": feature_2.replace("_WOE", ""),
                "Correlation": correlation,
                "Absolute_Correlation": abs(correlation)
            })

correlation_df = pd.DataFrame(correlation_pairs)

high_corr = correlation_df[
    correlation_df["Absolute_Correlation"] >= CORRELATION_THRESHOLD
].copy()

high_corr = high_corr.sort_values(
    "Absolute_Correlation",
    ascending=False
).reset_index(drop=True)

print(
    f"\nHighly correlated WOE variable pairs "
    f"(|Correlation| >= {CORRELATION_THRESHOLD}): "
    f"{len(high_corr)}"
)

if len(high_corr) > 0:
    print(
        high_corr[
            [
                "Feature_1",
                "Feature_2",
                "Correlation"
            ]
        ].to_string(index=False)
    )
else:
    print("None")

features_to_remove = set()

for _, row in high_corr.iterrows():

    feature_1 = row["Feature_1"]
    feature_2 = row["Feature_2"]

    iv_1 = iv_df.loc[
        iv_df["Feature"] == feature_1,
        "IV"
    ].iloc[0]

    iv_2 = iv_df.loc[
        iv_df["Feature"] == feature_2,
        "IV"
    ].iloc[0]

    if iv_1 >= iv_2:
        remove_feature = feature_2
    else:
        remove_feature = feature_1

    features_to_remove.add(remove_feature)

final_features = [
    feature
    for feature in candidate_features
    if feature not in features_to_remove
]

final_iv_df = iv_df[
    iv_df["Feature"].isin(final_features)
].copy()

final_iv_df = final_iv_df.sort_values(
    "IV",
    ascending=False
).reset_index(drop=True)

final_woe_columns = [
    feature + "_WOE"
    for feature in final_features
]

final_woe_df = woe_df[
    final_woe_columns + ["Performance_Default"]
].copy()

iv_output = OUTPUT_DIR / "iv_selected_variables.csv"
corr_output = OUTPUT_DIR / "woe_correlation_analysis.csv"
removed_output = OUTPUT_DIR / "correlation_removed_variables.csv"
final_output = OUTPUT_DIR / "final_woe_variables.csv"

final_iv_df.to_csv(
    iv_output,
    index=False
)

correlation_df.to_csv(
    corr_output,
    index=False
)

removed_df = iv_df[
    iv_df["Feature"].isin(features_to_remove)
].copy()

removed_df.to_csv(
    removed_output,
    index=False
)

final_woe_df.to_csv(
    final_output,
    index=False
)

print("\nVARIABLES REMOVED DUE TO HIGH CORRELATION:")

if len(removed_df) > 0:
    print(
        removed_df[
            ["Feature", "IV"]
        ].to_string(index=False)
    )
else:
    print("None")

print("\nFINAL VARIABLES FOR LOGISTIC REGRESSION:")

for feature in final_features:

    iv_value = final_iv_df.loc[
        final_iv_df["Feature"] == feature,
        "IV"
    ].iloc[0]

    print(f"{feature}: IV = {iv_value:.6f}")

print("\nVariable selection complete.")

print(f"Initial IV-selected variables: {len(candidate_features)}")
print(f"Correlation-removed variables: {len(features_to_remove)}")
print(f"Final variables: {len(final_features)}")

print("\nFiles created:")
print(iv_output)
print(corr_output)
print(removed_output)
print(final_output)

print("\nNext step: Logistic Regression")