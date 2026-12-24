import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import chi2

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "interim",
    "behavioral",
    "scorecard",
    "behavioral_scorecard_dataset.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "interim",
    "behavioral",
    "pd_calibration"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("BEHAVIORAL INDIVIDUAL - PD CALIBRATION")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Score",
    "Rating_Grade",
    "Performance_Default",
    "Logistic_PD"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

df = df[required_columns].copy()

df["Performance_Default"] = (
    df["Performance_Default"].astype(int)
)

overall_odr = (
    df["Performance_Default"].mean()
)

overall_logistic_pd = (
    df["Logistic_PD"].mean()
)

print(f"\nOverall Observed Default Rate: {overall_odr:.6f}")
print(f"Overall Logistic PD: {overall_logistic_pd:.6f}")

grade_order = ["A", "B", "C", "D", "E", "F", "G"]

grade_summary = (
    df.groupby("Rating_Grade")
    .agg(
        Observations=("Performance_Default", "size"),
        Defaults=("Performance_Default", "sum"),
        Average_Score=("Score", "mean"),
        Average_Logistic_PD=("Logistic_PD", "mean")
    )
    .reindex(grade_order)
)

grade_summary["Observed_Default_Rate"] = (
    grade_summary["Defaults"] /
    grade_summary["Observations"]
)

grade_summary["Observed_Default_Rate"] = (
    grade_summary["Observed_Default_Rate"].fillna(0)
)

print("\nGRADE-LEVEL SUMMARY")
print(grade_summary)

calibration_data = grade_summary[
    grade_summary["Observations"].notna()
].copy()

calibration_data["Defaults"] = (
    calibration_data["Defaults"].astype(int)
)

calibration_data["Observations"] = (
    calibration_data["Observations"].astype(int)
)

calibration_data["Smoothed_Defaults"] = (
    calibration_data["Defaults"] + 0.5
)

calibration_data["Smoothed_Non_Defaults"] = (
    calibration_data["Observations"]
    - calibration_data["Defaults"]
    + 0.5
)

calibration_data["Smoothed_Default_Rate"] = (
    calibration_data["Smoothed_Defaults"] /
    (
        calibration_data["Smoothed_Defaults"] +
        calibration_data["Smoothed_Non_Defaults"]
    )
)

calibration_data["Observed_Log_Odds"] = np.log(
    (
        1 -
        calibration_data["Smoothed_Default_Rate"]
    ) /
    calibration_data["Smoothed_Default_Rate"]
)

x = calibration_data["Average_Score"].values
y = calibration_data["Observed_Log_Odds"].values

slope, intercept = np.polyfit(x, y, 1)

calibration_data["Fitted_Log_Odds"] = (
    intercept +
    slope * calibration_data["Average_Score"]
)

calibration_data["Calibrated_PD"] = (
    1 /
    (
        1 +
        np.exp(calibration_data["Fitted_Log_Odds"])
    )
)

calibration_data["Calibrated_PD"] = (
    calibration_data["Calibrated_PD"]
    .clip(0.000001, 0.999999)
)

print("\nLOG-ODDS CALIBRATION")

print(f"Intercept: {intercept:.6f}")
print(f"Slope: {slope:.6f}")

ss_res = np.sum(
    (
        y -
        calibration_data["Fitted_Log_Odds"].values
    ) ** 2
)

ss_tot = np.sum(
    (
        y -
        np.mean(y)
    ) ** 2
)

r_squared = (
    1 -
    ss_res / ss_tot
)

print(f"R-squared: {r_squared:.6f}")

grade_summary = grade_summary.join(
    calibration_data[
        [
            "Smoothed_Default_Rate",
            "Observed_Log_Odds",
            "Fitted_Log_Odds",
            "Calibrated_PD"
        ]
    ]
)

print("\nCALIBRATED GRADE-LEVEL PD")

print(
    grade_summary[
        [
            "Observations",
            "Defaults",
            "Average_Score",
            "Average_Logistic_PD",
            "Observed_Default_Rate",
            "Calibrated_PD"
        ]
    ]
)

df = df.merge(
    grade_summary[
        ["Calibrated_PD"]
    ],
    left_on="Rating_Grade",
    right_index=True,
    how="left"
)

df["Calibrated_PD"] = (
    df["Calibrated_PD"]
    .fillna(df["Logistic_PD"])
)

df["Calibrated_PD"] = (
    df["Calibrated_PD"]
    .clip(0.000001, 0.999999)
)

calibrated_mean_pd = (
    df["Calibrated_PD"].mean()
)

print("\nOVERALL CALIBRATION CHECK")

print(f"Observed ODR: {overall_odr:.6f}")
print(
    f"Original Mean PD: "
    f"{overall_logistic_pd:.6f}"
)
print(
    f"Calibrated Mean PD: "
    f"{calibrated_mean_pd:.6f}"
)

if calibrated_mean_pd >= overall_odr:
    print("Conservatism check: PASS")
else:
    print("Conservatism check: REVIEW")

valid_grades = grade_summary[
    grade_summary["Observations"].notna()
].copy()

ordered_pd = (
    valid_grades["Calibrated_PD"]
    .values
)

monotonic = np.all(
    np.diff(ordered_pd) >= -1e-12
)

print(
    f"Grade PD monotonicity: "
    f"{monotonic}"
)

grade_check = valid_grades[
    [
        "Observations",
        "Defaults",
        "Observed_Default_Rate",
        "Average_Logistic_PD",
        "Calibrated_PD"
    ]
].copy()

grade_check["Expected_Defaults"] = (
    grade_check["Calibrated_PD"] *
    grade_check["Observations"]
)

chi_square_stat = np.sum(
    (
        grade_check["Defaults"] -
        grade_check["Expected_Defaults"]
    ) ** 2 /
    np.maximum(
        grade_check["Expected_Defaults"],
        1e-12
    )
)

degrees_freedom = max(
    len(grade_check) - 1,
    1
)

critical_value = chi2.ppf(
    0.99,
    degrees_freedom
)

p_value = (
    1 -
    chi2.cdf(
        chi_square_stat,
        degrees_freedom
    )
)

print("\nCHI-SQUARE GOODNESS OF FIT")

print(
    f"Chi-square statistic: "
    f"{chi_square_stat:.6f}"
)

print(
    f"Degrees of freedom: "
    f"{degrees_freedom}"
)

print(
    f"Critical value at 1%: "
    f"{critical_value:.6f}"
)

print(
    f"P-value: "
    f"{p_value:.6f}"
)

if chi_square_stat <= critical_value:
    print("Goodness-of-fit: PASS")
else:
    print("Goodness-of-fit: REVIEW")

original_auc = roc_auc_score(
    df["Performance_Default"],
    df["Logistic_PD"]
)

calibrated_auc = roc_auc_score(
    df["Performance_Default"],
    df["Calibrated_PD"]
)

print("\nDISCRIMINATION CHECK")

print(
    f"Original PD AUC: "
    f"{original_auc:.6f}"
)

print(
    f"Calibrated PD AUC: "
    f"{calibrated_auc:.6f}"
)

calibration_parameters = pd.DataFrame({
    "Parameter": [
        "Observed_Default_Rate",
        "Original_Mean_PD",
        "Calibrated_Mean_PD",
        "Intercept",
        "Slope",
        "R_Squared",
        "Chi_Square",
        "Critical_Value_1pct",
        "P_Value",
        "Original_AUC",
        "Calibrated_AUC"
    ],
    "Value": [
        overall_odr,
        overall_logistic_pd,
        calibrated_mean_pd,
        intercept,
        slope,
        r_squared,
        chi_square_stat,
        critical_value,
        p_value,
        original_auc,
        calibrated_auc
    ]
})

grade_output = (
    grade_summary
    .reset_index()
)

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "behavioral_calibrated_pd_dataset.csv"
    ),
    index=False
)

grade_output.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "calibration_grade_summary.csv"
    ),
    index=False
)

calibration_parameters.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "calibration_parameters.csv"
    ),
    index=False
)

print("\nPD CALIBRATION COMPLETE")

print("\nFiles created:")

print(
    os.path.join(
        OUTPUT_DIR,
        "behavioral_calibrated_pd_dataset.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "calibration_grade_summary.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "calibration_parameters.csv"
    )
)