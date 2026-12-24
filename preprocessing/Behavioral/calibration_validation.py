import os
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from scipy.stats import chi2


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "data" / "interim" / "behavioral"

FINAL_CALIBRATION_DATA = os.path.join(
    BASE_DIR,
    "final_calibration",
    "behavioral_final_calibrated_pd.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "calibration_validation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def calculate_auc(y, pd_values):
    if len(np.unique(y)) < 2:
        return np.nan

    return roc_auc_score(y, pd_values)


def calculate_chi_square(y, predicted_pd, n_bins=10):

    data = pd.DataFrame({
        "Target": y,
        "PD": predicted_pd
    })

    data["Bin"] = pd.qcut(
        data["PD"],
        q=n_bins,
        duplicates="drop"
    )

    grouped = (
        data
        .groupby("Bin", observed=False)
        .agg(
            Observations=("Target", "count"),
            Defaults=("Target", "sum"),
            Expected_Defaults=("PD", "sum")
        )
        .reset_index()
    )

    grouped["Non_Defaults"] = (
        grouped["Observations"] -
        grouped["Defaults"]
    )

    grouped["Expected_Non_Defaults"] = (
        grouped["Observations"] -
        grouped["Expected_Defaults"]
    )

    grouped["Default_Component"] = np.where(
        grouped["Expected_Defaults"] > 0,
        (
            grouped["Defaults"] -
            grouped["Expected_Defaults"]
        ) ** 2 /
        grouped["Expected_Defaults"],
        0
    )

    grouped["Non_Default_Component"] = np.where(
        grouped["Expected_Non_Defaults"] > 0,
        (
            grouped["Non_Defaults"] -
            grouped["Expected_Non_Defaults"]
        ) ** 2 /
        grouped["Expected_Non_Defaults"],
        0
    )

    chi_square = (
        grouped["Default_Component"].sum() +
        grouped["Non_Default_Component"].sum()
    )

    df = max(len(grouped) - 1, 1)

    critical_value = chi2.ppf(
        0.95,
        df
    )

    p_value = 1 - chi2.cdf(
        chi_square,
        df
    )

    return (
        chi_square,
        df,
        critical_value,
        p_value,
        grouped
    )


def calibration_statistics(y, pd_values):

    clipped_pd = np.clip(
        pd_values,
        1e-6,
        1 - 1e-6
    )

    logit_pd = np.log(
        clipped_pd /
        (1 - clipped_pd)
    )

    model = LogisticRegression(
        max_iter=2000
    )

    model.fit(
        logit_pd.reshape(-1, 1),
        y
    )

    intercept = model.intercept_[0]
    slope = model.coef_[0][0]

    return intercept, slope


def main():

    print("\nLoading final calibration dataset...")

    data = pd.read_csv(
        FINAL_CALIBRATION_DATA
    )

    print(
        f"Dataset shape: {data.shape}"
    )

    required_columns = [
        "Score",
        "Rating_Grade",
        "Logistic_PD",
        "Performance_Default",
        "Final_PD"
    ]

    for column in required_columns:

        if column not in data.columns:

            raise ValueError(
                f"Missing column: {column}"
            )

    y = data[
        "Performance_Default"
    ].astype(int)

    original_pd = data[
        "Logistic_PD"
    ].astype(float)

    final_pd = data[
        "Final_PD"
    ].astype(float)

    score = data[
        "Score"
    ].astype(float)

    grade = data[
        "Rating_Grade"
    ]

    observed_odr = y.mean()

    print("\nTarget Distribution:")

    print(
        y.value_counts()
    )

    print("\nObserved Default Rate:")

    print(
        f"{observed_odr:.6f}"
    )

    print("\nPD Summary:")

    print(
        f"Original Logistic PD: "
        f"{original_pd.mean():.6f}"
    )

    print(
        f"Final Calibrated PD: "
        f"{final_pd.mean():.6f}"
    )

    print(
        f"Original PD / ODR: "
        f"{original_pd.mean() / observed_odr:.6f}"
    )

    print(
        f"Final PD / ODR: "
        f"{final_pd.mean() / observed_odr:.6f}"
    )

    print("\nDiscrimination Validation:")

    original_auc = calculate_auc(
        y,
        original_pd
    )

    final_auc = calculate_auc(
        y,
        final_pd
    )

    original_ar = (
        2 * original_auc - 1
    )

    final_ar = (
        2 * final_auc - 1
    )

    auc_difference = (
        final_auc -
        original_auc
    )

    ar_difference = (
        final_ar -
        original_ar
    )

    print(
        f"Original AUC: "
        f"{original_auc:.6f}"
    )

    print(
        f"Final Calibrated AUC: "
        f"{final_auc:.6f}"
    )

    print(
        f"Original AR: "
        f"{original_ar:.6f}"
    )

    print(
        f"Final Calibrated AR: "
        f"{final_ar:.6f}"
    )

    print(
        f"AUC Difference: "
        f"{auc_difference:.6f}"
    )

    print(
        f"AR Difference: "
        f"{ar_difference:.6f}"
    )

    if abs(auc_difference) <= 0.01:

        auc_status = "PASS"

    else:

        auc_status = "REVIEW"

    print(
        f"AUC Preservation: "
        f"{auc_status}"
    )

    print("\nBrier Score:")

    original_brier = brier_score_loss(
        y,
        original_pd
    )

    final_brier = brier_score_loss(
        y,
        final_pd
    )

    print(
        f"Original Brier: "
        f"{original_brier:.6f}"
    )

    print(
        f"Final Brier: "
        f"{final_brier:.6f}"
    )

    print("\nCalibration Bias:")

    original_bias = (
        original_pd.mean() -
        observed_odr
    )

    final_bias = (
        final_pd.mean() -
        observed_odr
    )

    print(
        f"Original Bias: "
        f"{original_bias:.6f}"
    )

    print(
        f"Final Bias: "
        f"{final_bias:.6f}"
    )

    if abs(final_bias) <= abs(original_bias):

        bias_status = "PASS"

    else:

        bias_status = "REVIEW"

    print(
        f"Bias Improvement: "
        f"{bias_status}"
    )

    print("\nCalibration Slope and Intercept:")

    original_intercept, original_slope = (
        calibration_statistics(
            y.values,
            original_pd.values
        )
    )

    final_intercept, final_slope = (
        calibration_statistics(
            y.values,
            final_pd.values
        )
    )

    print(
        f"Original Intercept: "
        f"{original_intercept:.6f}"
    )

    print(
        f"Original Slope: "
        f"{original_slope:.6f}"
    )

    print(
        f"Final Intercept: "
        f"{final_intercept:.6f}"
    )

    print(
        f"Final Slope: "
        f"{final_slope:.6f}"
    )

    print("\nGrade-Level Validation:")

    grade_summary = (
        pd.DataFrame({
            "Rating_Grade": grade,
            "Score": score,
            "Target": y,
            "Original_PD": original_pd,
            "Final_PD": final_pd
        })
        .groupby("Rating_Grade")
        .agg(
            Observations=("Target", "count"),
            Defaults=("Target", "sum"),
            Observed_DR=("Target", "mean"),
            Mean_Score=("Score", "mean"),
            Mean_Original_PD=("Original_PD", "mean"),
            Mean_Final_PD=("Final_PD", "mean")
        )
        .reset_index()
    )

    grade_order = {
        "A": 1,
        "B": 2,
        "C": 3,
        "D": 4,
        "E": 5,
        "F": 6,
        "G": 7
    }

    grade_summary["Grade_Order"] = (
        grade_summary["Rating_Grade"]
        .map(grade_order)
    )

    grade_summary = (
        grade_summary
        .sort_values("Grade_Order")
        .drop(columns="Grade_Order")
    )

    print(
        grade_summary.to_string(
            index=False
        )
    )

    grade_pd_monotonic = (
        grade_summary["Mean_Final_PD"]
        .is_monotonic_increasing
    )

    observed_dr_monotonic = (
        grade_summary["Observed_DR"]
        .is_monotonic_increasing
    )

    print("\nGrade PD Monotonicity:")

    print(
        "PASS"
        if grade_pd_monotonic
        else "REVIEW"
    )

    print("\nObserved DR Monotonicity:")

    print(
        "PASS"
        if observed_dr_monotonic
        else "REVIEW"
    )

    print("\nScore Direction:")

    score_pd_correlation = np.corrcoef(
        score,
        final_pd
    )[0, 1]

    print(
        f"Score vs Final PD correlation: "
        f"{score_pd_correlation:.6f}"
    )

    if score_pd_correlation < 0:

        score_direction_status = "PASS"

    else:

        score_direction_status = "REVIEW"

    print(
        f"Score Direction: "
        f"{score_direction_status}"
    )

    print("\nGoodness-of-Fit:")

    (
        chi_square,
        chi_df,
        critical_value,
        p_value,
        gof_table
    ) = calculate_chi_square(
        y.values,
        final_pd.values,
        n_bins=10
    )

    print(
        f"Chi-square: "
        f"{chi_square:.6f}"
    )

    print(
        f"Degrees of freedom: "
        f"{chi_df}"
    )

    print(
        f"Critical value: "
        f"{critical_value:.6f}"
    )

    print(
        f"P-value: "
        f"{p_value:.10f}"
    )

    if chi_square <= critical_value:

        gof_status = "PASS"

    else:

        gof_status = "REVIEW"

    print(
        f"Goodness-of-Fit: "
        f"{gof_status}"
    )

    print("\nPortfolio Conservatism:")

    if final_pd.mean() >= observed_odr:

        portfolio_status = "PASS"

    else:

        portfolio_status = "REVIEW"

    print(
        f"Final PD >= ODR: "
        f"{portfolio_status}"
    )

    print(
        f"Final PD - ODR: "
        f"{final_pd.mean() - observed_odr:.6f}"
    )

    print("\nFinal Validation Summary:")

    summary = pd.DataFrame({
        "Metric": [
            "Observed ODR",
            "Original Mean PD",
            "Final Mean PD",
            "Original AUC",
            "Final AUC",
            "Original AR",
            "Final AR",
            "AUC Difference",
            "AR Difference",
            "Original Brier",
            "Final Brier",
            "Original Intercept",
            "Original Slope",
            "Final Intercept",
            "Final Slope",
            "Original Bias",
            "Final Bias",
            "Original PD / ODR",
            "Final PD / ODR",
            "Chi-square",
            "Critical Value",
            "P-value",
            "Score Direction",
            "Grade PD Monotonicity",
            "Observed DR Monotonicity",
            "Portfolio PD >= ODR",
            "AUC Preservation",
            "Goodness-of-Fit",
            "Bias Improvement"
        ],
        "Value": [
            observed_odr,
            original_pd.mean(),
            final_pd.mean(),
            original_auc,
            final_auc,
            original_ar,
            final_ar,
            auc_difference,
            ar_difference,
            original_brier,
            final_brier,
            original_intercept,
            original_slope,
            final_intercept,
            final_slope,
            original_bias,
            final_bias,
            original_pd.mean() / observed_odr,
            final_pd.mean() / observed_odr,
            chi_square,
            critical_value,
            p_value,
            score_direction_status,
            "PASS" if grade_pd_monotonic else "REVIEW",
            "PASS" if observed_dr_monotonic else "REVIEW",
            portfolio_status,
            auc_status,
            gof_status,
            bias_status
        ]
    })

    print(
        summary.to_string(
            index=False
        )
    )

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "calibration_validation_summary.csv"
        ),
        index=False
    )

    grade_summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "calibration_validation_grade_summary.csv"
        ),
        index=False
    )

    gof_table.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "calibration_validation_gof.csv"
        ),
        index=False
    )

    validation_dataset = pd.DataFrame({
        "Score": score,
        "Rating_Grade": grade,
        "Performance_Default": y,
        "Logistic_PD": original_pd,
        "Final_PD": final_pd
    })

    validation_dataset.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "calibration_validation_dataset.csv"
        ),
        index=False
    )

    print("\nValidation files saved successfully.")

    print(
        f"\nOutput folder: "
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()