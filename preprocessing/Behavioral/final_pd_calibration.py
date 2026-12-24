import os
import numpy as np
import pandas as pd

from scipy.stats import norm, chi2
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score


BASE_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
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
    "final_calibration"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


print("BEHAVIORAL INDIVIDUAL - FINAL PD CALIBRATION")


df = pd.read_csv(INPUT_FILE)


required_columns = [
    "Score",
    "Rating_Grade",
    "Logistic_PD",
    "Performance_Default"
]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )


df = df[required_columns].copy()


df["Score"] = pd.to_numeric(
    df["Score"],
    errors="coerce"
)

df["Logistic_PD"] = pd.to_numeric(
    df["Logistic_PD"],
    errors="coerce"
)

df["Performance_Default"] = pd.to_numeric(
    df["Performance_Default"],
    errors="coerce"
).astype("Int64")


df = df.dropna(
    subset=[
        "Score",
        "Rating_Grade",
        "Logistic_PD",
        "Performance_Default"
    ]
).copy()


df["Performance_Default"] = (
    df["Performance_Default"].astype(int)
)


overall_odr = (
    df["Performance_Default"].mean()
)


original_auc = roc_auc_score(
    df["Performance_Default"],
    df["Logistic_PD"]
)


original_ar = (
    2 * original_auc - 1
)


print("\nBASE MODEL")

print(
    f"Observations: {len(df)}"
)

print(
    f"Observed ODR: {overall_odr:.6f}"
)

print(
    f"Mean Logistic PD: {df['Logistic_PD'].mean():.6f}"
)

print(
    f"Original AUC: {original_auc:.6f}"
)

print(
    f"Original AR: {original_ar:.6f}"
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


grade = (
    df.groupby("Rating_Grade")
    .agg(
        Observations=(
            "Performance_Default",
            "size"
        ),
        Defaults=(
            "Performance_Default",
            "sum"
        ),
        Average_Score=(
            "Score",
            "mean"
        ),
        Average_Logistic_PD=(
            "Logistic_PD",
            "mean"
        )
    )
    .reindex(grade_order)
)


grade = grade[
    grade["Observations"].notna()
].copy()


grade["Observed_DR"] = (
    grade["Defaults"] /
    grade["Observations"]
)


z_value = norm.ppf(
    0.999
)


grade["CI_Width"] = (
    z_value *
    np.sqrt(
        grade["Observed_DR"] *
        (
            1 -
            grade["Observed_DR"]
        ) /
        grade["Observations"]
    )
)


grade["CI_Lower"] = (
    grade["Observed_DR"] -
    grade["CI_Width"]
).clip(
    lower=0
)


grade["CI_Upper"] = (
    grade["Observed_DR"] +
    grade["CI_Width"]
).clip(
    upper=1
)


grade["Initial_Status"] = "Within_CI"


grade.loc[
    grade["Average_Logistic_PD"] >
    grade["CI_Upper"],
    "Initial_Status"
] = "Overestimation"


grade.loc[
    grade["Average_Logistic_PD"] <
    grade["CI_Lower"],
    "Initial_Status"
] = "Underestimation"


print("\n99.9% CALIBRATION CONFIDENCE INTERVAL")

print(
    grade[
        [
            "Observations",
            "Defaults",
            "Average_Logistic_PD",
            "Observed_DR",
            "CI_Lower",
            "CI_Upper",
            "Initial_Status"
        ]
    ]
)


valid_grade = grade[
    grade["Defaults"] > 0
].copy()


if len(valid_grade) < 2:

    raise ValueError(
        "Not enough grades with defaults "
        "for log-odds calibration."
    )


print("\nINITIAL LOG-ODDS CALIBRATION")


valid_grade["Smoothed_DR"] = (
    (
        valid_grade["Defaults"] +
        0.5
    ) /
    (
        valid_grade["Observations"] +
        1
    )
)


valid_grade["Observed_Log_Odds"] = np.log(
    (
        1 -
        valid_grade["Smoothed_DR"]
    ) /
    valid_grade["Smoothed_DR"]
)


x = valid_grade[
    "Average_Score"
].values


y = valid_grade[
    "Observed_Log_Odds"
].values


slope, intercept = np.polyfit(
    x,
    y,
    1
)


print(
    f"Intercept: {intercept:.6f}"
)

print(
    f"Slope: {slope:.6f}"
)


def score_to_pd(
    score_values,
    delta
):

    log_odds = (
        intercept -
        delta +
        slope *
        score_values
    )

    log_odds = np.clip(
        log_odds,
        -30,
        30
    )

    probability = (
        1 /
        (
            1 +
            np.exp(log_odds)
        )
    )

    return probability


def individual_pd(
    delta
):

    return score_to_pd(
        df["Score"].values,
        delta
    )


def portfolio_pd(
    delta
):

    return individual_pd(
        delta
    ).mean()


def grade_expected_defaults(
    delta
):

    temp = pd.DataFrame({
        "Rating_Grade": df["Rating_Grade"],
        "PD": individual_pd(delta)
    })

    expected_defaults = (
        temp.groupby("Rating_Grade")["PD"]
        .sum()
        .reindex(
            grade.index,
            fill_value=0
        )
    )

    return expected_defaults


def chi_square_value(
    delta
):

    expected_defaults = (
        grade_expected_defaults(
            delta
        )
    )

    observed_defaults = (
        grade["Defaults"]
    )

    components = (
        (
            observed_defaults -
            expected_defaults
        ) ** 2
        /
        np.maximum(
            expected_defaults,
            1e-12
        )
    )

    return components.sum()


print("\nSECOND-LEVEL DELTA OPTIMIZATION")


optimization = minimize_scalar(
    chi_square_value,
    bounds=(-5, 5),
    method="bounded"
)


candidate_delta = optimization.x


candidate_portfolio_pd = (
    portfolio_pd(
        candidate_delta
    )
)


print(
    f"Unconstrained Delta: "
    f"{candidate_delta:.6f}"
)

print(
    f"Unconstrained Portfolio PD: "
    f"{candidate_portfolio_pd:.6f}"
)


if candidate_portfolio_pd >= overall_odr:

    optimal_delta = candidate_delta

else:

    print(
        "Applying portfolio ODR constraint."
    )

    feasible_grid = np.linspace(
        -5,
        5,
        2001
    )

    feasible_results = []

    for delta in feasible_grid:

        current_portfolio_pd = (
            portfolio_pd(
                delta
            )
        )

        if current_portfolio_pd >= overall_odr:

            feasible_results.append(
                (
                    chi_square_value(delta),
                    delta,
                    current_portfolio_pd
                )
            )

    if len(feasible_results) == 0:

        raise ValueError(
            "No feasible calibration delta "
            "satisfies Portfolio PD >= ODR."
        )

    feasible_results.sort(
        key=lambda item: item[0]
    )

    optimal_delta = (
        feasible_results[0][1]
    )


final_pd = individual_pd(
    optimal_delta
)


final_pd = np.clip(
    final_pd,
    0.000001,
    0.999999
)


final_portfolio_pd = (
    final_pd.mean()
)


final_auc = roc_auc_score(
    df["Performance_Default"],
    final_pd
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


final_chi_square = (
    chi_square_value(
        optimal_delta
    )
)


chi_df = max(
    len(grade) - 1,
    1
)


chi_critical = chi2.ppf(
    0.95,
    chi_df
)


chi_p_value = (
    1 -
    chi2.cdf(
        final_chi_square,
        chi_df
    )
)


df["Final_PD"] = final_pd


print("\nFINAL CALIBRATION RESULTS")


print(
    f"Optimal Delta: "
    f"{optimal_delta:.6f}"
)

print(
    f"Observed ODR: "
    f"{overall_odr:.6f}"
)

print(
    f"Original Mean PD: "
    f"{df['Logistic_PD'].mean():.6f}"
)

print(
    f"Final Mean PD: "
    f"{final_portfolio_pd:.6f}"
)

print(
    f"Original AUC: "
    f"{original_auc:.6f}"
)

print(
    f"Final AUC: "
    f"{final_auc:.6f}"
)

print(
    f"Original AR: "
    f"{original_ar:.6f}"
)

print(
    f"Final AR: "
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

print(
    f"Final Chi-square: "
    f"{final_chi_square:.6f}"
)

print(
    f"Chi-square Critical Value: "
    f"{chi_critical:.6f}"
)

print(
    f"Chi-square P-value: "
    f"{chi_p_value:.10f}"
)


grade_final = (
    df.groupby("Rating_Grade")
    .agg(
        Observations=(
            "Performance_Default",
            "size"
        ),
        Defaults=(
            "Performance_Default",
            "sum"
        ),
        Average_Score=(
            "Score",
            "mean"
        ),
        Mean_Original_PD=(
            "Logistic_PD",
            "mean"
        ),
        Mean_Final_PD=(
            "Final_PD",
            "mean"
        )
    )
    .reindex(grade_order)
)


grade_final = grade_final[
    grade_final["Observations"].notna()
].copy()


grade_final["Observed_DR"] = (
    grade_final["Defaults"] /
    grade_final["Observations"]
)


grade_final["Final_Bias"] = (
    grade_final["Mean_Final_PD"] -
    grade_final["Observed_DR"]
)


grade_final["Final_PD_ODR_Ratio"] = np.where(
    grade_final["Observed_DR"] > 0,
    grade_final["Mean_Final_PD"] /
    grade_final["Observed_DR"],
    np.nan
)


grade_final["Predicted_Defaults"] = (
    grade_final["Mean_Final_PD"] *
    grade_final["Observations"]
)


grade_pd_monotonic = (
    grade_final["Mean_Final_PD"]
    .is_monotonic_increasing
)


observed_dr_monotonic = (
    grade_final["Observed_DR"]
    .is_monotonic_increasing
)


print("\nFINAL CALIBRATED PD BY GRADE")


print(
    grade_final[
        [
            "Observations",
            "Defaults",
            "Mean_Original_PD",
            "Observed_DR",
            "Mean_Final_PD",
            "Final_Bias",
            "Final_PD_ODR_Ratio"
        ]
    ]
)


original_bias = (
    df["Logistic_PD"].mean() -
    overall_odr
)


final_bias = (
    final_portfolio_pd -
    overall_odr
)


portfolio_status = (
    "PASS"
    if final_portfolio_pd >= overall_odr
    else "REVIEW"
)


gof_status = (
    "PASS"
    if final_chi_square <= chi_critical
    else "REVIEW"
)


monotonicity_status = (
    "PASS"
    if grade_pd_monotonic
    else "REVIEW"
)


auc_status = (
    "PASS"
    if abs(auc_difference) <= 0.01
    else "REVIEW"
)


bias_status = (
    "PASS"
    if abs(final_bias) <= abs(original_bias)
    else "REVIEW"
)


print("\nVALIDATION STATUS")


print(
    f"Portfolio PD >= ODR: "
    f"{portfolio_status}"
)

print(
    f"Grade PD Monotonicity: "
    f"{monotonicity_status}"
)

print(
    f"Observed DR Monotonicity: "
    f"{'PASS' if observed_dr_monotonic else 'REVIEW'}"
)

print(
    f"Discrimination Preservation: "
    f"{auc_status}"
)

print(
    f"Goodness-of-Fit: "
    f"{gof_status}"
)

print(
    f"Bias Improvement: "
    f"{bias_status}"
)


parameters = pd.DataFrame({
    "Parameter": [
        "Observed_ODR",
        "Original_Mean_PD",
        "Original_AUC",
        "Original_AR",
        "LogOdds_Intercept",
        "LogOdds_Slope",
        "Optimal_Delta",
        "Final_Mean_PD",
        "Final_AUC",
        "Final_AR",
        "AUC_Difference",
        "AR_Difference",
        "Original_Bias",
        "Final_Bias",
        "Final_ChiSquare",
        "ChiSquare_DF",
        "ChiSquare_Critical",
        "ChiSquare_PValue",
        "Portfolio_PD_GE_ODR",
        "Grade_PD_Monotonicity",
        "Observed_DR_Monotonicity",
        "Discrimination_Preservation",
        "Goodness_of_Fit",
        "Bias_Improvement"
    ],
    "Value": [
        overall_odr,
        df["Logistic_PD"].mean(),
        original_auc,
        original_ar,
        intercept,
        slope,
        optimal_delta,
        final_portfolio_pd,
        final_auc,
        final_ar,
        auc_difference,
        ar_difference,
        original_bias,
        final_bias,
        final_chi_square,
        chi_df,
        chi_critical,
        chi_p_value,
        portfolio_status,
        monotonicity_status,
        "PASS"
        if observed_dr_monotonic
        else "REVIEW",
        auc_status,
        gof_status,
        bias_status
    ]
})


df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "behavioral_final_calibrated_pd.csv"
    ),
    index=False
)


grade_final.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "final_calibration_grade_summary.csv"
    )
)


parameters.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "final_calibration_parameters.csv"
    ),
    index=False
)


print("\nFINAL PD CALIBRATION COMPLETE")

print(
    "\nFiles saved:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "behavioral_final_calibrated_pd.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "final_calibration_grade_summary.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "final_calibration_parameters.csv"
    )
)