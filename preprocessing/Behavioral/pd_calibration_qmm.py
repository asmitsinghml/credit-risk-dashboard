import os
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2
from sklearn.metrics import roc_auc_score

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
    "pd_calibration_qmm"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("BEHAVIORAL INDIVIDUAL - TASCHЕ QMM PD CALIBRATION")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Score",
    "Rating_Grade",
    "Performance_Default",
    "Logistic_PD"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

df = df[required_columns].copy()

df["Performance_Default"] = (
    df["Performance_Default"].astype(int)
)

df["Score"] = pd.to_numeric(
    df["Score"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "Score",
        "Performance_Default"
    ]
).copy()

overall_pd = (
    df["Performance_Default"].mean()
)

model_auc = roc_auc_score(
    df["Performance_Default"],
    df["Logistic_PD"]
)

target_ar = (
    2 * model_auc - 1
)

print("\nTARGET PARAMETERS")

print(
    f"Observed Overall PD: "
    f"{overall_pd:.6f}"
)

print(
    f"Observed AUC: "
    f"{model_auc:.6f}"
)

print(
    f"Observed Accuracy Ratio: "
    f"{target_ar:.6f}"
)

if target_ar <= 0 or target_ar >= 1:
    raise ValueError(
        "Accuracy Ratio must be between 0 and 1."
    )

good = df[
    df["Performance_Default"] == 0
].copy()

bad = df[
    df["Performance_Default"] == 1
].copy()

print("\nGOOD / BAD DISTRIBUTION")

print(
    f"Good accounts: {len(good)}"
)

print(
    f"Bad accounts: {len(bad)}"
)

all_mean_score = df["Score"].mean()

all_variance_score = (
    df["Score"].var(ddof=0)
)

all_std_score = np.sqrt(
    all_variance_score
)

print("\nSCORE DISTRIBUTION")

print(
    f"Mean Score: "
    f"{all_mean_score:.6f}"
)

print(
    f"Score Variance: "
    f"{all_variance_score:.6f}"
)

print(
    f"Score Std: "
    f"{all_std_score:.6f}"
)

good_scores = np.sort(
    good["Score"].values
)

def normalized_score(score):
    position = np.searchsorted(
        good_scores,
        score,
        side="right"
    )

    cdf = (
        position + 0.5
    ) / (
        len(good_scores) + 1.0
    )

    cdf = np.clip(
        cdf,
        0.000001,
        0.999999
    )

    return norm.ppf(cdf)

df["Normalized_Score"] = (
    df["Score"]
    .apply(normalized_score)
)

mu = (
    df["Normalized_Score"].mean()
)

tau_squared = (
    df["Normalized_Score"].var(ddof=0)
)

tau = np.sqrt(
    tau_squared
)

print("\nNORMALIZED SCORE")

print(
    f"Mean normalized score: "
    f"{mu:.6f}"
)

print(
    f"Variance normalized score: "
    f"{tau_squared:.6f}"
)

print(
    f"Std normalized score: "
    f"{tau:.6f}"
)

c = (
    2 *
    norm.ppf(
        (target_ar + 1) / 2
    )
)

sigma_squared = (
    tau_squared /
    (
        1 +
        overall_pd *
        (1 - overall_pd) *
        c ** 2
    )
)

sigma = np.sqrt(
    sigma_squared
)

mu_good = (
    mu +
    overall_pd *
    sigma *
    c
)

mu_bad = (
    mu -
    (1 - overall_pd) *
    sigma *
    c
)

alpha = (
    (
        mu_bad ** 2 -
        mu_good ** 2
    ) /
    (
        2 *
        sigma_squared
    )
    +
    np.log(
        (1 - overall_pd) /
        overall_pd
    )
)

beta = (
    (
        mu_good -
        mu_bad
    ) /
    sigma_squared
)

print("\nTASCHE QMM PARAMETERS")

print(
    f"p: {overall_pd:.6f}"
)

print(
    f"AR: {target_ar:.6f}"
)

print(
    f"c: {c:.6f}"
)

print(
    f"sigma^2: {sigma_squared:.6f}"
)

print(
    f"mu_G: {mu_good:.6f}"
)

print(
    f"mu_B: {mu_bad:.6f}"
)

print(
    f"alpha: {alpha:.6f}"
)

print(
    f"beta: {beta:.6f}"
)

df["QMM_Log_Odds"] = (
    alpha +
    beta *
    df["Normalized_Score"]
)

df["QMM_PD"] = (
    1 /
    (
        1 +
        np.exp(
            df["QMM_Log_Odds"]
        )
    )
)

df["QMM_PD"] = (
    df["QMM_PD"]
    .clip(
        0.000001,
        0.999999
    )
)

print("\nQMM PD SUMMARY")

print(
    f"Minimum QMM PD: "
    f"{df['QMM_PD'].min():.6f}"
)

print(
    f"Maximum QMM PD: "
    f"{df['QMM_PD'].max():.6f}"
)

print(
    f"Mean QMM PD: "
    f"{df['QMM_PD'].mean():.6f}"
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
        Average_Normalized_Score=(
            "Normalized_Score",
            "mean"
        ),
        Average_Logistic_PD=(
            "Logistic_PD",
            "mean"
        ),
        Average_QMM_PD=(
            "QMM_PD",
            "mean"
        )
    )
    .reindex(grade_order)
)

grade_summary[
    "Observed_Default_Rate"
] = (
    grade_summary["Defaults"] /
    grade_summary["Observations"]
)

print("\nGRADE-LEVEL QMM CALIBRATION")

print(
    grade_summary[
        [
            "Observations",
            "Defaults",
            "Average_Score",
            "Average_Logistic_PD",
            "Average_QMM_PD",
            "Observed_Default_Rate"
        ]
    ]
)

valid_grades = grade_summary[
    grade_summary["Observations"].notna()
].copy()

ordered_qmm_pd = (
    valid_grades["Average_QMM_PD"]
    .values
)

monotonic = np.all(
    np.diff(ordered_qmm_pd) >= -1e-12
)

print(
    f"\nGrade PD monotonicity: "
    f"{monotonic}"
)

overall_qmm_pd = (
    df["QMM_PD"].mean()
)

print("\nOVERALL CALIBRATION CHECK")

print(
    f"Observed ODR: "
    f"{overall_pd:.6f}"
)

print(
    f"Original Mean PD: "
    f"{df['Logistic_PD'].mean():.6f}"
)

print(
    f"QMM Mean PD: "
    f"{overall_qmm_pd:.6f}"
)

if overall_qmm_pd >= overall_pd:
    print(
        "Conservatism check: PASS"
    )
else:
    print(
        "Conservatism check: REVIEW"
    )

original_auc = roc_auc_score(
    df["Performance_Default"],
    df["Logistic_PD"]
)

qmm_auc = roc_auc_score(
    df["Performance_Default"],
    df["QMM_PD"]
)

print("\nDISCRIMINATION CHECK")

print(
    f"Original AUC: "
    f"{original_auc:.6f}"
)

print(
    f"QMM AUC: "
    f"{qmm_auc:.6f}"
)

grade_summary["Expected_Defaults"] = (
    grade_summary["Average_QMM_PD"] *
    grade_summary["Observations"]
)

valid = grade_summary[
    "Observations"
].notna()

observed_defaults = (
    grade_summary.loc[
        valid,
        "Defaults"
    ].values
)

expected_defaults = (
    grade_summary.loc[
        valid,
        "Expected_Defaults"
    ].values
)

chi_square = np.sum(
    (
        observed_defaults -
        expected_defaults
    ) ** 2 /
    np.maximum(
        expected_defaults,
        1e-12
    )
)

df_chi = max(
    len(observed_defaults) - 1,
    1
)

critical_value = chi2.ppf(
    0.99,
    df_chi
)

p_value = (
    1 -
    chi2.cdf(
        chi_square,
        df_chi
    )
)

print("\nCHI-SQUARE GOODNESS OF FIT")

print(
    f"Chi-square: "
    f"{chi_square:.6f}"
)

print(
    f"Degrees of freedom: "
    f"{df_chi}"
)

print(
    f"Critical value at 1%: "
    f"{critical_value:.6f}"
)

print(
    f"P-value: "
    f"{p_value:.6f}"
)

if chi_square <= critical_value:
    print(
        "Goodness-of-fit: PASS"
    )
else:
    print(
        "Goodness-of-fit: REVIEW"
    )

parameters = pd.DataFrame({
    "Parameter": [
        "Observed_PD",
        "Observed_AUC",
        "Observed_AR",
        "Mean_Normalized_Score",
        "Variance_Normalized_Score",
        "c",
        "sigma_squared",
        "mu_good",
        "mu_bad",
        "alpha",
        "beta",
        "QMM_Mean_PD",
        "Original_AUC",
        "QMM_AUC",
        "Chi_Square",
        "Chi_Square_Critical",
        "Chi_Square_P_Value"
    ],
    "Value": [
        overall_pd,
        model_auc,
        target_ar,
        mu,
        tau_squared,
        c,
        sigma_squared,
        mu_good,
        mu_bad,
        alpha,
        beta,
        overall_qmm_pd,
        original_auc,
        qmm_auc,
        chi_square,
        critical_value,
        p_value
    ]
})

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "behavioral_qmm_calibrated_pd.csv"
    ),
    index=False
)

grade_summary.reset_index().to_csv(
    os.path.join(
        OUTPUT_DIR,
        "qmm_grade_summary.csv"
    ),
    index=False
)

parameters.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "qmm_parameters.csv"
    ),
    index=False
)

print("\nTASCHE QMM CALIBRATION COMPLETE")

print(
    "\nFiles created:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "behavioral_qmm_calibrated_pd.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "qmm_grade_summary.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "qmm_parameters.csv"
    )
)