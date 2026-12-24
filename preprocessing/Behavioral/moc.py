import os
import numpy as np
import pandas as pd

from scipy.stats import norm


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
    "final_calibration",
    "behavioral_final_calibrated_pd.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "interim",
    "behavioral",
    "moc"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


print("BEHAVIORAL INDIVIDUAL - MARGIN OF CONSERVATISM")


df = pd.read_csv(
    INPUT_FILE
)


required_columns = [
    "Score",
    "Rating_Grade",
    "Logistic_PD",
    "Performance_Default",
    "Final_PD"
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


df["Score"] = pd.to_numeric(
    df["Score"],
    errors="coerce"
)

df["Logistic_PD"] = pd.to_numeric(
    df["Logistic_PD"],
    errors="coerce"
)

df["Final_PD"] = pd.to_numeric(
    df["Final_PD"],
    errors="coerce"
)

df["Performance_Default"] = pd.to_numeric(
    df["Performance_Default"],
    errors="coerce"
)


df = df.dropna(
    subset=[
        "Score",
        "Rating_Grade",
        "Logistic_PD",
        "Performance_Default",
        "Final_PD"
    ]
).copy()


df["Performance_Default"] = (
    df["Performance_Default"]
    .astype(int)
)


n_obligors = len(df)

n_defaults = (
    df["Performance_Default"]
    .sum()
)


observed_dr = (
    n_defaults /
    n_obligors
)


mean_final_pd = (
    df["Final_PD"].mean()
)


print("\nBASE PD INFORMATION")

print(
    f"Number of obligors: "
    f"{n_obligors}"
)

print(
    f"Number of defaults: "
    f"{n_defaults}"
)

print(
    f"Observed Default Rate: "
    f"{observed_dr:.6f}"
)

print(
    f"Mean Final Calibrated PD: "
    f"{mean_final_pd:.6f}"
)


print("\nCATEGORY A ASSESSMENT")


category_a = []


category_a.append({
    "Issue":
    "Historical data and methodological deficiencies",

    "Category":
    "A",

    "Evidence":
    "Earlier development-stage data checks identified missing or affected observations; the current model-development dataset applies documented filtering and preprocessing.",

    "Quantified":
    "No",

    "MoC":
    0.0,

    "Status":
    "Corrected / not separately quantified"
})


category_a.append({
    "Issue":
    "Default trigger and default date consistency",

    "Category":
    "A",

    "Evidence":
    "Default status generation and reconciliation checks were performed during model development.",

    "Quantified":
    "No",

    "MoC":
    0.0,

    "Status":
    "No residual deficiency quantified"
})


category_a.append({
    "Issue":
    "Risk-driver data quality",

    "Category":
    "A",

    "Evidence":
    "Feature-level missingness and data-quality checks were performed before model development.",

    "Quantified":
    "No",

    "MoC":
    0.0,

    "Status":
    "No residual deficiency quantified"
})


category_a_df = pd.DataFrame(
    category_a
)


category_a_moc = (
    category_a_df["MoC"].sum()
)


print(
    category_a_df[
        [
            "Issue",
            "Category",
            "Quantified",
            "MoC",
            "Status"
        ]
    ].to_string(index=False)
)


print(
    f"\nCategory A MoC: "
    f"{category_a_moc:.6f}"
)


print("\nCATEGORY B ASSESSMENT")


category_b = []


category_b.append({
    "Issue":
    "Changes in underwriting standards / risk appetite",

    "Category":
    "B",

    "Evidence":
    "No independent evidence of a material change was supplied in the current model-development dataset.",

    "Quantified":
    "No",

    "MoC":
    0.0,

    "Status":
    "Not evidenced / not quantified"
})


category_b.append({
    "Issue":
    "Changes in collection and recovery policies",

    "Category":
    "B",

    "Evidence":
    "No independent policy-change data was supplied for the current behavioural model.",

    "Quantified":
    "No",

    "MoC":
    0.0,

    "Status":
    "Not evidenced / not quantified"
})


category_b.append({
    "Issue":
    "Market or legal environment changes",

    "Category":
    "B",

    "Evidence":
    "Macro variables are present in the development data, but a validated forward-looking adjustment dataset was not supplied.",

    "Quantified":
    "No",

    "MoC":
    0.0,

    "Status":
    "Not quantified"
})


category_b.append({
    "Issue":
    "Portfolio representativeness",

    "Category":
    "B",

    "Evidence":
    "A separate validated application-versus-development representativeness assessment is required before assigning a numerical Category B MoC.",

    "Quantified":
    "No",

    "MoC":
    0.0,

    "Status":
    "Pending representativeness analysis"
})


category_b_df = pd.DataFrame(
    category_b
)


category_b_moc = (
    category_b_df["MoC"].sum()
)


print(
    category_b_df[
        [
            "Issue",
            "Category",
            "Quantified",
            "MoC",
            "Status"
        ]
    ].to_string(index=False)
)


print(
    f"\nCategory B MoC: "
    f"{category_b_moc:.6f}"
)


print("\nCATEGORY C - CENTRAL ESTIMATION ERROR")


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
        Mean_PD=(
            "Final_PD",
            "mean"
        )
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


grade = (
    grade
    .reindex(grade_order)
    .dropna(
        subset=["Observations"]
    )
)


grade["Observed_DR"] = (
    grade["Defaults"] /
    grade["Observations"]
)


grade["PD_Error"] = (
    grade["Mean_PD"] -
    grade["Observed_DR"]
)


grade["Squared_Error"] = (
    grade["PD_Error"] ** 2
)


grade["Weight"] = (
    grade["Observations"] /
    grade["Observations"].sum()
)


grade["Weighted_PD_Squared"] = (
    grade["Weight"] *
    grade["Mean_PD"] ** 2
)


grade["Weighted_DR_Squared"] = (
    grade["Weight"] *
    grade["Observed_DR"] ** 2
)


print(
    "\nGRADE-LEVEL ESTIMATION ERROR"
)


print(
    grade[
        [
            "Observations",
            "Defaults",
            "Mean_PD",
            "Observed_DR",
            "PD_Error"
        ]
    ].to_string()
)


weighted_pd_squared = (
    grade["Weighted_PD_Squared"].sum()
)


central_dr = (
    grade["Observed_DR"] *
    grade["Weight"]
).sum()


variance_component = (
    weighted_pd_squared -
    central_dr ** 2
)


variance_component = max(
    variance_component,
    0
)


sigma = np.sqrt(
    variance_component /
    n_obligors
)


print(
    f"\nCentral tendency DR: "
    f"{central_dr:.6f}"
)

print(
    f"Central estimation sigma: "
    f"{sigma:.8f}"
)


print("\nCATEGORY C CONSERVATISM FACTOR")


k = norm.ppf(
    0.95
)


moc_c_absolute = (
    k *
    sigma
)


moc_c_relative = (
    moc_c_absolute /
    max(
        central_dr,
        1e-12
    )
)


print(
    f"k: "
    f"{k:.6f}"
)

print(
    f"Category C absolute MoC: "
    f"{moc_c_absolute:.8f}"
)

print(
    f"Category C relative MoC: "
    f"{moc_c_relative:.6%}"
)


print("\nTOTAL MoC")


total_moc_absolute = (
    category_a_moc +
    category_b_moc +
    moc_c_absolute
)


uncorrected_pd = (
    mean_final_pd
)


moc_adjusted_pd = (
    uncorrected_pd +
    total_moc_absolute
)


moc_adjusted_pd = min(
    moc_adjusted_pd,
    0.999999
)


total_moc_relative = (
    total_moc_absolute /
    max(
        uncorrected_pd,
        1e-12
    )
)


print(
    f"Uncorrected PD: "
    f"{uncorrected_pd:.6f}"
)

print(
    f"Category A MoC: "
    f"{category_a_moc:.8f}"
)

print(
    f"Category B MoC: "
    f"{category_b_moc:.8f}"
)

print(
    f"Category C MoC: "
    f"{moc_c_absolute:.8f}"
)

print(
    f"Total MoC: "
    f"{total_moc_absolute:.8f}"
)

print(
    f"Total MoC relative to PD: "
    f"{total_moc_relative:.6%}"
)

print(
    f"MoC Adjusted PD: "
    f"{moc_adjusted_pd:.6f}"
)


print("\nGRADE-LEVEL MoC ADJUSTMENT")


grade["MoC_Adjusted_PD"] = (
    grade["Mean_PD"] +
    total_moc_absolute
)


grade["MoC_Adjusted_PD"] = (
    grade["MoC_Adjusted_PD"]
    .clip(
        lower=0.000001,
        upper=0.999999
    )
)


grade["MoC_Add_On"] = (
    grade["MoC_Adjusted_PD"] -
    grade["Mean_PD"]
)


grade["MoC_Adjusted_Bias"] = (
    grade["MoC_Adjusted_PD"] -
    grade["Observed_DR"]
)


print(
    grade[
        [
            "Observations",
            "Defaults",
            "Mean_PD",
            "Observed_DR",
            "MoC_Add_On",
            "MoC_Adjusted_PD",
            "MoC_Adjusted_Bias"
        ]
    ].to_string()
)


df["MoC_Add_On"] = (
    total_moc_absolute
)


df["MoC_Adjusted_PD"] = (
    df["Final_PD"] +
    total_moc_absolute
)


df["MoC_Adjusted_PD"] = (
    df["MoC_Adjusted_PD"]
    .clip(
        lower=0.000001,
        upper=0.999999
    )
)


print("\nFINAL MoC VALIDATION")


final_moc_mean = (
    df["MoC_Adjusted_PD"].mean()
)


print(
    f"Original Calibrated PD: "
    f"{mean_final_pd:.6f}"
)

print(
    f"Observed ODR: "
    f"{observed_dr:.6f}"
)

print(
    f"MoC Adjusted PD: "
    f"{final_moc_mean:.6f}"
)


print(
    f"MoC Adjusted PD >= ODR: "
    f"{'PASS' if final_moc_mean >= observed_dr else 'REVIEW'}"
)


grade_monotonicity = (
    grade[
        "MoC_Adjusted_PD"
    ]
    .is_monotonic_increasing
)


print(
    f"Grade PD Monotonicity: "
    f"{'PASS' if grade_monotonicity else 'REVIEW'}"
)


moc_summary = pd.DataFrame({
    "Metric": [
        "Number of Obligors",
        "Number of Defaults",
        "Observed ODR",
        "Mean Calibrated PD",
        "Category A MoC",
        "Category B MoC",
        "Category C MoC",
        "Total MoC Absolute",
        "Total MoC Relative",
        "MoC Adjusted PD",
        "MoC Adjusted PD >= ODR",
        "Grade PD Monotonicity",
        "Category C k"
    ],
    "Value": [
        n_obligors,
        n_defaults,
        observed_dr,
        mean_final_pd,
        category_a_moc,
        category_b_moc,
        moc_c_absolute,
        total_moc_absolute,
        total_moc_relative,
        final_moc_mean,
        "PASS"
        if final_moc_mean >= observed_dr
        else "REVIEW",
        "PASS"
        if grade_monotonicity
        else "REVIEW",
        k
    ]
})


moc_parameters = pd.DataFrame({
    "Parameter": [
        "Observed_ODR",
        "Central_Tendency_DR",
        "Number_of_Obligors",
        "Number_of_Defaults",
        "Category_A_MoC",
        "Category_B_MoC",
        "Category_C_Sigma",
        "Category_C_k",
        "Category_C_MoC",
        "Total_MoC_Absolute",
        "Total_MoC_Relative",
        "Uncorrected_PD",
        "MoC_Adjusted_PD"
    ],
    "Value": [
        observed_dr,
        central_dr,
        n_obligors,
        n_defaults,
        category_a_moc,
        category_b_moc,
        sigma,
        k,
        moc_c_absolute,
        total_moc_absolute,
        total_moc_relative,
        uncorrected_pd,
        moc_adjusted_pd
    ]
})


df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "behavioral_moc_pd.csv"
    ),
    index=False
)


grade.reset_index().to_csv(
    os.path.join(
        OUTPUT_DIR,
        "moc_grade_summary.csv"
    ),
    index=False
)


category_a_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "moc_category_a_assessment.csv"
    ),
    index=False
)


category_b_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "moc_category_b_assessment.csv"
    ),
    index=False
)


moc_parameters.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "moc_parameters.csv"
    ),
    index=False
)


moc_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "moc_summary.csv"
    ),
    index=False
)


print("\nMoC FILES SAVED")

print(
    os.path.join(
        OUTPUT_DIR,
        "behavioral_moc_pd.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "moc_grade_summary.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "moc_category_a_assessment.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "moc_category_b_assessment.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "moc_parameters.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "moc_summary.csv"
    )
)


print("\nMARGIN OF CONSERVATISM COMPLETED")