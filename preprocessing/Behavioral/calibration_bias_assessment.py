import os
import numpy as np
import pandas as pd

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
    "calibration_bias"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("BEHAVIORAL INDIVIDUAL - CALIBRATION BIAS ASSESSMENT")

df = pd.read_csv(INPUT_FILE)

required = [
    "Rating_Grade",
    "Logistic_PD",
    "Performance_Default"
]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

df = df[required].copy()

df["Logistic_PD"] = pd.to_numeric(
    df["Logistic_PD"],
    errors="coerce"
)

df["Performance_Default"] = (
    df["Performance_Default"].astype(int)
)

df = df.dropna(
    subset=[
        "Logistic_PD",
        "Rating_Grade"
    ]
).copy()

overall_pd = df["Logistic_PD"].mean()
overall_odr = df["Performance_Default"].mean()

overall_bias = overall_pd - overall_odr

overall_ratio = (
    overall_pd / overall_odr
)

print("\nOVERALL CALIBRATION")

print(
    f"Observed Default Rate: "
    f"{overall_odr:.6f}"
)

print(
    f"Mean Logistic PD: "
    f"{overall_pd:.6f}"
)

print(
    f"Absolute Bias: "
    f"{overall_bias:.6f}"
)

print(
    f"Relative PD / ODR Ratio: "
    f"{overall_ratio:.6f}"
)

if overall_bias > 0:
    print(
        "Overall model direction: "
        "OVER-PREDICTION"
    )
elif overall_bias < 0:
    print(
        "Overall model direction: "
        "UNDER-PREDICTION"
    )
else:
    print(
        "Overall model direction: "
        "NO BIAS"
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
        Mean_PD=(
            "Logistic_PD",
            "mean"
        )
    )
    .reindex(grade_order)
)

grade["Observed_DR"] = (
    grade["Defaults"] /
    grade["Observations"]
)

grade["Absolute_Bias"] = (
    grade["Mean_PD"] -
    grade["Observed_DR"]
)

grade["Relative_Bias"] = (
    grade["Absolute_Bias"] /
    grade["Observed_DR"]
)

grade["PD_ODR_Ratio"] = (
    grade["Mean_PD"] /
    grade["Observed_DR"]
)

grade["Weighted_PD"] = (
    grade["Mean_PD"] *
    grade["Observations"]
)

grade["Weighted_Observed_DR"] = (
    grade["Observed_DR"] *
    grade["Observations"]
)

print("\nGRADE-LEVEL CALIBRATION BIAS")

print(
    grade[
        [
            "Observations",
            "Defaults",
            "Mean_PD",
            "Observed_DR",
            "Absolute_Bias",
            "Relative_Bias",
            "PD_ODR_Ratio"
        ]
    ]
)

print("\nGRADE INTERPRETATION")

for rating, row in grade.iterrows():

    if pd.isna(row["Observations"]):
        continue

    if row["Defaults"] == 0:
        direction = "ZERO DEFAULTS"
    elif row["Absolute_Bias"] > 0:
        direction = "OVER-PREDICTING"
    elif row["Absolute_Bias"] < 0:
        direction = "UNDER-PREDICTING"
    else:
        direction = "ALIGNED"

    print(
        f"{rating}: "
        f"{direction}"
    )

valid = grade[
    grade["Observations"].notna()
].copy()

weighted_predicted = (
    valid["Weighted_PD"].sum()
)

weighted_observed = (
    valid["Weighted_Observed_DR"].sum()
)

portfolio_bias = (
    weighted_predicted -
    weighted_observed
)

portfolio_ratio = (
    weighted_predicted /
    weighted_observed
)

print("\nPORTFOLIO WEIGHTED BIAS")

print(
    f"Weighted Predicted PD: "
    f"{weighted_predicted / len(df):.6f}"
)

print(
    f"Weighted Observed DR: "
    f"{weighted_observed / len(df):.6f}"
)

print(
    f"Portfolio Bias: "
    f"{portfolio_bias / len(df):.6f}"
)

print(
    f"Portfolio PD / ODR Ratio: "
    f"{portfolio_ratio:.6f}"
)

under_predicting = valid[
    valid["Absolute_Bias"] < 0
]

over_predicting = valid[
    valid["Absolute_Bias"] > 0
]

print("\nUNDER-PREDICTING GRADES")

if len(under_predicting) == 0:
    print("None")
else:
    for rating in under_predicting.index:
        print(rating)

print("\nOVER-PREDICTING GRADES")

if len(over_predicting) == 0:
    print("None")
else:
    for rating in over_predicting.index:
        print(rating)

print("\nZERO-DEFAULT GRADES")

zero_default = valid[
    valid["Defaults"] == 0
]

if len(zero_default) == 0:
    print("None")
else:
    for rating, row in zero_default.iterrows():
        print(
            f"{rating}: "
            f"{int(row['Observations'])} observations"
        )

print("\nLOW SAMPLE GRADES")

low_sample = valid[
    valid["Observations"] < 100
]

if len(low_sample) == 0:
    print("None")
else:
    for rating, row in low_sample.iterrows():
        print(
            f"{rating}: "
            f"{int(row['Observations'])} observations"
        )

print("\nCALIBRATION BIAS SUMMARY")

bias_summary = pd.DataFrame({
    "Metric": [
        "Overall Observed Default Rate",
        "Overall Mean Logistic PD",
        "Overall Absolute Bias",
        "Overall PD ODR Ratio",
        "Portfolio Weighted Bias",
        "Portfolio PD ODR Ratio"
    ],
    "Value": [
        overall_odr,
        overall_pd,
        overall_bias,
        overall_ratio,
        portfolio_bias / len(df),
        portfolio_ratio
    ]
})

print(bias_summary)

grade_output = (
    grade.reset_index()
)

grade_output.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "grade_calibration_bias.csv"
    ),
    index=False
)

bias_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "calibration_bias_summary.csv"
    ),
    index=False
)

print("\nCALIBRATION BIAS ASSESSMENT COMPLETE")

print(
    "\nFiles created:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "grade_calibration_bias.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "calibration_bias_summary.csv"
    )
)