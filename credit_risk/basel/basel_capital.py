import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

BASE_DIR = Path(__file__).resolve().parents[2]
INPUT_FILE = BASE_DIR / "data" / "interim" / "behavioral" / "moc" / "behavioral_moc_pd.csv"
OUTPUT_DIR = BASE_DIR / "data" / "interim" / "behavioral" / "basel"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading MoC-adjusted PD dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Dataset shape: {df.shape}")

required_columns = [
    "Score",
    "Rating_Grade",
    "Performance_Default",
    "MoC_Adjusted_PD"
]

missing_columns = [
    c for c in required_columns
    if c not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["MoC_Adjusted_PD"] = pd.to_numeric(
    df["MoC_Adjusted_PD"],
    errors="coerce"
)

df["Score"] = pd.to_numeric(
    df["Score"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "MoC_Adjusted_PD",
        "Rating_Grade"
    ]
)

df["MoC_Adjusted_PD"] = df[
    "MoC_Adjusted_PD"
].clip(0.000001, 0.999999)

print(f"Valid observations: {len(df)}")

R = 0.15
CONFIDENCE_LEVEL = 0.999
CAPITAL_RATIO = 0.115

WORKING_LGD = 0.28

print("\nBasel Parameters")
print(f"Asset Correlation: {R}")
print(f"Confidence Level: {CONFIDENCE_LEVEL}")
print(f"Capital Ratio: {CAPITAL_RATIO:.2%}")
print(f"Working LGD: {WORKING_LGD:.2%}")

print("\nCalculating Basel capital by rating grade...")

grade_summary = (
    df.groupby("Rating_Grade")
    .agg(
        Observations=("Rating_Grade", "size"),
        Mean_Score=("Score", "mean"),
        MoC_PD=("MoC_Adjusted_PD", "mean")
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
    .reset_index(drop=True)
)

def basel_capital(pd_value, lgd):

    pd_value = np.clip(
        pd_value,
        0.000001,
        0.999999
    )

    lgd = np.clip(
        lgd,
        0.000001,
        0.999999
    )

    d_lgd = (
        0.08
        + 0.92 * lgd
    )

    pd_inverse = norm.ppf(pd_value)

    confidence_inverse = norm.ppf(
        CONFIDENCE_LEVEL
    )

    asset_term = np.sqrt(
        R / (1 - R)
    )

    systematic_factor = (
        pd_inverse
        + asset_term * confidence_inverse
    )

    wcdr = norm.cdf(
        systematic_factor
    )

    K = (
        d_lgd * wcdr
        - lgd * pd_value
    )

    K = max(K, 0)

    risk_weight = K / 0.08

    return (
        d_lgd,
        wcdr,
        K,
        risk_weight
    )

results = []

for _, row in grade_summary.iterrows():

    pd_value = row["MoC_PD"]

    (
        d_lgd,
        wcdr,
        K,
        risk_weight
    ) = basel_capital(
        pd_value,
        WORKING_LGD
    )

    results.append({
        "Rating_Grade": row["Rating_Grade"],
        "Observations": row["Observations"],
        "Mean_Score": row["Mean_Score"],
        "MoC_Adjusted_PD": pd_value,
        "LGD": WORKING_LGD,
        "DLGD": d_lgd,
        "WCDR": wcdr,
        "K": K,
        "Risk_Weight": risk_weight,
        "Risk_Weight_Percent": risk_weight * 100
    })

basel_grade = pd.DataFrame(results)

print("\nBasel Grade Results")

print(
    basel_grade[
        [
            "Rating_Grade",
            "Observations",
            "MoC_Adjusted_PD",
            "LGD",
            "WCDR",
            "K",
            "Risk_Weight_Percent"
        ]
    ].to_string(index=False)
)

print("\nCreating exposure-level calculation...")

df = df.merge(
    basel_grade[
        [
            "Rating_Grade",
            "LGD",
            "DLGD",
            "WCDR",
            "K",
            "Risk_Weight"
        ]
    ],
    on="Rating_Grade",
    how="left"
)

df["EAD"] = 1.0

df["Expected_Loss"] = (
    df["MoC_Adjusted_PD"]
    * df["LGD"]
    * df["EAD"]
)

df["RWA"] = (
    df["EAD"]
    * df["Risk_Weight"]
)

df["Capital_Requirement"] = (
    df["RWA"]
    * CAPITAL_RATIO
)

df["Capital_Requirement_Per_EAD"] = (
    df["Capital_Requirement"]
    / df["EAD"]
)

total_ead = df["EAD"].sum()

total_rwa = df["RWA"].sum()

total_capital = (
    df["Capital_Requirement"].sum()
)

total_expected_loss = (
    df["Expected_Loss"].sum()
)

portfolio_pd = (
    df["MoC_Adjusted_PD"].mean()
)

average_risk_weight = (
    total_rwa / total_ead
)

portfolio_capital_ratio = (
    total_capital / total_ead
)

portfolio_summary = pd.DataFrame({
    "Metric": [
        "Number of Observations",
        "Total EAD",
        "Mean MoC Adjusted PD",
        "Total Expected Loss",
        "Average Risk Weight",
        "Total RWA",
        "Capital Ratio",
        "Total Capital Requirement",
        "Capital Requirement / EAD"
    ],
    "Value": [
        len(df),
        total_ead,
        portfolio_pd,
        total_expected_loss,
        average_risk_weight,
        total_rwa,
        CAPITAL_RATIO,
        total_capital,
        portfolio_capital_ratio
    ]
})

parameters = pd.DataFrame({
    "Parameter": [
        "Asset Correlation",
        "Confidence Level",
        "Capital Ratio",
        "Working LGD",
        "EAD",
        "Approach",
        "Asset Class"
    ],
    "Value": [
        R,
        CONFIDENCE_LEVEL,
        CAPITAL_RATIO,
        WORKING_LGD,
        "1.0 unit per observation",
        "Simplified FIRB-style",
        "Residential Mortgage"
    ]
})

basel_grade.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "basel_grade_summary.csv"
    ),
    index=False
)

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "basel_capital_dataset.csv"
    ),
    index=False
)

portfolio_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "basel_portfolio_summary.csv"
    ),
    index=False
)

parameters.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "basel_parameters.csv"
    ),
    index=False
)

print("\nPortfolio Basel Summary")

print(
    f"Observations: {len(df):,}"
)

print(
    f"Total EAD: {total_ead:,.2f}"
)

print(
    f"Mean MoC Adjusted PD: {portfolio_pd:.6f}"
)

print(
    f"Total Expected Loss: "
    f"{total_expected_loss:,.6f}"
)

print(
    f"Average Risk Weight: "
    f"{average_risk_weight:.6f}"
)

print(
    f"Total RWA: {total_rwa:,.6f}"
)

print(
    f"Capital Ratio: "
    f"{CAPITAL_RATIO:.2%}"
)

print(
    f"Total Capital Requirement: "
    f"{total_capital:,.6f}"
)

print("\nBasel Capital Engine completed successfully.")

print(
    f"Output folder: {OUTPUT_DIR}"
)