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
    "score_validation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("BEHAVIORAL INDIVIDUAL - SCORE / RATING VALIDATION")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Score",
    "Rating_Grade",
    "Logistic_PD",
    "Performance_Default"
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

df["Score"] = pd.to_numeric(
    df["Score"],
    errors="coerce"
)

df["Logistic_PD"] = pd.to_numeric(
    df["Logistic_PD"],
    errors="coerce"
)

df["Performance_Default"] = (
    df["Performance_Default"].astype(int)
)

df = df.dropna(
    subset=[
        "Score",
        "Logistic_PD",
        "Rating_Grade"
    ]
).copy()

print(f"\nDataset shape: {df.shape}")

print("\nSCORE DISTRIBUTION")

print(
    f"Minimum Score: "
    f"{df['Score'].min():.2f}"
)

print(
    f"Maximum Score: "
    f"{df['Score'].max():.2f}"
)

print(
    f"Mean Score: "
    f"{df['Score'].mean():.2f}"
)

print(
    f"Median Score: "
    f"{df['Score'].median():.2f}"
)

print(
    f"Score Std: "
    f"{df['Score'].std():.2f}"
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
        Min_Score=(
            "Score",
            "min"
        ),
        Max_Score=(
            "Score",
            "max"
        ),
        Average_Score=(
            "Score",
            "mean"
        ),
        Min_PD=(
            "Logistic_PD",
            "min"
        ),
        Max_PD=(
            "Logistic_PD",
            "max"
        ),
        Average_PD=(
            "Logistic_PD",
            "mean"
        )
    )
    .reindex(grade_order)
)

grade_summary["Population_Percent"] = (
    grade_summary["Observations"] /
    len(df) *
    100
)

grade_summary["Observed_Default_Rate"] = (
    grade_summary["Defaults"] /
    grade_summary["Observations"]
)

grade_summary["Default_Count"] = (
    grade_summary["Defaults"]
)

print("\nRATING GRADE DISTRIBUTION")

print(
    grade_summary[
        [
            "Observations",
            "Population_Percent",
            "Defaults",
            "Observed_Default_Rate",
            "Min_Score",
            "Max_Score",
            "Average_Score",
            "Average_PD"
        ]
    ]
)

valid = grade_summary[
    grade_summary["Observations"].notna()
].copy()

valid["Grade_Number"] = range(
    1,
    len(valid) + 1
)

print("\nGRADE POPULATION CHECK")

for grade, row in valid.iterrows():
    print(
        f"{grade}: "
        f"{int(row['Observations'])} observations "
        f"({row['Population_Percent']:.2f}%)"
    )

print("\nSCORE-PD DIRECTION CHECK")

score_pd_corr = (
    df["Score"].corr(
        df["Logistic_PD"]
    )
)

print(
    f"Score vs Logistic PD correlation: "
    f"{score_pd_corr:.6f}"
)

if score_pd_corr < 0:
    print(
        "Higher score -> lower PD: PASS"
    )
else:
    print(
        "Higher score -> lower PD: REVIEW"
    )

print("\nGRADE PD MONOTONICITY CHECK")

grade_pd = (
    valid["Average_PD"]
    .values
)

pd_monotonic = np.all(
    np.diff(grade_pd) >= -1e-12
)

print(
    f"Grade order: "
    f"{' -> '.join(valid.index.tolist())}"
)

print(
    "Average PD: "
    + " -> ".join(
        f"{x:.6f}"
        for x in grade_pd
    )
)

if pd_monotonic:
    print(
        "Grade PD monotonicity: PASS"
    )
else:
    print(
        "Grade PD monotonicity: REVIEW"
    )

print("\nGRADE OBSERVED DEFAULT RATE CHECK")

grade_odr = (
    valid["Observed_Default_Rate"]
    .fillna(0)
    .values
)

odr_monotonic = np.all(
    np.diff(grade_odr) >= -1e-12
)

print(
    "Observed Default Rate: "
    + " -> ".join(
        f"{x:.6f}"
        for x in grade_odr
    )
)

if odr_monotonic:
    print(
        "Observed DR monotonicity: PASS"
    )
else:
    print(
        "Observed DR monotonicity: REVIEW"
    )

print("\nGRADE PD VS OBSERVED DR")

valid["PD_vs_Observed_DR"] = (
    valid["Average_PD"] /
    valid["Observed_Default_Rate"]
)

valid["PD_Difference"] = (
    valid["Average_PD"] -
    valid["Observed_Default_Rate"]
)

print(
    valid[
        [
            "Observations",
            "Defaults",
            "Average_PD",
            "Observed_Default_Rate",
            "PD_Difference",
            "PD_vs_Observed_DR"
        ]
    ]
)

print("\nSMALL SAMPLE CHECK")

small_grade_threshold = 100

small_grades = valid[
    valid["Observations"] <
    small_grade_threshold
]

if len(small_grades) == 0:
    print(
        "No grade has fewer than "
        f"{small_grade_threshold} observations."
    )
else:
    print(
        "Grades with fewer than "
        f"{small_grade_threshold} observations:"
    )

    for grade, row in small_grades.iterrows():
        print(
            f"{grade}: "
            f"{int(row['Observations'])} observations"
        )

print("\nZERO DEFAULT CHECK")

zero_default_grades = valid[
    valid["Defaults"] == 0
]

if len(zero_default_grades) == 0:
    print("No zero-default grade.")
else:
    print("Zero-default grades:")

    for grade, row in zero_default_grades.iterrows():
        print(
            f"{grade}: "
            f"{int(row['Observations'])} observations"
        )

print("\nSCORE GAP CHECK")

score_ranges = valid[
    [
        "Min_Score",
        "Max_Score"
    ]
].copy()

previous_max = None

for grade, row in score_ranges.iterrows():

    current_min = row["Min_Score"]
    current_max = row["Max_Score"]

    if previous_max is not None:

        if current_min < previous_max:
            print(
                f"{grade}: score range overlaps "
                "previous grade"
            )

    previous_max = current_max

print("Score range validation complete.")

print("\nGRADE SUMMARY")

final_summary = valid[
    [
        "Observations",
        "Population_Percent",
        "Defaults",
        "Observed_Default_Rate",
        "Min_Score",
        "Max_Score",
        "Average_Score",
        "Min_PD",
        "Max_PD",
        "Average_PD"
    ]
]

print(final_summary)

grade_output = (
    final_summary
    .reset_index()
)

grade_output.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "rating_grade_validation.csv"
    ),
    index=False
)

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "score_validation_dataset.csv"
    ),
    index=False
)

print("\nSCORE / RATING VALIDATION COMPLETE")

print(
    "\nFiles created:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "rating_grade_validation.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "score_validation_dataset.csv"
    )
)