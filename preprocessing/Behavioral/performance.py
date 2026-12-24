from pathlib import Path
import pandas as pd
import numpy as np


# PROJECT PATH

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SNAPSHOT_FILE = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "behavioral"
    / "snapshot"
    / "snapshot_features.csv"
)

RAW_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Behavioral"
    / "Final_scorecard_1_Data check.xlsm"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "behavioral"
    / "performance"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 70)
print("BEHAVIORAL SCORECARD - 12 MONTH PERFORMANCE")
print("=" * 70)

# STEP 1 - LOAD SNAPSHOT DATA

print("\nSTEP 1 - LOAD SNAPSHOT DATA")

snapshot = pd.read_csv(SNAPSHOT_FILE)

# Remove columns that may already exist from a previous snapshot run
snapshot = snapshot.drop(
    columns=["last_time", "Performance_Available"],
    errors="ignore"
)

print(f"Rows         : {len(snapshot):,}")
print(f"Unique Loans : {snapshot['id'].nunique():,}")

print("\nSnapshot columns:")
print(list(snapshot.columns))

# STEP 2 - LOAD RAW DATA
print("\nSTEP 2 - LOAD RAW DATA")

required_columns = [
    "id",
    "time",
    "default_time",
    "payoff_time",
    "status_time"
]

raw = pd.read_excel(
    RAW_FILE,
    sheet_name="Reconciliation",
    engine="openpyxl",
    usecols=required_columns
)

raw = raw.sort_values(
    ["id", "time"]
).reset_index(drop=True)

print(f"Raw rows    : {len(raw):,}")
print(f"Unique IDs  : {raw['id'].nunique():,}")

# STEP 3 - LAST OBSERVATION BY ID

print("\nSTEP 3 - LAST OBSERVATION")

last_observation = (
    raw.groupby("id")["time"]
    .max()
    .rename("last_time")
    .reset_index()
)

snapshot = snapshot.merge(
    last_observation,
    on="id",
    how="left"
)

print("Last observation added.")

# STEP 4 - PERFORMANCE WINDOW

print("\nSTEP 4 - CREATE 12-MONTH PERFORMANCE WINDOW")

snapshot["Performance_Start"] = snapshot["Snapshot"]

snapshot["Performance_End"] = (
    snapshot["Snapshot"] + 12
)

print(
    snapshot[
        [
            "id",
            "Snapshot",
            "Performance_Start",
            "Performance_End"
        ]
    ].head(10).to_string(index=False)
)

# STEP 5 - PERFORMANCE AVAILABILITY

print("\nSTEP 5 - PERFORMANCE AVAILABILITY")

snapshot["Performance_Available"] = (
    snapshot["last_time"]
    >= snapshot["Performance_End"]
).astype(int)

print(
    snapshot["Performance_Available"]
    .value_counts()
    .sort_index()
)


# STEP 6 - FIND DEFAULT DURING NEXT 12 MONTHS

print("\nSTEP 6 - FIND DEFAULT DURING NEXT 12 MONTHS")

# Only actual default observations
default_rows = raw[
    raw["default_time"] > 0
].copy()

print(
    f"Default observations in raw data : "
    f"{len(default_rows):,}"
)

print(
    f"Unique IDs with default           : "
    f"{default_rows['id'].nunique():,}"
)

# Merge snapshots with default observations

performance_check = snapshot[
    [
        "id",
        "Snapshot",
        "Performance_End"
    ]
].merge(
    default_rows[
        [
            "id",
            "time",
            "default_time"
        ]
    ],
    on="id",
    how="left"
)


# Default must occur AFTER snapshot
# and within the 12-month performance period.

performance_check["Default_In_12M"] = (
    (performance_check["time"] > performance_check["Snapshot"])
    &
    (performance_check["time"] <= performance_check["Performance_End"])
    &
    (performance_check["default_time"] > 0)
).astype(int)


# One default is enough to mark the snapshot as bad.

default_target = (
    performance_check
    .groupby(
        ["id", "Snapshot"],
        as_index=False
    )["Default_In_12M"]
    .max()
    .rename(
        columns={
            "Default_In_12M": "Performance_Default"
        }
    )
)

# STEP 7 - MERGE TARGET

print("\nSTEP 7 - CREATE PERFORMANCE TARGET")

snapshot = snapshot.merge(
    default_target,
    on=["id", "Snapshot"],
    how="left"
)

snapshot["Performance_Default"] = (
    snapshot["Performance_Default"]
    .fillna(0)
    .astype(int)
)

# STEP 8 - REMOVE ALREADY DEFAULTED / PAID OFF

print("\nSTEP 8 - SNAPSHOT STATUS FILTER")

print("\nStatus before filtering:")

print(
    snapshot["status_time"]
    .value_counts()
    .sort_index()
)


# Behavioral performance population:
# status at snapshot must be 0.

before_status_filter = len(snapshot)

snapshot = snapshot[
    snapshot["status_time"] == 0
].copy()

removed_status = (
    before_status_filter - len(snapshot)
)

print(
    f"\nRows removed because status != 0 : "
    f"{removed_status:,}"
)

print(
    f"Rows remaining                    : "
    f"{len(snapshot):,}"
)


# STEP 9 - KEEP ONLY 12M PERFORMANCE AVAILABLE

print("\nSTEP 9 - PERFORMANCE AVAILABILITY FILTER")

before_availability = len(snapshot)

snapshot = snapshot[
    snapshot["Performance_Available"] == 1
].copy()

removed_unavailable = (
    before_availability - len(snapshot)
)

print(
    f"\nRows without complete 12M history removed : "
    f"{removed_unavailable:,}"
)

print(
    f"Rows remaining                             : "
    f"{len(snapshot):,}"
)

# STEP 10 - FINAL TARGET DISTRIBUTION

print("\nSTEP 10 - FINAL PERFORMANCE TARGET")

target_counts = (
    snapshot["Performance_Default"]
    .value_counts()
    .sort_index()
)

print(target_counts)

target_rate = (
    snapshot["Performance_Default"].mean()
    * 100
)

print(
    f"\n12-Month Default Rate : "
    f"{target_rate:.4f}%"
)

# STEP 11 - TARGET BY SNAPSHOT

print("\nSTEP 11 - TARGET BY SNAPSHOT")

performance_summary = (
    snapshot
    .groupby("Snapshot")
    .agg(
        observations=("id", "size"),
        unique_loans=("id", "nunique"),
        defaults=("Performance_Default", "sum")
    )
    .reset_index()
)

performance_summary["default_rate"] = (
    performance_summary["defaults"]
    / performance_summary["observations"]
    * 100
)

print(
    performance_summary.to_string(index=False)
)

# STEP 12 - FINAL DUPLICATE CHECK

print("\nSTEP 12 - DUPLICATE CHECK")

duplicates = snapshot.duplicated(
    subset=["id", "Snapshot"],
    keep=False
)

print(
    f"Duplicate ID-Snapshot rows : "
    f"{duplicates.sum():,}"
)

# STEP 13 - SAVE

print("\nSTEP 13 - SAVE PERFORMANCE DATA")

output_file = (
    OUTPUT_DIR
    / "behavioral_performance_dataset.csv"
)

summary_file = (
    OUTPUT_DIR
    / "performance_summary.csv"
)

snapshot.to_csv(
    output_file,
    index=False
)

performance_summary.to_csv(
    summary_file,
    index=False
)

print("\nPerformance dataset saved:")
print(output_file)

print("\nPerformance summary saved:")
print(summary_file)

# FINAL

print("\n" + "=" * 70)
print("12-MONTH PERFORMANCE COMPLETED")
print("=" * 70)

print(
    f"Final Rows       : {len(snapshot):,}"
)

print(
    f"Unique Loans     : {snapshot['id'].nunique():,}"
)

print(
    f"Defaults         : "
    f"{snapshot['Performance_Default'].sum():,}"
)

print(
    f"Default Rate     : "
    f"{target_rate:.4f}%"
)

print("=" * 70)