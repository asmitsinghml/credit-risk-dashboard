from pathlib import Path
import pandas as pd
import numpy as np

# PROJECT PATH

PROJECT_ROOT = Path(__file__).resolve().parents[2]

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
    / "snapshot"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# SETTINGS

# Source recommends quarterly historical snapshots.
# Dataset time runs from 1 to 60.
# Snapshot + 12 months must be available for performance.
#
# Therefore the development snapshots currently run through 48.
SNAPSHOT_TIMES = list(range(3, 49, 3))


# HEADER

print("=" * 70)
print("BEHAVIORAL SCORECARD - SNAPSHOT")
print("=" * 70)

print("\nSnapshot times:")
print(SNAPSHOT_TIMES)

print("\nLoading raw data...")

# LOAD REQUIRED DATA

required_columns = [
    "id",
    "time",
    "orig_time",
    "first_time",
    "mat_time",
    "balance_time",
    "balance_orig_time",
    "LTV_time",
    "interest_rate_time",
    "rate_time",
    "hpi_time",
    "gdp_time",
    "uer_time",
    "REtype_CO_orig_time",
    "REtype_PU_orig_time",
    "REtype_SF_orig_time",
    "investor_orig_time",
    "FICO_orig_time",
    "LTV_orig_time",
    "Interest_Rate_orig_time",
    "state_orig_time",
    "hpi_orig_time",
    "default_time",
    "payoff_time",
    "status_time",
]


df = pd.read_excel(
    RAW_FILE,
    sheet_name="Reconciliation",
    engine="openpyxl",
    usecols=required_columns
)

print("\nRaw data loaded.")
print(f"Rows         : {len(df):,}")
print(f"Unique Loans : {df['id'].nunique():,}")
print(f"Columns      : {len(df.columns)}")

# BASIC SORTING

df = df.sort_values(["id", "time"]).reset_index(drop=True)

# STEP 1 - CHECK AVAILABLE TIME PERIOD

print("\n" + "=" * 70)
print("STEP 1 - AVAILABLE TIME PERIOD")
print("=" * 70)

print(f"Minimum time : {df['time'].min()}")
print(f"Maximum time : {df['time'].max()}")

available_times = sorted(df["time"].dropna().unique())

print("\nAvailable snapshot times:")
print(
    [
        t
        for t in SNAPSHOT_TIMES
        if t in available_times
    ]
)

missing_snapshot_times = [
    t
    for t in SNAPSHOT_TIMES
    if t not in available_times
]

if missing_snapshot_times:
    print("\nQuarterly snapshot times not present in data:")
    print(missing_snapshot_times)
else:
    print("\nAll requested quarterly snapshot times exist.")


# STEP 2 - CREATE HISTORICAL SNAPSHOTS

print("\n" + "=" * 70)
print("STEP 2 - CREATE HISTORICAL SNAPSHOTS")
print("=" * 70)

snapshot_df = df[
    df["time"].isin(SNAPSHOT_TIMES)
].copy()

snapshot_df["Snapshot"] = snapshot_df["time"]


print(f"\nSnapshot observations : {len(snapshot_df):,}")
print(f"Unique loans          : {snapshot_df['id'].nunique():,}")
print(f"Unique snapshots      : {snapshot_df['Snapshot'].nunique()}")

# STEP 3 - CREATE SNAPSHOT INDEX

print("\n" + "=" * 70)
print("STEP 3 - CREATE ID-SNAPSHOT INDEX")
print("=" * 70)

snapshot_df["id_index"] = (
    snapshot_df["id"].astype(str)
    + "-"
    + snapshot_df["Snapshot"].astype(str)
)

print("\nExample id_index values:")
print(
    snapshot_df[
        ["id", "Snapshot", "id_index"]
    ].head(10).to_string(index=False)
)

# STEP 4 - MOB AT SNAPSHOT

print("\n" + "=" * 70)
print("STEP 4 - MOB AT SNAPSHOT")
print("=" * 70)

snapshot_df["MOB"] = (
    snapshot_df["Snapshot"]
    - snapshot_df["orig_time"]
)

snapshot_df["MOB_squared"] = (
    snapshot_df["MOB"] ** 2
)

print("\nMOB summary:")
print(snapshot_df["MOB"].describe())

# STEP 5 - SNAPSHOT STATUS

print("\n" + "=" * 70)
print("STEP 5 - STATUS AT SNAPSHOT")
print("=" * 70)

print("\nStatus distribution at snapshot:")

print(
    snapshot_df["status_time"]
    .value_counts(dropna=False)
    .sort_index()
)

# STEP 6 - REMOVE NON-EXISTENT / INVALID SNAPSHOTS

print("\n" + "=" * 70)
print("STEP 6 - SNAPSHOT VALIDITY")
print("=" * 70)

before_validity = len(snapshot_df)

# Snapshot should not occur before first observation.
invalid_before_first = (
    snapshot_df["Snapshot"]
    < snapshot_df["first_time"]
)

invalid_count = invalid_before_first.sum()

print(
    f"\nSnapshots before first observation : "
    f"{invalid_count:,}"
)

snapshot_df = snapshot_df[
    ~invalid_before_first
].copy()

print(
    f"Rows after validity check          : "
    f"{len(snapshot_df):,}"
)

# STEP 7 - PERFORMANCE DATE
 
print("\n" + "=" * 70)
print("STEP 7 - PERFORMANCE DATE")
print("=" * 70)

snapshot_df["Performance"] = (
    snapshot_df["Snapshot"] + 12
)

print("\nExample:")
print(
    snapshot_df[
        ["id", "Snapshot", "Performance"]
    ].head(10).to_string(index=False)
)

# STEP 8 - PERFORMANCE AVAILABILITY FLAG

print("\n" + "=" * 70)
print("STEP 8 - 12-MONTH PERFORMANCE AVAILABILITY")
print("=" * 70)

# Find last observation for every loan
last_time_by_id = (
    df.groupby("id")["time"]
    .max()
    .rename("last_time")
)

snapshot_df = snapshot_df.merge(
    last_time_by_id,
    on="id",
    how="left"
)

snapshot_df["Performance_Available"] = (
    snapshot_df["last_time"]
    >= snapshot_df["Performance"]
).astype(int)

print("\nPerformance availability:")
print(
    snapshot_df[
        "Performance_Available"
    ].value_counts()
    .sort_index()
)

# STEP 9 - SNAPSHOT SUMMARY

print("\n" + "=" * 70)
print("STEP 9 - SNAPSHOT SUMMARY")
print("=" * 70)

snapshot_summary = (
    snapshot_df
    .groupby("Snapshot")
    .agg(
        observations=("id", "size"),
        unique_loans=("id", "nunique"),
        performance_available=(
            "Performance_Available",
            "sum"
        )
    )
    .reset_index()
)

snapshot_summary[
    "performance_not_available"
] = (
    snapshot_summary["observations"]
    - snapshot_summary["performance_available"]
)

print("\n")
print(snapshot_summary.to_string(index=False))


# STEP 10 - DUPLICATE ID-SNAPSHOT CHECK

print("\n" + "=" * 70)
print("STEP 10 - DUPLICATE ID-SNAPSHOT CHECK")
print("=" * 70)

duplicate_id_snapshot = (
    snapshot_df
    .duplicated(
        subset=["id", "Snapshot"],
        keep=False
    )
)

duplicate_count = duplicate_id_snapshot.sum()

print(
    f"\nDuplicate ID-Snapshot rows : "
    f"{duplicate_count:,}"
)

# SAVE

print("\n" + "=" * 70)
print("STEP 11 - SAVE SNAPSHOT DATA")
print("=" * 70)


snapshot_file = (
    OUTPUT_DIR
    / "snapshot_features.csv"
)

summary_file = (
    OUTPUT_DIR
    / "snapshot_summary.csv"
)


snapshot_df.to_csv(
    snapshot_file,
    index=False
)

snapshot_summary.to_csv(
    summary_file,
    index=False
)


print("\nSnapshot file saved:")
print(snapshot_file)

print("\nSnapshot summary saved:")
print(summary_file)

# FINAL SUMMARY

print("\n" + "=" * 70)
print("SNAPSHOT COMPLETED")
print("=" * 70)

print(
    f"Rows              : {len(snapshot_df):,}"
)

print(
    f"Unique Loans      : {snapshot_df['id'].nunique():,}"
)

print(
    f"Snapshot Periods  : "
    f"{snapshot_df['Snapshot'].nunique()}"
)

print(
    f"Snapshot Times    : "
    f"{sorted(snapshot_df['Snapshot'].unique())}"
)

print(
    f"Performance +12m  : CREATED"
)

print("=" * 70)


print("\nDuplicate ID-Snapshot records:")

duplicate_records = snapshot_df[
    snapshot_df.duplicated(
        subset=["id", "Snapshot"],
        keep=False
    )
].sort_values(["id", "Snapshot"])

print(
    duplicate_records[
        [
            "id",
            "Snapshot",
            "time",
            "orig_time",
            "status_time",
            "balance_time",
            "LTV_time"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 70)
print("DUPLICATE ID-SNAPSHOT DETAILED CHECK")
print("=" * 70)

duplicate_ids = (
    snapshot_df.loc[
        snapshot_df.duplicated(
            subset=["id", "Snapshot"],
            keep=False
        ),
        "id"
    ]
    .unique()
)

print("\nDuplicate IDs:")
print(duplicate_ids)

print("\nDetailed records:")

duplicate_detail = df[
    df["id"].isin(duplicate_ids)
].sort_values(["id", "time", "orig_time"])

print(
    duplicate_detail[
        [
            "id",
            "time",
            "orig_time",
            "first_time",
            "mat_time",
            "balance_time",
            "balance_orig_time",
            "LTV_time",
            "default_time",
            "payoff_time",
            "status_time"
        ]
    ].to_string(index=False)
)