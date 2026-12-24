from pathlib import Path
import pandas as pd
import numpy as np

# PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PERFORMANCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "behavioral"
    / "performance"
    / "behavioral_performance_dataset.csv"
)

APC_FILE = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "behavioral"
    / "apc"
    / "apc_final_features.csv"
)

DOUBLE_TRIGGER_FILE = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "behavioral"
    / "double_trigger"
    / "double_trigger_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "behavioral"
    / "master"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 70)
print("MASTER BEHAVIORAL DATASET")
print("=" * 70)

# STEP 1 - LOAD PERFORMANCE DATASET

print("\nSTEP 1 - LOAD PERFORMANCE DATASET")

performance = pd.read_csv(PERFORMANCE_FILE)

print(f"Rows         : {len(performance):,}")
print(f"Unique Loans : {performance['id'].nunique():,}")
print(f"Columns      : {len(performance.columns)}")

# STEP 2 - LOAD APC FEATURES

print("\nSTEP 2 - LOAD APC FEATURES")

apc = pd.read_csv(APC_FILE)

print(f"Rows         : {len(apc):,}")
print(f"Unique Loans : {apc['id'].nunique():,}")
print(f"Columns      : {len(apc.columns)}")

# STEP 3 - LOAD DOUBLE TRIGGER FEATURES

print("\nSTEP 3 - LOAD DOUBLE TRIGGER FEATURES")

double_trigger = pd.read_csv(DOUBLE_TRIGGER_FILE)

print(f"Rows         : {len(double_trigger):,}")
print(f"Unique Loans : {double_trigger['id'].nunique():,}")
print(f"Columns      : {len(double_trigger.columns)}")


# STEP 4 - PREPARE JOIN KEYS

print("\nSTEP 4 - PREPARE JOIN KEYS")

# Snapshot identifies the point in time.
# We use id + Snapshot/time as the observation key.

performance["join_time"] = performance["Snapshot"]

apc["join_time"] = apc["time"]

double_trigger["join_time"] = double_trigger["time"]


print("Join key created: id + join_time")

# STEP 5 - SELECT APC FEATURES

print("\nSTEP 5 - SELECT APC FEATURES")

apc_columns = [
    "id",
    "join_time",
    "MOB",
    "MOB_squared",
    "Vintage",
    "Period",
    "hpi_time",
    "gdp_time",
    "uer_time",
    "rate_time",
    "interest_rate_time",
    "balance_time",
    "balance_orig_time",
    "LTV_time",
]

apc_selected = apc[apc_columns].copy()

print(
    f"APC features selected : "
    f"{len(apc_selected.columns) - 2}"
)

# STEP 6 - SELECT DOUBLE TRIGGER FEATURES

print("\nSTEP 6 - SELECT DOUBLE TRIGGER FEATURES")

double_columns = [
    "id",
    "join_time",
    "Equity",
    "CEP",
    "Liquidity_Trigger",
    "Equity_Trigger",
    "Double_Trigger",
]

double_selected = double_trigger[
    double_columns
].copy()

print(
    f"Double Trigger features selected : "
    f"{len(double_selected.columns) - 2}"
)

# STEP 7 - CHECK APC DUPLICATES

print("\nSTEP 7 - APC KEY CHECK")

apc_duplicates = apc_selected.duplicated(
    subset=["id", "join_time"],
    keep=False
).sum()

print(
    f"Duplicate APC id-time records : "
    f"{apc_duplicates:,}"
)

# STEP 8 - CHECK DOUBLE TRIGGER DUPLICATES

print("\nSTEP 8 - DOUBLE TRIGGER KEY CHECK")

double_duplicates = double_selected.duplicated(
    subset=["id", "join_time"],
    keep=False
).sum()

print(
    f"Duplicate Double Trigger id-time records : "
    f"{double_duplicates:,}"
)

# STEP 9 - MERGE PERFORMANCE + APC

print("\nSTEP 9 - MERGE PERFORMANCE + APC")

master = performance.merge(
    apc_selected,
    on=["id", "join_time"],
    how="left",
    suffixes=("", "_APC")
)

print(
    f"Rows after Performance + APC : "
    f"{len(master):,}"
)

# STEP 10 - MERGE DOUBLE TRIGGER

print("\nSTEP 10 - MERGE DOUBLE TRIGGER")

master = master.merge(
    double_selected,
    on=["id", "join_time"],
    how="left",
    suffixes=("", "_DT")
)

print(
    f"Rows after Double Trigger : "
    f"{len(master):,}"
)


# STEP 11 - MERGE VALIDATION

print("\nSTEP 11 - MERGE VALIDATION")

print(
    f"Original Performance rows : "
    f"{len(performance):,}"
)

print(
    f"Final Master rows         : "
    f"{len(master):,}"
)

if len(master) == len(performance):
    print("PASS - No rows were lost or multiplied during merge.")
else:
    print(
        "WARNING - Row count changed during merge."
    )


# STEP 12 - REMOVE TEMP JOIN COLUMN

master = master.drop(
    columns=["join_time"],
    errors="ignore"
)

# STEP 13 - MASTER DATASET SUMMARY

print("\nSTEP 13 - MASTER DATASET SUMMARY")

print(
    f"Rows         : "
    f"{len(master):,}"
)

print(
    f"Unique Loans : "
    f"{master['id'].nunique():,}"
)

print(
    f"Columns      : "
    f"{len(master.columns)}"
)

print("\nTarget distribution:")

print(
    master["Performance_Default"]
    .value_counts(dropna=False)
    .sort_index()
)

# STEP 14 - MISSING VALUES

print("\nSTEP 14 - MISSING VALUE CHECK")

missing = (
    master.isna()
    .sum()
    .sort_values(ascending=False)
)

missing = missing[
    missing > 0
]

if len(missing) == 0:
    print("No missing values found.")
else:
    print(missing.to_string())

# STEP 15 - MOB DISTRIBUTION

print("\nSTEP 15 - MOB DISTRIBUTION")

print(
    master["MOB"]
    .describe()
)

# STEP 16 - SEASONED ACCOUNT FILTER

print("\nSTEP 16 - SEASONED ACCOUNT FILTER")
print("Rule: MOB >= 6")

before_filter = len(master)

behavioral_model_data = master[
    master["MOB"] >= 6
].copy()

removed = (
    before_filter
    - len(behavioral_model_data)
)

print(
    f"\nRows before MOB filter : "
    f"{before_filter:,}"
)

print(
    f"Rows removed (MOB < 6) : "
    f"{removed:,}"
)

print(
    f"Rows after MOB >= 6    : "
    f"{len(behavioral_model_data):,}"
)

print(
    f"Unique Loans           : "
    f"{behavioral_model_data['id'].nunique():,}"
)

# STEP 17 - FINAL TARGET AFTER MOB FILTER

print("\nSTEP 17 - MODEL TARGET AFTER MOB FILTER")

target = (
    behavioral_model_data[
        "Performance_Default"
    ]
    .value_counts()
    .sort_index()
)

print(target)

if len(behavioral_model_data) > 0:
    default_rate = (
        behavioral_model_data[
            "Performance_Default"
        ].mean()
        * 100
    )

    print(
        f"\nDefault Rate : "
        f"{default_rate:.4f}%"
    )


# STEP 18 - DUPLICATE CHECK

print("\nSTEP 18 - FINAL DUPLICATE CHECK")

duplicates = behavioral_model_data.duplicated(
    subset=["id", "Snapshot"],
    keep=False
)

print(
    f"Duplicate id-Snapshot rows : "
    f"{duplicates.sum():,}"
)

# STEP 19 - SAVE MASTER DATASET

print("\nSTEP 19 - SAVE MASTER DATASET")

master_file = (
    OUTPUT_DIR
    / "master_behavioral_dataset.csv"
)

model_file = (
    OUTPUT_DIR
    / "behavioral_model_development_dataset.csv"
)

master.to_csv(
    master_file,
    index=False
)

behavioral_model_data.to_csv(
    model_file,
    index=False
)

print("\nMaster dataset saved:")
print(master_file)

print("\nModel development dataset saved:")
print(model_file)

# STEP 20 - FEATURE LIST

print("\nSTEP 20 - FINAL FEATURE LIST")

print("\nModel development columns:")

for i, col in enumerate(
    behavioral_model_data.columns,
    start=1
):
    print(f"{i:2d}. {col}")


# FINAL

print("\n" + "=" * 70)
print("MASTER BEHAVIORAL DATASET COMPLETED")
print("=" * 70)

print(
    f"Master Rows       : "
    f"{len(master):,}"
)

print(
    f"Master Loans      : "
    f"{master['id'].nunique():,}"
)

print(
    f"Model Rows        : "
    f"{len(behavioral_model_data):,}"
)

print(
    f"Model Loans       : "
    f"{behavioral_model_data['id'].nunique():,}"
)

print(
    f"MOB Filter        : MOB >= 6"
)

print("=" * 70)