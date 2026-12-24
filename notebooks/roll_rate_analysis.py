import os
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "raw" / "Behavioral" / "2.1.4 Roll rate_student copy.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "Behavioral"

os.makedirs(OUTPUT_DIR, exist_ok=True)


print("Loading Excel file...")

xls = pd.ExcelFile(INPUT_FILE)

print("\nAvailable Sheets:")
for i, sheet in enumerate(xls.sheet_names):
    print(f"{i}: {sheet}")


sheet_name = "Sheet1"

print(f"\nUsing Sheet: {sheet_name}")

df = pd.read_excel(INPUT_FILE, sheet_name=sheet_name)

print(f"Shape: {df.shape}")

print("\nColumns:")
print(df.columns.tolist())


print("\nPreparing data...")

df["Reporting Month"] = pd.to_datetime(
    df["Reporting Month"],
    errors="coerce"
)

df["include"] = pd.to_numeric(
    df["include"],
    errors="coerce"
)

df["Bucket"] = pd.to_numeric(
    df["Bucket"],
    errors="coerce"
)

df["Loan Id"] = df["Loan Id"].astype(str)


df = df[df["include"] == 1].copy()

print(f"Rows after include filter: {len(df)}")


df = df.dropna(
    subset=[
        "Loan Id",
        "Reporting Month",
        "Bucket"
    ]
)


df = df.sort_values(
    ["Loan Id", "Reporting Month"]
)


duplicate_count = df.duplicated(
    subset=["Loan Id", "Reporting Month"]
).sum()

print(f"Duplicate Loan-Month rows: {duplicate_count}")


if duplicate_count > 0:
    df = df.drop_duplicates(
        subset=["Loan Id", "Reporting Month"],
        keep="first"
    )


print(f"Final rows after preparation: {len(df)}")


print("\nCreating 6-month transitions...")


transitions = []

for loan_id, loan_data in df.groupby("Loan Id"):

    loan_data = loan_data.sort_values(
        "Reporting Month"
    ).reset_index(drop=True)

    if len(loan_data) < 7:
        continue

    source_row = loan_data.iloc[0]
    destination_row = loan_data.iloc[6]

    transitions.append({
        "Loan Id": loan_id,
        "Source": int(source_row["Bucket"]),
        "Destination": int(destination_row["Bucket"]),
        "Source Month": source_row["Reporting Month"],
        "Destination Month": destination_row["Reporting Month"]
    })


transitions_df = pd.DataFrame(transitions)


print(
    f"6-month transitions found: {len(transitions_df)}"
)


transitions_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "six_month_transitions.csv"
    ),
    index=False
)


print("\nCreating transition matrix...")


transition_counts = pd.crosstab(
    transitions_df["Source"],
    transitions_df["Destination"]
)


transition_counts = transition_counts.reindex(
    index=range(7),
    columns=range(7),
    fill_value=0
)


print("\nTransition Matrix - Counts")
print(transition_counts)


transition_counts.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "transition_matrix_counts.csv"
    )
)


print("\nCalculating transition percentages...")


transition_percentages = (
    transition_counts
    .div(transition_counts.sum(axis=1), axis=0)
    * 100
)


transition_percentages = transition_percentages.round(2)


print("\nTransition Matrix - Percentages")
print(transition_percentages)


transition_percentages.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "transition_matrix_percentages.csv"
    )
)


print("\nCalculating Roll Forward / Roll Back / Status Quo...")


roll_rate_summary = []


for source_bucket in range(7):

    row = transition_percentages.loc[source_bucket]

    status_quo = row[source_bucket]

    roll_forward = row.loc[
        [x for x in range(7) if x > source_bucket]
    ].sum()

    roll_back = row.loc[
        [x for x in range(7) if x < source_bucket]
    ].sum()

    roll_rate_summary.append({
        "Source_Bucket": source_bucket,
        "Roll_Forward_%": round(roll_forward, 2),
        "Roll_Back_%": round(roll_back, 2),
        "Status_Quo_%": round(status_quo, 2)
    })


roll_rates = pd.DataFrame(
    roll_rate_summary
)


print("\nRoll Rate Summary")
print(roll_rates)


roll_rates.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "roll_rates.csv"
    ),
    index=False
)


highest_forward_bucket = roll_rates.loc[
    roll_rates["Roll_Forward_%"].idxmax(),
    "Source_Bucket"
]


print(
    f"\nPotential Defaulting Bucket "
    f"(highest roll-forward rate): "
    f"{highest_forward_bucket}"
)


print("\nOutput files created:")
print("1. six_month_transitions.csv")
print("2. transition_matrix_counts.csv")
print("3. transition_matrix_percentages.csv")
print("4. roll_rates.csv")

print("\nRoll Rate Analysis Completed Successfully.")