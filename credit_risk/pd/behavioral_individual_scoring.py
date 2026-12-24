import os
import numpy as np
import pandas as pd
import joblib


BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "data/interim/behavioral/logistic_model/behavioral_logistic_model.pkl"
)

WOE_DETAILS_PATH = os.path.join(
    BASE_DIR,
    "data/interim/behavioral/woe_binning/woe_binning_details.csv"
)

CALIBRATION_PATH = os.path.join(
    BASE_DIR,
    "data/interim/behavioral/final_calibration/final_calibration_parameters.csv"
)

MOC_PATH = os.path.join(
    BASE_DIR,
    "data/interim/behavioral/moc/moc_grade_summary.csv"
)


BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20

GRADE_CUTOFFS = {
    "A": 750,
    "B": 700,
    "C": 650,
    "D": 600,
    "E": 550,
    "F": 500
}


FEATURES = [
    "MOB",
    "time",
    "state_orig_time",
    "mat_time",
    "interest_rate_time",
    "LTV_time",
    "FICO_orig_time",
    "balance_orig_time",
    "Interest_Rate_orig_time",
    "Liquidity_Trigger",
    "LTV_orig_time"
]


WOE_FEATURES = [
    "MOB_WOE",
    "time_WOE",
    "state_orig_time_WOE",
    "mat_time_WOE",
    "interest_rate_time_WOE",
    "LTV_time_WOE",
    "FICO_orig_time_WOE",
    "balance_orig_time_WOE",
    "Interest_Rate_orig_time_WOE",
    "Liquidity_Trigger_WOE",
    "LTV_orig_time_WOE"
]


def load_components():

    print("Loading Behavioral Individual components...")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found:\n{MODEL_PATH}"
        )

    if not os.path.exists(WOE_DETAILS_PATH):
        raise FileNotFoundError(
            f"WOE file not found:\n{WOE_DETAILS_PATH}"
        )

    if not os.path.exists(CALIBRATION_PATH):
        raise FileNotFoundError(
            f"Calibration file not found:\n{CALIBRATION_PATH}"
        )

    if not os.path.exists(MOC_PATH):
        raise FileNotFoundError(
            f"MoC file not found:\n{MOC_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    woe_details = pd.read_csv(
        WOE_DETAILS_PATH
    )

    calibration = pd.read_csv(
        CALIBRATION_PATH
    )

    moc = pd.read_csv(
        MOC_PATH
    )

    print("All components loaded successfully.")

    return model, woe_details, calibration, moc


def parse_interval(value):

    value = str(value).strip()

    if not (
        value.startswith("(")
        or value.startswith("[")
    ):
        return None

    if not (
        value.endswith(")")
        or value.endswith("]")
    ):
        return None

    left_closed = value.startswith("[")
    right_closed = value.endswith("]")

    body = value[1:-1]

    try:

        left, right = body.split(",")

        left = float(left.strip())
        right = float(right.strip())

        return (
            left,
            right,
            left_closed,
            right_closed
        )

    except (ValueError, TypeError):
        return None


def is_in_interval(value, interval):

    if interval is None:
        return False

    left, right, left_closed, right_closed = interval

    if left_closed:
        left_ok = value >= left
    else:
        left_ok = value > left

    if right_closed:
        right_ok = value <= right
    else:
        right_ok = value < right

    return left_ok and right_ok


def get_woe(feature, value, woe_details):

    feature_data = woe_details[
        woe_details["Feature"] == feature
    ]

    if feature_data.empty:
        raise ValueError(
            f"No WOE rules found for feature: {feature}"
        )

    for _, row in feature_data.iterrows():

        bin_value = str(
            row["bin"]
        ).strip()

        interval = parse_interval(
            bin_value
        )

        if interval is not None:

            try:

                numeric_value = float(value)

                if is_in_interval(
                    numeric_value,
                    interval
                ):
                    return float(
                        row["WOE"]
                    )

            except (
                ValueError,
                TypeError
            ):
                continue

        else:

            if str(value).strip() == bin_value:

                return float(
                    row["WOE"]
                )

    raise ValueError(
        f"No WOE bin found for "
        f"{feature} = {value}"
    )


def calculate_score(pd_value):

    pd_value = np.clip(
        pd_value,
        1e-10,
        1 - 1e-10
    )

    factor = PDO / np.log(2)

    offset = (
        BASE_SCORE
        - factor * np.log(BASE_ODDS)
    )

    score = (
        offset
        + factor
        * np.log(
            (1 - pd_value) / pd_value
        )
    )

    return int(
        round(score)
    )


def assign_grade(score):

    for grade, cutoff in GRADE_CUTOFFS.items():

        if score >= cutoff:
            return grade

    return "G"


def get_calibration_parameters(calibration):

    required_parameters = [
        "LogOdds_Intercept",
        "LogOdds_Slope",
        "Optimal_Delta"
    ]

    if "Parameter" not in calibration.columns:
        raise ValueError(
            "Parameter column missing from calibration file."
        )

    if "Value" not in calibration.columns:
        raise ValueError(
            "Value column missing from calibration file."
        )

    parameter_values = {}

    for _, row in calibration.iterrows():

        parameter = str(
            row["Parameter"]
        ).strip()

        parameter_values[parameter] = row["Value"]

    missing = [
        parameter
        for parameter in required_parameters
        if parameter not in parameter_values
    ]

    if missing:
        raise ValueError(
            "Missing calibration parameters: "
            + ", ".join(missing)
        )

    intercept = float(
        parameter_values["LogOdds_Intercept"]
    )

    slope = float(
        parameter_values["LogOdds_Slope"]
    )

    delta = float(
        parameter_values["Optimal_Delta"]
    )

    return intercept, slope, delta


def calculate_calibrated_pd(
    score,
    intercept,
    slope,
    delta
):

    log_odds = (
        intercept
        - delta
        + slope * score
    )

    calibrated_pd = 1 / (
        1 + np.exp(log_odds)
    )

    return float(
        calibrated_pd
    )


def get_moc_add_on(
    grade,
    moc
):

    if (
        "Rating_Grade"
        not in moc.columns
    ):
        raise ValueError(
            "Rating_Grade column missing "
            "from MoC file."
        )

    if (
        "MoC_Add_On"
        not in moc.columns
    ):
        raise ValueError(
            "MoC_Add_On column missing "
            "from MoC file."
        )

    grade_data = moc[
        moc["Rating_Grade"] == grade
    ]

    if grade_data.empty:
        return 0.0

    return float(
        grade_data.iloc[0]["MoC_Add_On"]
    )


def collect_account_input():

    print("\nEnter Account Information")

    account_id = input(
        "Account ID: "
    ).strip()

    customer_name = input(
        "Customer Name: "
    ).strip()

    orig_time = float(
        input(
            "Origination Time: "
        )
    )

    current_time = float(
        input(
            "Current / Snapshot Time: "
        )
    )

    mat_time = float(
        input(
            "Maturity Time: "
        )
    )

    original_balance = float(
        input(
            "Original Balance: "
        )
    )

    current_balance = float(
        input(
            "Current Balance: "
        )
    )

    fico = float(
        input(
            "FICO at Origination: "
        )
    )

    original_ltv = float(
        input(
            "Original LTV: "
        )
    )

    current_ltv = float(
        input(
            "Current LTV: "
        )
    )

    state = input(
        "State: "
    ).strip().upper()

    original_interest_rate = float(
        input(
            "Original Interest Rate: "
        )
    )

    current_interest_rate = float(
        input(
            "Current Interest Rate: "
        )
    )

    if original_balance <= 0:
        raise ValueError(
            "Original Balance must be greater than zero."
        )

    mob = (
        current_time
        - orig_time
    )

    if mob < 0:
        raise ValueError(
            "Current Time cannot be "
            "less than Origination Time."
        )

    cep = (
        original_balance
        - current_balance
    ) / original_balance

    liquidity_trigger = int(
        cep < 0
    )

    account = {

        "MOB": mob,

        "time": current_time,

        "state_orig_time": state,

        "mat_time": mat_time,

        "interest_rate_time":
            current_interest_rate,

        "LTV_time":
            current_ltv,

        "FICO_orig_time":
            fico,

        "balance_orig_time":
            original_balance,

        "Interest_Rate_orig_time":
            original_interest_rate,

        "Liquidity_Trigger":
            liquidity_trigger,

        "LTV_orig_time":
            original_ltv
    }

    metadata = {

        "Account_ID":
            account_id,

        "Customer_Name":
            customer_name,

        "Origination_Time":
            orig_time,

        "Current_Time":
            current_time,

        "Maturity_Time":
            mat_time,

        "Original_Balance":
            original_balance,

        "Current_Balance":
            current_balance,

        "FICO":
            fico,

        "Original_LTV":
            original_ltv,

        "Current_LTV":
            current_ltv,

        "State":
            state,

        "Original_Interest_Rate":
            original_interest_rate,

        "Current_Interest_Rate":
            current_interest_rate,

        "CEP":
            cep,

        "Liquidity_Trigger":
            liquidity_trigger
    }

    return account, metadata


def transform_to_woe(
    account,
    woe_details
):

    print("\nWOE Transformation")

    woe_values = {}

    for feature in FEATURES:

        value = account[feature]

        woe = get_woe(
            feature,
            value,
            woe_details
        )

        woe_feature = (
            f"{feature}_WOE"
        )

        woe_values[
            woe_feature
        ] = woe

        print(
            f"{feature}: "
            f"{value} -> WOE {woe:.6f}"
        )

    X = pd.DataFrame(
        [[
            woe_values[
                feature
            ]
            for feature in WOE_FEATURES
        ]],
        columns=WOE_FEATURES
    )

    return X, woe_values


def score_account(
    model,
    calibration,
    moc,
    X
):

    logistic_pd = float(
        model.predict_proba(X)[0, 1]
    )

    score = calculate_score(
        logistic_pd
    )

    grade = assign_grade(
        score
    )

    intercept, slope, delta = (
        get_calibration_parameters(
            calibration
        )
    )

    calibrated_pd = (
        calculate_calibrated_pd(
            score,
            intercept,
            slope,
            delta
        )
    )

    moc_add_on = get_moc_add_on(
        grade,
        moc
    )

    moc_adjusted_pd = (
        calibrated_pd
        + moc_add_on
    )

    return {
        "Logistic_PD":
            logistic_pd,

        "Score":
            score,

        "Rating_Grade":
            grade,

        "Calibrated_PD":
            calibrated_pd,

        "MoC_Add_On":
            moc_add_on,

        "MoC_Adjusted_PD":
            moc_adjusted_pd
    }


def save_result(
    metadata,
    result,
    woe_values
):

    output_dir = os.path.join(
        BASE_DIR,
        "data/interim/behavioral/"
        "individual_scoring"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    output = {}

    output.update(
        metadata
    )

    output.update(
        result
    )

    output.update(
        woe_values
    )

    result_df = pd.DataFrame(
        [output]
    )

    output_path = os.path.join(
        output_dir,
        "individual_account_scoring_result.csv"
    )

    result_df.to_csv(
        output_path,
        index=False
    )

    return output_path


def main():

    print(
        "\nBehavioral Individual "
        "Account Scoring"
    )

    model, woe_details, calibration, moc = (
        load_components()
    )

    account, metadata = (
        collect_account_input()
    )

    X, woe_values = (
        transform_to_woe(
            account,
            woe_details
        )
    )

    result = score_account(
        model,
        calibration,
        moc,
        X
    )

    print("\nModel Result")

    print(
        f"Logistic PD: "
        f"{result['Logistic_PD']:.6f}"
    )

    print(
        f"Score: "
        f"{result['Score']}"
    )

    print(
        f"Rating Grade: "
        f"{result['Rating_Grade']}"
    )

    print("\nFinal Risk Result")

    print(
        f"Logistic_PD: "
        f"{result['Logistic_PD']:.6f}"
    )

    print(
        f"Score: "
        f"{result['Score']}"
    )

    print(
        f"Rating_Grade: "
        f"{result['Rating_Grade']}"
    )

    print(
        f"Calibrated_PD: "
        f"{result['Calibrated_PD']:.6f}"
    )

    print(
        f"MoC_Add_On: "
        f"{result['MoC_Add_On']:.6f}"
    )

    print(
        f"MoC_Adjusted_PD: "
        f"{result['MoC_Adjusted_PD']:.6f}"
    )

    output_path = save_result(
        metadata,
        result,
        woe_values
    )

    print(
        "\nScoring completed successfully."
    )

    print(
        f"Output: {output_path}"
    )


if __name__ == "__main__":
    main()