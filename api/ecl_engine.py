"""In-memory IFRS 9 learning prototype for uploaded loan portfolio CSVs.

The service never writes uploaded borrower data to disk. It trains a logistic
PD scorecard, applies the configured SICR rules, builds an illustrative PD/EAD
term structure, and returns account-level outputs for the browser to download.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


MAX_ROWS = 700_000
MAX_FEATURES = 80

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "target": ("default", "default_flag", "performance_default", "default_12m", "bad_flag", "target", "event", "default_outcome", "defaulted"),
    "id": ("loan_id", "account_id", "facility_id", "customer_id", "id"),
    "date": ("observation_date", "reporting_date", "snapshot_date", "as_of_date", "date"),
    "dpd": ("dpd", "days_past_due", "days_overdue", "arrears_days", "delinquency_days"),
    "current_default": ("current_default", "is_defaulted", "default_status", "credit_impaired"),
    "ead": ("ead", "exposure_at_default", "outstanding_balance", "current_balance", "principal_outstanding", "balance", "balance_time"),
    "limit": ("credit_limit", "limit", "facility_limit", "approved_limit"),
    "ccf": ("ccf", "credit_conversion_factor", "conversion_factor"),
    "lgd": ("lgd", "loss_given_default", "expected_lgd"),
    "recovery_pv": ("pv_recoveries", "present_value_recoveries", "discounted_recoveries", "recovery_pv"),
    "ead_at_default": ("ead_at_default", "exposure_at_default_amount", "default_ead"),
    "initial_pd": ("initial_lifetime_pd", "origination_lifetime_pd", "initial_pd", "origination_pd", "original_pd"),
    "eir": ("eir", "effective_interest_rate", "interest_rate", "interest_rate_time", "coupon_rate"),
    "maturity": ("remaining_term_months", "remaining_months", "maturity_months", "remaining_term", "term_months"),
    "low_credit_risk": ("low_credit_risk", "investment_grade", "low_risk_flag"),
    "restructured": ("restructured", "forborne", "restructuring_flag", "modified_for_credit"),
    "initial_rating": ("initial_rating", "origination_rating", "original_rating"),
    "current_rating": ("current_rating", "rating_grade", "risk_grade", "current_grade"),
    "ltv": ("ltv", "ltv_time", "loan_to_value", "loan_to_value_ratio"),
    "smm": ("smm", "single_monthly_mortality", "monthly_prepayment_rate"),
}

LEAKAGE_TOKENS = (
    "default", "target", "performance", "stage", "loss", "outcome", "recovery",
    "dpd", "delinq", "arrears", "score", "pd", "ead", "lgd", "balance",
    "exposure", "writeoff", "write_off", "chargeoff", "charge_off", "restime",
    "payofftime", "statustime",
)


def _norm_name(value: Any) -> str:
    return "".join(ch.lower() for ch in str(value) if ch.isalnum())


def detect_columns(frame: pd.DataFrame) -> dict[str, str | None]:
    normalized: dict[str, str] = {}
    for column in frame.columns:
        normalized.setdefault(_norm_name(column), str(column))
    result: dict[str, str | None] = {}
    for key, aliases in COLUMN_ALIASES.items():
        found = None
        for alias in aliases:
            target = _norm_name(alias)
            if target in normalized:
                found = normalized[target]
                break
        result[key] = found
    return result


def closest_columns(frame: pd.DataFrame, aliases: tuple[str, ...], limit: int = 3) -> list[str]:
    """Return likely header matches for a user-facing mapping hint; never auto-map these."""
    ranked: list[tuple[float, str]] = []
    alias_names = [_norm_name(alias) for alias in aliases]
    for column in frame.columns:
        name = _norm_name(column)
        score = max((SequenceMatcher(None, name, alias).ratio() for alias in alias_names), default=0.0)
        if any(len(alias) >= 5 and (alias in name or name in alias) for alias in alias_names):
            score = max(score, 0.82)
        if score >= 0.68:
            ranked.append((score, str(column)))
    ranked.sort(key=lambda item: (-item[0], item[1].lower()))
    return [name for _, name in ranked[:limit]]


def preview_frame(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        raise ValueError("The CSV has a header but no data rows.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"This prototype supports up to {MAX_ROWS:,} rows per analysis.")
    columns = []
    for name in frame.columns:
        series = frame[name]
        non_null = series.dropna()
        numeric = pd.to_numeric(non_null, errors="coerce")
        numeric_share = float(numeric.notna().mean()) if len(non_null) else 0.0
        kind = "numeric" if numeric_share >= 0.85 else "categorical"
        columns.append({
            "name": str(name),
            "kind": kind,
            "missing_pct": round(float(series.isna().mean()) * 100, 2),
            "unique_count": int(series.nunique(dropna=True)),
        })
    guessed = detect_columns(frame)
    excluded = {v for v in guessed.values() if v}
    features = []
    for col in frame.columns:
        name = str(col)
        normalized = _norm_name(name)
        if name in excluded or any(token in normalized for token in LEAKAGE_TOKENS):
            continue
        if frame[name].nunique(dropna=True) < 2:
            continue
        features.append(name)
    suggestions = []
    if not guessed.get("target"):
        normalized_headers = {_norm_name(column) for column in frame.columns}
        dcr_required = {"id", "time", "defaulttime", "statustime"}
        dcr_missing = sorted(dcr_required - normalized_headers)
        dcr_seen = bool(dcr_required & normalized_headers)
        nearby = closest_columns(frame, COLUMN_ALIASES["target"])
        suffix = f" Closest headers: {', '.join(nearby)}." if nearby else ""
        message = "No default outcome column was matched. Map a binary 0/1 or clear default/non-default column, or add that label." + suffix
        if dcr_seen and dcr_missing:
            message = (
                "This looks like a raw monthly mortgage file, but its 12-month default outcome could not be derived. "
                f"Missing required DCR headers: {', '.join(dcr_missing)}. Expected id, time, default_time and status_time."
            )
        suggestions.append({
            "field": "Historical default outcome",
            "required": True,
            "matched_column": None,
            "closest_columns": nearby,
            "message": message,
        })
    if not features:
        nearby = closest_columns(frame, ("fico", "credit_score", "ltv", "balance", "income", "loan_amount", "interest_rate"))
        suffix = f" Closest headers: {', '.join(nearby)}." if nearby else ""
        suggestions.append({
            "field": "Borrower or loan model feature",
            "required": True,
            "matched_column": None,
            "closest_columns": nearby,
            "message": "No eligible borrower/loan feature was found. Choose at least one useful input column." + suffix,
        })
    for key, label in (("ead", "EAD/balance"), ("lgd", "LGD"), ("eir", "EIR"), ("maturity", "remaining maturity")):
        if not guessed.get(key):
            nearby = closest_columns(frame, COLUMN_ALIASES[key])
            suffix = f" Possible match: {', '.join(nearby)}." if nearby else ""
            suggestions.append({
                "field": label,
                "required": False,
                "matched_column": None,
                "closest_columns": nearby,
                "message": f"No {label} column matched; the configured fallback will be used.{suffix}",
            })
    return {
        "rows": int(len(frame)),
        "columns": columns,
        "detected": guessed,
        "suggested_features": features[:MAX_FEATURES],
        "feature_limit": MAX_FEATURES,
        "mapping_suggestions": suggestions,
    }


def _normalise_binary(values: pd.Series, name: str) -> tuple[pd.Series, list[str]]:
    numeric = pd.to_numeric(values, errors="coerce")
    clean_numeric = set(numeric.dropna().unique().tolist())
    if clean_numeric and clean_numeric <= {0, 1}:
        return numeric, []

    text = values.astype("string").str.strip().str.lower()
    positive = {"1", "true", "yes", "y", "default", "defaulted", "bad", "event", "impaired", "nonperforming", "non-performing"}
    negative = {"0", "false", "no", "n", "nondefault", "non-default", "performing", "good", "current", "notdefaulted"}
    mapped = text.map(lambda x: 1.0 if x in positive else 0.0 if x in negative else np.nan)
    if mapped.notna().sum() and set(mapped.dropna().unique()) == {0.0, 1.0}:
        return mapped, []
    labels = sorted(text.dropna().unique().tolist())
    raise ValueError(
        f"Target '{name}' must be binary (0/1 or clear Default/Non-default labels). "
        f"Found {len(labels)} distinct labels."
    )


def _unit_fraction(series: pd.Series, default: float, label: str) -> tuple[np.ndarray, str | None]:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    note = None
    if len(finite) and np.nanpercentile(np.abs(finite), 95) > 1.0 and np.nanpercentile(np.abs(finite), 95) <= 100:
        values = values / 100.0
        note = f"{label} values were interpreted as percentages and divided by 100."
    values = np.where(np.isfinite(values), values, default)
    return np.clip(values, 0, 1), note


def _bool_values(series: pd.Series) -> np.ndarray:
    nums = pd.to_numeric(series, errors="coerce")
    result = nums.fillna(0).to_numpy(dtype=float) > 0
    text = series.astype("string").str.strip().str.lower()
    truthy = text.isin({"true", "yes", "y", "default", "defaulted", "restructured", "forborne", "low", "1"}).to_numpy()
    return result | truthy


def _rating_score(series: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    result = numeric.to_numpy(dtype=float, copy=True)
    grade_map = {letter: float(index) for index, letter in enumerate("ABCDEFG", 1)}
    grades = series.astype("string").str.strip().str.upper().map(grade_map)
    missing = ~np.isfinite(result)
    result[missing] = grades.to_numpy(dtype=float, na_value=np.nan)[missing]
    return result


def _suggested_features(frame: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    excluded = {value for key, value in config.items() if key.endswith("_column") and value}
    raw = config.get("feature_columns") or []
    if raw:
        selected = [str(item) for item in raw if str(item) in frame.columns]
    else:
        selected = []
        for col in frame.columns:
            name = str(col)
            normalized = _norm_name(name)
            if name in excluded or any(token in normalized for token in LEAKAGE_TOKENS):
                continue
            if frame[name].nunique(dropna=True) >= 2:
                selected.append(name)
    return selected[:MAX_FEATURES]


def _make_pipeline(frame: pd.DataFrame, features: list[str]) -> tuple[Pipeline, list[str], list[str]]:
    numeric_features: list[str] = []
    categorical_features: list[str] = []
    for name in features:
        series = frame[name]
        numeric = pd.to_numeric(series, errors="coerce")
        if series.dtype.kind in "biuf" or (series.notna().sum() and numeric.notna().sum() / series.notna().sum() >= 0.85):
            frame[name] = numeric
            if numeric.notna().any():
                numeric_features.append(name)
        else:
            frame[name] = series.astype("string").fillna("(missing)").astype(str)
            if frame[name].nunique(dropna=True) >= 2:
                categorical_features.append(name)
    transforms = []
    if numeric_features:
        transforms.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), numeric_features))
    if categorical_features:
        transforms.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="(missing)")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5, max_categories=60)),
        ]), categorical_features))
    if not transforms:
        raise ValueError("No usable model features were found. Choose at least one borrower or loan attribute.")
    return Pipeline([
        ("features", ColumnTransformer(transforms, remainder="drop", sparse_threshold=0.25)),
        ("scorecard", LogisticRegression(max_iter=1200, solver="lbfgs")),
    ]), numeric_features, categorical_features


def _ks_statistic(y_true: np.ndarray, probability: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    order = np.argsort(probability)
    y = y_true[order]
    bad = np.cumsum(y == 1) / max(1, int((y == 1).sum()))
    good = np.cumsum(y == 0) / max(1, int((y == 0).sum()))
    return float(np.max(np.abs(bad - good)))


def _split_data(frame: pd.DataFrame, y: np.ndarray, date_column: str | None) -> tuple[np.ndarray, np.ndarray, str, list[str]]:
    warnings: list[str] = []
    indices = np.arange(len(frame))
    if date_column and date_column in frame:
        dates = pd.to_datetime(frame[date_column], errors="coerce", utc=True)
        if dates.notna().sum() >= 20 and dates.nunique(dropna=True) >= 3:
            order = np.argsort(dates.fillna(dates.min()).to_numpy())
            split_at = max(1, min(len(order) - 1, int(len(order) * 0.8)))
            train, test = order[:split_at], order[split_at:]
            if len(np.unique(y[train])) == 2 and len(np.unique(y[test])) == 2:
                return train, test, "Out-of-time split (earliest 80% train, latest 20% validation)", warnings
            warnings.append("The time-based validation slice did not contain both outcome classes; a stratified random split was used instead.")
    train, test = train_test_split(indices, test_size=0.2, random_state=42, stratify=y)
    return train, test, "Stratified 80/20 holdout", warnings


def _scenario_defaults() -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    return (
        {"Upside": 0.2, "Base": 0.5, "Downside": 0.3},
        {"Upside": 0.8, "Base": 1.0, "Downside": 1.3},
        {"Upside": 0.9, "Base": 1.0, "Downside": 1.1},
    )


def analyse_portfolio(frame: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    if frame.empty:
        raise ValueError("The CSV has no data rows.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"This prototype supports up to {MAX_ROWS:,} rows per analysis.")
    target_col = config.get("target_column")
    if not target_col or target_col not in frame.columns:
        raise ValueError("Choose the historical default/non-default outcome column used for model training.")

    y_all, target_notes = _normalise_binary(frame[target_col], target_col)
    target_mask = y_all.notna().to_numpy()
    if target_mask.sum() < 40:
        raise ValueError("At least 40 rows with a known default outcome are required for a useful training/validation split.")
    y = y_all.to_numpy(dtype=float)[target_mask].astype(int)
    counts = np.bincount(y, minlength=2)
    if counts.min() < 2:
        raise ValueError("The selected outcome column must contain both default and non-default observations.")
    warnings = list(target_notes)
    if counts.min() < 10:
        warnings.append("There are fewer than 10 examples in one outcome class; validation metrics may be unstable.")

    training_frame = frame.loc[target_mask].copy().reset_index(drop=True)
    features = _suggested_features(training_frame, config)
    if not features:
        raise ValueError("No eligible feature columns were detected. Choose columns that describe the borrower or loan before the outcome.")
    X = training_frame[features].copy()
    pipeline, numeric_features, categorical_features = _make_pipeline(X, features)
    all_X = frame[features].copy()
    for name in numeric_features:
        all_X[name] = pd.to_numeric(all_X[name], errors="coerce")
    for name in categorical_features:
        all_X[name] = all_X[name].astype("string").fillna("(missing)").astype(str)
    date_col = config.get("date_column")
    train_idx, test_idx, split_label, split_notes = _split_data(training_frame, y, date_col)
    warnings.extend(split_notes)
    pipeline.fit(X.iloc[train_idx], y[train_idx])
    test_probability = pipeline.predict_proba(X.iloc[test_idx])[:, 1]
    all_probability = pipeline.predict_proba(all_X)[:, 1]

    try:
        auc = float(roc_auc_score(y[test_idx], test_probability))
    except ValueError:
        auc = None
    metrics = {
        "validation_method": split_label,
        "train_rows": int(len(train_idx)),
        "validation_rows": int(len(test_idx)),
        "defaults_in_validation": int(y[test_idx].sum()),
        "roc_auc": auc,
        "gini": (2 * auc - 1) if auc is not None else None,
        "ks": _ks_statistic(y[test_idx], test_probability),
        "brier_score": float(brier_score_loss(y[test_idx], test_probability)),
    }
    try:
        transformed_names = pipeline.named_steps["features"].get_feature_names_out()
        coefficients = pipeline.named_steps["scorecard"].coef_[0]
        top = np.argsort(np.abs(coefficients))[::-1][:10]
        importance = [
            {"feature": str(transformed_names[index]), "coefficient": float(coefficients[index])}
            for index in top
        ]
    except Exception:
        importance = []

    n = len(frame)
    target_horizon_months = max(1.0, float(config.get("target_horizon_months", 12)))
    target_probability = np.clip(all_probability, 1e-8, 1 - 1e-8)
    pd12 = np.clip(1 - np.power(1 - target_probability, 12.0 / target_horizon_months), 1e-8, 1 - 1e-8)
    warnings.extend([])
    default_lgd = float(config.get("default_lgd", 0.28))
    lgd = np.full(n, default_lgd, dtype=float)
    lgd_col = config.get("lgd_column")
    ltv_col = config.get("ltv_column")
    lgd_note = None
    if lgd_col and lgd_col in frame:
        lgd, lgd_note = _unit_fraction(frame[lgd_col], default_lgd, "LGD")
        if lgd_note:
            warnings.append(lgd_note)
    elif ltv_col and ltv_col in frame:
        ltv_raw = pd.to_numeric(frame[ltv_col], errors="coerce").to_numpy(dtype=float, copy=True)
        valid_ltv = np.isfinite(ltv_raw) & (ltv_raw >= 0)
        if valid_ltv.any() and np.nanpercentile(ltv_raw[valid_ltv], 95) > 1 and np.nanpercentile(ltv_raw[valid_ltv], 95) <= 100:
            ltv_raw[valid_ltv] /= 100.0
            warnings.append("LTV values were interpreted as percentages and divided by 100.")
        alpha = float(config.get("mortgage_lgd_alpha", 0.75))
        break_even_ltv = float(config.get("ltv_break_even", 0.70))
        lgd[valid_ltv] = np.clip(alpha * np.maximum(ltv_raw[valid_ltv] - break_even_ltv, 0), 0, 1)
        warnings.append("LGD uses the practice workbook's collateral proxy: alpha × max(LTV − break-even LTV, 0).")
    else:
        warnings.append(f"LGD is the configured portfolio assumption ({default_lgd:.1%}); no recovery-based LGD was fitted.")
    lgd = np.clip(lgd, 0, 1)

    ead_col = config.get("ead_column")
    if ead_col and ead_col in frame:
        ead = pd.to_numeric(frame[ead_col], errors="coerce").to_numpy(dtype=float, copy=True)
        missing_ead = ~np.isfinite(ead) | (ead < 0)
        ead[missing_ead] = 1.0
        if missing_ead.any():
            warnings.append(f"{int(missing_ead.sum()):,} missing or invalid EAD values were set to one model unit.")
        ead_basis = f"Exposure from '{ead_col}'"
    else:
        ead = np.ones(n, dtype=float)
        ead_basis = "One model unit per row because no EAD/balance column was selected"
        warnings.append("No EAD/balance column was selected; ECL and capital are in model units, not currency.")

    limit_col = config.get("limit_column")
    ccf_col = config.get("ccf_column")
    if limit_col and limit_col in frame and ccf_col and ccf_col in frame:
        limit = pd.to_numeric(frame[limit_col], errors="coerce").fillna(0).to_numpy(dtype=float)
        ccf, ccf_note = _unit_fraction(frame[ccf_col], 0.0, "CCF")
        if ccf_note:
            warnings.append(ccf_note)
        drawn = pd.to_numeric(frame[ead_col], errors="coerce").fillna(0).to_numpy(dtype=float) if ead_col and ead_col in frame else np.zeros(n, dtype=float)
        ead = np.maximum(drawn, 0) + ccf * np.maximum(limit - np.maximum(drawn, 0), 0)
        ead_basis = f"Drawn exposure plus CCF × undrawn limit ('{limit_col}', '{ccf_col}')"
        warnings.append("Revolving exposure includes the mapped CCF applied to the undrawn limit.")
    elif limit_col and limit_col in frame and not ead_col:
        warnings.append("A credit limit is mapped without drawn exposure and CCF; a unit EAD fallback is retained.")

    recovery_col = config.get("recovery_pv_column")
    default_ead_col = config.get("ead_at_default_column")
    if not lgd_col and recovery_col and recovery_col in frame:
        recovery = pd.to_numeric(frame[recovery_col], errors="coerce").to_numpy(dtype=float)
        if default_ead_col and default_ead_col in frame:
            recovery_ead = pd.to_numeric(frame[default_ead_col], errors="coerce").to_numpy(dtype=float)
        else:
            recovery_ead = np.full(n, np.nan)
        valid_recovery = np.isfinite(recovery) & np.isfinite(recovery_ead) & (recovery_ead > 0)
        if valid_recovery.any():
            lgd[valid_recovery] = np.clip(1 - recovery[valid_recovery] / recovery_ead[valid_recovery], 0, 1)
            warnings.append("LGD is derived from mapped present-value recoveries divided by EAD at default.")
        else:
            warnings.append("Recovery data needs a mapped EAD-at-default column to derive LGD; configured LGD fallback is used.")

    maturity_col = config.get("maturity_column")
    default_months = max(1.0, float(config.get("default_maturity_months", 120)))
    if maturity_col and maturity_col in frame:
        months = pd.to_numeric(frame[maturity_col], errors="coerce").to_numpy(dtype=float, copy=True)
        invalid = ~np.isfinite(months) | (months <= 0)
        months[invalid] = default_months
        maturity_basis = f"Remaining term from '{maturity_col}'"
        if invalid.any():
            warnings.append(f"{int(invalid.sum()):,} missing/invalid maturities use the configured {default_months:g}-month fallback.")
    else:
        months = np.full(n, default_months, dtype=float)
        maturity_basis = f"Configured {default_months:g}-month fallback; no remaining-term column was selected"
        warnings.append("No remaining-term column was selected; Stage 2 lifetime horizon uses the configured fallback maturity.")
    term_years = np.maximum(months / 12.0, 1.0 / 12.0)

    eir_col = config.get("eir_column")
    default_eir = float(config.get("default_eir", 0.12))
    if eir_col and eir_col in frame:
        eir, eir_note = _unit_fraction(frame[eir_col], default_eir, "EIR")
        if eir_note:
            warnings.append(eir_note)
        # Rates may be slightly negative in some portfolios; preserve them while keeping a safe discount denominator.
        eir = np.clip(eir, -0.99, 2.0)
        discount_basis = f"Discount rate from '{eir_col}'"
    else:
        eir = np.full(n, default_eir, dtype=float)
        discount_basis = f"Configured EIR fallback of {default_eir:.2%}"
        warnings.append("No EIR column was selected; the configured EIR fallback is used for discounting.")

    smm_col = config.get("smm_column")
    if smm_col and smm_col in frame:
        smm, smm_note = _unit_fraction(frame[smm_col], 0.0, "Monthly SMM")
        if smm_note:
            warnings.append(smm_note)
    else:
        default_smm = float(config.get("default_smm", 0.0))
        smm = np.full(n, np.clip(default_smm, 0, 1), dtype=float)
        if default_smm > 0:
            warnings.append("Configured monthly SMM is applied as the prepayment assumption.")

    lifetime_pd = 1 - np.power(1 - pd12, term_years)
    dpd_col = config.get("dpd_column")
    dpd = pd.to_numeric(frame[dpd_col], errors="coerce").fillna(0).to_numpy(dtype=float) if dpd_col and dpd_col in frame else np.zeros(n)
    stage3 = dpd >= 90
    current_default_col = config.get("current_default_column")
    if current_default_col and current_default_col in frame:
        stage3 |= _bool_values(frame[current_default_col])

    stage2_reasons: dict[str, np.ndarray] = {}
    stage2_reasons["30+ days past due"] = dpd >= 30
    initial_pd_col = config.get("initial_pd_column")
    relative_sicr = np.zeros(n, dtype=bool)
    if initial_pd_col and initial_pd_col in frame:
        initial_pd, initial_note = _unit_fraction(frame[initial_pd_col], np.nan, "Initial lifetime PD")
        if initial_note:
            warnings.append(initial_note)
        threshold = float(config.get("relative_sicr_threshold", 3.5))
        relative_sicr = np.isfinite(initial_pd) & (initial_pd > 0) & (lifetime_pd / np.maximum(initial_pd, 1e-8) >= threshold)
        stage2_reasons[f"Lifetime PD ratio ≥ {threshold:g}x"] = relative_sicr
    else:
        warnings.append("PD-based SICR was not assessed because an initial/origination lifetime PD column is missing. DPD and other mapped triggers still apply.")

    restructure_col = config.get("restructured_column")
    if restructure_col and restructure_col in frame:
        stage2_reasons["Restructured/forborne"] = _bool_values(frame[restructure_col])
    initial_rating_col = config.get("initial_rating_column")
    current_rating_col = config.get("current_rating_column")
    if initial_rating_col and current_rating_col and initial_rating_col in frame and current_rating_col in frame:
        initial_rating = _rating_score(frame[initial_rating_col])
        current_rating = _rating_score(frame[current_rating_col])
        stage2_reasons["Rating downgrade by 2+ notches"] = np.isfinite(initial_rating) & np.isfinite(current_rating) & ((current_rating - initial_rating) >= 2)

    low_risk_col = config.get("low_credit_risk_column")
    low_risk = _bool_values(frame[low_risk_col]) if low_risk_col and low_risk_col in frame else np.zeros(n, dtype=bool)
    stage2 = stage2_reasons["30+ days past due"].copy()
    for reason, trigger in stage2_reasons.items():
        if reason == "30+ days past due":
            continue
        stage2 |= trigger & ~low_risk
    stage2 &= ~stage3
    stages = np.where(stage3, "Stage 3", np.where(stage2, "Stage 2", "Stage 1"))

    weights, pd_multipliers, lgd_multipliers = _scenario_defaults()
    weights.update({str(k): float(v) for k, v in (config.get("scenario_weights") or {}).items()})
    pd_multipliers.update({str(k): float(v) for k, v in (config.get("pd_scenario_multipliers") or {}).items()})
    lgd_multipliers.update({str(k): float(v) for k, v in (config.get("lgd_scenario_multipliers") or {}).items()})
    weight_total = sum(max(0, value) for value in weights.values())
    if weight_total <= 0:
        raise ValueError("Scenario weights must have a positive total.")
    weights = {key: max(0, value) / weight_total for key, value in weights.items()}
    warnings.append("Scenario PD/LGD multipliers are editable illustrative overlays; a macroeconomic forecast regression was not fitted by these three factors.")

    ecl_by_scenario: dict[str, np.ndarray] = {}
    max_years = max(1, min(50, int(np.ceil(np.max(term_years)))))
    for scenario, weight in weights.items():
        pd_factor = max(0.0, float(pd_multipliers.get(scenario, 1.0)))
        lgd_factor = max(0.0, float(lgd_multipliers.get(scenario, 1.0)))
        p_s = np.clip(1 - np.power(1 - pd12, pd_factor), 0, 1)
        lgd_s = np.clip(lgd * lgd_factor, 0, 1)
        scenario_ecl = np.zeros(n, dtype=float)
        for year in range(max_years):
            span = np.clip(term_years - year, 0, 1)
            if year == 0:
                eligible = stages != "Stage 3"
            else:
                eligible = (stages == "Stage 2") & (span > 0)
            if not np.any(eligible):
                continue
            marginal_pd = np.power(1 - p_s, year) * (1 - np.power(1 - p_s, span))
            # Straight-line principal amortisation is the explicit proxy when a future payment schedule is absent.
            ead_at_default = ead * np.maximum(0, 1 - year / term_years) * np.power(1 - smm, 12 * year)
            discount_time = year + np.maximum(span, 0.5) / 2
            discounted = marginal_pd * lgd_s * ead_at_default / np.power(1 + eir, discount_time)
            scenario_ecl += np.where(eligible, discounted, 0.0)
        # For credit-impaired accounts the selected LGD represents the present-value loss fraction at the reporting date.
        scenario_ecl = np.where(stages == "Stage 3", ead * lgd_s, scenario_ecl)
        ecl_by_scenario[scenario] = scenario_ecl

    macro_features = [name for name in features if any(token in _norm_name(name) for token in ("gdp", "hpi", "cpi", "unemployment", "inflation", "interest", "employment", "exchange"))]
    if not macro_features:
        warnings.append("No macroeconomic feature was selected; the PD model is borrower/loan-data driven without a macro driver.")
    warnings.append("Stage 3 uses an immediate EAD × LGD present-value shortfall proxy; a granular workout recovery cash-flow schedule is not fitted.")

    weighted_ecl = sum(ecl_by_scenario[name] * weights[name] for name in weights)
    stage1_12m = np.zeros(n, dtype=float)
    for scenario, weight in weights.items():
        p_s = np.clip(1 - np.power(1 - pd12, max(0, float(pd_multipliers.get(scenario, 1.0)))), 0, 1)
        lgd_s = np.clip(lgd * max(0, float(lgd_multipliers.get(scenario, 1.0))), 0, 1)
        stage1_12m += weight * p_s * lgd_s * ead / (1 + eir) ** (np.minimum(term_years, 1) / 2)

    # Basel IRB residential mortgage function. Capital is shown separately from the IFRS 9 loss allowance.
    rho = float(config.get("asset_correlation", 0.15))
    confidence = float(config.get("confidence_level", 0.999))
    capital_ratio = float(config.get("capital_ratio", 0.115))
    if not (0 < rho < 1 and 0.5 < confidence < 1 and 0 < capital_ratio <= 1):
        raise ValueError("Capital correlation, confidence level, or capital ratio is outside its valid range.")
    phi_pd = ndtri(np.clip(pd12, 1e-8, 1 - 1e-8))
    phi_confidence = float(ndtri(confidence))
    stress_pd = ndtr((phi_pd + np.sqrt(rho) * phi_confidence) / np.sqrt(1 - rho))
    k = np.maximum(lgd * stress_pd - pd12 * lgd, 0)
    # Basel's defaulted-exposure treatment uses max(LGD - best-estimate loss, 0).
    k = np.where(stage3, np.maximum(lgd - np.divide(weighted_ecl, ead, out=np.zeros(n), where=ead > 0), 0), k)
    risk_weight = 12.5 * k
    rwa = risk_weight * ead
    capital_requirement = rwa * capital_ratio

    row_id_col = config.get("id_column")
    identifiers = frame[row_id_col].astype("string").fillna("").tolist() if row_id_col and row_id_col in frame else [str(i + 1) for i in range(n)]
    outputs = pd.DataFrame({
        "Account_ID": identifiers,
        "Stage": stages,
        "PD_12M": pd12,
        "Lifetime_PD": lifetime_pd,
        "LGD": lgd,
        "EAD": ead,
        "ECL_12M": stage1_12m,
        "ECL": weighted_ecl,
        "Risk_Weight": risk_weight,
        "RWA": rwa,
        "Capital_Requirement": capital_requirement,
    })
    outputs["Risk_Grade"] = np.select([pd12 < .01, pd12 < .02, pd12 < .05, pd12 < .10, pd12 < .20], ["A", "B", "C", "D", "E"], default="F")

    stage_rows = []
    for stage_name in ("Stage 1", "Stage 2", "Stage 3"):
        part = outputs.loc[outputs.Stage == stage_name]
        stage_rows.append({
            "stage": stage_name,
            "accounts": int(len(part)),
            "share": float(len(part) / max(1, n)),
            "ead": float(part.EAD.sum()),
            "ecl": float(part.ECL.sum()),
            "mean_pd_12m": float(part.PD_12M.mean()) if len(part) else 0.0,
        })
    scenario_summary = [
        {"scenario": name, "weight": float(weights[name]), "pd_multiplier": float(pd_multipliers[name]), "lgd_multiplier": float(lgd_multipliers[name]), "ecl": float(ecl_by_scenario[name].sum())}
        for name in weights
    ]
    grade_summary = []
    for grade, group in outputs.groupby("Risk_Grade", sort=True):
        grade_summary.append({"grade": grade, "accounts": int(len(group)), "mean_pd": float(group.PD_12M.mean()), "ead": float(group.EAD.sum()), "ecl": float(group.ECL.sum())})

    # Validation deciles are calculated on the holdout sample, never on training observations.
    calibration = []
    bins = pd.DataFrame({"pd": test_probability, "actual": y[test_idx]}).copy()
    bins["decile"] = pd.qcut(bins.pd.rank(method="first"), q=min(10, len(bins)), labels=False, duplicates="drop")
    for decile, group in bins.groupby("decile", sort=True):
        calibration.append({"band": int(decile) + 1, "accounts": int(len(group)), "mean_pd": float(group.pd.mean()), "observed_default_rate": float(group.actual.mean())})

    reason_summary = {name: int(np.sum(mask)) for name, mask in stage2_reasons.items()}
    return {
        "model": {"name": "Logistic PD scorecard", "features": features, "feature_count": len(features), "macro_features": macro_features, "performance_horizon": f"{target_horizon_months:g}-month default outcome; transformed to 12-month PD under constant hazard", "metrics": metrics, "top_coefficients": importance},
        "portfolio": {
            "accounts": int(n), "training_rows": int(target_mask.sum()), "defaults": int(y.sum()), "default_rate": float(y.mean()),
            "mean_pd_12m": float(pd12.mean()), "mean_lifetime_pd": float(lifetime_pd.mean()),
            "total_ead": float(ead.sum()), "total_ecl": float(weighted_ecl.sum()), "total_stage1_12m_ecl": float(stage1_12m[stages == "Stage 1"].sum()),
            "total_rwa": float(rwa.sum()), "total_capital_requirement": float(capital_requirement.sum()),
            "capital_ratio": capital_ratio, "capital_correlation": rho, "confidence_level": confidence,
            "ead_basis": ead_basis, "maturity_basis": maturity_basis, "discount_basis": discount_basis,
        },
        "stages": stage_rows,
        "sicr": {"relative_lifetime_pd_threshold": float(config.get("relative_sicr_threshold", 3.5)), "trigger_counts": reason_summary, "pd_based_sicr_available": bool(initial_pd_col and initial_pd_col in frame)},
        "scenarios": scenario_summary,
        "grades": grade_summary,
        "validation_curve": calibration,
        "top_accounts": [
            {
                "Account_ID": str(row.Account_ID), "Risk_Grade": str(row.Risk_Grade), "Stage": str(row.Stage),
                "PD_12M": float(row.PD_12M), "Lifetime_PD": float(row.Lifetime_PD), "LGD": float(row.LGD),
                "EAD": float(row.EAD), "ECL_12M": float(row.ECL_12M), "ECL": float(row.ECL),
                "Risk_Weight": float(row.Risk_Weight), "RWA": float(row.RWA), "Capital_Requirement": float(row.Capital_Requirement),
            }
            for row in outputs.nlargest(12, "ECL").itertuples(index=False)
        ],
        "warnings": list(dict.fromkeys(warnings)),
        "results": [
            {
                "Account_ID": str(row.Account_ID), "Risk_Grade": str(row.Risk_Grade), "Stage": str(row.Stage),
                "PD_12M": float(row.PD_12M), "Lifetime_PD": float(row.Lifetime_PD), "LGD": float(row.LGD),
                "EAD": float(row.EAD), "ECL_12M": float(row.ECL_12M), "ECL": float(row.ECL),
                "Risk_Weight": float(row.Risk_Weight), "RWA": float(row.RWA), "Capital_Requirement": float(row.Capital_Requirement),
            }
            for row in outputs.itertuples(index=False)
        ] if config.get("include_results", True) else [],
        "last_account": {
            "Account_ID": str(outputs.iloc[-1].Account_ID), "Risk_Grade": str(outputs.iloc[-1].Risk_Grade),
            "Stage": str(outputs.iloc[-1].Stage), "PD_12M": float(outputs.iloc[-1].PD_12M),
            "Lifetime_PD": float(outputs.iloc[-1].Lifetime_PD), "LGD": float(outputs.iloc[-1].LGD),
            "EAD": float(outputs.iloc[-1].EAD), "ECL_12M": float(outputs.iloc[-1].ECL_12M),
            "ECL": float(outputs.iloc[-1].ECL), "Risk_Weight": float(outputs.iloc[-1].Risk_Weight),
            "RWA": float(outputs.iloc[-1].RWA), "Capital_Requirement": float(outputs.iloc[-1].Capital_Requirement),
        } if config.get("include_last_account", False) else None,
        "privacy": "The service does not retain uploaded CSVs or account-level outputs after responding.",
        "status": "Prototype: model estimates and assumptions require independent validation before any accounting or regulatory use.",
    }
