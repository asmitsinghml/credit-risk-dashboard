"""Asmit Singh Credit Risk Studio API.

CSV uploads are processed in memory for the request and are not persisted.
This is an educational modelling prototype, not a bank reporting service.
"""

from __future__ import annotations

import io
import csv
import os
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.ecl_engine import MAX_ROWS, analyse_portfolio, preview_frame


SERVICE_NAME = "Asmit Singh | IFRS 9 Credit Risk Studio API"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024

GRADE_SUMMARY = [
    {"grade": "A", "observations": 196, "moc_adjusted_pd": 0.00007083349711679757, "risk_weight": 0.02543760714832657},
    {"grade": "B", "observations": 247, "moc_adjusted_pd": 0.0006846366941015053, "risk_weight": 0.11798859741565346},
    {"grade": "C", "observations": 7011, "moc_adjusted_pd": 0.0030561554369098777, "risk_weight": 0.3034172590885147},
    {"grade": "D", "observations": 42445, "moc_adjusted_pd": 0.010651160672216674, "risk_weight": 0.6277369655053404},
    {"grade": "E", "observations": 16019, "moc_adjusted_pd": 0.03166987475367003, "risk_weight": 1.105372505468004},
    {"grade": "F", "observations": 50, "moc_adjusted_pd": 0.10248655585025512, "risk_weight": 1.802885271982163},
]

SNAPSHOT_SUMMARY = {
    "observations": 65968,
    "total_ead_units": 65968.0,
    "mean_moc_adjusted_pd": 0.014948797304766597,
    "total_expected_loss_units": 276.119832968236,
    "average_risk_weight": 0.7064453869694026,
    "total_rwa_units": 46602.78928759755,
    "capital_ratio": 0.115,
    "total_capital_requirement_units": 5359.32076807372,
    "working_lgd": 0.28,
    "asset_correlation": 0.15,
    "confidence_level": 0.999,
    "ead_basis": "1 unit per observation",
    "grades": GRADE_SUMMARY,
}


class ECLBaselineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pd: float = Field(ge=0, le=1)
    lgd: float = Field(ge=0, le=1)
    ead: float = Field(ge=0)
    pd_horizon: Literal["12_month", "lifetime", "unspecified"] = "unspecified"


class AnalysisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_column: str
    feature_columns: list[str] = Field(default_factory=list)
    id_column: str | None = None
    date_column: str | None = None
    dpd_column: str | None = None
    current_default_column: str | None = None
    ead_column: str | None = None
    limit_column: str | None = None
    ccf_column: str | None = None
    lgd_column: str | None = None
    recovery_pv_column: str | None = None
    ead_at_default_column: str | None = None
    initial_pd_column: str | None = None
    eir_column: str | None = None
    maturity_column: str | None = None
    smm_column: str | None = None
    low_credit_risk_column: str | None = None
    restructured_column: str | None = None
    initial_rating_column: str | None = None
    current_rating_column: str | None = None
    ltv_column: str | None = None
    default_lgd: float = Field(default=0.28, ge=0, le=1)
    default_eir: float = Field(default=0.12, ge=-0.99, le=2)
    default_maturity_months: float = Field(default=120, ge=1, le=600)
    target_horizon_months: float = Field(default=12, ge=1, le=600)
    default_smm: float = Field(default=0, ge=0, le=1)
    relative_sicr_threshold: float = Field(default=3.5, ge=1, le=100)
    mortgage_lgd_alpha: float = Field(default=0.75, ge=0, le=1)
    ltv_break_even: float = Field(default=0.70, ge=0, le=1)
    capital_ratio: float = Field(default=0.115, gt=0, le=1)
    asset_correlation: float = Field(default=0.15, gt=0, lt=1)
    confidence_level: float = Field(default=0.999, gt=0.5, lt=1)
    scenario_weights: dict[str, float] = Field(default_factory=lambda: {"Upside": 0.2, "Base": 0.5, "Downside": 0.3})
    pd_scenario_multipliers: dict[str, float] = Field(default_factory=lambda: {"Upside": 0.8, "Base": 1.0, "Downside": 1.3})
    lgd_scenario_multipliers: dict[str, float] = Field(default_factory=lambda: {"Upside": 0.9, "Base": 1.0, "Downside": 1.1})
    include_results: bool = True
    include_last_account: bool = False


class ModelAccountRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account_label: str = Field(min_length=1, max_length=120)
    origination_time: float
    current_time: float
    maturity_time: float
    original_balance: float = Field(gt=0)
    current_balance: float = Field(ge=0)
    fico: float = Field(ge=300, le=850)
    original_ltv: float = Field(ge=0, le=200)
    current_ltv: float = Field(ge=0, le=200)
    state: str = Field(min_length=2, max_length=2)
    original_interest_rate: float = Field(ge=0, le=100)
    current_interest_rate: float = Field(ge=0, le=100)
    dpd: int = Field(default=0, ge=0, le=36500)
    current_default: bool = False
    initial_lifetime_pd_percent: float | None = Field(default=None, ge=0, le=100)
    restructured: bool = False


app = FastAPI(
    title=SERVICE_NAME,
    version="2.0.0",
    description=(
        "In-memory upload, logistic PD scorecard training, SICR staging, "
        "scenario-weighted discounted ECL, Basel IRB mortgage capital estimate, "
        "and model validation diagnostics. Prototype outputs require review."
    ),
)

cors_origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


async def _read_upload(file: UploadFile) -> pd.DataFrame:
    if file.filename and not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Please upload a CSV file.")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV must be 100 MB or smaller for this prototype.")
    if not raw.strip():
        raise HTTPException(status_code=400, detail="The uploaded CSV is empty.")
    try:
        sample = raw[:65_536].decode("utf-8-sig", errors="replace")
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1252", "latin1"):
        try:
            frame = pd.read_csv(io.BytesIO(raw), sep=delimiter, encoding=encoding)
            break
        except Exception as exc:  # try common CSV encodings before returning a clear client error
            last_error = exc
    else:
        raise HTTPException(status_code=400, detail=f"Could not parse this CSV: {last_error}")
    if frame.shape[1] < 2:
        raise HTTPException(status_code=400, detail="CSV needs a header row and at least two columns.")
    if len(frame) > MAX_ROWS:
        raise HTTPException(status_code=413, detail=f"This prototype supports up to {MAX_ROWS:,} rows per analysis.")
    if frame.columns.duplicated().any():
        raise HTTPException(status_code=400, detail="Column names must be unique. Rename duplicate headers and upload again.")
    frame.columns = [str(column).strip() for column in frame.columns]
    if any(not name for name in frame.columns):
        raise HTTPException(status_code=400, detail="Every CSV column needs a non-empty header name.")
    frame = _prepare_dcr_full(frame)
    return frame


def _prepare_dcr_full(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive a supervised 12-month outcome from the raw DCR monthly mortgage file."""
    normalized_headers = {"".join(ch.lower() for ch in str(column) if ch.isalnum()): str(column) for column in frame.columns}
    canonical_dcr = {"id": "id", "time": "time", "defaulttime": "default_time", "statustime": "status_time", "mattime": "mat_time"}
    renames = {
        normalized_headers[key]: canonical
        for key, canonical in canonical_dcr.items()
        if key in normalized_headers and normalized_headers[key] != canonical
    }
    if renames:
        frame = frame.rename(columns=renames)
    existing_target = normalized_headers.get("performancedefault")
    if existing_target and existing_target != "Performance_Default":
        frame = frame.rename(columns={existing_target: "Performance_Default"})
    required = {"id", "time", "default_time", "status_time"}
    if "Performance_Default" in frame.columns or not required.issubset(frame.columns):
        return frame

    time = pd.to_numeric(frame["time"], errors="coerce")
    default_event = pd.to_numeric(frame["default_time"], errors="coerce").fillna(0) > 0
    status = pd.to_numeric(frame["status_time"], errors="coerce").fillna(0)
    event_time_by_id = time.loc[default_event].groupby(frame.loc[default_event, "id"]).min()
    last_time_by_id = time.groupby(frame["id"]).max()
    event_time = frame["id"].map(event_time_by_id)
    last_time = frame["id"].map(last_time_by_id)

    available = last_time >= time + 12
    active = status == 0
    keep = available & active & time.notna()
    if not bool(keep.any()):
        raise HTTPException(status_code=400, detail="No active DCR snapshots have 12 months of follow-up for deriving the default outcome.")

    prepared = frame.loc[keep].copy()
    snapshot_time = time.loc[keep]
    future_default_time = event_time.loc[keep]
    maturity_time = pd.to_numeric(prepared.get("mat_time"), errors="coerce") if "mat_time" in prepared else None
    if maturity_time is not None:
        prepared["Remaining_Term_Months"] = (maturity_time - snapshot_time).clip(lower=1).to_numpy()
    prepared["Performance_Default"] = (
        future_default_time.gt(snapshot_time)
        & future_default_time.le(snapshot_time + 12)
    ).astype("int8").to_numpy()
    prepared["Performance_Available"] = 1
    prepared["Default_Event_Time"] = future_default_time.to_numpy()
    prepared.attrs["preparation_notes"] = [
        "Derived Performance_Default from default_time events over the next 12 monthly observations.",
        "Mapped balance_time as exposure, LTV_time as LTV, interest_rate_time as EIR, and derived remaining maturity from mat_time minus time.",
        "Kept active snapshots with at least 12 months of observed follow-up; removed already-defaulted and incomplete-horizon rows.",
    ]
    return prepared


@app.get("/", tags=["service"])
def root() -> dict[str, str]:
    return {"service": SERVICE_NAME, "status": "online", "docs": "/docs", "health": "/health"}


@app.get("/health", tags=["service"])
def health() -> dict[str, Any]:
    return {"status": "ok", "service": SERVICE_NAME, "analysis": "in-memory CSV model and ECL prototype", "uploads_persisted": False}


@app.get("/api/v1/dashboard/summary", tags=["dashboard"])
def dashboard_summary() -> dict[str, Any]:
    return {
        "workspace": "Credit Risk Studio",
        "snapshot_type": "aggregate_development_summary",
        "summary": SNAPSHOT_SUMMARY,
        "workflow": ["Review the built-in portfolio snapshot", "Upload and map your own raw data", "Train and validate PD", "Apply SICR staging", "Calculate discounted scenario ECL", "Estimate Basel mortgage capital"],
        "upload_persistence": False,
        "model_status": "prototype",
        "limitations": ["EAD is one unit per observation in this snapshot.", "The built-in summary is an aggregate model snapshot and is not a complete IFRS 9 ECL result."],
        "status": "The original aggregate portfolio snapshot is available; upload a CSV to create a dataset-specific result.",
    }


@app.post("/api/v1/ifrs9/preview", tags=["IFRS 9 workflow"])
async def preview_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    frame = await _read_upload(file)
    try:
        preview = preview_frame(frame)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "file_name": file.filename or "portfolio.csv",
        "preparation_notes": frame.attrs.get("preparation_notes", []),
        **preview,
    }


MODEL_DATA_PATH = Path(__file__).resolve().parent / "data" / "behavioral_model_development_dataset.csv"
MODEL_FEATURES = [
    "MOB", "time", "state_orig_time", "mat_time", "interest_rate_time", "LTV_time",
    "FICO_orig_time", "balance_orig_time", "Interest_Rate_orig_time", "Liquidity_Trigger", "LTV_orig_time",
]


def _model_training_frame() -> pd.DataFrame:
    if not MODEL_DATA_PATH.is_file():
        raise HTTPException(status_code=503, detail="The built-in project training dataset is unavailable on the modelling service.")
    try:
        frame = pd.read_csv(MODEL_DATA_PATH)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not read the built-in project training dataset: {exc}") from exc
    frame["Remaining_Term_Months"] = (pd.to_numeric(frame["mat_time"], errors="coerce") - pd.to_numeric(frame["time"], errors="coerce")).clip(lower=1, upper=600)
    frame["Days_Past_Due"] = 0
    frame["Current_Default"] = 0
    frame["Initial_Lifetime_PD"] = np.nan
    frame["Restructured"] = 0
    return frame


@app.get("/api/v1/ifrs9/project-data/preview", tags=["IFRS 9 workflow"])
def preview_project_data() -> dict[str, Any]:
    frame = _model_training_frame()
    preview = preview_frame(frame)
    preview["detected"].update({
        "target": "Performance_Default", "id": "id", "ead": "balance_time",
        "dpd": "Days_Past_Due", "current_default": "Current_Default",
        "initial_pd": "Initial_Lifetime_PD", "eir": "interest_rate_time",
        "maturity": "Remaining_Term_Months", "restructured": "Restructured", "ltv": "LTV_time",
    })
    preview["suggested_features"] = MODEL_FEATURES
    preview["file_name"] = "Original project training portfolio"
    preview["source"] = "behavioral_model_development_dataset.csv"
    return preview


PROJECT_ANALYSIS_CACHE: dict[str, Any] | None = None


@app.get("/api/v1/ifrs9/project-data/analyse", tags=["IFRS 9 workflow"])
def analyse_project_data() -> dict[str, Any]:
    """Train and calculate the built-in portfolio once for the default dashboard view."""
    global PROJECT_ANALYSIS_CACHE
    if PROJECT_ANALYSIS_CACHE is not None:
        return PROJECT_ANALYSIS_CACHE
    frame = _model_training_frame()
    config = AnalysisConfig(
        target_column="Performance_Default",
        feature_columns=MODEL_FEATURES,
        id_column="id",
        dpd_column="Days_Past_Due",
        current_default_column="Current_Default",
        ead_column="balance_time",
        initial_pd_column="Initial_Lifetime_PD",
        eir_column="interest_rate_time",
        maturity_column="Remaining_Term_Months",
        restructured_column="Restructured",
        ltv_column="LTV_time",
        default_lgd=0.28,
        default_eir=0.12,
        default_maturity_months=120,
        target_horizon_months=12,
        relative_sicr_threshold=3.5,
        mortgage_lgd_alpha=0.75,
        ltv_break_even=0.70,
        capital_ratio=0.115,
        asset_correlation=0.15,
        confidence_level=0.999,
        include_results=False,
        include_last_account=False,
    )
    try:
        result = analyse_portfolio(frame, config.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Could not build the initial project portfolio results: {exc}") from exc
    result["file_name"] = "Original project training portfolio"
    result["data_preparation"] = ["Default dashboard results were trained and calculated from the bundled 65,968-row mortgage development dataset."]
    PROJECT_ANALYSIS_CACHE = result
    return result


@app.post("/api/v1/ifrs9/project-data/score-account", tags=["IFRS 9 workflow"])
def score_project_account(payload: ModelAccountRequest) -> dict[str, Any]:
    if payload.current_time < payload.origination_time:
        raise HTTPException(status_code=422, detail="Current time must be on or after origination time.")
    if payload.maturity_time <= payload.current_time:
        raise HTTPException(status_code=422, detail="Maturity time must be later than the current snapshot time.")

    frame = _model_training_frame()
    new_row: dict[str, Any] = {column: np.nan for column in frame.columns}
    new_row.update({
        "id": payload.account_label,
        "time": payload.current_time,
        "orig_time": payload.origination_time,
        "mat_time": payload.maturity_time,
        "balance_time": payload.current_balance,
        "LTV_time": payload.current_ltv,
        "interest_rate_time": payload.current_interest_rate,
        "balance_orig_time": payload.original_balance,
        "FICO_orig_time": payload.fico,
        "LTV_orig_time": payload.original_ltv,
        "Interest_Rate_orig_time": payload.original_interest_rate,
        "state_orig_time": payload.state.strip().upper(),
        "MOB": payload.current_time - payload.origination_time,
        "Liquidity_Trigger": int(payload.current_balance > payload.original_balance),
        "Performance_Default": np.nan,
        "Remaining_Term_Months": payload.maturity_time - payload.current_time,
        "Days_Past_Due": payload.dpd,
        "Current_Default": int(payload.current_default),
        "Initial_Lifetime_PD": payload.initial_lifetime_pd_percent / 100 if payload.initial_lifetime_pd_percent is not None else np.nan,
        "Restructured": int(payload.restructured),
    })
    frame = pd.concat([frame, pd.DataFrame([new_row])], ignore_index=True)

    config = AnalysisConfig(
        target_column="Performance_Default",
        feature_columns=MODEL_FEATURES,
        id_column="id",
        dpd_column="Days_Past_Due",
        current_default_column="Current_Default",
        ead_column="balance_time",
        initial_pd_column="Initial_Lifetime_PD",
        eir_column="interest_rate_time",
        maturity_column="Remaining_Term_Months",
        restructured_column="Restructured",
        ltv_column="LTV_time",
        default_lgd=0.28,
        default_eir=0.12,
        default_maturity_months=120,
        target_horizon_months=12,
        relative_sicr_threshold=3.5,
        mortgage_lgd_alpha=0.75,
        ltv_break_even=0.70,
        capital_ratio=0.115,
        asset_correlation=0.15,
        confidence_level=0.999,
        include_results=False,
        include_last_account=True,
    )
    try:
        result = analyse_portfolio(frame, config.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    account = result.pop("last_account")
    result["results"] = [account]
    result["new_account"] = account
    result["file_name"] = "Original project training portfolio + one new account"
    result["training_source"] = {
        "file_name": "behavioral_model_development_dataset.csv",
        "historical_rows": int(len(frame) - 1),
        "outcome_column": "Performance_Default",
        "scored_account_outcome": "Blank; excluded from model fitting",
        "feature_columns": MODEL_FEATURES,
    }
    return result


@app.post("/api/v1/ifrs9/analyse", tags=["IFRS 9 workflow"])
async def analyse_csv(file: UploadFile = File(...), config: str = Form(...)) -> dict[str, Any]:
    frame = await _read_upload(file)
    try:
        selected = AnalysisConfig.model_validate_json(config)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False)) from exc
    try:
        result = analyse_portfolio(frame, selected.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    result["file_name"] = file.filename or "portfolio.csv"
    result["data_preparation"] = frame.attrs.get("preparation_notes", [])
    return result


@app.post("/api/v1/ecl/baseline", tags=["calculations"])
def baseline_expected_loss(payload: ECLBaselineRequest) -> dict[str, Any]:
    """Keep a transparent arithmetic baseline beside the full prototype flow."""
    return {
        "method": "PD × LGD × EAD",
        "pd": payload.pd,
        "pd_horizon": payload.pd_horizon,
        "lgd": payload.lgd,
        "ead": payload.ead,
        "expected_loss": payload.pd * payload.lgd * payload.ead,
        "currency_or_unit": "same unit as EAD",
        "is_full_ifrs9_ecl": False,
        "limitations": ["No term structure, staging, scenario weighting, EAD schedule, or discounting is applied."],
    }
