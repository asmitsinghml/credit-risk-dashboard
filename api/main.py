"""Asmit Singh Credit Risk Studio API.

CSV uploads are processed in memory for the request and are not persisted.
This is an educational modelling prototype, not a bank reporting service.
"""

from __future__ import annotations

import io
import os
from typing import Any, Literal

import pandas as pd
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
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1252", "latin1"):
        try:
            frame = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=encoding)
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
    return frame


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
    return {"file_name": file.filename or "portfolio.csv", **preview}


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
