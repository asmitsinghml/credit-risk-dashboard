"""Small, read-only dashboard API and baseline expected-loss calculator.

The model artifacts and borrower-level records are intentionally not bundled
with this service. This API does not perform trained-model inference or claim
to calculate a complete IFRS 9 ECL.
"""

from __future__ import annotations

import os
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field


SERVICE_NAME = "Asmit Singh AI Credit Risk Platform API"

GRADE_SUMMARY = [
    {"grade": "A", "observations": 196, "mean_score": 883.265306122449, "moc_adjusted_pd": 0.00007083349711759757, "risk_weight": 0.02543760714832657},
    {"grade": "B", "observations": 247, "mean_score": 712.1740890688259, "moc_adjusted_pd": 0.0006846366941015053, "risk_weight": 0.11798859741565346},
    {"grade": "C", "observations": 7011, "mean_score": 661.9254029382399, "moc_adjusted_pd": 0.0030561554369098777, "risk_weight": 0.3034172590885147},
    {"grade": "D", "observations": 42445, "mean_score": 622.610696195076, "moc_adjusted_pd": 0.010651160672216674, "risk_weight": 0.6277369655053404},
    {"grade": "E", "observations": 16019, "mean_score": 585.9879518072289, "moc_adjusted_pd": 0.03166987475367003, "risk_weight": 1.105372505468004},
    {"grade": "F", "observations": 50, "mean_score": 544.76, "moc_adjusted_pd": 0.10248655585025512, "risk_weight": 1.802885271982163},
]

SUMMARY = {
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
    """Inputs for the simple PD × LGD × EAD arithmetic baseline."""

    model_config = ConfigDict(extra="forbid")

    pd: float = Field(ge=0, le=1, description="Probability of default as a decimal")
    lgd: float = Field(ge=0, le=1, description="Loss given default as a decimal")
    ead: float = Field(ge=0, description="Exposure at default in the caller's currency/unit")
    pd_horizon: Literal["12_month", "lifetime", "unspecified"] = "unspecified"


app = FastAPI(
    title=SERVICE_NAME,
    version="1.0.0",
    description=(
        "Portfolio dashboard summary and a transparent baseline expected-loss "
        "calculation. This API does not serve trained-model predictions or a "
        "complete IFRS 9 ECL engine."
    ),
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.get("/", tags=["service"])
def root() -> dict[str, str]:
    return {
        "service": SERVICE_NAME,
        "status": "online",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["service"])
def health() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "service": SERVICE_NAME,
        "trained_model_inference": False,
        "model_artifacts_available": False,
    }


@app.get("/api/v1/dashboard/summary", tags=["dashboard"])
def dashboard_summary() -> dict[str, object]:
    """Return aggregate development metrics only; no account records."""
    return {
        "snapshot_type": "aggregate_development_summary",
        "summary": SUMMARY,
        "model_status": "prototype",
        "limitations": [
            "EAD is one unit per observation in this snapshot.",
            "This summary is not a complete IFRS 9 ECL result.",
            "Trained model files are not included in this repository.",
        ],
    }


@app.post("/api/v1/ecl/baseline", tags=["calculations"])
def baseline_expected_loss(payload: ECLBaselineRequest) -> dict[str, object]:
    """Calculate a transparent baseline: PD × LGD × EAD."""
    return {
        "method": "PD × LGD × EAD",
        "pd": payload.pd,
        "pd_horizon": payload.pd_horizon,
        "lgd": payload.lgd,
        "ead": payload.ead,
        "expected_loss": payload.pd * payload.lgd * payload.ead,
        "currency_or_unit": "same unit as EAD",
        "is_full_ifrs9_ecl": False,
        "limitations": [
            "No scenario weighting or discounting is applied.",
            "The supplied PD horizon is reported but not modelled by this arithmetic endpoint.",
            "Stage 1/2/3 and lifetime term structures are not implemented here.",
        ],
    }
