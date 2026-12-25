# Asmit Singh | IFRS 9 Credit Risk Studio

An educational credit risk modelling platform for raw portfolio data. The project combines a static Vercel dashboard with a FastAPI service on Render.

## Current application

- `frontend/index.html` — the original 65,968-observation aggregate model snapshot, retained as the landing page.
- `frontend/ifrs9.html` — separate raw CSV upload workspace with model validation charts, staging, ECL, capital and account-level export, plus a standalone single-account calculator.
- `api/main.py` — CSV preview and analysis endpoints, baseline calculator and health check.
- `api/ecl_engine.py` — logistic PD scorecard training, SICR rules, term-structure approximations, scenario-weighted discounted ECL and Basel IRB mortgage capital estimate.
- `preprocessing/Behavioral/` — separate project development scripts for reconciliation, EDA, WOE, scorecard, PD calibration and validation.
- `feature_engineering/` — APC and double-trigger feature engineering scripts.
- `credit_risk/` — existing PD integration and Basel modules.

Raw data and model artifacts are excluded from the repository. CSV uploads up to 100 MB are processed transiently by the hosted API; the service does not persist the uploaded CSV or account-level result after responding. Use public or synthetic data for this portfolio demonstration.

## Calculation outline

For one account without a portfolio upload, the separate calculator uses an entered 12-month PD or a built-in snapshot grade-mean proxy, then calculates stage-aware ECL and a separate capital estimate. For portfolio modelling, the selected historical default outcome and eligible borrower/loan columns train a logistic PD scorecard. The app applies Stage 3 for current default or 90+ DPD; Stage 2 for 30+ DPD, mapped restructuring/forbearance, two-notch downgrade, or a 3.5x current-to-origination lifetime PD ratio when the initial PD is supplied. Stage 1 uses 12-month ECL, Stage 2 uses remaining maturity and Stage 3 uses an immediate EAD × LGD shortfall proxy.

The account-level ECL is scenario-weighted and discounted using EIR. When a contractual EAD schedule is not supplied, the engine uses straight-line principal amortisation and optional SMM. The PD term structure uses a constant-hazard conversion from the modelled target horizon. PD/LGD scenario multipliers are editable illustrative overlays; no macro ODR regression or macro forecast paths are fitted by those factors.

Basel IRB residential mortgage capital is estimated separately from IFRS 9 loss allowance. Outputs are educational estimates and require independent model validation and jurisdiction-specific review before accounting or regulatory use.

## Deployment

### Vercel

Deploy `frontend/` as the root directory with the `Other` framework preset and no build command. `frontend/api-config.js` must point to the Render service origin.

### Render

The Blueprint is `render.yaml`. It installs `api/requirements.txt`, starts `api.main:app`, and checks `/health`. Configure `CORS_ORIGINS` to the live Vercel origin in Render if preview deployments are not needed.

## Local development

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r api\requirements.txt
uvicorn api.main:app --reload
```

Serve the static frontend locally from `frontend/` and set `CREDIT_RISK_API_BASE` in `frontend/api-config.js` to the local API origin.
