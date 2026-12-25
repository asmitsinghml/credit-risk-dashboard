# Asmit Singh | IFRS 9 Credit Risk Studio

An educational credit risk modelling platform for raw portfolio data. The project combines a static Vercel dashboard with a FastAPI service on Render.

## Current application

- `frontend/index.html` — the original 65,968-observation aggregate model snapshot, retained as the landing page.
- `frontend/ifrs9.html` — IFRS 9 workspace with the original project training portfolio, a model-scored one-account flow, and optional CSV replacement.
- `api/main.py` — project-data and uploaded CSV analysis endpoints, baseline calculator and health check.
- `api/ecl_engine.py` — logistic PD scorecard training, SICR rules, term-structure approximations, scenario-weighted discounted ECL and Basel IRB mortgage capital estimate.
- `preprocessing/Behavioral/` — separate project development scripts for reconciliation, EDA, WOE, scorecard, PD calibration and validation.
- `feature_engineering/` — APC and double-trigger feature engineering scripts.
- `credit_risk/` — existing PD integration and Basel modules.

The source project training portfolio is bundled at `api/data/behavioral_model_development_dataset.csv` so the website can score one new account without requiring a portfolio upload. User-submitted CSVs and account-level request results are processed in memory and are not persisted by the API.

## Calculation outline

For one account, the app appends the account with an empty outcome to the project's historical training dataset and fits a logistic PD scorecard on the labeled rows using the project's 11 behavioral features. The new account outcome is never used for fitting. Stage 3 applies for current default or 90+ DPD; Stage 2 applies for 30+ DPD, mapped restructuring/forbearance, two-notch downgrade, or a 3.5x current-to-origination lifetime PD ratio when initial PD is supplied. Stage 1 uses 12-month ECL, Stage 2 uses remaining maturity and Stage 3 uses an immediate EAD × LGD shortfall proxy.

Raw DCR monthly mortgage files with `id`, `time`, `default_time` and `status_time` are supported. The API derives a next-12-month default outcome, keeps active snapshots with a complete 12-month follow-up window, and then previews/models those eligible rows. The upload limit is 100 MB and 700,000 raw rows.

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
