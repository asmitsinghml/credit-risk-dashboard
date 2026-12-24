# AI Credit Risk Platform

Behavioral residential mortgage credit risk modeling platform by **Asmit Singh**, paired with **Credit Risk Studio** — a dependency-free static dashboard for inspecting portfolio PD, risk grade distribution, expected loss, and simplified Basel-style capital indicators.

## Repository overview

- `frontend/` — Static web dashboard (`index.html`, `styles.css`, `app.js`). Parses optional user-supplied CSVs locally in the browser; no backend or data upload required.
- `preprocessing/Behavioral/` — Data reconciliation, EDA, snapshot, performance, feature/variable selection, WOE binning, logistic regression, scorecard, PD calibration, validation, and MoC scripts.
- `feature_engineering/` — APC and double-trigger feature engineering scripts.
- `credit_risk/basel/` — Simplified FIRB-style Basel capital engine (`basel_capital.py`).
- `credit_risk/pd/` — Behavioral individual pipeline integration and CLI account scoring (`behavioral_individual_scoring.py`).
- `notebooks/` — Roll-rate transition analysis script.

> Raw, interim, and processed datasets (including `.pkl` artifacts) are excluded via `.gitignore` so account-level records and large binaries are never pushed to GitHub or deployed to Vercel.

## Deploy the dashboard to Vercel

This repository includes `vercel.json` at both the repo root and `frontend/`, so either setup works:

1. Import `asmitsinghml/credit-risk-dashboard` into Vercel.
2. Select branch `main`.
3. Leave **Framework Preset** as `Other` and **Build Command** empty.
   - If **Root Directory** is repo root, `vercel.json` serves `frontend/` automatically.
   - If **Root Directory** is set to `frontend`, `frontend/vercel.json` serves it directly.
4. Deploy.

## Local preview (dashboard)

```bash
python -m http.server 8000 --directory frontend
```

Then open `http://localhost:8000`.

## Python environment setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
