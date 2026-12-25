# IFRS 9 Credit Risk Studio

Credit Risk Studio is an educational workflow prototype for Asmit Singh's credit risk portfolio. The homepage keeps the original aggregate project snapshot. Its IFRS 9 workspace starts with the project's 65,968-row behavioral mortgage development dataset and supports one-account model scoring; uploading a replacement CSV (up to 100 MB) is optional. User-submitted files and one-account request results are not persisted by the API.

## One-account model scoring

The IFRS 9 workspace includes the project's 65,968-row behavioral mortgage development dataset. Enter one account's origination and current borrower/loan fields in the top form. The service appends it to the in-memory training frame with `Performance_Default` blank, fits the project scorecard features on the historical labeled records, then scores the new account and calculates staging, scenario-weighted discounted ECL and a separate mortgage capital estimate. The new account's outcome is excluded from fitting. The account row is returned to the browser and is not saved.

## Workflow

1. Inspect a raw account-level CSV and confirm the historical default/non-default outcome column.
2. Auto-select eligible borrower and loan fields, then fit a logistic PD scorecard.
3. Validate on an out-of-time split when an observation date is usable; otherwise use a stratified holdout. Show ROC AUC, KS, Brier score and a predicted-versus-observed curve.
4. Apply Stage 3 for a mapped current default or 90+ DPD. Apply Stage 2 for 30+ DPD, mapped restructuring/forbearance, a two-notch rating downgrade, or a current-to-origination lifetime PD ratio of at least 3.5x when the initial lifetime PD is available.
5. Build an illustrative constant-hazard PD term structure, calculate scenario-weighted ECL and discount with EIR. Stage 1 uses up to 12 months; Stage 2 uses the remaining maturity; Stage 3 uses an immediate EAD × LGD shortfall proxy.
6. Calculate a separate Basel IRB residential mortgage capital estimate and export account-level outputs.

## Supported fields

Column names are detected from common aliases and can be changed in the mapping panel. Raw DCR monthly mortgage files with `id`, `time`, `default_time`, and `status_time` get an automatically derived 12-month default outcome and are filtered to active snapshots with a full follow-up window. Other files need a binary historical default outcome and at least one eligible borrower/loan feature. Optional mappings include account ID, date, DPD, current-default flag, EAD/balance, credit limit and CCF, LGD, present-value recoveries and EAD at default, initial lifetime PD, EIR, remaining maturity, SMM, low-credit-risk flag, restructuring flag, initial/current ratings, and LTV.

If a component is missing, the dashboard shows the fallback it used. Defaults include 28% LGD, 12% EIR, 120 months of maturity, no monthly prepayment, scenario weights of 20/50/30%, and 11.5% capital ratio. These are editable demonstration assumptions, not bank policy.

## Method and limits

- PD is fitted from the selected historical outcome with regularised logistic regression and automatic imputation/one-hot encoding.
- If the selected outcome horizon is not 12 months, the fitted probability is converted to a 12-month PD using a constant-hazard assumption.
- Lifetime PD uses the same constant hazard. EAD uses straight-line principal amortisation and optional monthly SMM when no contractual schedule is supplied.
- The scenario multipliers are explicit illustrative overlays. The prototype does not fit a macroeconomic ODR regression or ingest forward macro forecast paths.
- LGD uses a supplied LGD, a mapped PV-recovery/default-EAD ratio, the workbook's LTV proxy, or a clearly labelled configured assumption.
- Basel capital is estimated using the residential mortgage IRB risk-weight function. Local rule sets, exposure eligibility, floors, supervisory approval and bank-specific buffers are not represented.
- Outputs are not validated accounting provisions or regulatory capital numbers. Model governance, data lineage, representative samples and independent validation are still required.

## Deploy

Deploy `frontend/` as the Vercel root directory with no build command. `index.html` is the portfolio snapshot; `ifrs9.html` is the upload and modelling workspace. The built-in training CSV is stored in `api/data/behavioral_model_development_dataset.csv` and loaded by the API for one-account scoring. The API is deployed from `api/main.py` using `api/requirements.txt` and the repository's `render.yaml`. Set `window.CREDIT_RISK_API_BASE` in `api-config.js` to the deployed Render origin.
