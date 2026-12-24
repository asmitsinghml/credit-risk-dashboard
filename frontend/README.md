# Credit Risk Studio

Personalized frontend for Asmit Singh's AI Credit Risk Platform. This is a dependency-free static site and can be hosted as a Vercel project with `frontend/` as its root directory and no build command.

## Dashboard data

The initial view uses only aggregate values from the project's model summary files. It does not bundle borrower-level or account-level records.

Use **Import model CSV** to read a local CSV containing `Rating_Grade` and one of `MoC_Adjusted_PD`, `Final_PD`, or `Logistic_PD`. Optional columns are `LGD`, `EAD`, `Expected_Loss`, and `Risk_Weight`. The file is parsed in the browser and is not sent to a server. If `EAD` is missing, the dashboard uses one model unit per row; this is a demo convention, not monetary exposure.

The page presents model development indicators. Its current project snapshot uses a simplified Basel-style capital prototype with EAD set to one unit per observation. It is not a production IFRS 9 ECL calculation.

## Vercel setup

1. Import the GitHub repository into Vercel.
2. Set **Root Directory** to `frontend`.
3. Select **Other** as the framework preset; leave build command and output directory empty/default.
4. Deploy the static files.

Deploy only this folder as the site root. Do not copy the project's `data/interim` or `data/raw` folders into the frontend.
