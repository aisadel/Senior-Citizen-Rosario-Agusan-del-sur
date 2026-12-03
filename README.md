# Title 1 - Senior Citizen Benefit Discontinuation Risk Profiling and Forecasting Decision Support Dashboard (Rosario LGU)

Streamlit dashboard using classification (Logistic Regression, Decision Tree, Random Forest) and time series forecasting (naive, ETS, ARIMA) for the Social Pension for Indigent Senior Citizens (SocPen) in Rosario, Agusan del Sur.
All data are SYNTHETIC (1,050 rows x 25 columns) - not real OSCA/SocPen records. Output is a screening aid, not an eligibility decision. The dashboard never delists, suspends or removes anyone.

## Files

| File | What it does |
| --- | --- |
| `app.py` | Streamlit dashboard with the 6 required modules (Data Exploration, Data Mining Analysis, Interactive Visualization, Interpretation and Insights, Decision Support, Reporting) |
| `common.py` | Shared code: loading the CSV (`keep_default_na=False`), the 8 predictors, chronological split, models, metrics, fairness audit, quarterly series and forecasting |
| `rules.py` | Business rules: discontinuation types, priority score, risk tiers, suggested actions, small-count mask (`<5`), export columns |
| `generate_data.py` | Builds the synthetic file `synthetic_socpen_1050x25.csv` (`python generate_data.py`) |
| `synthetic_socpen_1050x25.csv` | Synthetic demonstration data: 8 quarters (2024-Q4 to 2026-Q3), 11 barangays (Brgy A to K), pseudonymous IDs only |
| `requirements.txt` | Python packages needed |

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Put it on GitHub and Streamlit

1. Create a new GitHub repository (for example `senior_citizen_rosario`) and upload all files in this folder with **Add file > Upload files**.
2. Go to https://share.streamlit.io, sign in with GitHub and choose **Create app**.
3. Select the repository, branch `main` and main file path `app.py`, then **Deploy**.
4. Every later commit to `main` redeploys the app automatically.

## Safeguards (from the proposal)

- Public hosting uses synthetic or aggregated data only. Real LGU records never go in this repository.
- Pseudonymous IDs only: no names, no exact addresses. Exports show barangay and age group, not exact age or purok.
- Counts under 5 are shown as `<5`.
- Every model gets a fairness audit (recall by sex, age group, barangay and mobility). LGU staff review every flagged person.
- Optional: add `STAFF_PIN = "your-pin"` under **Settings > Secrets** in Streamlit to protect the pseudonymous lists. Replace this with a proper login before using real data.

## Limits

- The synthetic file has few administrative-discontinuation events in the training periods (below the guideline of about 80), so Random Forest is not fitted and every forecast is labelled indicative.
- Values in the dashboard are illustrative and are not findings about Rosario.
