# Explainable credit risk and calibration audit

A research dashboard checks whether estimated next-month default probabilities match observed outcomes and where errors differ between groups.

List under personal projects. This is AI-assisted work. Use these bullets after reproducing the results and checking that you can explain the code. No employment or production deployment is implied.

- Engineered six repayment features and profiled default rates across 30,000 historical accounts in DuckDB.
- Compared logistic regression, random forest and boosting with five stratified folds and calibrated the selected model.
- Evaluated ROC AUC of 0.790 on 6,000 held-out observations and exposed subgroup errors and score explanations through a local application.

**Skills** — Python 3.12, pandas, NumPy, FastAPI, Plotly, pytest, DuckDB SQL, scikit-learn, cross-validation, Brier loss, calibration.

## Evidence

Calibrated boosting reached 0.790 test ROC AUC, 0.577 average precision and 0.132 Brier loss. Precision, recall and F1 each measured 55.3% at an illustrative 30% cutoff. Historical research only. Never use this for credit approvals. The random split measures within-cohort performance. Binary sex coding excludes other identities, proxy effects remain possible, and raw group gaps neither prove nor rule out discrimination.

## Tailor the emphasis

- **Data Scientist** — Discuss the small Brier improvement and reliability bands.
- **ML Engineer** — Describe the saved calibrated ensemble and request validation.
- **Data Analyst** — Explain the SQL delay groups and differences in error rates.

[GitHub repository](https://github.com/Karanaldo-07/explainable-credit-risk)
