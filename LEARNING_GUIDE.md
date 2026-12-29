# Learning guide · Credit Default Modeling and Probability Calibration

Start with Python functions, DataFrame indexing, HTTP and basic probability. Review DuckDB SQL, scikit-learn, cross-validation, Brier loss, calibration. Keep a copy of the baseline report before experimenting.

## 1. Understand the observation

The Taiwan 2005 workbook contains 30,000 unique client IDs, 23 predictors and 6,636 defaults, with no blank cells. Historical codes include nonpositive repayment values. Preserve the latest code and count positive delays. Exclude ID, sex, age, education and marital status from inputs.

## 2. Trace the code in execution order

- `source.py` checks the SHA-256 digest before replacing a cached snapshot.
- `pipeline.py` builds [report.json](report.json). `analysis.sql` profiles repayment groups. `/predict` loads the local calibrator.
- `app.py` serves the report and local Plotly bundle. `index.html` handles interaction and chart updates.
- `test_*.py` contains automated checks. GitHub Actions runs pytest without downloading raw data.

## 3. Work through the reasoning

Use limit, latest status, months late, latest utilization and six-month mean bill and payment. DuckDB groups delay codes to profile prevalence. Split 60/20/20 with outcome stratification and seed 42. Five-fold mean training ROC AUC was 0.744 for logistic regression, 0.782 for forest and 0.783 for boosting. Compare raw boosting with a five-fold sigmoid-calibrated ensemble on validation Brier loss (0.137960 vs 0.137895). Keep the lower loss and evaluate once on the last 6,000 accounts. Ten-point probability bands compare predicted and observed rates.

**7. What does the SQL CTE do?**

It assigns one repayment group per account before computing counts, prevalence and median utilization.

**8. Why group nonpositive codes?**

They have different meanings. The SQL label avoids calling them all fully paid.

**9. Why stratify?**

It preserves roughly the same fraction of defaults in each split.

**10. What is ROC AUC?**

The probability that a random positive ranks above a random negative, with half credit for ties.



## 4. Run your own copy

From a clean checkout in Windows PowerShell, use Python 3.12 and run these commands in order.

```powershell
uv venv --python 3.12 --seed
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pipeline.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m uvicorn app:app --port 8000
```

Install uv first or use `python -m venv .venv` with Python 3.12 instead of line one. On Linux use `python3.12 -m venv .venv` and `.venv/bin/python`. Open [the dashboard](http://127.0.0.1:8000) and [interactive API docs](http://127.0.0.1:8000/docs). Stop with Ctrl+C. The report is included for quick viewing. Run the pipeline before testing all features. Use `python source.py` in the activated environment to refresh the pinned input. Investigate any checksum change before updating it. Restart the server after rebuilding. Only load artifacts generated locally. The container downloads the pinned dataset and trains at startup. The Docker job in GitHub Actions checks permissions, training and the live service.

Compare estimated and observed rates. The slider changes overall counts while the group table stays at 30%. Open Explain a score and use synthetic amounts in NT dollars. POST /predict accepts the six inputs shown in the form. Signed effects replace one feature at a time with its training median. A substitution can create an implausible combination.

## 5. Exercises

1. Recompute mean loss for three hypothetical probabilities and labels.
2. Change the latest delay while keeping the six-month count plausible and inspect the new score.
3. Add a reliability table split by recorded group and show the sample size of every bin.
4. Bootstrap subgroup gaps and compare isotonic calibration on a later cohort.

## Self-check

- [ ] I can sketch UCI workbook → DuckDB profile → Stratified folds → Calibration → Model audit from memory.
- [ ] I can explain the denominator behind this result — Calibrated boosting reached 0.790 test ROC AUC, 0.577 average precision and 0.132 Brier loss. Precision, recall and F1 each measured 55.3% at an illustrative 30% cutoff.
- [ ] I can change one input, predict the direction of the change and test it.
- [ ] I can explain the main caveat in my own words — Historical research only. Never use this for credit approvals. The random split measures within-cohort performance. Binary sex coding excludes other identities, proxy effects remain possible, and raw group gaps neither prove nor rule out discrimination.
