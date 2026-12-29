# Interview guide · Credit Default Modeling and Probability Calibration

## 30 seconds

A research dashboard checks whether estimated next-month default probabilities match observed outcomes and where errors differ between groups. Calibrated boosting reached 0.790 test ROC AUC, 0.577 average precision and 0.132 Brier loss. Precision, recall and F1 each measured 55.3% at an illustrative 30% cutoff. The false positive rate was 14.4% for the male group and 11.6% for the female group at the same cutoff. Investigate differences in case mix and calibration. The small calibration improvement needs replication.

## Two-minute walkthrough

Estimate next-month default in a historical cohort and audit subgroup errors. The Taiwan 2005 workbook contains 30,000 unique client IDs, 23 predictors and 6,636 defaults, with no blank cells. Historical codes include nonpositive repayment values. Preserve the latest code and count positive delays. Exclude ID, sex, age, education and marital status from inputs.

Use limit, latest status, months late, latest utilization and six-month mean bill and payment. DuckDB groups delay codes to profile prevalence. Split 60/20/20 with outcome stratification and seed 42. Five-fold mean training ROC AUC was 0.744 for logistic regression, 0.782 for forest and 0.783 for boosting. Compare raw boosting with a five-fold sigmoid-calibrated ensemble on validation Brier loss (0.137960 vs 0.137895). Keep the lower loss and evaluate once on the last 6,000 accounts. Ten-point probability bands compare predicted and observed rates.

Calibrated boosting reached 0.790 test ROC AUC, 0.577 average precision and 0.132 Brier loss. Precision, recall and F1 each measured 55.3% at an illustrative 30% cutoff. The false positive rate was 14.4% for the male group and 11.6% for the female group at the same cutoff. Investigate differences in case mix and calibration. The small calibration improvement needs replication. Historical research only. Never use this for credit approvals. The random split measures within-cohort performance. Binary sex coding excludes other identities, proxy effects remain possible, and raw group gaps neither prove nor rule out discrimination.

I would open the application and demonstrate the following workflow. Compare estimated and observed rates. The slider changes overall counts while the group table stays at 30%. Open Explain a score and use synthetic amounts in NT dollars. POST /predict accepts the six inputs shown in the form. Signed effects replace one feature at a time with its training median. A substitution can create an implausible combination.

## Trace the implementation

UCI workbook → DuckDB profile → Stratified folds → Calibration → Model audit

- `source.py` checks the SHA-256 digest before replacing a cached snapshot.
- `pipeline.py` builds [report.json](report.json). `analysis.sql` profiles repayment groups. `/predict` loads the local calibrator.
- `app.py` serves the report and local Plotly bundle. `index.html` handles interaction and chart updates.
- `test_*.py` contains automated checks. GitHub Actions runs pytest without downloading raw data.

## Questions to answer at the keyboard

**1. What decision does the application support?**

Estimate next-month default in a historical cohort and audit subgroup errors.

**2. Where does the evidence come from?**

The Taiwan 2005 workbook contains 30,000 unique client IDs, 23 predictors and 6,636 defaults, with no blank cells. Historical codes include nonpositive repayment values. Preserve the latest code and count positive delays. Exclude ID, sex, age, education and marital status from inputs.

**3. How does a raw observation reach the screen?**

UCI workbook → DuckDB profile → Stratified folds → Calibration → Model audit. The UI reads the generated report through /report.

**4. Why use a separate pipeline?**

A dashboard interaction should not trigger a new download or change the benchmark. The saved report gives everyone the same starting point.

**5. How can you detect an upstream change?**

source.check hashes the file, then compares it with the pinned digest. Inspect any mismatch before changing the pin.

**6. Why use FastAPI and Plotly together?**

FastAPI provides a typed HTTP boundary and a local JavaScript bundle. Plotly lets the reader inspect points without rerunning Python.

**7. What does the SQL CTE do?**

It assigns one repayment group per account before computing counts, prevalence and median utilization.

**8. Why group nonpositive codes?**

They have different meanings. The SQL label avoids calling them all fully paid.

**9. Why stratify?**

It preserves roughly the same fraction of defaults in each split.

**10. What is ROC AUC?**

The probability that a random positive ranks above a random negative, with half credit for ties.

**11. What is Brier loss?**

The average squared distance from predicted probability to a binary outcome. Smaller is better.

**12. How is a sigmoid fitted?**

Fit a logistic mapping from held-out fold scores to observed outcomes, then average calibrated fold predictions.

**13. Why separate validation from CV?**

The folds compare model families. A separate validation set chooses the calibration variant.

**14. Why might a well-ranked model be unreliable?**

A monotone transformation keeps ranking but can badly distort probability levels.

**15. How does the code prevent divide-by-zero?**

It rejects nonpositive account limits before dividing the latest bill by the limit.

**16. What is the false positive denominator?**

All observed nondefaults in the relevant group, including correct negatives.

**17. Why are precision and recall equal here?**

At 30% the number above threshold equals the observed number of defaults. This is a coincidence.

**18. What does a negative contribution mean?**

The current feature value produces a lower estimate than substituting the median while fixing all other values.

**19. What did the measured run show?**

Calibrated boosting reached 0.790 test ROC AUC, 0.577 average precision and 0.132 Brier loss. Precision, recall and F1 each measured 55.3% at an illustrative 30% cutoff.

**20. What would you tell a stakeholder?**

The false positive rate was 14.4% for the male group and 11.6% for the female group at the same cutoff. Investigate differences in case mix and calibration. The small calibration improvement needs replication.

**21. What restricts generalization?**

Historical research only. Never use this for credit approvals. The random split measures within-cohort performance. Binary sex coding excludes other identities, proxy effects remain possible, and raw group gaps neither prove nor rule out discrimination.

**22. What alternative would you try?**

Bootstrap subgroup gaps and compare isotonic calibration on a later cohort.

**23. How do you verify a change?**

Run pytest, rebuild the report and compare both totals and denominators against the committed result. Recompute mean loss for three hypothetical probabilities and labels.

**24. How do you know the demo is using your new result?**

Restart the process, download /report and compare it with report.json. Change the latest delay while keeping the six-month count plausible and inspect the new score.

## Reproduce

From a clean checkout in Windows PowerShell, use Python 3.12 and run these commands in order.

```powershell
uv venv --python 3.12 --seed
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pipeline.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m uvicorn app:app --port 8000
```

Install uv first or use `python -m venv .venv` with Python 3.12 instead of line one. On Linux use `python3.12 -m venv .venv` and `.venv/bin/python`. Open [the dashboard](http://127.0.0.1:8000) and [interactive API docs](http://127.0.0.1:8000/docs). Stop with Ctrl+C. The report is included for quick viewing. Run the pipeline before testing all features. Use `python source.py` in the activated environment to refresh the pinned input. Investigate any checksum change before updating it. Restart the server after rebuilding. Only load artifacts generated locally. The container downloads the pinned dataset and trains at startup. The Docker job in GitHub Actions checks permissions, training and the live service.
