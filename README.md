# Credit Default Modeling and Probability Calibration

A research dashboard checks whether estimated next-month default probabilities match observed outcomes and where errors differ between groups.

**Calibrated boosting reached 0.790 test ROC AUC, 0.577 average precision and 0.132 Brier loss. Precision, recall and F1 each measured 55.3% at an illustrative 30% cutoff.**

![Running dashboard](dashboard.png)

## What the analysis supports

The false positive rate was 14.4% for the male group and 11.6% for the female group at the same cutoff. Investigate differences in case mix and calibration. The small calibration improvement needs replication.

## Pipeline

```mermaid
flowchart LR
  N0["UCI workbook"] --> N1["DuckDB profile"] --> N2["Stratified folds"] --> N3["Calibration"] --> N4["Model audit"]
```

Use limit, latest status, months late, latest utilization and six-month mean bill and payment. DuckDB groups delay codes to profile prevalence. Split 60/20/20 with outcome stratification and seed 42. Five-fold mean training ROC AUC was 0.744 for logistic regression, 0.782 for forest and 0.783 for boosting. Compare raw boosting with a five-fold sigmoid-calibrated ensemble on validation Brier loss (0.137960 vs 0.137895). Keep the lower loss and evaluate once on the last 6,000 accounts. Ten-point probability bands compare predicted and observed rates.

**Stack** — Python 3.12, pandas, NumPy, FastAPI, Plotly, pytest, DuckDB SQL, scikit-learn, cross-validation, Brier loss, calibration.

## Data and attribution

[I-Cheng Yeh • UCI Default of Credit Card Clients • CC BY 4.0](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

The Taiwan 2005 workbook contains 30,000 unique client IDs, 23 predictors and 6,636 defaults, with no blank cells. Historical codes include nonpositive repayment values. Preserve the latest code and count positive delays. Exclude ID, sex, age, education and marital status from inputs.

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) permits adaptation with credit. These terms cover data and applicable derivatives separately from the MIT code license. Tracked data outputs are limited to analytical summaries and, for sales, product-level weekly totals and forecasts. The raw download stays in `.cache`.

## Run locally

From a clean checkout in Windows PowerShell, use Python 3.12 and run these commands in order.

```powershell
uv venv --python 3.12 --seed
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pipeline.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m uvicorn app:app --port 8000
```

Install uv first or use `python -m venv .venv` with Python 3.12 instead of line one. On Linux use `python3.12 -m venv .venv` and `.venv/bin/python`. Open [the dashboard](http://127.0.0.1:8000) and [interactive API docs](http://127.0.0.1:8000/docs). Stop with Ctrl+C. The report is included for quick viewing. Run the pipeline before testing all features. Use `python source.py` in the activated environment to refresh the pinned input. Investigate any checksum change before updating it. Restart the server after rebuilding. Only load artifacts generated locally. The container downloads the pinned dataset and trains at startup. The Docker job in GitHub Actions checks permissions, training and the live service.

GitHub Actions runs `python pipeline.py` before pytest. The pipeline downloads the checksum-pinned dataset and trains the model from scratch. The job checks the generated files and fails if any test skips or if `test_score` is missing. To exercise credit scoring and feature effects locally, run the pipeline first with network access. The files under `.cache/` stay on the runner.

Compare estimated and observed rates. The slider changes overall counts while the group table stays at 30%. Open Explain a score and use synthetic amounts in NT dollars. POST /predict accepts the six inputs shown in the form. Signed effects replace one feature at a time with its training median. A substitution can create an implausible combination.

## Validation and scope

Local pytest run — 5 passed with warnings treated as errors. Edge was used to exercise the local interface. Hosted checks run separately. Historical research only. Never use this for credit approvals. The random split measures within-cohort performance. Binary sex coding excludes other identities, proxy effects remain possible, and raw group gaps neither prove nor rule out discrimination.

**Next experiment** — Bootstrap subgroup gaps and compare isotonic calibration on a later cohort.

## Repository map

- `source.py` checks the SHA-256 digest before replacing a cached snapshot.
- `pipeline.py` builds [report.json](report.json). `analysis.sql` profiles repayment groups. `/predict` loads the local calibrator.
- `app.py` serves the report and local Plotly bundle. `index.html` handles interaction and chart updates.
- `test_*.py` contains automated checks. GitHub Actions runs pytest without downloading raw data.

[Learning path](LEARNING_GUIDE.md) · [Interview practice](INTERVIEW_GUIDE.md) · [Résumé notes](RESUME_GUIDE.md)

[Karan Sampat Bise](https://github.com/Karanaldo-07) · [MIT code license](LICENSE)

**Data Science Project** · Personal portfolio work. AI tools supported development and documentation.


## Docker startup and verification

Run from the repository root with Docker and network access. The image starts as `analyst`. Application code stays root-owned. Only the cache directory and the initially empty report are writable by the service under `/app`. The public dataset is checksum-verified before training. The API becomes available once training finishes.

```sh
docker build -t credit-demo .
docker run --rm -p 127.0.0.1:8000:8000 credit-demo
```

In a second terminal, run `python smoke.py` to wait for the report and exercise the dashboard, scoring and invalid-input handling. Use `python smoke.py 8080` if you publish on port 8080 instead. Stop the container with Ctrl+C. The disposable run discards its model and data when stopped.
