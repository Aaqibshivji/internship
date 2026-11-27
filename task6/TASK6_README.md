# Task 6 - Drift monitor

Compares a reference dataset to a new batch with PSI and KS tests (plus Wasserstein distance, missingness and unseen categories),
assigns a severity to every column, and writes an HTML report with a status summary. Evidently's own report is an optional extra.

## Data (made by `make_drift_data.py`, seeded)
| File | What it is | Expected |
|---|---|---|
| `reference.csv` | 20,000 rows, 8 columns | the baseline |
| `batch_ok.csv` | 5,000 rows, same distribution | status OK (negative control) |
| `batch_shifted.csv` | 5,000 rows with planted shifts | status CRITICAL |

Planted shifts: `income` (+30% log-mean), `num_orders` (same mean, much wider spread), `tenure_months` (15% become missing),
`country` (mix change and a new category "Brazil"), `device` (mild mix change).
Not shifted and must not be flagged: `age` (tiny wobble), `avg_basket`, `plan`.

## Severity rules (top of `drift.py`)
| Signal | MODERATE | SEVERE |
|---|---|---|
| PSI | >= 0.10 | >= 0.25 |
| KS statistic D (needs p < 0.01) | >= 0.10 | >= 0.20 |
| Missing values rise | >= 5 points | >= 10 points |
| Unseen categories | >= 1% | >= 5% |

Column severity is its worst signal. Overall status: any SEVERE column = CRITICAL, else any MODERATE = WARNING, else OK.
KS p-values alone are not used: with thousands of rows they are tiny even for a meaningless difference (see `age`).

## Run (VS Code terminal inside task6; use `py` instead of `python` if needed)
```bash
pip install -r requirements.txt
pip install evidently            # optional - if it fails, ignore it, everything else still works
python test_drift.py
python make_drift_data.py
python run_drift.py
```
Any two CSV files: `python run_drift.py --reference old.csv --current new.csv` (exit code 1 when the status is CRITICAL, so CI can use it).

## Outputs (reports/)
`drift_report_batch_ok.html`, `drift_report_batch_shifted.html` (open in a browser), `drift_summary.csv`,
and `evidently_<batch>.html` if Evidently is installed and works.
