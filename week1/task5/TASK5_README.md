# Task 5 - Leakage detective

Plants 3 leakage patterns in a churn dataset, detects them automatically, shows the inflated metric, fixes the data and shows the honest metric.

## The 3 planted leaks
| # | Pattern | Where | How it leaks |
|---|---|---|---|
| 1 | Target proxy | `final_invoice_sent` | billing flag set when a customer leaves (97% match with the target) |
| 2 | Future information | `last_activity_date` | extracted after the prediction date 2025-06-30; retained customers have future dates |
| 3 | Duplicates across split | `customer_id` / identical rows | 20% of customers appear twice, a random split puts copies in train and test |

## The detector (`leakage_detector.py`)
- **target_proxy**: cross-validated AUC of each feature alone (>= 0.95 CRITICAL, >= 0.85 HIGH) + suspicious names.
- **future_information**: date columns with values after the prediction date (>= 10% CRITICAL, >= 1% HIGH) + suspicious names.
- **split_duplicates**: share of test rows with an identical feature row, or the same `customer_id`, in train.
- Output: findings sorted by severity and a ranked list of risky columns. Thresholds sit at the top of the file.
- The fix: drops CRITICAL/HIGH leaking columns, removes duplicate rows, re-splits by customer.

## Run (VS Code terminal inside task5; use `py` instead of `python` if needed)
```bash
pip install -r requirements.txt
python test_leakage.py
python make_leakage_data.py
python run_leakage.py
```

## Outputs
`reports/leakage_report.md` (the deliverable), `leakage_metrics.png`, `leakage_experiments.csv`, `leakage_findings.csv`,
and the repaired data in `data/fixed_train.csv` / `data/fixed_test.csv`.

## Notes
- Each leak is also tested on its own (experiments 2-4) so you can see how much each one inflates the metric.
- A strong feature is not automatically leakage. The detector ranks suspects; a human decides.
- Random forest and all splits use fixed seeds, so your numbers should match the ones I got.
