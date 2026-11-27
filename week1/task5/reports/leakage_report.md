# Leakage report

Task: predict `churned` as of 2025-06-30. Model: random forest. Metric: test ROC-AUC.

## What the detector found

| Severity | Pattern | Column | Evidence |
|---|---|---|---|
| CRITICAL | target_proxy | final_invoice_sent | alone it predicts the target with cross-validated AUC 0.970; name suggests it is recorded after the outcome |
| CRITICAL | target_proxy | last_activity_date | alone it predicts the target with cross-validated AUC 0.950 |
| CRITICAL | future_information | last_activity_date | 43.6% of values are dated after the prediction date 2025-06-30 |
| CRITICAL | split_duplicates | (rows) | 25.4% of test rows have an identical copy (all feature values) in train |
| CRITICAL | split_duplicates | customer_id | 25.4% of test rows belong to a customer_id that also appears in train |

Planted leaks found: **3/3**.

## Ranked risky columns

| Rank | Column | Severity | Reasons |
|---|---|---|---|
| 1 | final_invoice_sent | CRITICAL | target_proxy |
| 2 | last_activity_date | CRITICAL | target_proxy, future_information |

## Inflated vs honest metric

| Experiment | AUC | Accuracy |
|---|---|---|
| 1. Honest features, clean split | 0.718 | 0.682 |
| 2. + target proxy only | 0.981 | 0.971 |
| 3. + future information only | 0.971 | 0.899 |
| 4. + duplicates across split only | 0.832 | 0.760 |
| 5. ALL THREE LEAKS (before fix) | 0.998 | 0.990 |
| 6. AFTER FIX (detector-guided) | 0.718 | 0.682 |

Before the fix the model scored AUC **0.998**. After removing ['final_invoice_sent', 'last_activity_date'], dropping duplicate rows and re-splitting by `customer_id`, it scores **0.718**. The difference is leakage, not skill.

![metrics](leakage_metrics.png)

## Fix applied

- Dropped columns: final_invoice_sent, last_activity_date
- Removed duplicate rows (identical features) and re-split so no `customer_id` is in both train and test
- Control: detector on the fixed data reports 0 issues.

## Limits

- `last_activity_date` is flagged twice: it is both a near-perfect predictor and dated after the prediction date.
- A strong single feature is not always leakage. A human has to decide; the detector ranks, it does not judge.
- Thresholds (AUC 0.85 / 0.95, 1% future dates, 1% duplicate share) are configurable at the top of `leakage_detector.py`.
