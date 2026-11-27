# Task 3 - Findings (generated automatically from study_results.csv)

Complete-data model RMSE: **64.7** (mean of 3 seeds). Percentages below are RMSE increase vs. that baseline.

## Best strategy per mechanism and missing rate (lowest downstream RMSE)

| Mechanism | Rate | Best strategy | RMSE | +% vs complete | Worst strategy | +% vs complete |
|---|---|---|---|---|---|---|
| MCAR | 10% | iterative | 66.6 | +2.9% | median | +5.2% |
| MCAR | 30% | iterative | 73.7 | +13.9% | knn | +18.1% |
| MCAR | 50% | iterative | 82.6 | +27.6% | knn | +33.5% |
| MAR | 10% | iterative | 72.0 | +11.3% | knn | +17.5% |
| MAR | 30% | iterative | 85.8 | +32.6% | knn | +36.1% |
| MAR | 50% | iterative | 96.6 | +49.3% | knn | +52.9% |
| MNAR | 10% | median | 72.2 | +11.6% | knn | +32.4% |
| MNAR | 30% | mean | 81.9 | +26.6% | knn | +52.3% |
| MNAR | 50% | median | 90.4 | +39.7% | knn | +57.8% |

## Average over all rates

| Mechanism | mean | median | knn | iterative |
|---|---|---|---|---|
| MCAR | +17.6% | +17.9% | +18.7% | +14.8% |
| MAR | +34.1% | +34.2% | +35.5% | +31.1% |
| MNAR | +26.2% | +26.1% | +47.5% | +35.8% |

## Imputation accuracy (NRMSE of imputed vs true values, lower = better), averaged over rates

| Mechanism | mean | median | knn | iterative |
|---|---|---|---|---|
| MCAR | 0.987 | 0.998 | 0.794 | 0.666 |
| MAR | 1.314 | 1.389 | 0.925 | 0.771 |
| MNAR | 1.771 | 1.828 | 1.399 | 1.321 |

## Cost: average seconds per run (imputation + model)

| mean | median | knn | iterative |
|---|---|---|---|
| 0.31 | 0.31 | 1.78 | 0.56 |
