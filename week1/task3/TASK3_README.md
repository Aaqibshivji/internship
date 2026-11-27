# Task 3: Missing-Value Study (MCAR vs MAR vs MNAR, 4 imputation strategies)

**Goal:** Create artificial missingness (MCAR, MAR, MNAR) on a complete dataset and compare 4 imputation strategies by downstream model error.
**Deliverable:** Study with charts and conclusions.

## Folder layout (put everything in `week1/task3/`)

```
week1/task3/
├── make_complete_data.py   creates the COMPLETE dataset (6,000 rows, no missing values)
├── missingness.py          MCAR / MAR / MNAR injectors + proof diagnostics
├── run_study.py            the experiment: injects, imputes, trains, measures, draws charts
├── test_missingness.py     9 unit tests
├── requirements.txt
├── data/                   (created automatically)
└── reports/                (created automatically)
```

## Steps (terminal opened inside `week1/task3`)

```bash
pip install -r requirements.txt
python make_complete_data.py     # prints (6000, 7) | missing cells: 0
python run_study.py              # takes about 2 to 5 minutes
python test_missingness.py       # ends with: All 9 tests passed
```
Use `py -m pip` / `py` if the short commands are not recognised.
Optional: `python run_study.py --quick` (about 15 seconds) to test that everything works first.

## What the study does

| Item | Choice |
|---|---|
| Data | Synthetic customer data, target = `annual_spend`; features are correlated on purpose |
| Columns that lose values | `income`, `tenure_months`, `avg_basket` |
| MCAR | every row equally likely to be missing |
| MAR | missingness depends on another, always-observed column (age, num_orders, web_visits) |
| MNAR | missingness depends on the column's own value (high values hide themselves) |
| Missing rates | 10%, 30%, 50% |
| Imputation strategies | mean, median, KNN (k=5, scaled), iterative (MICE-style, BayesianRidge) |
| Downstream model | Random forest predicting `annual_spend` |
| Metrics | test RMSE and MAE; imputation error (NRMSE) on the hidden cells |
| Repeats | 3 random seeds (change with `--seeds 5`) |
| Leakage control | imputers are fitted on the TRAIN rows only, then applied to the test rows |

## Outputs (in `reports/`)

- `chart1_downstream_error.png`: test RMSE vs % missing, one panel per mechanism
- `chart2_imputation_error.png`: how close the imputed values are to the truth
- `chart3_heatmap_rmse_increase.png`: % error increase vs the complete-data model
- `conclusions.md`: tables generated automatically from the results
- `study_results.csv`, `study_summary.csv`, `diagnostics.csv`: raw numbers

## What to send back to Claude

1. The whole printed output of `python run_study.py` (the sanity table, the two result tables and the final line)
2. The output of `python test_missingness.py`
3. The contents of `reports/conclusions.md`
4. Any error messages
Optional: screenshots of the 3 charts.

Small differences from other machines (different library versions) are normal; the overall pattern should be the same.
