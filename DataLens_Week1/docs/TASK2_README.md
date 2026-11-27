# Task 2: Messy-Data Cleaning in Code (deterministic pipeline + audit log)

**Goal:** Take 3 raw datasets with injected problems (duplicates, mixed types, impossible values, inconsistent categories) and write a deterministic cleaning pipeline with a change log of every row altered.
**Deliverable:** Cleaning module + audit log.

## Folder layout (put everything in `week1/task2/`)

```
week1/task2/
├── make_messy_data.py     creates the 3 raw datasets
├── cleaning.py            THE CLEANING MODULE (rules + audit log engine)
├── run_cleaning.py        runs the pipeline, writes outputs, proves determinism
├── test_cleaning.py       7 unit tests
├── requirements.txt
├── data/raw/              (created by make_messy_data.py)
├── data/clean/            (created by run_cleaning.py)
└── reports/               (created by run_cleaning.py)
```

## Steps (terminal opened inside `week1/task2`)

```bash
pip install -r requirements.txt
python make_messy_data.py      # prints: customers 5250 rows | orders 20300 rows | products 1040 rows
python run_cleaning.py         # about 10 seconds. Ends with: DETERMINISM CHECK: PASS
python test_cleaning.py        # ends with: All 7 tests passed
```
Use `py -m pip` / `py` instead of `pip` / `python` if the short commands are not recognised.

## Injected problems

| Dataset | Injected problems |
|---|---|
| customers.csv | exact + near duplicates, ages like "N/A", "twenty five", "34.0", "34 years", -5, 250; 4 date formats, future dates; invalid emails; country spelled many ways (USA, U.S.A., united states...); whitespace and case noise |
| orders.csv | duplicate order rows; prices like "$1,200.50", "free", negatives; quantities "three", 0, -1, 9999; status typos (shpd, deliverd, canceled); category variants; future dates; orphan customer_ids |
| products.json | duplicate product rows; stock "out of stock", "ten", "12 pcs", negatives; ratings 11, 50, -1; weight "4.2 kg", 0, negatives; category variants |

## Design rules

1. **Deterministic:** no randomness, no `today()` (a fixed reference date is used). Same input gives byte-identical output, proven by SHA-256 hashes in `reports/manifest.json`.
2. **Every change is logged:** dataset, source row, column, rule, action, old value, new value.
3. **Impossible values become NULL, never silently "fixed".** Filling them in is Task 3's job.
4. **Duplicates:** the first occurrence is kept; each dropped row is logged with a pointer to the row it duplicates.

## Outputs

- `data/clean/*_clean.csv`: cleaned datasets
- `reports/audit_log.csv`: one line per changed cell or dropped row
- `reports/cleaning_summary.csv`: rows in / out / dropped / altered per dataset
- `reports/cleaning_summary_by_rule.csv`: counts per rule
- `reports/manifest.json`: file hashes and the determinism result

## What to send back to Claude

1. The printed output of `python run_cleaning.py` (copy the whole terminal text)
2. The output of `python test_cleaning.py`
3. Contents of `reports/cleaning_summary.csv`
4. Any error messages
Optional: the first 20 lines of `reports/audit_log.csv`.
