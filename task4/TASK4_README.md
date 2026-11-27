# Task 4 - Validation suite (data contract with 48 checks)

**Tool:** Pandera. **Contract:** `checks.py` (the rules) + `contract.py` (turns them into Pandera schemas).

## What it does
- 48 checks over 3 tables (16 customers, 18 orders, 14 products): types, ranges, uniqueness,
  completeness (null rates), formats, allowed values, referential integrity, business rules.
- 47 checks are `error` (fail the run); 1 is `warn` (order dated before customer signup - reported only).
- `run_validation.py <scenario>` exits with code 1 and prints every violation if the contract is broken.
- Four runs prove it works:

| Scenario | Data | Expected |
|---|---|---|
| raw   | untouched messy files from Task 2 | FAIL (many checks) |
| clean | Task 2 output | FAIL - 203 orders reference customers that do not exist |
| fixed | after `apply_fixes.py` quarantines those 203 orders | PASS |
| bad   | fixed data + 27 kinds of injected violations | FAIL (loudly) |

## Setup
Put these files in `week1/task4/`. Then either copy `task2/data/raw` and `task2/data/clean` into `task4/data/`,
or do nothing: the scripts also look in `../task2/data/`.

## Run (VS Code terminal inside task4; use `py` instead of `python` if needed)
```bash
pip install -r requirements.txt
python test_contract.py          # 10 unit tests, no Pandera needed
python apply_fixes.py            # quarantines orphan orders -> data/fixed/
python make_bad_data.py          # builds the deliberately bad data -> data/bad/
python run_all.py                # runs all 4 scenarios, writes reports/
python run_validation.py fixed   # single run, passes (exit code 0)
python run_validation.py bad     # single run, fails loudly (exit code 1)
```

## Outputs (reports/)
`validation_overview.csv`, `validation_<scenario>.csv` (one row per check), `failure_samples.csv`,
`fix_log.csv`, `data_contract.md` (generated contract documentation).

## Things worth knowing
- Order dates are before the customer's signup date for about 3,700 orders. This comes from how the synthetic data
  was generated (random dates), so it is a WARNING and not an error. In real data you would investigate it.
- `is_number` fails on almost every row of the raw/bad CSVs for some columns because the column is stored as text
  once a single string (like "twenty") is in it. That is the intended "mixed types" detection.
