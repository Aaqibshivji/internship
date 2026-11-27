# Task 1: Performance Audit (Pandas vs Polars vs DuckDB)

**Goal:** Process a 1M+ row dataset with Pandas, Polars and DuckDB. Report time and memory for 5 operations and recommend a tool for each.
**Deliverable:** Benchmark notebook + results table.

## Folder layout

```
week1/
├── requirements.txt
├── data/            (created by you, starts empty)
├── reports/         (created by you, starts empty)
└── src/
    ├── make_data.py
    └── benchmark.py
```

## Steps

1. Create the folders above and put the 3 files in place.
2. Open a terminal in `week1/` and run:
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   mkdir -p data reports
   ```
3. Generate the 2M-row dataset (about 1 minute):
   ```bash
   python src/make_data.py
   ```
   You should see `(2000000, 8) (100000, 3)` and 3 files in `data/`.
4. Run the benchmark (about 3 to 10 minutes):
   ```bash
   python src/benchmark.py
   ```
   It prints one line per tool and operation, then a final table.
5. Open `reports/benchmark_results.csv` and check it has 15 rows (5 operations x 3 tools).

## What to send back to Claude

Paste these 4 things in the chat:

1. The contents of `reports/benchmark_results.csv`
   (columns: operation, tool, time_s, peak_mem_mb)
2. Your machine: CPU cores, RAM, Windows/Mac/Linux
3. Any error messages, if something failed
4. Whether you used the synthetic data or your own dataset

## What Claude will build from it

- A chart of time and memory per operation
- A "recommended tool per operation" table with reasons
- The final benchmark notebook (.ipynb) ready to submit

## Notes

- Run from the `week1/` folder, because the scripts use paths like `data/sales.csv`.
- Close heavy apps first. The full sort in Pandas can use 1 to 2 GB of RAM.
- Do not touch the machine while it runs, so timings stay fair.
- Using your own dataset? Tell Claude the column names so the operations can be adapted.
