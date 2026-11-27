# DataLens — Data Quality & Reliability Pipeline

**Week 1 | Machine Learning Internship Project**

DataLens is a Python-based data engineering project focused on preparing reliable, consistent, and analysis-ready datasets for machine learning workflows. It brings together data profiling, cleaning, missing-value analysis, validation, data-leakage detection, and drift monitoring.

The project explores how data quality issues affect downstream machine learning and demonstrates practical techniques for identifying and addressing them through reproducible scripts and automated tests.

## Project Objectives

- Examine dataset performance across different processing tools.
- Identify and handle messy, inconsistent, and incomplete records.
- Study missing-data patterns and compare imputation strategies.
- Validate datasets against quality rules and data contracts.
- Detect potential target leakage and duplicate records across splits.
- Monitor changes between reference and incoming datasets.
- Maintain reproducible experiments, reports, and automated tests.

## Project Structure

```text
DataLens_Week1/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample/
│
├── docs/
│   ├── TASK1_README.md
│   ├── TASK2_README.md
│   ├── TASK3_README.md
│   ├── TASK4_README.md
│   ├── TASK5_README.md
│   └── TASK6_README.md
│
├── notebooks/
│
├── reports/
│   ├── task1/
│   ├── task2/
│   ├── task3/
│   ├── task4/
│   ├── task5/
│   └── task6/
│
├── scripts/
├── src/
│   └── datalens/
│
├── tests/
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Implemented Tasks

| Task | Area | Description |
|---|---|---|
| 1 | Performance Audit | Compares data-processing performance using Pandas, Polars, and DuckDB. |
| 2 | Data Cleaning | Identifies and fixes inconsistent records, applies cleaning rules, and maintains audit information. |
| 3 | Missing-Value Study | Evaluates MCAR, MAR, and MNAR missingness patterns and compares imputation strategies. |
| 4 | Data Validation | Applies data-quality checks and contract-based validation to identify invalid records. |
| 5 | Leakage Detection | Identifies target proxies, future-information leakage, and duplicate records across data splits. |
| 6 | Drift Monitoring | Compares reference and incoming batches to identify potential data distribution changes. |

## Technology Stack

- **Language:** Python
- **Data Processing:** Pandas, Polars, DuckDB
- **Machine Learning / Data Analysis:** Scikit-learn
- **Testing:** Pytest
- **Data Formats:** CSV, JSON, Parquet
- **Visualization and Reporting:** Matplotlib and generated HTML/CSV reports
- **Environment:** Python virtual environment

## Installation

Clone the repository and move into the project directory:

```bash
git clone https://github.com/Aaqibshivji/internship.git
cd internship/DataLens_Week1
```

Create and activate a virtual environment.

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Running the Project

The individual task scripts are located in the `scripts/` directory.

Run the task scripts from the project root:

```powershell
python scripts/benchmark.py
python scripts/run_cleaning.py
python scripts/run_missing_study.py
python scripts/run_validation.py
python scripts/run_leakage.py
python scripts/run_drift.py
```

Run the automated test suite:

```powershell
pytest -q
```

Generated reports are saved in the `reports/` directory. The exact output files depend on the task being executed.

## Key Findings

The experiments demonstrate several important data-engineering principles:

- Processing engines can differ significantly in execution time and memory behavior.
- Cleaning rules can resolve inconsistent records, while unresolved records may need to be quarantined.
- Imputation performance depends on the missingness pattern and selected strategy.
- Validation checks help distinguish acceptable data from records that violate expected constraints.
- Leakage detection can reveal suspiciously high model performance caused by information unavailable at prediction time.
- Drift monitoring helps identify incoming data batches that differ from a reference dataset.

## Testing

The project test suite covers core functionality, including cleaning, contract validation, missing-value handling, leakage detection, and drift monitoring.

Run:

```powershell
pytest -q
```

## Documentation and Reports

- `docs/` contains task-specific documentation.
- `reports/` contains experiment outputs, charts, validation results, and generated reports.
- `data/sample/` contains sample datasets used for project demonstrations.

## Project Scope

DataLens was developed as a practical internship project to explore data engineering challenges that arise before machine learning model development. The six tasks provide separate, testable components and experiments. They should not be interpreted as a claim that every component is already exposed through one unified production application.

## Author

**Aaqib Al Amin**  
BS Computer Science  
FAST-NUCES, Karachi

**Repository:** [DataLens Internship Project](https://github.com/Aaqibshivji/internship)

