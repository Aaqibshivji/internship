# TabularPro: Competition-Grade Tabular ML (Week 3)

Leakage-safe feature engineering, tuned XGBoost / LightGBM / CatBoost, a stacked ensemble, SHAP explanations, ONNX export, and a served model (FastAPI, Streamlit, Docker) on the California Housing dataset.

Target: median house value in units of $100k. Metric: RMSE (lower is better).

## Results at a glance

| Step | Test RMSE |
|---|---|
| Dummy (mean) | 1.1449 |
| Linear regression | 0.7456 |
| Single tree (depth 8) | 0.6497 |
| Random forest | 0.5040 |
| HistGradientBoosting, default | 0.4642 |
| Tuned CatBoost + 31 features (best single) | 0.4104 +/- 0.0004 |
| 3-model average ensemble (5-seed mean) | **0.4067 +/- 0.0006** |

- The ensemble beat the best single model on 5 of 5 seeds (mean gain 0.0037 +/- 0.0006).
- The ensemble costs about 37x the latency of CatBoost (278 ms vs 7.6 ms per 1,000 rows, single thread) for a 0.9% RMSE gain.
- Only the geographic feature group gave a clear gain in ablation (CV RMSE 0.4558 -> 0.4334 with all groups).

Full details are in the technical report.

## Repository layout

```
week3/
  src/
    features.py          FeatureFactory (34 features in 6 groups)
    api.py               FastAPI service with input validation
    app_streamlit.py     Streamlit demo
  tests/
    test_features.py     7 tests for the feature module
    test_api.py          4 tests for the API
  notebooks/             Colab notebooks (Tasks 1-6, baseline + MLflow)
  artifacts/             Model, plots, results JSON/CSV, trials, MLflow export
  Dockerfile
  .dockerignore
  requirements.txt
```

## Setup

```bash
cd week3
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
```

## Run the tests

```bash
python -m pytest -q
```

Expected: `11 passed`.

## Run the API

```bash
python -m uvicorn src.api:app --reload
```

Open http://127.0.0.1:8000/docs and try `POST /predict`. Inputs are validated (for example, latitude must be 32 to 42; anything else returns HTTP 422).

Example request body:

```json
{"MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.984, "AveBedrms": 1.0238,
 "Population": 322, "AveOccup": 2.5556, "Latitude": 37.88, "Longitude": -122.23}
```

Response: `predicted_price_100k_usd` = 4.1818 (about $418,184). The true value for this row is 4.526.

## Run the Streamlit demo

```bash
python -m streamlit run src/app_streamlit.py
```

Opens at http://localhost:8501.

## Run with Docker

```bash
docker build -t tabularpro .
docker run -p 8000:8000 tabularpro
```

Streamlit in the container:

```bash
docker run -p 8501:8501 tabularpro python -m streamlit run src/app_streamlit.py --server.address 0.0.0.0
```

## Method summary

| Stage | What was done |
|---|---|
| Task 1 | Gradient boosting from scratch; matches scikit-learn (regression RMSE 31.0232 for both; classifier AUC 0.88502 vs 0.88504) |
| Task 2 | Showed target-encoding leakage (CV AUC 0.882 vs test 0.553); out-of-fold encoder in a Pipeline gives CV 0.677 / test 0.681 |
| Task 3 | 34 engineered features, 6 groups, leave-one-group-out and add-one-group ablation |
| Task 4 | Optuna tuning of XGBoost, LightGBM, CatBoost (40-minute cap each) |
| Task 5 | 5-fold out-of-fold stack; ties a simple average (0.4072) |
| Task 6 | SHAP, single-thread latency table, LightGBM to ONNX (3.3x faster) |
| Advanced | 5-seed stability test; multi-objective Optuna Pareto front (11 points) |

### Feature groups and ablation

The final model uses ratios, interactions, geo and transforms (31 features: 8 raw + 23 engineered). Binning and aggregations were dropped after ablation.

| Group | Gain alone | Change when removed |
|---|---|---|
| geo | +0.0209 | +0.0118 |
| aggregations | +0.0044 | -0.0036 |
| interactions | +0.0040 | -0.0001 |
| ratios | +0.0026 | +0.0004 |
| binning | +0.0012 | -0.0012 |
| transforms | 0.0000 | 0.0000 |

### Boosting shoot-out

| Model | Trials (complete / pruned) | CV RMSE | Test RMSE | Train | Inference per 1,000 rows |
|---|---|---|---|---|---|
| CatBoost | 32 (24 / 8) | 0.4266 | 0.4104 | 63.3 s | 4.9 ms |
| LightGBM | 100 (62 / 38) | 0.4285 | 0.4137 | 5.7 s | 107.5 ms |
| XGBoost | 100 (67 / 33) | 0.4303 | 0.4149 | 10.4 s | 29.2 ms |

CatBoost reached only 32 trials in the 40-minute cap because its trials are about 3x slower. Budgets are equal in time, not in trial count.

### Latency and size (single thread, 1,000 rows)

| Model | Latency | Size | Test RMSE |
|---|---|---|---|
| CatBoost | 7.6 ms | 6.9 MB | 0.4104 |
| XGBoost | 77.4 ms | 3.4 MB | 0.4149 |
| LightGBM | 192.9 ms | 2.6 MB | 0.4137 |
| Ensemble (3 models) | 277.9 ms | 13.0 MB | 0.4078 |

## Experiment tracking

All runs were logged to MLflow: 242 runs (232 Optuna trials, 5 baseline steps, 3 final models, 1 stack, 1 stability run). The export is in `artifacts/mlflow_runs.csv`. The `mlflow.db` file is not committed (see `.gitignore`). To browse it locally:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## What did not work

1. Log / sqrt / square transforms: exactly zero gain for tree models.
2. Binning: slightly hurt.
3. Cell-level aggregations: helped alone, hurt in the full set (overlap with geo).
4. Interaction features: about zero effect.
5. Learned Ridge meta-model: no better than a plain average (residual correlation about 0.98).
6. Thread overhead as the cause of LightGBM's slow inference: wrong; it is slow with about 1,500 trees.
7. Equal trial counts: CatBoost completed only 32 trials in the same time cap.

## Limitations

- One dataset and one fixed train/test split; the 5-seed test varies model randomness only.
- Shuffled K-fold ignores spatial correlation between neighbouring blocks; scores are likely optimistic for new regions.
- The target is capped at $500k in the source data.
- Latencies were measured on shared Colab CPUs and vary between runs.

## Reproducing the Colab experiments

The notebooks in `notebooks/` contain Tasks 1-6 and the baseline/MLflow runs. Run them top to bottom on Google Colab (CPU is enough). Task 4 tuning takes about 1 to 2 hours in total.
