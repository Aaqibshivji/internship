# DecisionIQ: Probabilistic Demand Forecasting and Inventory Optimization

Forecasts retail demand with uncertainty and turns it into order quantities.

## Data
Kaggle M5 subset: 150 items x 4 stores (CA_1, CA_2, TX_1, WI_1) = 600 daily series, about five years.
Hierarchy: total, state, store, store-category, store-department, item-store.

## Method
- Rolling-origin backtest: 4 windows of 28 days
- Baselines, AutoETS, AutoARIMA, AutoTheta and a global LightGBM (all sales lags at least 28 days)
- Quantile, CQR and scaled conformal intervals
- Bottom-up and MinT reconciliation
- Reorder-point / order-up-to inventory policy, simulated for 90 days

## Results

| Model | RMSSE | WAPE |
|---|---|---|
| LightGBM | 0.7456 | 0.7350 |
| AutoETS | 0.7492 | 0.7436 |
| AutoTheta | 0.7570 | 0.7526 |
| Moving average (28) | 0.7573 | 0.7570 |
| AutoARIMA | 0.7674 | 0.7691 |
| Seasonal naive | 0.9784 | 0.8946 |
| Naive | 1.0170 | 1.0643 |

A deliberately leaky LightGBM scored 0.7223, which shows how leakage flatters a model.

**Coverage (scaled conformal):** 79.9% at the 80% level, 94.7% at the 95% level.

**Reconciliation:** MinT improved RMSSE at every level (up to 2.4% at total). Bottom-up was worse at upper levels.

| Policy (90 days) | Total cost | Stock-outs | Wasted units | Fill rate |
|---|---|---|---|---|
| Naive | 29,242 | 4,013 | 5,243 | 84.3% |
| Moving average | 17,988 | 1,942 | 2,419 | 93.5% |
| ML, service targets | 16,897 | 2,353 | 1,849 | 91.3% |
| ML, critical ratio | 20,423 | 1,422 | 2,496 | 95.3% |

The ML policy is 6% cheaper than the moving average but has more stock-outs.

**Sensitivity:** a +10% forecast bias raised cost by 1.15%, -10% by 0.95%, and half-width intervals by 4.48%.

## Run
From `week5/dashboard`:

    pip install -r requirements.txt
    streamlit run dashboard.py
    uvicorn api:app --reload      # docs at /docs

Tests: `pip install pytest httpx`, then `python -m pytest -q test_api.py`

Tracking: `pip install mlflow`, `python track.py`, `mlflow ui --backend-store-uri sqlite:///mlflow.db`
(`track.py` logs finished Kaggle results; it does not retrain.)

Docker: `docker build -t decisioniq .` (built in GitHub Actions).

## Assumptions and limitations
- Unit cost is 70% of price, holding 1% of cost per day, order cost 0.10, lead time 2 days, food shelf life 7 days.
- Recorded sales are treated as demand, although stock-outs may have hidden some of it.
- Future prices are assumed known.
- The food expiry cap was added after the first policy lost on the test period, so the final cost result is somewhat optimistic.
- AutoARIMA used a restricted search and one year of history.
- The dashboard serves precomputed recommendations for the 90 simulated days. Its expected cost excludes waste.
