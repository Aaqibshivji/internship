"""Logs the results of the Kaggle runs to MLflow."""
import mlflow
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("DecisionIQ")

# RMSSE, WAPE, MAE from the 4-window rolling-origin backtest (copied from the notebook)
forecasts = {
    "LightGBM": (0.7456, 0.7350, 1.0221), "AutoETS": (0.7492, 0.7436, 1.0342),
    "AutoTheta": (0.7570, 0.7526, 1.0467), "MovingAvg28": (0.7573, 0.7570, 1.0527),
    "AutoARIMA": (0.7674, 0.7691, 1.0696), "SeasonalNaive": (0.9784, 0.8946, 1.2442),
    "Naive": (1.0170, 1.0643, 1.4801)}

for name, (rmsse, wape, mae) in forecasts.items():
    with mlflow.start_run(run_name=f"forecast_{name}"):
        mlflow.log_params({"model": name, "horizon": 28, "windows": 4, "series": 600})
        mlflow.log_metrics({"RMSSE": rmsse, "WAPE": wape, "MAE": mae})

inventory = pd.read_csv("inventory_comparison.csv", index_col=0)
for name, row in inventory.iterrows():
    with mlflow.start_run(run_name=f"inventory_{name}"):
        mlflow.log_params({"policy": name, "days": 90, "lead_time": 2})
        mlflow.log_metrics({"total_cost": row.total_cost, "stockouts": row.stockouts,
                            "waste": row.waste, "fill_rate": row["fill_rate_%"]})
        mlflow.log_artifact("sensitivity.csv")
print("Logged", len(forecasts) + len(inventory), "runs")
