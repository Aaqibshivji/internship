"""Log a finished benchmark to MLflow: one parent run (config, versions, artifacts) and one child run per algorithm
(mean score over datasets, average rank, and every per-dataset score as a metric)."""
import json
from pathlib import Path

import mlflow
import pandas as pd

from .leaderboard import METRICS, leaderboard


def log_results(results_dir="results", tracking_uri="sqlite:///mlflow.db", experiment="ModelBench"):
    results_dir = Path(results_dir)
    raw = pd.read_csv(results_dir / "raw_results.csv")
    meta_path = results_dir / "run_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    boards = {m: leaderboard(raw, m).set_index("algorithm") for m in METRICS if m in raw.columns}
    with mlflow.start_run(run_name="benchmark") as parent:
        for k, v in meta.get("config", {}).items():
            mlflow.log_param(f"config.{k}", str(v))
        for k, v in meta.items():
            if k not in ("config", "started"):
                mlflow.log_param(f"env.{k}", str(v))
        mlflow.log_param("n_datasets", raw.dataset.nunique())
        mlflow.log_param("n_algorithms", raw.algorithm.nunique())
        for art in ["raw_results.csv", "run_metadata.json"]:
            if (results_dir / art).exists():
                mlflow.log_artifact(str(results_dir / art))
        for sub in ["stats", "stage3"]:
            if (results_dir / sub).exists():
                mlflow.log_artifacts(str(results_dir / sub), artifact_path=sub)
        for algo, g in raw.groupby("algorithm"):
            with mlflow.start_run(run_name=algo, nested=True):
                mlflow.log_param("algorithm", algo)
                for m, b in boards.items():
                    mlflow.log_metric(f"mean_{m}", float(b.loc[algo, "mean_score"]))
                    mlflow.log_metric(f"avg_rank_{m}", float(b.loc[algo, "avg_rank"]))
                per = g.groupby("dataset")[[m for m in boards]].mean()
                for ds, row in per.iterrows():
                    for m, v in row.items():
                        mlflow.log_metric(f"{m}__{ds}", float(v))
        return parent.info.run_id
