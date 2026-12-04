"""Log results to MLflow:   python log_to_mlflow.py     then     mlflow ui --backend-store-uri sqlite:///mlflow.db"""
import argparse

from modelbench.tracking import log_results

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    ap.add_argument("--experiment", default="ModelBench")
    a = ap.parse_args()
    rid = log_results(a.results_dir, a.tracking_uri, a.experiment)
    print(f"Logged run {rid}.\nView it:  mlflow ui --backend-store-uri {a.tracking_uri}   (then open http://127.0.0.1:5000)")
