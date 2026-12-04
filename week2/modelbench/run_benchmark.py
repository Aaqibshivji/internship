"""ModelBench CLI.   python run_benchmark.py --quick        (3 small datasets, fast sanity run)
                    python run_benchmark.py                 (full benchmark from config.json, resumable)"""
import argparse
import json

from modelbench.runner import run_benchmark, summarize

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="results/raw_results.csv")
    ap.add_argument("--quick", action="store_true", help="3 small datasets, 3 outer folds, budget 3")
    ap.add_argument("--datasets", nargs="+", help="override dataset list")
    ap.add_argument("--algorithms", nargs="+", help="override algorithm list")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--fresh", action="store_true", help="ignore existing results (do not resume)")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    if a.datasets:
        cfg["datasets"] = a.datasets
    if a.algorithms:
        cfg["algorithms"] = a.algorithms
    out = run_benchmark(cfg, a.out, n_jobs=a.n_jobs, resume=not a.fresh, quick=a.quick and not a.datasets)
    summarize(out)
