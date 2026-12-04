"""Benchmark runner: NESTED cross-validation, per-dataset search spaces, fixed tuning budget.

For every (dataset, algorithm) pair:
  outer loop  : RepeatedStratifiedKFold  -> unbiased performance estimate (identical splits for all algorithms)
  inner loop  : RandomizedSearchCV (budget configs, stratified k-fold) on the OUTER-TRAIN part only
  evaluation  : the refit best model is scored on the untouched OUTER-TEST fold
Results are streamed to a tidy CSV (one row per outer fold) so long runs can be resumed."""
import json
import os
import platform
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold, RandomizedSearchCV, StratifiedKFold

from .algorithms import ALGORITHM_NAMES, get_algorithm
from .datasets import load_datasets
from .metrics import compute_metrics

QUICK = {"datasets": ["iris", "wine", "moons"], "outer_splits": 3, "budget": 3}


def run_pair(dname, X, y, aname, cfg):
    warnings.simplefilter("ignore")
    outer = RepeatedStratifiedKFold(n_splits=cfg["outer_splits"], n_repeats=cfg["outer_repeats"],
                                    random_state=cfg["seed"])
    rows = []
    for fold, (tr, te) in enumerate(outer.split(X, y)):
        est, space = get_algorithm(aname, cfg["seed"], len(tr), X.shape[1])
        inner = StratifiedKFold(cfg["inner_splits"], shuffle=True, random_state=cfg["seed"] + fold)
        search = RandomizedSearchCV(est, space, n_iter=cfg["budget"], cv=inner, scoring=cfg["tuning_metric"],
                                    random_state=cfg["seed"] + fold, refit=True, n_jobs=1)
        t0 = time.perf_counter()
        search.fit(X[tr], y[tr])
        tune_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = search.best_estimator_.predict_proba(X[te])
        predict_ms_per_1000 = 1000 * (time.perf_counter() - t0) / len(te) * 1000
        m = compute_metrics(y[te], proba, search.best_estimator_.classes_)
        rows.append(dict(dataset=dname, algorithm=aname, fold=fold, n_train=len(tr), n_test=len(te),
                         **m, tune_time_s=tune_time, fit_time_s=float(search.refit_time_),
                         predict_ms_per_1000=predict_ms_per_1000,
                         best_params=json.dumps(search.best_params_, default=str)))
    return rows


def run_benchmark(cfg, out_path="results/raw_results.csv", n_jobs=-1, resume=True, quick=False):
    cfg = dict(cfg)
    if quick:
        cfg.update({k: v for k, v in QUICK.items() if k != "datasets"})
        cfg["datasets"] = QUICK["datasets"]
    data = load_datasets()
    names = list(data) if cfg["datasets"] == "all" else list(cfg["datasets"])
    algos = ALGORITHM_NAMES if cfg["algorithms"] == "all" else list(cfg["algorithms"])
    expected = cfg["outer_splits"] * cfg["outer_repeats"]

    done = set()
    if resume and os.path.exists(out_path):
        old = pd.read_csv(out_path)
        counts = old.groupby(["dataset", "algorithm"]).size()
        done = {k for k, v in counts.items() if v == expected}
    todo = [(d, a) for d in names for a in algos if (d, a) not in done]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    print(f"{len(names)} datasets x {len(algos)} algorithms = {len(names) * len(algos)} pairs "
          f"({len(done)} already done, {len(todo)} to run); nested CV {cfg['outer_splits']}x{cfg['outer_repeats']} outer, "
          f"{cfg['inner_splits']} inner, budget {cfg['budget']} configs")

    meta = dict(config=cfg, started=datetime.now().isoformat(timespec="seconds"), python=platform.python_version(),
                sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__)
    with open(os.path.join(os.path.dirname(out_path) or ".", "run_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    t_start = time.time()
    gen = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
        delayed(run_pair)(d, *data[d], a, cfg) for d, a in todo)
    for i, rows in enumerate(gen, 1):
        pd.DataFrame(rows).to_csv(out_path, mode="a", header=not os.path.exists(out_path), index=False)
        r = pd.DataFrame(rows)
        print(f"[{i}/{len(todo)}] {rows[0]['dataset']:<18}{rows[0]['algorithm']:<22}"
              f"acc={r.accuracy.mean():.3f}  ece={r.ece.mean():.3f}  ({time.time() - t_start:.0f}s)")
    return out_path


def summarize(out_path):
    df = pd.read_csv(out_path)
    pd.set_option("display.width", 250)
    for metric in ["accuracy", "f1_macro", "pr_auc", "ece"]:
        print(f"\nMean {metric} (outer folds), datasets x algorithms")
        print(df.pivot_table(index="dataset", columns="algorithm", values=metric).round(3).to_string())
    print("\nMean tuning / refit / inference time per algorithm")
    print(df.groupby("algorithm")[["tune_time_s", "fit_time_s", "predict_ms_per_1000"]].mean().round(4).to_string())
