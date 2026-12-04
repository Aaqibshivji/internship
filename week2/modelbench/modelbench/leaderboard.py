"""Leaderboard logic (no Streamlit imports, so it is unit-testable): load results, filter, rank, confidence intervals."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

METRICS = ["accuracy", "f1_macro", "pr_auc", "log_loss", "ece", "tune_time_s", "fit_time_s", "predict_ms_per_1000"]
LOWER_BETTER = {"log_loss", "ece", "tune_time_s", "fit_time_s", "predict_ms_per_1000"}
LABELS = {"accuracy": "Accuracy", "f1_macro": "Macro-F1", "pr_auc": "PR-AUC", "log_loss": "Log-loss",
          "ece": "Calibration error (ECE)", "tune_time_s": "Tuning time (s)", "fit_time_s": "Training time (s)",
          "predict_ms_per_1000": "Inference (ms per 1000 rows)"}


def higher_is_better(metric):
    return metric not in LOWER_BETTER


def load_raw(path):
    return pd.read_csv(path)


def _filter(raw, datasets=None, algorithms=None):
    d = raw
    if datasets:
        d = d[d.dataset.isin(datasets)]
    if algorithms:
        d = d[d.algorithm.isin(algorithms)]
    return d


def dataset_means(raw, metric, datasets=None, algorithms=None):
    """datasets x algorithms table of mean-over-outer-folds scores."""
    return _filter(raw, datasets, algorithms).groupby(["dataset", "algorithm"])[metric].mean().unstack("algorithm")


def leaderboard(raw, metric, datasets=None, algorithms=None):
    """One row per algorithm: average rank over the selected datasets (direction-aware), mean score, spread, wins, speed."""
    P = dataset_means(raw, metric, datasets, algorithms)
    if P.empty:
        return pd.DataFrame()
    hib = higher_is_better(metric)
    R = P.rank(axis=1, ascending=not hib, method="average")
    best = P.max(axis=1) if hib else P.min(axis=1)
    wins = (P.sub(best, axis=0).abs() < 1e-12).sum()
    sub = _filter(raw, datasets, algorithms)
    speed = sub.groupby("algorithm")[["fit_time_s", "predict_ms_per_1000"]].mean()
    out = pd.DataFrame({"avg_rank": R.mean(), "mean_score": P.mean(), "std_across_datasets": P.std(),
                        "wins": wins, "datasets": P.notna().sum()}).join(speed)
    out = out.sort_values("avg_rank").reset_index().rename(columns={"index": "algorithm"})
    out.insert(0, "#", np.arange(1, len(out) + 1))
    return out


def fold_ci(raw, dataset, metric, algorithms=None, level=0.95):
    """Mean and t-interval over the outer folds of one dataset."""
    d = _filter(raw, [dataset], algorithms)
    rows = []
    for a, g in d.groupby("algorithm"):
        v = g[metric].to_numpy(float)
        m = v.mean()
        h = 0.0 if len(v) < 2 else sps.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        rows.append(dict(algorithm=a, mean=m, low=m - h, high=m + h, n_folds=len(v)))
    return pd.DataFrame(rows).sort_values("mean", ascending=not higher_is_better(metric)).reset_index(drop=True)


def report_section(md_text, metric):
    """Extract the '## <metric> ...' block from stats_report.md."""
    m = re.search(rf"^## {re.escape(metric)}\b.*?(?=^## |\Z)", md_text, re.S | re.M)
    return m.group(0).strip() if m else ""


def split_markdown_images(md_text):
    """Split markdown into [('text', str) | ('image', filename)] so a UI can render local images."""
    parts, last = [], 0
    for m in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", md_text):
        parts.append(("text", md_text[last:m.start()]))
        parts.append(("image", m.group(1)))
        last = m.end()
    parts.append(("text", md_text[last:]))
    return [p for p in parts if p[1].strip()]


def available_files(root):
    root = Path(root)
    return {"raw": root / "results" / "raw_results.csv", "meta": root / "results" / "run_metadata.json",
            "stats": root / "results" / "stats", "stage3": root / "results" / "stage3", "stage5": root / "results" / "stage5"}
