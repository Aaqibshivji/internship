"""Learning curves for every algorithm on a few datasets (Stage 5).

For each (dataset, algorithm) the hyper-parameters are FIXED to the configuration that the nested-CV benchmark chose most
often (mode of `best_params` in raw_results.csv), so a curve shows the effect of training-set size alone, not of re-tuning.
Protocol: stratified outer K-fold; inside each training fold the first m rows of a shuffled copy (class-stratified) are used
to fit the model; train and validation accuracy are recorded for every m."""
import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split

from .algorithms import get_algorithm

DEFAULT_FRACTIONS = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


def modal_params(raw, dataset, algorithm):
    """Most frequent best_params dict for this pair in the benchmark ({} if unavailable)."""
    if raw is None or "best_params" not in raw:
        return {}
    d = raw[(raw.dataset == dataset) & (raw.algorithm == algorithm)]
    if d.empty:
        return {}
    return json.loads(d.best_params.value_counts().index[0])


def _build(aname, params, seed, n_fit, n_features):
    est, _ = get_algorithm(aname, seed, n_fit, n_features)
    p = dict(params)
    if "clf__n_neighbors" in p:                     # k cannot exceed the number of training rows
        p["clf__n_neighbors"] = int(min(p["clf__n_neighbors"], n_fit))
    return est.set_params(**p)


def _subsample(y_tr, frac, seed):
    if frac >= 1.0:
        return np.arange(len(y_tr))
    idx, _ = train_test_split(np.arange(len(y_tr)), train_size=frac, stratify=y_tr, random_state=seed)
    return np.sort(idx)


def curve_one(dname, X, y, aname, params, fractions, n_splits, seed):
    warnings.simplefilter("ignore")
    rows = []
    for fold, (tr, te) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y)):
        for frac in fractions:
            try:
                sub = tr[_subsample(y[tr], frac, seed + fold)]
                est = _build(aname, params, seed, len(sub), X.shape[1]).fit(X[sub], y[sub])
                rows.append(dict(dataset=dname, algorithm=aname, fold=fold, fraction=frac, n_train=len(sub),
                                 train_acc=float((est.predict(X[sub]) == y[sub]).mean()),
                                 val_acc=float((est.predict(X[te]) == y[te]).mean())))
            except ValueError:                       # e.g. a subsample missing a class: skip that point
                continue
    return rows


def run_learning_curves(data, datasets, algorithms, raw=None, fractions=DEFAULT_FRACTIONS, n_splits=5, seed=42, n_jobs=-1):
    jobs = [(d, a) for d in datasets for a in algorithms]
    out = Parallel(n_jobs=n_jobs)(delayed(curve_one)(d, *data[d], a, modal_params(raw, d, a), fractions, n_splits, seed)
                                  for d, a in jobs)
    return pd.DataFrame([r for rows in out for r in rows])


def summarize_curves(curves, gap_thr=0.08, gain_thr=0.005, tol=0.01):
    """One row per (dataset, algorithm): validation accuracy at the smallest and full size, train-validation gap at full
    size, gain over the last step, the smallest size within `tol` of the final accuracy, and a rule-based diagnosis."""
    rows = []
    for (d, a), g in curves.groupby(["dataset", "algorithm"]):
        m = g.groupby("fraction")[["n_train", "train_acc", "val_acc"]].mean().sort_index()
        last, prev = m.iloc[-1], m.iloc[-2]
        reach = m.index[(m.val_acc >= last.val_acc - tol).to_numpy()][0]
        rows.append(dict(dataset=d, algorithm=a, val_small=m.val_acc.iloc[0], val_full=last.val_acc,
                         train_full=last.train_acc, gap=last.train_acc - last.val_acc,
                         gain_last_step=last.val_acc - prev.val_acc, frac_within_1pt=reach,
                         n_train_full=int(last.n_train)))
    S = pd.DataFrame(rows)
    best = S.groupby("dataset").val_full.transform("max")
    S["diagnosis"] = [diagnose(r.gap, r.gain_last_step, b - r.val_full, gap_thr, gain_thr) for r, b in zip(S.itertuples(), best)]
    return S


def diagnose(gap, gain, behind_best, gap_thr=0.08, gain_thr=0.005, bias_thr=0.05):
    if gap > gap_thr:
        return "high variance, still improving (more data helps)" if gain > gain_thr else "high variance, plateaued (regularise or simplify)"
    if behind_best > bias_thr:
        return "high bias (underfits vs the best model: needs a more flexible model)"
    return "still improving" if gain > gain_thr else "converged, well matched"


def plot_curves(curves, dataset, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = curves[curves.dataset == dataset]
    algos = sorted(d.algorithm.unique())
    ncol = 5
    nrow = int(np.ceil(len(algos) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.9 * nrow), sharey=True, squeeze=False)
    for ax, a in zip(axes.ravel(), algos):
        g = d[d.algorithm == a].groupby("fraction")[["train_acc", "val_acc"]].agg(["mean", "std"])
        xs = d[d.algorithm == a].groupby("fraction").n_train.mean().to_numpy()      # folds differ by +-1 row
        for col, c, lab in [("train_acc", "tab:blue", "train"), ("val_acc", "tab:red", "validation")]:
            mu, sd = g[col]["mean"], g[col]["std"].fillna(0)
            ax.plot(xs, mu, "o-", ms=3, color=c, label=lab)
            ax.fill_between(xs, mu - sd, mu + sd, color=c, alpha=0.15)
        ax.set_title(a, fontsize=9)
        ax.set_xlabel("training rows", fontsize=8)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(algos):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("accuracy")
    axes[0, 0].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Learning curves on {dataset} (hyper-parameters fixed to the benchmark's most frequent choice)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
