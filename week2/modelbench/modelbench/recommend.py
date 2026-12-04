"""Algorithm recommender (Stage 5).

Given dataset characteristics (rows, features, number of classes, minority-class share, share of categorical features),
suggest which algorithm family to try first.  The justification is the project's OWN benchmark: the query is placed among the
benchmark datasets in a standardised meta-feature space, the k nearest datasets vote with their per-dataset ranks, and the
output lists those neighbours and the ranks that produced the recommendation.

Honest scope: the benchmark has 13 datasets, all numeric.  `leave_one_out` measures how much this recommender helps over
simply always choosing the overall winner."""
import numpy as np
import pandas as pd

FAMILY = {"LogReg_sklearn": "linear", "LogReg_scratch": "linear", "CART_scratch": "single tree",
          "DecisionTree_sklearn": "single tree", "KNN": "instance-based", "SVM_RBF": "kernel (SVM)",
          "NaiveBayes": "probabilistic (Naive Bayes)", "RandomForest": "tree ensemble", "HistGB": "tree ensemble (boosting)",
          "MLP": "neural network"}
SCRATCH = {"LogReg_scratch", "CART_scratch"}
META = ["log_n", "log_d", "minority_share", "n_classes"]


def meta_features(X, y):
    """Characteristics of a dataset (X: rows x features, y: labels)."""
    _, counts = np.unique(y, return_counts=True)
    return dict(n_samples=int(X.shape[0]), n_features=int(X.shape[1]), n_classes=int(len(counts)),
                minority_share=float(counts.min() / counts.sum()), pct_categorical=0.0)


def benchmark_meta(data):
    """Meta-feature table of the benchmark datasets (dict name -> (X, y))."""
    return pd.DataFrame({k: meta_features(*v) for k, v in data.items()}).T.astype(float)


def _space(M):
    """Map raw characteristics to the comparison space (log scale for sizes)."""
    return pd.DataFrame({"log_n": np.log10(M["n_samples"].astype(float)), "log_d": np.log10(M["n_features"].astype(float)),
                         "minority_share": M["minority_share"].astype(float), "n_classes": np.log2(M["n_classes"].astype(float))},
                        index=M.index)[META]


def _ranks(raw, metric, algos):
    P = raw[raw.algorithm.isin(algos)].groupby(["dataset", "algorithm"])[metric].mean().unstack("algorithm")
    lower = metric in {"log_loss", "ece", "tune_time_s", "fit_time_s", "predict_ms_per_1000"}
    return P, P.rank(axis=1, ascending=lower, method="average")


def recommend(raw, meta, query, metric="accuracy", k=3, include_scratch=False, exclude_dataset=None):
    """Return dict(table, neighbours, top, family, text).  `query` has n_samples, n_features, n_classes, minority_share."""
    algos = [a for a in sorted(raw.algorithm.unique()) if include_scratch or a not in SCRATCH]
    P, R = _ranks(raw, metric, algos)
    names = [d for d in P.index if d != exclude_dataset and d in meta.index]
    S = _space(meta.loc[names])
    q = _space(pd.DataFrame([query], index=["query"]))
    sd = S.std(ddof=0).replace(0, 1.0)
    dist = (((S - q.iloc[0]) / sd) ** 2).sum(axis=1) ** 0.5
    near = dist.sort_values().head(min(k, len(dist)))
    w = 1.0 / (near + 0.25)
    score = (R.loc[near.index].mul(w, axis=0).sum() / w.sum()).sort_values()
    table = pd.DataFrame({"algorithm": score.index, "family": [FAMILY.get(a, "other") for a in score.index], "weighted_avg_rank": score.values})
    table.insert(0, "#", np.arange(1, len(table) + 1))
    nb = pd.DataFrame({"dataset": near.index, "distance": near.values,
                       "best_there": [P.loc[d].idxmax() if metric not in {"log_loss", "ece"} else P.loc[d].idxmin() for d in near.index]})
    top = table.algorithm.iloc[0]
    notes = []
    if query.get("pct_categorical", 0) > 0:
        notes.append("The benchmark has only numeric features, so there is no evidence about categorical data: one-hot encode "
                     "and treat the advice as a starting point (tree ensembles usually cope well).")
    if query["n_samples"] < 200:
        notes.append("Very small dataset: cross-validation estimates are noisy and rank differences are unreliable.")
    if query["minority_share"] < 0.2:
        notes.append("Imbalanced: the benchmark's rankings use accuracy; also check PR-AUC, calibration and the decision threshold (Stage 3).")
    ev = "; ".join(f"{d}: best was {b}, {top} ranked {R.loc[d, top]:.1f}" for d, b in zip(nb.dataset, nb.best_there))
    family = FAMILY.get(top, "other")
    text = (f"Try **{top}** first ({family}), then {' and '.join(table.algorithm.iloc[1:3])}. "
            f"Evidence: on the {len(near)} most similar benchmark datasets ({ev}).")
    return dict(table=table, neighbours=nb, top=top, family=family, text=text, notes=notes)


def leave_one_out(raw, meta, metric="accuracy", ks=(1, 3, 5), include_scratch=False):
    """For each benchmark dataset, recommend from the OTHER datasets and score the recommendation on the held-out one.
    Reports mean rank of the recommended algorithm, mean regret to the best algorithm, and how often it is in the top 3,
    next to the baseline 'always pick the overall best by mean rank on the other datasets'."""
    algos = [a for a in sorted(raw.algorithm.unique()) if include_scratch or a not in SCRATCH]
    P, R = _ranks(raw, metric, algos)
    hib = metric not in {"log_loss", "ece", "tune_time_s", "fit_time_s", "predict_ms_per_1000"}
    rows = []
    for d in P.index:
        others = [x for x in P.index if x != d]
        q = meta.loc[d].to_dict()
        picks = {f"kNN meta-features (k={k})": recommend(raw, meta, q, metric, k, include_scratch, exclude_dataset=d)["top"] for k in ks}
        picks["always overall best"] = R.loc[others].mean().idxmin()
        picks["random (expected)"] = None
        best = P.loc[d].max() if hib else P.loc[d].min()
        for name, a in picks.items():
            if a is None:
                rows.append(dict(dataset=d, method=name, rank=R.loc[d].mean(), regret=abs(best - P.loc[d].mean()),
                                 top3=float((R.loc[d] <= 3).mean())))
            else:
                rows.append(dict(dataset=d, method=name, rank=R.loc[d, a], regret=abs(best - P.loc[d, a]), top3=float(R.loc[d, a] <= 3)))
    L = pd.DataFrame(rows)
    return L, L.groupby("method").agg(mean_rank=("rank", "mean"), mean_regret=("regret", "mean"), in_top3=("top3", "mean")).reset_index()
