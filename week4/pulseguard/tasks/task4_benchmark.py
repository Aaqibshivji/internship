"""Task 4: 6 anomaly detectors on 5 labelled ADBench datasets."""
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

SEED, N_BOOT = 42, 500
URL = "https://raw.githubusercontent.com/Minqi824/ADBench/main/adbench/datasets/Classical/"
DATASETS = ["2_annthyroid", "6_cardio", "23_mammography", "31_satimage-2", "38_thyroid"]


def load(name):
    os.makedirs("data", exist_ok=True)
    path = f"data/{name}.npz"
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL + name + ".npz", path)
    d = np.load(path, allow_pickle=True)
    return StandardScaler().fit_transform(d["X"].astype(float)), d["y"].astype(int).ravel()


# Each detector returns one score per row; higher means more anomalous.
def zscore(X):
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    return (np.abs(X - med) / np.where(mad > 0, mad, 1)).mean(axis=1)


def knn(X):
    dist, _ = NearestNeighbors(n_neighbors=11).fit(X).kneighbors(X)
    return dist[:, -1]


def lof(X):
    return -LocalOutlierFactor(n_neighbors=35).fit(X).negative_outlier_factor_


def iforest(X, seed=SEED):
    return -IsolationForest(n_estimators=200, random_state=seed).fit(X).score_samples(X)


def ocsvm(X):
    rng = np.random.default_rng(SEED)
    fit = X[rng.choice(len(X), min(len(X), 4000), replace=False)]
    return -OneClassSVM(nu=0.1, gamma="scale").fit(fit).decision_function(X)


def pca_error(X):
    p = PCA(n_components=0.90).fit(X)
    return ((X - p.inverse_transform(p.transform(X))) ** 2).sum(axis=1)


DETECTORS = {"RobustZ (statistical)": zscore, "kNN (distance)": knn,
             "LOF (density)": lof, "IsolationForest": iforest,
             "OneClassSVM (boundary)": ocsvm, "PCA (reconstruction)": pca_error}


def p_at_k(y, s):
    k = y.sum()
    return y[np.argsort(s)[::-1][:k]].mean()


def evaluate(y, s):
    """Point estimate plus 95% bootstrap interval."""
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        boot.append((average_precision_score(y[i], s[i]), p_at_k(y[i], s[i])))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return average_precision_score(y, s), lo[0], hi[0], p_at_k(y, s), lo[1], hi[1]


def main():
    rows = []
    for ds in DATASETS:
        X, y = load(ds)
        print(f"{ds}: {X.shape[0]} rows, {X.shape[1]} features, {y.mean():.1%} anomalies", flush=True)
        for name, fn in DETECTORS.items():
            ap, al, ah, pk, pl, ph = evaluate(y, fn(X))
            rows.append({"dataset": ds, "detector": name,
                         "pr_auc": ap, "pr_low": al, "pr_high": ah,
                         "p_at_k": pk, "pk_low": pl, "pk_high": ph})
    res = pd.DataFrame(rows).round(3)
    res.to_csv("benchmark_results.csv", index=False)
    print("\n" + res.to_string(index=False))

    summary = res.groupby("detector")[["pr_auc", "p_at_k"]].mean()
    ranks = res.pivot(index="dataset", columns="detector", values="pr_auc").rank(axis=1, ascending=False)
    summary["mean_rank"] = ranks.mean()
    summary = summary.sort_values("mean_rank").round(3)
    summary.to_csv("benchmark_summary.csv")
    print("\n=== Summary (lower rank is better) ===\n" + summary.to_string())


if __name__ == "__main__":
    main()
