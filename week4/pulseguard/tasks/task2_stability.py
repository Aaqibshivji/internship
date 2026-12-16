"""Task 2: cluster stability across 50 bootstrap samples (simulated customer data)."""
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

SEED, N_BOOT, BOOT_SIZE, EVAL_SIZE = 42, 50, 4000, 3000
FEATURES = ["monthly_spend", "txn_per_month", "avg_basket",
            "days_since_last", "online_share", "night_share"]
SKEWED = FEATURES[:4]


def make_customers(n=120_000):
    rng = np.random.default_rng(SEED)
    # weight, txns, basket, recency (days), online share, night share
    profiles = [(.35, 8, 25, 10, .25, .05), (.25, 3, 30, 45, .30, .08),
                (.18, 25, 20, 4, .85, .15), (.12, 6, 180, 20, .55, .07),
                (.10, 12, 35, 8, .80, .60)]
    seg = rng.choice(len(profiles), n, p=[p[0] for p in profiles])
    p = np.array(profiles)[seg]
    txn = p[:, 1] * rng.lognormal(0, .35, n)
    basket = p[:, 2] * rng.lognormal(0, .35, n)
    return pd.DataFrame({
        "customer_id": np.arange(n),
        "monthly_spend": txn * basket * rng.lognormal(0, .15, n),
        "txn_per_month": txn,
        "avg_basket": basket,
        "days_since_last": p[:, 3] * rng.lognormal(0, .5, n),
        "online_share": np.clip(p[:, 4] + rng.normal(0, .12, n), 0, 1),
        "night_share": np.clip(p[:, 5] + rng.normal(0, .07, n), 0, 1),
    })


def preprocess(df):
    X = df[FEATURES].copy()
    X[SKEWED] = np.log1p(X[SKEWED])
    return StandardScaler().fit_transform(X)


def main():
    df = make_customers()
    df.to_csv("customers.csv", index=False)
    X = preprocess(df)
    rng = np.random.default_rng(SEED)
    ev = X[rng.choice(len(X), EVAL_SIZE, replace=False)]

    ks, sizes = range(2, 9), [50, 100, 200]
    runs = {(m, k): [] for m in ("kmeans", "gmm", "hierarchical") for k in ks}
    runs.update({("hdbscan", s): [] for s in sizes})

    for b in range(N_BOOT):
        S = X[rng.integers(0, len(X), BOOT_SIZE)]  # sample with replacement

        def extend(labels):  # assign evaluation rows via nearest sampled row
            return KNeighborsClassifier(1).fit(S, labels).predict(ev)

        tree = linkage(S, method="ward")
        for k in ks:
            runs["kmeans", k].append(KMeans(k, n_init=5, random_state=b).fit(S).predict(ev))
            runs["gmm", k].append(GaussianMixture(k, n_init=2, random_state=b).fit(S).predict(ev))
            runs["hierarchical", k].append(extend(fcluster(tree, k, criterion="maxclust")))
        for s in sizes:
            runs["hdbscan", s].append(extend(HDBSCAN(min_cluster_size=s, copy=True).fit_predict(S)))
        if (b + 1) % 10 == 0:
            print(f"bootstrap {b + 1}/{N_BOOT} done", flush=True)

    rows = []
    for (method, param), labels in runs.items():
        ari = [adjusted_rand_score(a, b) for a, b in combinations(labels, 2)]
        sil, dbi, found, noise = [], [], [], []
        for lab in labels[:10]:
            keep = lab != -1  # HDBSCAN marks noise as -1
            n_found = len(np.unique(lab[keep]))
            found.append(n_found)
            noise.append(1 - keep.mean())
            if n_found > 1:
                sil.append(silhouette_score(ev[keep], lab[keep]))
                dbi.append(davies_bouldin_score(ev[keep], lab[keep]))
        rows.append({
            "method": method, "k_or_min_size": param,
            "clusters": np.median(found),
            "ari_mean": np.mean(ari), "ari_p5": np.percentile(ari, 5),
            "silhouette": np.mean(sil) if sil else np.nan,
            "davies_bouldin": np.mean(dbi) if dbi else np.nan,
            "noise": np.mean(noise),
        })
    res = pd.DataFrame(rows).round(3)
    res.to_csv("stability_results.csv", index=False)
    print(res.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method in ("kmeans", "gmm", "hierarchical"):
        r = res[res.method == method]
        axes[0].plot(r.k_or_min_size, r.ari_mean, marker="o", label=method)
        axes[1].plot(r.k_or_min_size, r.silhouette, marker="o", label=method)
    for ax, title in zip(axes, ["Stability (mean ARI)", "Silhouette"]):
        ax.set(title=title, xlabel="k")
        ax.legend()
    fig.tight_layout()
    fig.savefig("stability_plot.png", dpi=150)


if __name__ == "__main__":
    main()
