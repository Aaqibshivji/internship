"""
Week 2 - Task 6: Statistical comparison of algorithms over multiple datasets (Demsar, 2006)

  9 algorithms  x  13 datasets  x  repeated stratified 5-fold CV (3 repeats = 15 folds, identical splits
  for every algorithm on a dataset, so comparisons are paired).

Statistics
  1. Per-dataset score = mean over the 15 folds.  Rank algorithms within each dataset (1 = best).
  2. Friedman test (+ Iman-Davenport correction): is there ANY difference among the algorithms?
  3. Post-hoc, only if (2) is significant:
       - Nemenyi critical difference (CD) + critical-difference diagram
       - Pairwise Wilcoxon signed-rank tests with Holm correction (more powerful, recommended)
  4. Bootstrap 95% confidence intervals (resampling datasets) for each algorithm's mean rank.

Hyper-parameters are FIXED sensible defaults here (tuning with nested CV comes in the ModelBench project).

Run:  python task6_statistical_comparison.py            (a few minutes; uses all CPU cores)
Needs: numpy, scipy, pandas, scikit-learn, joblib, matplotlib (optional)
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.datasets import (load_breast_cancer, load_digits, load_iris, load_wine,
                              make_circles, make_classification, make_moons)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ALPHA = 0.05
N_SPLITS, N_REPEATS = 5, 3
PRIMARY_METRIC = "accuracy"
SECONDARY_METRIC = "f1_macro"
N_BOOT = 5000


# ============================================================ datasets (13)
def load_datasets():
    rng = np.random.default_rng(0)
    D = {}
    for name, loader in [("iris", load_iris), ("wine", load_wine),
                         ("breast_cancer", load_breast_cancer), ("digits", load_digits)]:
        D[name] = loader(return_X_y=True)
    D["linear_easy"] = make_classification(1000, 10, n_informative=5, class_sep=1.5, random_state=1)
    D["noisy_linear"] = make_classification(1500, 15, n_informative=6, flip_y=0.15, class_sep=0.8, random_state=2)
    D["moons"] = make_moons(1000, noise=0.25, random_state=3)
    D["circles"] = make_circles(1000, noise=0.15, factor=0.5, random_state=4)
    D["many_irrelevant"] = make_classification(800, 60, n_informative=5, n_redundant=0, class_sep=1.0, random_state=5)
    D["imbalanced_70_30"] = make_classification(2000, 12, n_informative=5, weights=[0.7, 0.3], flip_y=0.03, random_state=6)
    D["multiclass_5"] = make_classification(1500, 15, n_informative=8, n_classes=5, n_clusters_per_class=1, random_state=7)
    Xx = rng.normal(size=(1000, 8))
    D["xor_8d"] = (Xx, (Xx[:, 0] * Xx[:, 1] > 0).astype(int))      # 2 informative dims, pure interaction
    D["small_n"] = make_classification(120, 20, n_informative=6, class_sep=1.0, random_state=9)
    return D


# ============================================================ algorithms (9)
def get_algorithms():
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "LDA": LinearDiscriminantAnalysis(),
        "NaiveBayes": GaussianNB(),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "SVM_RBF": make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale")),
        "DecisionTree": DecisionTreeClassifier(random_state=0),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=0),
        "HistGB": HistGradientBoostingClassifier(random_state=0),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier((64,), max_iter=600, random_state=0)),
    }


def run_one(dname, X, y, aname, model):
    warnings.simplefilter("ignore")
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)   # same splits for all algos
    r = cross_validate(clone(model), X, y, cv=cv, scoring=[PRIMARY_METRIC, SECONDARY_METRIC], n_jobs=1)
    return dname, aname, r[f"test_{PRIMARY_METRIC}"].mean(), r[f"test_{SECONDARY_METRIC}"].mean(), r["fit_time"].mean()


# ============================================================ statistics helpers
def rank_matrix(S):
    """S: datasets x algos scores (higher = better) -> ranks (1 = best, ties averaged)."""
    return np.vstack([stats.rankdata(-row) for row in S])


def friedman_iman_davenport(R):
    N, k = R.shape
    mean_r = R.mean(0)
    chi2 = 12 * N / (k * (k + 1)) * (np.sum(mean_r ** 2) - k * (k + 1) ** 2 / 4)
    p_chi2 = stats.chi2.sf(chi2, k - 1)
    F = (N - 1) * chi2 / (N * (k - 1) - chi2)
    p_F = stats.f.sf(F, k - 1, (k - 1) * (N - 1))
    return chi2, p_chi2, F, p_F


def nemenyi_cd(k, N, alpha=ALPHA):
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return q * np.sqrt(k * (k + 1) / (6 * N)), q


def holm(pvals):
    p = np.asarray(pvals)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def wilcoxon_p(a, b):
    if np.allclose(a, b):
        return 1.0
    return stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue


def bootstrap_rank_ci(R, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    N = R.shape[0]
    boots = np.array([R[rng.integers(0, N, N)].mean(0) for _ in range(n_boot)])
    return np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)


def cliques(sorted_ranks, cd):
    """Maximal groups of consecutive algorithms whose rank spread is < CD (not significantly different)."""
    groups = []
    for i in range(len(sorted_ranks)):
        j = i
        while j + 1 < len(sorted_ranks) and sorted_ranks[j + 1] - sorted_ranks[i] < cd:
            j += 1
        if j > i and not any(g[0] <= i and g[1] >= j for g in groups):
            groups.append((i, j))
    return groups


# ============================================================ plots
def cd_diagram(names, ranks, cd, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(names)
    order = np.argsort(ranks)
    nm = [names[i] for i in order]
    rk = np.array(ranks)[order]
    half = (k + 1) // 2
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot([1, k], [0, 0], "k-", lw=1.2)
    for t in range(1, k + 1):
        ax.plot([t, t], [0, 0.12], "k-", lw=1)
        ax.text(t, 0.17, str(t), ha="center", va="bottom", fontsize=8, color="grey")
    for i in range(half):                                   # best half -> labels on the left
        h = 0.7 + 0.45 * i
        ax.plot([rk[i], rk[i], 0.55], [0, h, h], "k-", lw=0.9)
        ax.text(0.5, h, f"{nm[i]} ({rk[i]:.2f})", ha="right", va="center", fontsize=9)
    for j, i in enumerate(range(k - 1, half - 1, -1)):      # worst half -> labels on the right
        h = 0.7 + 0.45 * j
        ax.plot([rk[i], rk[i], k + 0.45], [0, h, h], "k-", lw=0.9)
        ax.text(k + 0.5, h, f"{nm[i]} ({rk[i]:.2f})", ha="left", va="center", fontsize=9)
    groups = cliques(rk, cd)
    for c, (a, b) in enumerate(groups):
        y = -0.3 - 0.22 * c
        ax.plot([rk[a] - 0.05, rk[b] + 0.05], [y, y], "-", lw=4, color="#444", solid_capstyle="round")
    top = 0.7 + 0.45 * (half - 1) + 0.9
    ax.plot([1, 1 + cd], [top, top], "r-", lw=2)
    ax.text(1 + cd / 2, top + 0.12, f"CD = {cd:.2f}", ha="center", color="r", fontsize=9)
    ax.set_xlim(-3.2, k + 3.7)
    ax.set_ylim(-0.3 - 0.22 * max(len(groups), 1) - 0.2, top + 0.6)
    ax.axis("off")
    ax.set_title(title + "\n(average rank, 1 = best; thick bars join algorithms NOT significantly different)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def rank_heatmap(R, datasets, algos, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 6.5))
    im = ax.imshow(R, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(algos)))
    ax.set_xticklabels(algos, rotation=40, ha="right")
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels(datasets)
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            ax.text(j, i, f"{R[i, j]:.1f}", ha="center", va="center", fontsize=7)
    ax.set_title("Rank of each algorithm on each dataset (1 = best)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================ analysis
def analyse(S, datasets, algos, metric, full=True):
    N, k = S.shape
    R = rank_matrix(S)
    mean_r = R.mean(0)
    chi2, p_chi2, F, p_F = friedman_iman_davenport(R)
    cd, q = nemenyi_cd(k, N)
    print(f"\n{'#' * 100}\nMETRIC: {metric}   ({N} datasets, {k} algorithms)\n{'#' * 100}")
    print(f"Friedman chi2 = {chi2:.2f} (p = {p_chi2:.2e});  Iman-Davenport F({k - 1},{(k - 1) * (N - 1)}) = {F:.2f} (p = {p_F:.2e})")
    print("-> " + ("REJECT H0: the algorithms do not all perform equally. Post-hoc tests are justified."
                   if p_F < ALPHA else "Cannot reject H0: no evidence that the algorithms differ. Stop here."))
    lo, hi = bootstrap_rank_ci(R)
    best = int(np.argmin(mean_r))
    wins = [(S[:, j] == S.max(1)).sum() for j in range(k)]
    order = np.argsort(mean_r)
    tbl = pd.DataFrame({"algorithm": [algos[j] for j in order],
                        "avg_rank": mean_r[order].round(2),
                        "rank_95%CI": [f"[{lo[j]:.2f}, {hi[j]:.2f}]" for j in order],
                        "mean_score": S.mean(0)[order].round(4),
                        "wins": [wins[j] for j in order]})
    print("\nAVERAGE RANKS (bootstrap CI over datasets)")
    print(tbl.to_string(index=False))
    if not full:
        return R, mean_r, cd
    print(f"\nNemenyi critical difference (alpha = {ALPHA}): CD = {cd:.3f}  (q_alpha = {q:.3f})")
    print("Two algorithms differ significantly (Nemenyi) if their average ranks differ by more than CD.")
    srt = mean_r[order]
    for a, b in cliques(srt, cd):
        print("  not significantly different: " + ", ".join(algos[order[i]] for i in range(a, b + 1)))

    # Wilcoxon + Holm: all pairs
    pairs = list(itertools.combinations(range(k), 2))
    raw = np.array([wilcoxon_p(S[:, i], S[:, j]) for i, j in pairs])
    adj = holm(raw)
    min_p = 2 / 2 ** N
    print(f"\nPAIRWISE WILCOXON SIGNED-RANK + HOLM ({len(pairs)} comparisons)")
    print(f"  smallest possible raw p with N = {N} datasets is {min_p:.5f}; after Holm it can only be < {ALPHA} "
          f"when the same algorithm wins on (almost) every dataset.")
    sig = [(pairs[n], adj[n], raw[n]) for n in range(len(pairs)) if adj[n] < ALPHA]
    if sig:
        print("  Significant pairs (Holm-adjusted p < 0.05):")
        for (i, j), pa, pr in sorted(sig, key=lambda t: t[1]):
            w, l = (i, j) if S[:, i].mean() > S[:, j].mean() else (j, i)
            print(f"    {algos[w]:<13} > {algos[l]:<13} adj p = {pa:.4f}  (raw {pr:.4f}); mean diff = "
                  f"{(S[:, w] - S[:, l]).mean():+.4f}; wins {int((S[:, w] > S[:, l]).sum())}/{N}")
    else:
        print("  No pair is significant after Holm correction.")

    print(f"\nBEST ALGORITHM ({algos[best]}) vs EACH OTHER (Holm over {k - 1} comparisons)")
    others = [j for j in range(k) if j != best]
    pv = np.array([wilcoxon_p(S[:, best], S[:, j]) for j in others])
    pa = holm(pv)
    print(f"{'vs':<14}{'mean diff':>10}{'W/T/L':>10}{'raw p':>10}{'Holm p':>10}  significant?")
    for n_, j in enumerate(others):
        d = S[:, best] - S[:, j]
        print(f"{algos[j]:<14}{d.mean():>+10.4f}{f'{(d > 1e-12).sum()}/{(abs(d) <= 1e-12).sum()}/{(d < -1e-12).sum()}':>10}"
              f"{pv[n_]:>10.4f}{pa[n_]:>10.4f}  {'YES' if pa[n_] < ALPHA else 'no'}")
    return R, mean_r, cd


def main():
    D = load_datasets()
    algos = get_algorithms()
    print(f"{len(algos)} algorithms x {len(D)} datasets x {N_SPLITS}x{N_REPEATS} repeated stratified CV "
          f"= {len(algos) * len(D) * N_SPLITS * N_REPEATS} model fits\n")
    info = pd.DataFrame([dict(dataset=n, rows=len(y), features=X.shape[1], classes=len(np.unique(y)),
                              majority_class=f"{np.bincount(y).max() / len(y):.2f}") for n, (X, y) in D.items()])
    print(info.to_string(index=False))

    jobs = [delayed(run_one)(dn, X, y, an, m) for dn, (X, y) in D.items() for an, m in algos.items()]
    print("\nRunning (parallel)...")
    out = Parallel(n_jobs=-1, verbose=0)(jobs)

    dnames, anames = list(D), list(algos)
    S1 = np.zeros((len(dnames), len(anames)))
    S2 = np.zeros_like(S1)
    T = np.zeros_like(S1)
    for dn, an, a, f, t in out:
        i, j = dnames.index(dn), anames.index(an)
        S1[i, j], S2[i, j], T[i, j] = a, f, t

    pd.set_option("display.width", 250)
    df1 = pd.DataFrame(S1, index=dnames, columns=anames)
    print(f"\nMEAN {PRIMARY_METRIC.upper()} PER DATASET (mean over {N_SPLITS * N_REPEATS} folds)")
    print(df1.round(3).to_string())
    df1.to_csv(f"task6_scores_{PRIMARY_METRIC}.csv")
    pd.DataFrame(S2, index=dnames, columns=anames).to_csv(f"task6_scores_{SECONDARY_METRIC}.csv")
    print("\nMean fit time per fold (seconds): " + ", ".join(f"{a}={T[:, j].mean():.3f}" for j, a in enumerate(anames)))

    R, mean_r, cd = analyse(S1, dnames, anames, PRIMARY_METRIC, full=True)
    analyse(S2, dnames, anames, SECONDARY_METRIC, full=False)

    print("""
LIMITATIONS TO STATE IN THE REPORT
 * Multiple comparisons: 36 pairwise tests; Holm controls the family-wise error, which is why few pairs
   survive. An uncorrected p < 0.05 among 36 tests would be expected by chance ~2 times.
 * Dataset selection bias: results hold for THESE 13 datasets (4 real, 9 synthetic with known structure).
   Different datasets (e.g. OpenML-CC18) can reorder the algorithms. N = 13 limits statistical power.
 * Datasets are not independent samples from a population of 'all problems'; the tests assume they are.
 * Hyper-parameters were fixed defaults, not tuned per dataset (nested CV in ModelBench). Algorithms that
   need tuning (SVM, MLP, GB) are disadvantaged vs those that do not.
 * Per-dataset scores average 15 overlapping CV folds; the fold-level variance is ignored by rank tests.
 * Statistical significance is not practical significance: check the mean score difference as well.""")

    try:
        cd_diagram(anames, mean_r, cd, "task6_cd_diagram.png", f"Critical-difference diagram ({PRIMARY_METRIC}, Nemenyi, alpha=0.05)")
        rank_heatmap(R, dnames, anames, "task6_rank_heatmap.png")
        print("\nSaved: task6_cd_diagram.png, task6_rank_heatmap.png, task6_scores_*.csv")
    except ImportError:
        print("\n(matplotlib not installed - skipping figures)")


if __name__ == "__main__":
    main()
