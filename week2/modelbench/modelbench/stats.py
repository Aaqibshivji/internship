"""Statistical analysis of ModelBench results (Demsar 2006; Benavoli et al. 2016).

Input : results/raw_results.csv  (one row per dataset x algorithm x outer fold)
Steps : per-dataset scores -> ranks -> Friedman + Iman-Davenport -> Nemenyi CD and Wilcoxon-Holm post-hoc
        -> bootstrap CIs (over datasets) for average ranks -> t-intervals (over folds) per dataset
Output: CSV tables, PNG figures and a Markdown report in results/stats/"""
import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
HIGHER_IS_BETTER = {"accuracy": True, "f1_macro": True, "pr_auc": True, "log_loss": False, "ece": False}


# ------------------------------------------------------------------ core statistics
def rank_matrix(S):
    """S: datasets x algorithms, HIGHER = BETTER.  Returns ranks (1 = best, ties averaged)."""
    return np.vstack([stats.rankdata(-row) for row in S])


def friedman_iman_davenport(R):
    N, k = R.shape
    mean_r = R.mean(0)
    chi2 = 12 * N / (k * (k + 1)) * (np.sum(mean_r ** 2) - k * (k + 1) ** 2 / 4)
    F = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) > chi2 else np.inf
    return chi2, stats.chi2.sf(chi2, k - 1), F, stats.f.sf(F, k - 1, (k - 1) * (N - 1))


def nemenyi_cd(k, N, alpha=ALPHA):
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return q * np.sqrt(k * (k + 1) / (6 * N)), q


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def wilcoxon_p(a, b):
    if np.allclose(a, b):
        return 1.0
    return float(stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)


def bootstrap_ci(mat, n_boot=5000, seed=0):
    """95% percentile bootstrap CI of the column means of `mat`, resampling ROWS (datasets)."""
    rng = np.random.default_rng(seed)
    N = mat.shape[0]
    boots = np.array([mat[rng.integers(0, N, N)].mean(0) for _ in range(n_boot)])
    return np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)


def cliques(sorted_ranks, cd):
    """Maximal runs of consecutive algorithms whose rank spread is < CD (not significantly different)."""
    groups = []
    for i in range(len(sorted_ranks)):
        j = i
        while j + 1 < len(sorted_ranks) and sorted_ranks[j + 1] - sorted_ranks[i] < cd:
            j += 1
        if j > i and not any(g[0] <= i and g[1] >= j for g in groups):
            groups.append((i, j))
    return groups


# ------------------------------------------------------------------ tables from raw results
def score_matrix(df, metric):
    """datasets x algorithms mean over outer folds; only datasets where every algorithm finished."""
    piv = df.pivot_table(index="dataset", columns="algorithm", values=metric, aggfunc="mean")
    full = piv.dropna(axis=0)
    return full, sorted(set(piv.index) - set(full.index))


def fold_ci_table(df, metrics):
    """Mean, std and 95% t-interval over outer folds, for every dataset x algorithm."""
    rows = []
    for (d, a), g in df.groupby(["dataset", "algorithm"]):
        for m in metrics:
            x = g[m].to_numpy()
            n = len(x)
            half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            rows.append(dict(dataset=d, algorithm=a, metric=m, n_folds=n, mean=x.mean(),
                             std=x.std(ddof=1) if n > 1 else np.nan, ci95_low=x.mean() - half, ci95_high=x.mean() + half))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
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
    for i in range(half):
        h = 0.7 + 0.45 * i
        ax.plot([rk[i], rk[i], 0.55], [0, h, h], "k-", lw=0.9)
        ax.text(0.5, h, f"{nm[i]} ({rk[i]:.2f})", ha="right", va="center", fontsize=9)
    for j, i in enumerate(range(k - 1, half - 1, -1)):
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
    ax.set_xlim(-3.4, k + 3.9)
    ax.set_ylim(-0.3 - 0.22 * max(len(groups), 1) - 0.2, top + 0.6)
    ax.axis("off")
    ax.set_title(title + "\n(average rank, 1 = best; thick bars join algorithms NOT significantly different)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def rank_heatmap(R, datasets, algos, path, metric):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.0 * len(algos) + 2, 0.45 * len(datasets) + 2))
    im = ax.imshow(R, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(algos)))
    ax.set_xticklabels(algos, rotation=40, ha="right")
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels(datasets)
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            ax.text(j, i, f"{R[i, j]:.1f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"Rank per dataset - {metric} (1 = best)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ one metric, end to end
def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def analyze_metric(raw, metric, out_dir, alpha=ALPHA, n_boot=5000):
    hib = HIGHER_IS_BETTER.get(metric, True)
    S_raw, dropped = score_matrix(raw, metric)
    algos, datasets = list(S_raw.columns), list(S_raw.index)
    S = S_raw.to_numpy() * (1 if hib else -1)          # internally: higher = better
    N, k = S.shape
    if N < 5 or k < 3:
        return f"## {metric}\nNot enough complete datasets ({N}) / algorithms ({k}) for rank-based tests.\n"
    R = rank_matrix(S)
    mean_r = R.mean(0)
    chi2, p_chi2, F, p_F = friedman_iman_davenport(R)
    cd, q = nemenyi_cd(k, N, alpha)
    lo, hi = bootstrap_ci(R, n_boot)
    order = np.argsort(mean_r)
    best = int(order[0])
    win = [(S[:, j] >= S.max(1) - 1e-12).sum() for j in range(k)]

    rank_tbl = pd.DataFrame({
        "algorithm": [algos[j] for j in order], "avg_rank": [f"{mean_r[j]:.2f}" for j in order],
        "rank_95%_CI": [f"[{lo[j]:.2f}, {hi[j]:.2f}]" for j in order],
        f"mean_{metric}": [f"{S_raw.to_numpy()[:, j].mean():.4f}" for j in order], "wins": [win[j] for j in order]})
    rank_tbl.to_csv(os.path.join(out_dir, f"avg_ranks_{metric}.csv"), index=False)

    # pairwise Wilcoxon + Holm
    pairs = list(itertools.combinations(range(k), 2))
    raw_p = np.array([wilcoxon_p(S[:, i], S[:, j]) for i, j in pairs])
    adj_p = holm(raw_p)
    pw = pd.DataFrame([dict(a=algos[i], b=algos[j], mean_diff_a_minus_b=(S_raw.to_numpy()[:, i] - S_raw.to_numpy()[:, j]).mean(),
                            raw_p=rp, holm_p=ap, significant=bool(ap < alpha)) for (i, j), rp, ap in zip(pairs, raw_p, adj_p)])
    pw.to_csv(os.path.join(out_dir, f"pairwise_holm_{metric}.csv"), index=False)

    others = [j for j in range(k) if j != best]
    pv = np.array([wilcoxon_p(S[:, best], S[:, j]) for j in others])
    pa = holm(pv)
    vs_best = pd.DataFrame({
        "vs": [algos[j] for j in others],
        "mean_diff": [f"{(S_raw.to_numpy()[:, best] - S_raw.to_numpy()[:, j]).mean():+.4f}" for j in others],
        "W/T/L (best)": [f"{(S[:, best] > S[:, j] + 1e-12).sum()}/{(abs(S[:, best] - S[:, j]) <= 1e-12).sum()}/{(S[:, best] < S[:, j] - 1e-12).sum()}" for j in others],
        "raw_p": [f"{p:.4f}" for p in pv], "holm_p": [f"{p:.4f}" for p in pa],
        "significant": ["YES" if p < alpha else "no" for p in pa]})

    cd_diagram(algos, mean_r, cd, os.path.join(out_dir, f"cd_diagram_{metric}.png"),
               f"Critical-difference diagram - {metric} (Nemenyi, alpha={alpha})")
    rank_heatmap(R, datasets, algos, os.path.join(out_dir, f"rank_heatmap_{metric}.png"), metric)

    srt = mean_r[order]
    grp_txt = [", ".join(algos[order[i]] for i in range(a, b + 1)) for a, b in cliques(srt, cd)]
    sig_pairs = pw[pw.significant].sort_values("holm_p")
    lines = [f"## {metric}  ({'higher' if hib else 'lower'} is better; {N} datasets, {k} algorithms)", ""]
    if dropped:
        lines += [f"*Datasets excluded (not every algorithm finished): {', '.join(dropped)}*", ""]
    verdict = ("**H0 rejected**: the algorithms do not all perform equally, so post-hoc tests are justified."
               if p_F < alpha else "**H0 not rejected**: no evidence that the algorithms differ; post-hoc results below should NOT be interpreted.")
    lines += [f"Friedman chi2 = {chi2:.2f} (p = {p_chi2:.2e}); Iman-Davenport F({k - 1},{(k - 1) * (N - 1)}) = {F:.2f} (p = {p_F:.2e}). {verdict}", "",
              "### Average ranks (bootstrap 95% CI over datasets)", md_table(rank_tbl), "",
              f"### Nemenyi critical difference: CD = {cd:.3f} (q = {q:.3f}, alpha = {alpha})",
              "Groups that are **not** significantly different:"]
    lines += [f"- {g}" for g in grp_txt] or ["- (none: every pair differs by more than CD)"]
    lines += ["", f"### Pairwise Wilcoxon signed-rank + Holm ({len(pairs)} comparisons)",
              f"With N = {N} datasets the smallest possible raw p is {2 / 2 ** N:.5f}, so only near-unanimous wins survive Holm.", ""]
    if len(sig_pairs):
        lines += ["Significant pairs (Holm p < 0.05):"]
        for _, r in sig_pairs.iterrows():
            a_better = (r.mean_diff_a_minus_b > 0) == hib      # lower-is-better metrics: smaller value wins
            w, l, d = (r.a, r.b, abs(r.mean_diff_a_minus_b)) if a_better else (r.b, r.a, abs(r.mean_diff_a_minus_b))
            lines.append(f"- {w} better than {l}: mean difference {d:.4f} ({metric}), Holm p = {r.holm_p:.4f}")
    else:
        lines += ["No pair is significant after Holm correction."]
    sign_note = "mean_diff = best minus other in raw metric units" + ("" if hib else " (negative = best has the LOWER, i.e. better, value)")
    lines += ["", f"### Best algorithm ({algos[best]}) against each other algorithm (Holm over {len(others)} comparisons)",
              f"*{sign_note}; W/T/L = datasets where the best algorithm wins/ties/loses.*", "", md_table(vs_best), ""]
    return "\n".join(lines)


LIMITATIONS = """## Limitations (read before quoting any result)
- **Multiple comparisons.** Each metric involves k(k-1)/2 pairwise tests. Holm controls the family-wise error rate within one
  metric, but analysing several metrics multiplies the number of opportunities for a false positive. Treat the primary metric
  (accuracy) as confirmatory and the others as supporting evidence.
- **Dataset selection bias.** Conclusions apply to *these* datasets only (a curated mix of 4 real and 9 simulated sets). Rankings can
  change on other collections (e.g. OpenML-CC18); the simulated sets were designed with known structure (XOR, circles...) which
  favours flexible models. The tests also treat datasets as independent draws from a population of problems, which they are not.
- **Few datasets, low power.** With N datasets the exact Wilcoxon test cannot give p smaller than 2/2^N, and Holm multiplies it by
  up to k(k-1)/2. Non-significant does **not** mean equal - only that the evidence is insufficient.
- **Nested CV estimates are noisy.** Per-dataset scores average a small number of outer folds; the rank tests ignore fold variance
  (see summary_by_dataset.csv for per-dataset 95% t-intervals).
- **Fixed tuning budget.** All algorithms got the same number of random-search configurations. That is fair in cost, not in
  potential: algorithms with larger or more sensitive search spaces (SVM, MLP, boosting) may be disadvantaged.
- **Statistical vs practical significance.** Check the mean difference as well as the p-value.
"""


def run_analysis(results_csv="results/raw_results.csv", out_dir="results/stats",
                 metrics=("accuracy", "f1_macro", "pr_auc", "ece")):
    os.makedirs(out_dir, exist_ok=True)
    raw = pd.read_csv(results_csv)
    fold_ci_table(raw, [m for m in metrics]).to_csv(os.path.join(out_dir, "summary_by_dataset.csv"), index=False)
    parts = [f"# ModelBench statistical report\n\nSource: `{results_csv}` - {raw.dataset.nunique()} datasets, "
             f"{raw.algorithm.nunique()} algorithms, {raw.groupby(['dataset', 'algorithm']).size().iloc[0]} outer folds each.\n"]
    for m in metrics:
        parts.append(analyze_metric(raw, m, out_dir))
    parts.append(LIMITATIONS)
    report = "\n".join(parts)
    with open(os.path.join(out_dir, "stats_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    return report
