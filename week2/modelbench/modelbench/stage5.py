"""Stage 5: learning curves, algorithm recommender, written limitations.  Output: results/stage5/stage5_report.md (+ CSVs, PNGs)."""
import os

import numpy as np
import pandas as pd

from .algorithms import ALGORITHM_NAMES
from .datasets import load_datasets
from .learning import plot_curves, run_learning_curves, summarize_curves
from .recommend import benchmark_meta, leave_one_out, recommend
from .sensitivity import REAL, bootstrap_winner, leave_one_out_winners, multiplicity, rank_table, subset_ranks
from .stats import md_table

CURVE_DATASETS = ["digits", "noisy_linear", "xor_8d"]
EXAMPLES = {"small, balanced, 2 classes": dict(n_samples=150, n_features=20, n_classes=2, minority_share=0.5),
            "large, many features, 10 classes": dict(n_samples=1800, n_features=64, n_classes=10, minority_share=0.1),
            "medium, imbalanced 70/30": dict(n_samples=2000, n_features=12, n_classes=2, minority_share=0.3)}


def shift_sentence(sub):
    c = [c for c in sub.columns if c.startswith("real")][0]
    s_ = [c for c in sub.columns if c.startswith("simulated")][0]
    d = (sub[c] - sub[s_])
    a = d.abs().idxmax()
    return (f"The ranking depends on the dataset mix: {a} has average rank {sub.loc[a, c]:.1f} on the real datasets but "
            f"{sub.loc[a, s_]:.1f} on the simulated ones. A different collection (e.g. OpenML-CC18) could reorder the middle of the table.")


def interpret(S, ds):
    s = S[S.dataset == ds].set_index("algorithm")
    best = s.val_full.idxmax()
    parts = [f"**{ds}.** Best final validation accuracy: {best} ({s.val_full.max():.3f})."]
    hv = s.index[s.diagnosis.str.startswith("high variance")].tolist()
    hb = s.index[s.diagnosis.str.startswith("high bias")].tolist()
    if hv:
        parts.append(f"Large train-validation gap (high variance) for {', '.join(hv)}.")
    if hb:
        parts.append(f"Underfitting (high bias, far behind the best model even with all data) for {', '.join(hb)}.")
    imp = s[s.gain_last_step > 0.005].index.tolist()
    parts.append(f"Still improving at the largest size: {', '.join(imp) if imp else 'none'}.")
    fast = s[s.val_full >= s.val_full.max() - 0.05].frac_within_1pt.nsmallest(2)      # only models competitive with the best
    parts.append(f"Most data-efficient among models within 5 points of the best (smallest share of the data needed to come within 1 point of final accuracy): "
                 f"{', '.join(f'{a} ({f:.0%} of the data)' for a, f in fast.items())}.")
    return " ".join(parts)


def run_stage5(out_dir="results/stage5", raw_path="results/raw_results.csv", stats_dir="results/stats",
               datasets=CURVE_DATASETS, n_splits=5, n_boot=5000, n_jobs=-1, fractions=None):
    os.makedirs(out_dir, exist_ok=True)
    raw = pd.read_csv(raw_path)
    data = load_datasets()
    algos = [a for a in ALGORITHM_NAMES if a in set(raw.algorithm)]
    L = ["# ModelBench Stage 5: learning curves, recommender, limitations", ""]

    # ---- 1. learning curves --------------------------------------------------------------------------------------
    kw = dict(fractions=fractions) if fractions else {}
    curves = run_learning_curves(data, datasets, algos, raw, n_splits=n_splits, n_jobs=n_jobs, **kw)
    curves.to_csv(os.path.join(out_dir, "learning_curves.csv"), index=False)
    S = summarize_curves(curves)
    S.to_csv(os.path.join(out_dir, "learning_curve_summary.csv"), index=False)
    L += ["## A. Learning curves", "",
          f"Every algorithm on {len(datasets)} datasets ({', '.join(datasets)}). Hyper-parameters are fixed to the benchmark's most "
          f"frequent tuned choice for that dataset (no re-tuning per size). {n_splits}-fold stratified CV; training sets of "
          "10% to 100% of each training fold. Bands are +-1 SD over folds.", ""]
    for ds in datasets:
        plot_curves(curves, ds, os.path.join(out_dir, f"learning_curves_{ds}.png"))
        t = S[S.dataset == ds].drop(columns="dataset").sort_values("val_full", ascending=False)
        t = t.rename(columns={"val_small": "val@10%", "val_full": "val@100%", "train_full": "train@100%",
                              "gain_last_step": "gain last step", "frac_within_1pt": "frac within 1pt", "n_train_full": "n_train"})
        L += [f"### {ds}", "", f"![learning curves {ds}](learning_curves_{ds}.png)", "", md_table(t.round(3)), "", interpret(S, ds), ""]
    L += ["**How to read this.** A large gap between the train and validation curves means variance (memorising noise); two curves "
          "that meet at a low value mean bias (the model class is too simple); a validation curve that is still rising means "
          "more data would help. Diagnosis rules: gap > 0.08 -> high variance; far (> 0.05) behind the best algorithm with a small gap "
          "-> high bias; last-step gain > 0.005 -> still improving. A last-step gain smaller than the fold-to-fold SD (the bands) is noise, so \"still improving\" on a flat curve near chance level means nothing. These are heuristics, not tests.", ""]

    # ---- 2. recommender ------------------------------------------------------------------------------------------
    meta = benchmark_meta(data)
    meta.to_csv(os.path.join(out_dir, "benchmark_meta_features.csv"))
    loo_rows, loo = leave_one_out(raw, meta)
    loo_rows.to_csv(os.path.join(out_dir, "recommender_leave_one_out_rows.csv"), index=False)
    L += ["## B. Algorithm recommender", "",
          "Input: number of rows, features, classes, minority-class share (and share of categorical features). The query is matched "
          "to the nearest benchmark datasets (standardised log-size, log-features, minority share, log-classes) and their accuracy "
          "ranks are averaged with distance weights. `python recommend_algorithm.py --help` or the Streamlit tab runs it on your data.", ""]
    for name, q in EXAMPLES.items():
        r = recommend(raw, meta, q)
        L += [f"**{name}** (n={q['n_samples']}, d={q['n_features']}, classes={q['n_classes']}, minority={q['minority_share']:.0%}): " + r["text"], ""]
        L += [f"- {n}" for n in r["notes"]] + ([""] if r["notes"] else [])
    L += ["### Does it work? Leave-one-dataset-out check", "",
          "For every benchmark dataset the recommender sees only the other 12 datasets and its pick is scored on the held-out one "
          "(scratch twins excluded; rank among 8 algorithms, 1 = best).", "", md_table(loo.round(3)), ""]
    one = loo.set_index("method")
    r3, base = float(one.loc["kNN meta-features (k=3)", "mean_rank"]), float(one.loc["always overall best", "mean_rank"])
    if r3 < base - 0.25:
        verdict = f"better than always picking the overall winner (mean rank {r3:.2f} vs {base:.2f} with k=3, the default)"
    else:
        verdict = f"no clear improvement over always picking the overall winner (mean rank {r3:.2f} vs {base:.2f} with k=3)"
    L += [f"**Verdict:** the recommender is {verdict}. Caveats: only 13 datasets, the held-out datasets overlap in type with the "
          "others (e.g. several simulated binary sets), and trying three values of k on the same 13 datasets is itself mildly "
          "optimistic. Treat the output as a benchmark-backed starting point, not a validated predictor.", ""]

    # ---- 3. limitations with numbers -----------------------------------------------------------------------------
    metrics = ["accuracy", "f1_macro", "pr_auc", "ece"]
    R = rank_table(raw, "accuracy")
    bw = bootstrap_winner(R, n_boot)
    bw.to_csv(os.path.join(out_dir, "bootstrap_winner.csv"), index=False)
    sub = subset_ranks(R, {"all datasets": list(R.index), "real datasets (4)": REAL,
                           "simulated datasets (9)": [d for d in R.index if d not in REAL]})
    sub.to_csv(os.path.join(out_dir, "subset_ranks.csv"))
    loo_w = leave_one_out_winners(R)
    mult = multiplicity(len(algos), metrics, stats_dir)
    L += ["## C. Limitations", "", "### C1. Multiple-comparison risk", "",
          f"The statistics stage tested {mult['pairs_per_metric']} algorithm pairs for each of {len(metrics)} metrics, "
          f"{mult['total_tests']} tests in total. If no real differences existed and nothing were corrected, about "
          f"{mult['expected_false_uncorrected']:.1f} would still reach p < 0.05. Holm correction controls false positives *within one "
          "metric*, not across metrics, and the metrics are strongly correlated. Number of pairs significant per metric:", ""]
    if mult["significant"]:
        t = pd.DataFrame([dict(metric=m, pairs=n, uncorrected_p_lt_005=u, holm_significant=s) for m, (s, u, n) in mult["significant"].items()])
        L += [md_table(t), ""]
    L += ["Accuracy is the pre-declared primary metric; results for the other metrics are supporting evidence. A finding that "
          "survives Holm on accuracy *and* appears in the other metrics is much safer than one that does not.", "",
          "### C2. Dataset-selection bias", "",
          "The datasets are 4 small real sets plus 9 simulated sets whose structure I chose (XOR, circles, irrelevant features...). "
          "The ranking therefore describes this collection, not tabular data in general. Three checks of how fragile it is:", "",
          "**(i) Bootstrap over datasets** (resample the 13 datasets with replacement; how often does each algorithm have the best "
          "average rank, and what is its 95% rank interval?):", "", md_table(bw.head(6).round(3)), "",
          "**(ii) Real vs simulated subsets** (average accuracy rank):", "", md_table(sub.round(2).reset_index().rename(columns={"index": "algorithm", "algorithm": "algorithm"})), "",
          "**(iii) Leave-one-dataset-out:** the overall winner after removing each dataset in turn is "
          f"{', '.join(f'{a} ({n}x)' for a, n in loo_w.winner.value_counts().items())}.", "",
          shift_sentence(sub), "",
          "### C3. Other limitations", "",
          "- **Few datasets, low power.** With 13 datasets the exact Wilcoxon test has a floor on p; non-significant means insufficient evidence, not equality.",
          "- **One outer repeat.** `outer_repeats = 1` gives 5 outer folds per pair; fold-to-fold variance is not averaged out. Set it to 3+ in `config.json` for tighter estimates.",
          "- **Fixed small tuning budget** (6 random configurations): fair in cost, not in potential. Algorithms with larger or more sensitive spaces (SVM, MLP, boosting) may be under-tuned.",
          "- **Learning curves use fixed hyper-parameters** tuned at full size; small-sample curves could be better with re-tuning, so the apparent need for data is somewhat overstated for flexible models.",
          "- **Recommender evidence is thin:** 13 datasets, all numeric, no categorical or missing-value data; see the leave-one-out check above.",
          "- **Stage 3 uses simulated data** (fraud/rare-event and loan datasets) with planted structure, so those findings demonstrate the methods, not real-world effect sizes.",
          "- **Statistical vs practical significance:** check the size of the accuracy difference, not only the p-value.", ""]
    path = os.path.join(out_dir, "stage5_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return path
