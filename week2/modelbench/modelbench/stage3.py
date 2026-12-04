"""Stage 3 orchestration: imbalance/threshold/calibration (2 datasets), slice analysis, Fairlearn check.
Writes figures, CSV tables and results/stage3/stage3_report.md."""
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import fairness, imbalance, slices
from .analysis_data import CATEGORICAL, NUMERIC, make_imbalanced_datasets, make_loan_data


def md_table(df, floatfmt="{:.4f}", index=True):
    d = df.reset_index() if index else df.copy()
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    body = ""
    for _, r in d.iterrows():
        body += "| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |\n"
    return head + body


def mean_std(df, keys, cols, fmt="{:.3f}"):
    g = df.groupby(keys, sort=False)[cols].agg(["mean", "std"])
    out = pd.DataFrame(index=g.index)
    for c in cols:
        out[c] = [fmt.format(m) + " ± " + fmt.format(0 if np.isnan(s) else s) for m, s in zip(g[(c, "mean")], g[(c, "std")])]
    return out


# ---------------------------------------------------------------- part A: imbalance / thresholds / calibration
def part_imbalance(out, seeds, n, c_fn, c_fp):
    md = [f"## A. Imbalance, thresholds and calibration\n",
          f"Cost matrix: missed positive = **{c_fn:g}**, false alarm = **{c_fp:g}**. Cost-optimal threshold for a *calibrated* "
          f"probability: {c_fp:g}/({c_fp:g}+{c_fn:g}) = **{c_fp / (c_fp + c_fn):.4f}**. Split: train 50% | calibration 15% | "
          f"validation 15% | test 20%, stratified; {seeds} seeds, mean ± std on the test part. Resampling touches the training part only, "
          "calibrators use the calibration part only, thresholds are chosen on validation only.\n"]
    for name, (X, y) in make_imbalanced_datasets(n).items():
        res = imbalance.run_study(name, X, y, seeds, c_fn, c_fp)
        s, c = res["strategies"], res["calibration"]
        s.to_csv(f"{out}/imbalance_{name}_raw.csv", index=False)
        c.to_csv(f"{out}/calibration_{name}_raw.csv", index=False)
        imbalance.plot_study(name, res, f"{out}/imbalance_{name}.png")
        t1 = mean_std(s, ["strategy"], ["pr_auc", "roc_auc", "cost_at_0_5", "cost_at_best_thr", "best_thr", "recall", "precision"])
        t2 = mean_std(c, ["model", "method"], ["brier", "ece", "pr_auc", "cost_at_theory_thr", "cost_at_best_thr"], "{:.4f}")
        best_s = s.groupby("strategy").cost_at_best_thr.mean().idxmin()
        best_pr = s.groupby("strategy").pr_auc.mean().idxmax()
        gain = s[s.strategy == "baseline"].cost_at_0_5.mean() / max(1e-9, s[s.strategy == "baseline"].cost_at_best_thr.mean())
        md.append(f"### {name}  (n={res['n']:,}, positives={res['n_pos']:,}, imbalance 1:{(res['n'] - res['n_pos']) / res['n_pos']:.0f})\n")
        md.append("**Four imbalance strategies** (cost is per 1,000 test cases; 'best thr' = threshold chosen on validation):\n")
        md.append(md_table(t1) + "\n")
        md.append(f"Best PR-AUC: **{best_pr}**. Lowest expected cost at its validated threshold: **{best_s}**. "
                  f"Threshold moving alone cut the baseline's cost by a factor of **{gain:.1f}** (0.5 -> validated threshold).\n")
        md.append(f"![cost curves]({'imbalance_' + name + '.png'})\n")
        md.append("**Calibration before/after** (Brier and equal-mass-bin ECE of the positive-class probability; "
                  "'theory thr' = cost at the 1/(1+FN/FP) rule, which is only right if probabilities are calibrated):\n")
        md.append(md_table(t2) + "\n")
        raw = c[c.method == "raw"].groupby("model").ece.mean()
        iso = c[c.method == "isotonic"].groupby("model").ece.mean()
        plat = c[c.method == "platt"].groupby("model").ece.mean()
        md.append("ECE raw -> Platt -> isotonic: " + "; ".join(f"{m}: {raw[m]:.4f} -> {plat[m]:.4f} -> {iso[m]:.4f}" for m in raw.index) + ".\n")
    return "\n".join(md)


# ---------------------------------------------------------------- part B/C: slices and fairness on the loan data
def loan_model(kind="logreg", extra=()):
    pre = ColumnTransformer([("num", StandardScaler(), NUMERIC + list(extra)),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
    clf = LogisticRegression(max_iter=3000) if kind == "logreg" else HistGradientBoostingClassifier(max_iter=150, random_state=0)
    return Pipeline([("pre", pre), ("clf", clf)])


def part_slices_fairness(out, n_loans, seed=0):
    X, y, sens = make_loan_data(n_loans, seed)
    idx = np.arange(len(y))
    i_tr, i_rest = train_test_split(idx, test_size=0.5, stratify=y, random_state=seed)
    i_va, i_te = train_test_split(i_rest, test_size=0.5, stratify=y[i_rest], random_state=seed)
    Xtr, Xva, Xte = X.iloc[i_tr], X.iloc[i_va], X.iloc[i_te]
    ytr, yva, yte = y[i_tr], y[i_va], y[i_te]
    model = loan_model().fit(Xtr, ytr)
    pva, pte = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
    md = ["## B. Slice-based error analysis (loan-default model: logistic regression)\n",
          f"Loan data: {len(y):,} rows, default rate {y.mean():.1%}. Split: train 50% | **discovery (validation) 25%** | **replication (test) 25%**. "
          f"Overall test log-loss {log_loss(yte, pte):.4f}, AUC {roc_auc_score(yte, pte):.3f}. Slices are 1- and 2-feature subgroups "
          "(numeric features in quartiles); ranked by the 95%-CI lower bound of the log-loss excess over the rest; min support 150 rows; BH-corrected.\n"]
    edges = slices.learn_edges(Xva, NUMERIC)
    dva, dte, dtr = (slices.discretize(d, NUMERIC, CATEGORICAL, edges) for d in (Xva, Xte, Xtr))
    allsl = slices.find_slices(dva, yva, pva, min_support=150)
    top = slices.top_distinct(allsl, dva, k=3)
    allsl.assign(slice=allsl["slice"].map(slices.describe)).head(50).to_csv(f"{out}/slices_top50_discovery.csv", index=False)
    rep = slices.replicate(top, dte, yte, pte)
    tab = pd.DataFrame({"slice": [slices.describe(s) for s in top["slice"]], "rows": top["support"].astype(int),
                        "error rate": top["error_rate"], "error rest": top["error_rate_rest"],
                        "logloss": top["logloss"], "logloss rest": top["logloss_rest"],
                        "excess (disc.)": top["excess_logloss"], "q (BH)": top["q_value_BH"],
                        "excess (TEST)": rep["excess_logloss"], "p (TEST)": rep["p_value"]})
    md.append(f"Tested {len(allsl):,} slices. The 3 worst *distinct* slices:\n")
    md.append(md_table(tab, index=False) + "\n")

    # ---- fixes, trained on TRAIN only, scored on TEST
    top_sl = list(top["slice"])

    def aug(df, disc):
        d = df.copy()
        for i, s in enumerate(top_sl):
            d[f"slice_{i + 1}"] = slices.slice_mask(disc, s).astype(float)
        return d
    extra = [f"slice_{i + 1}" for i in range(len(top_sl))]
    masks_te = [slices.slice_mask(dte, s) for s in top_sl]
    w = np.ones(len(ytr))
    for s in top_sl:
        w[slices.slice_mask(dtr, s)] *= 3.0
    fits = {"baseline logistic regression": (model, Xte),
            "+ slice indicator features": (loan_model(extra=extra).fit(aug(Xtr, dtr), ytr), aug(Xte, dte)),
            "upweight slice rows x3": (loan_model().fit(Xtr, ytr, clf__sample_weight=w), Xte),
            "gradient boosting": (loan_model("hgb").fit(Xtr, ytr), Xte)}
    rows = {}
    for k, (m, Xt) in fits.items():
        p = m.predict_proba(Xt)[:, 1]
        r = {"overall logloss": log_loss(yte, p)}
        for i, mk in enumerate(masks_te):
            r[f"slice {i + 1} logloss"] = log_loss(yte[mk], p[mk], labels=[0, 1])
        rows[k] = r
    fx = pd.DataFrame(rows).T
    fx.index.name = "fix"
    md.append("**Fix experiments** (trained on train only, scored on the untouched test part; lower is better):\n")
    md.append(md_table(fx) + "\n")
    base = fx.loc["baseline logistic regression"]
    verdicts = []
    for i in range(len(top_sl)):
        col = f"slice {i + 1} logloss"
        best = fx[col].idxmin()
        gain = 1 - fx.loc[best, col] / base[col]
        kind = "FIXABLE" if gain > 0.10 else "mostly IRREDUCIBLE (flag it, collect more/better data)"
        verdicts.append(f"- Slice {i + 1} ({slices.describe(top_sl[i])}): best fix = **{best}**, log-loss {base[col]:.3f} -> {fx.loc[best, col]:.3f} "
                        f"({gain:+.0%}) -> {kind}.")
    md.append("\n".join(verdicts) + "\n")
    md.append("*Caveat:* a high-loss slice is not automatically fixable. When a slice's true default rate is near 50% or its labels are noisy, "
              "even a perfect model has high log-loss there. Compare to the best achievable (gradient boosting) before promising a fix.\n")
    md.append("*Ground truth of the simulation (revealed after the analysis):* planted weaknesses were (1) young AND low income (an interaction a linear "
              "model cannot express), (2) business loans with a large loan-to-income ratio, (3) region E, which has extra label noise. "
              "Compare them with the discovered slices: a weakness that is small or noisy may not rank in the top 3, which is realistic.\n")
    plot_slices(tab, fx, f"{out}/slices.png")
    md.append("![slices](slices.png)\n")

    # ---- fairness
    md.append("## C. Fairness check (Fairlearn)\n")
    md.append("Positive prediction = *flagged high-risk (loan denied)*. `sex` and `age_band` are **not** model features; income, credit history and age are "
              "proxies. Baseline = one global threshold maximising balanced accuracy on validation; mitigators are fitted on validation; all numbers on test. "
              "Difference = max over groups minus min over groups (0 = perfectly fair on that criterion).\n")
    fair_model = loan_model("hgb").fit(Xtr, ytr)
    for attr in ["sex", "age_band"]:
        summ, byg = fairness.fairness_study(fair_model, Xva, yva, sens.iloc[i_va], Xte, yte, sens.iloc[i_te], attr, seed)
        summ.index.name = "method"
        summ.to_csv(f"{out}/fairness_{attr}_summary.csv")
        byg["baseline (one global threshold)"].to_csv(f"{out}/fairness_{attr}_by_group_baseline.csv")
        md.append(f"### Sensitive attribute: `{attr}`\n")
        md.append("Gaps and accuracy:\n\n" + md_table(summ) + "\n")
        md.append("Per-group metrics, baseline model:\n\n" + md_table(byg["baseline (one global threshold)"]) + "\n")
        b, e = summ.iloc[0], summ.iloc[1]
        md.append(f"Equalized-odds difference {b['equalized_odds_diff']:.3f} -> {e['equalized_odds_diff']:.3f} with ThresholdOptimizer, at a balanced-accuracy "
                  f"change of {e['balanced_accuracy'] - b['balanced_accuracy']:+.3f}. Mitigation redistributes errors between groups; it does not remove the "
                  "proxy effect, needs the sensitive attribute at prediction time (often not allowed), and its randomised decisions can themselves be "
                  "contested. Treat it as a measurement and a trade-off, not a certificate of fairness.\n")
    return "\n".join(md)


def plot_slices(tab, fx, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    x = np.arange(len(tab))
    ax[0].bar(x - 0.2, tab["logloss"], 0.4, label="slice (discovery)")
    ax[0].bar(x + 0.2, tab["logloss rest"], 0.4, label="rest of data")
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"S{i + 1}" for i in x]); ax[0].set_ylabel("log-loss")
    ax[0].set_title("3 worst distinct slices vs the rest\n" + "\n".join(f"S{i + 1}: {s[:70]}" for i, s in enumerate(tab["slice"])), fontsize=8)
    ax[0].legend()
    cols = [c for c in fx.columns if c.startswith("slice")]
    w = 0.8 / len(fx)
    for j, (k, r) in enumerate(fx.iterrows()):
        ax[1].bar(np.arange(len(cols)) + j * w, [r[c] for c in cols], w, label=k)
    ax[1].set_xticks(np.arange(len(cols)) + 0.4 - w / 2); ax[1].set_xticklabels(cols)
    ax[1].set_ylabel("test log-loss"); ax[1].set_title("effect of each fix on each slice (test)"); ax[1].legend(fontsize=7)
    plt.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def run_stage3(out="results/stage3", seeds=5, n=60000, n_loans=20000, c_fn=imbalance.COST_FN, c_fp=imbalance.COST_FP,
               parts=("imbalance", "slices")):
    os.makedirs(out, exist_ok=True)
    md = ["# ModelBench Stage 3: imbalance, calibration, thresholds, slices, fairness\n"]
    if "imbalance" in parts:
        md.append(part_imbalance(out, seeds, n, c_fn, c_fp))
    if "slices" in parts:
        md.append(part_slices_fairness(out, n_loans))
    path = f"{out}/stage3_report.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return path
