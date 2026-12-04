"""Imbalance, threshold and calibration study (rare-event datasets).

Protocol (no leakage): stratified split  train 50% | calibration 15% | validation 15% | test 20%.
  * resampling (SMOTE / undersampling) touches ONLY the training part
  * calibrators (Platt / isotonic) are fitted ONLY on the calibration part
  * the decision threshold is chosen on the validation part by minimising expected cost
  * everything is REPORTED on the untouched test part
Cost matrix: a missed positive costs COST_FN, a false alarm costs COST_FP (defaults 50 and 1).
For a calibrated probability the cost-optimal threshold is COST_FP / (COST_FP + COST_FN)."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

COST_FN, COST_FP = 50.0, 1.0
STRATEGIES = ["baseline", "class_weight", "smote", "undersample"]


# ---------------------------------------------------------------- cost / threshold helpers
def cost_per_1000(y, pred, c_fn=COST_FN, c_fp=COST_FP):
    y = np.asarray(y)
    pred = np.asarray(pred).astype(bool)
    fn = np.sum((y == 1) & ~pred)
    fp = np.sum((y == 0) & pred)
    return float((c_fn * fn + c_fp * fp) / len(y) * 1000)


def best_threshold(y, score, c_fn=COST_FN, c_fp=COST_FP):
    """Exact cost-minimising threshold (predict positive when score >= threshold). Returns (thr, cost_per_1000)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-score, kind="stable")
    s, ys = score[order], y[order]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    last = np.r_[s[1:] != s[:-1], True]                      # only cut between distinct scores
    cost = c_fn * (y.sum() - tp[last]) + c_fp * fp[last]
    thr = s[last]
    none_cost = c_fn * y.sum()                                # predict nobody positive
    i = int(np.argmin(cost))
    if none_cost <= cost[i]:
        return float(np.nextafter(s[0], np.inf)), float(none_cost / len(y) * 1000)
    return float(thr[i]), float(cost[i] / len(y) * 1000)


def cost_curve(y, score, grid, c_fn=COST_FN, c_fp=COST_FP):
    return np.array([cost_per_1000(y, score >= t, c_fn, c_fp) for t in grid])


def ece_binary(y, p, n_bins=10):
    """Expected calibration error for the POSITIVE-class probability with equal-mass bins
    (equal-width bins are useless when 99% of predictions are tiny)."""
    order = np.argsort(p, kind="stable")
    y, p = np.asarray(y)[order], np.asarray(p)[order]
    ece = 0.0
    for idx in np.array_split(np.arange(len(p)), n_bins):
        ece += len(idx) / len(p) * abs(y[idx].mean() - p[idx].mean())
    return float(ece)


def reliability_points(y, p, qs=(0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0)):
    """Tail-focused equal-mass bins: with ~1% positives almost all predictions are tiny, so the interesting
    region is the top of the score distribution."""
    order = np.argsort(p, kind="stable")
    y, p = np.asarray(y)[order], np.asarray(p)[order]
    cuts = (np.array(qs) * len(p)).astype(int)
    pts = [(p[a:b].mean(), y[a:b].mean()) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    return np.array(pts)


# ---------------------------------------------------------------- models
def _lr(class_weight=None):
    return LogisticRegression(max_iter=3000, class_weight=class_weight)


def make_strategy(name, seed):
    if name == "baseline":
        return ImbPipeline([("s", StandardScaler()), ("clf", _lr())])
    if name == "class_weight":
        return ImbPipeline([("s", StandardScaler()), ("clf", _lr("balanced"))])
    if name == "smote":
        return ImbPipeline([("s", StandardScaler()), ("smote", SMOTE(random_state=seed)), ("clf", _lr())])
    if name == "undersample":
        return ImbPipeline([("s", StandardScaler()), ("us", RandomUnderSampler(random_state=seed)), ("clf", _lr())])
    raise ValueError(name)


def make_calibration_model(name, seed):
    if name == "LogReg":
        return make_strategy("baseline", seed)
    if name == "LogReg+SMOTE":
        return make_strategy("smote", seed)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=seed)
    if name == "NaiveBayes":
        return GaussianNB()
    raise ValueError(name)


CALIBRATION_MODELS = ["LogReg", "LogReg+SMOTE", "RandomForest", "NaiveBayes"]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(method, p_cal, y_cal):
    """Returns a function raw_prob -> calibrated_prob (fitted on held-out calibration data only)."""
    if method == "platt":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p_cal), y_cal)
        return lambda p: lr.predict_proba(_logit(p))[:, 1]
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_cal, y_cal)
        return lambda p: iso.predict(p)
    return lambda p: p


# ---------------------------------------------------------------- the study
def split4(X, y, seed):
    X1, Xte, y1, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)
    X2, Xva, y2, yva = train_test_split(X1, y1, test_size=0.15 / 0.80, stratify=y1, random_state=seed)
    Xtr, Xca, ytr, yca = train_test_split(X2, y2, test_size=0.15 / 0.65, stratify=y2, random_state=seed)
    return (Xtr, ytr), (Xca, yca), (Xva, yva), (Xte, yte)


def run_study(name, X, y, seeds=5, c_fn=COST_FN, c_fp=COST_FP, verbose=True):
    """Returns dict of DataFrames (+ curve data for the plots) for one dataset."""
    strat_rows, cal_rows, curves = [], [], {}
    thr_theory = c_fp / (c_fp + c_fn)
    grid = np.unique(np.r_[np.geomspace(1e-4, 0.999, 120), 0.5, thr_theory])
    for seed in range(seeds):
        (Xtr, ytr), (Xca, yca), (Xva, yva), (Xte, yte) = split4(X, y, seed)
        # --- 1) four imbalance strategies (+ threshold moving on each)
        for s in STRATEGIES:
            m = make_strategy(s, seed).fit(Xtr, ytr)
            pva, pte = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
            thr, _ = best_threshold(yva, pva, c_fn, c_fp)
            pred = pte >= thr
            tp = np.sum(pred & (yte == 1))
            strat_rows.append(dict(dataset=name, seed=seed, strategy=s,
                                   pr_auc=average_precision_score(yte, pte), roc_auc=roc_auc_score(yte, pte),
                                   cost_at_0_5=cost_per_1000(yte, pte >= 0.5, c_fn, c_fp),
                                   cost_at_best_thr=cost_per_1000(yte, pred, c_fn, c_fp), best_thr=thr,
                                   recall=tp / max(1, np.sum(yte == 1)), precision=tp / max(1, pred.sum())))
            if seed == 0:
                curves[s] = dict(y=yte, p=pte, cost=cost_curve(yte, pte, grid, c_fn, c_fp), thr=thr)
        # --- 2) calibration: raw vs Platt vs isotonic (calibrator fitted on the held-out calibration part)
        for mname in CALIBRATION_MODELS:
            m = make_calibration_model(mname, seed).fit(Xtr, ytr)
            raw = {k: m.predict_proba(v)[:, 1] for k, v in dict(ca=Xca, va=Xva, te=Xte).items()}
            for method in ["raw", "platt", "isotonic"]:
                f = fit_calibrator(method, raw["ca"], yca)
                pva, pte = f(raw["va"]), f(raw["te"])
                thr, _ = best_threshold(yva, pva, c_fn, c_fp)
                cal_rows.append(dict(dataset=name, seed=seed, model=mname, method=method,
                                     brier=brier_score_loss(yte, pte), ece=ece_binary(yte, pte),
                                     pr_auc=average_precision_score(yte, pte),
                                     cost_at_theory_thr=cost_per_1000(yte, pte >= thr_theory, c_fn, c_fp),
                                     cost_at_best_thr=cost_per_1000(yte, pte >= thr, c_fn, c_fp)))
                if seed == 0 and mname in ("LogReg+SMOTE", "RandomForest", "NaiveBayes"):
                    curves[f"cal:{mname}:{method}"] = reliability_points(yte, pte)
        if verbose:
            print(f"  {name}: seed {seed + 1}/{seeds} done", flush=True)
    strat, cal = pd.DataFrame(strat_rows), pd.DataFrame(cal_rows)
    return dict(strategies=strat, calibration=cal, curves=curves, grid=grid, thr_theory=thr_theory,
                prevalence=float(np.mean(y)), n=len(y), n_pos=int(np.sum(y)))


def summarize(df, keys, cols):
    g = df.groupby(keys)[cols].agg(["mean", "std"])
    return g


# ---------------------------------------------------------------- plots
def plot_study(name, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = res["curves"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for s in STRATEGIES:
        ax[0].plot(res["grid"], c[s]["cost"], label=f"{s} (val thr {c[s]['thr']:.3f})")
        ax[0].scatter([c[s]["thr"]], [cost_per_1000(c[s]["y"], c[s]["p"] >= c[s]["thr"])], zorder=5)
        from sklearn.metrics import precision_recall_curve
        pr, rc, _ = precision_recall_curve(c[s]["y"], c[s]["p"])
        ax[1].plot(rc, pr, label=f"{s} (AP {average_precision_score(c[s]['y'], c[s]['p']):.3f})")
    ax[0].set_xscale("log"); ax[0].axvline(0.5, color="grey", ls=":"); ax[0].axvline(res["thr_theory"], color="k", ls="--", lw=0.8)
    ax[0].set_xlabel("decision threshold"); ax[0].set_ylabel("expected cost per 1,000 cases (test)")
    ax[0].set_title(f"{name}: cost vs threshold\n(dashed = 1/(1+{COST_FN:g}) rule, dotted = 0.5)"); ax[0].legend(fontsize=7)
    ax[1].axhline(res["prevalence"], color="grey", ls=":"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision")
    ax[1].set_title("precision-recall curves (dotted = prevalence)"); ax[1].legend(fontsize=7)
    lo = 1e-3
    for method, col in [("raw", "tab:red"), ("platt", "tab:blue"), ("isotonic", "tab:green")]:
        pts = c[f"cal:LogReg+SMOTE:{method}"]
        ax[2].plot(pts[:, 0].clip(lo), pts[:, 1].clip(lo), "o-", color=col, label=f"LogReg+SMOTE {method}", ms=4)
    pts = c["cal:RandomForest:raw"]
    ax[2].plot(pts[:, 0].clip(lo), pts[:, 1].clip(lo), "s--", color="grey", label="RandomForest raw", ms=4)
    ax[2].plot([lo, 1], [lo, 1], "k--", lw=0.8); ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_xlabel("mean predicted probability (tail-focused bins)"); ax[2].set_ylabel("observed positive rate")
    ax[2].set_title("reliability: SMOTE inflates probabilities; Platt/isotonic repair them"); ax[2].legend(fontsize=8)
    plt.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
