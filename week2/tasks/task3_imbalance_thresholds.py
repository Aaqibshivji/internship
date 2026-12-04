"""
Week 2 - Task 3: Imbalance and thresholds
Dataset with 1:100 imbalance; compare 4 handling strategies by PR-AUC and by expected cost
at the best decision threshold, using a business cost matrix.

Strategies
  1. baseline          - plain model, no handling
  2. class_weight      - class_weight="balanced"
  3. SMOTE             - synthetic oversampling of the minority class (training data only)
  4. undersampling     - random undersampling of the majority class (training data only)

Protocol (no leakage):
  train (60%) / validation (20%) / test (20%), all stratified.
  - model (and any resampling) fitted on TRAIN only
  - threshold chosen on VALIDATION (untouched, original class ratio) by minimising expected cost
  - everything reported on TEST
  - repeated over N_REPEATS random seeds -> mean +/- std

Cost matrix (edit these!):  a missed positive (FN) costs 50, a false alarm (FP) costs 1.

Run:  python task3_imbalance_thresholds.py
Needs: numpy, scikit-learn, imbalanced-learn   (pip install imbalanced-learn)  matplotlib optional
"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

COST_FN = 50.0     # cost of missing a positive (e.g. undetected fraud)
COST_FP = 1.0      # cost of a false alarm (e.g. manual review)
N_REPEATS = 5
THRESHOLDS = np.linspace(0.005, 0.995, 199)


# ---------------------------------------------------------------- data
def make_data(seed):
    X, y = make_classification(
        n_samples=60_000, n_features=20, n_informative=8, n_redundant=4,
        weights=[0.99, 0.01], flip_y=0.002, class_sep=0.9, n_clusters_per_class=2,
        random_state=seed)
    return X, y


# ---------------------------------------------------------------- cost helpers
def expected_cost(y_true, scores, thr):
    """Average cost PER SAMPLE when flagging scores >= thr."""
    pred = scores >= thr
    fn = np.sum((~pred) & (y_true == 1))
    fp = np.sum(pred & (y_true == 0))
    return (COST_FN * fn + COST_FP * fp) / len(y_true)


def cost_curve(y_true, scores):
    return np.array([expected_cost(y_true, scores, t) for t in THRESHOLDS])


# ---------------------------------------------------------------- strategies
def fit_strategy(name, Xtr, ytr, seed):
    kw = dict(random_state=seed, max_iter=200, learning_rate=0.1)
    if name == "baseline":
        return HistGradientBoostingClassifier(**kw).fit(Xtr, ytr)
    if name == "class_weight":
        return HistGradientBoostingClassifier(class_weight="balanced", **kw).fit(Xtr, ytr)
    if name == "SMOTE":
        Xr, yr = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
        return HistGradientBoostingClassifier(**kw).fit(Xr, yr)
    if name == "undersampling":
        Xr, yr = RandomUnderSampler(random_state=seed).fit_resample(Xtr, ytr)
        return HistGradientBoostingClassifier(**kw).fit(Xr, yr)
    raise ValueError(name)


STRATEGIES = ["baseline", "class_weight", "SMOTE", "undersampling"]


def main():
    X0, y0 = make_data(0)
    print(f"Dataset: {len(y0)} rows, {X0.shape[1]} features, positives = {y0.sum()} "
          f"(imbalance 1:{(len(y0) - y0.sum()) / y0.sum():.0f})")
    print(f"Cost matrix: FN = {COST_FN}, FP = {COST_FP}, TP = TN = 0")

    store = {s: dict(pr=[], roc=[], cost05=[], cost_val=[], thr_val=[], cost_oracle=[],
                     curves=[], prec=[], rec=[]) for s in STRATEGIES}
    ref = dict(all_neg=[], all_pos=[])

    for rep in range(N_REPEATS):
        X, y = make_data(rep)
        Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=rep)
        Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=rep)
        ref["all_neg"].append(COST_FN * yte.sum() / len(yte))                 # flag nobody
        ref["all_pos"].append(COST_FP * (yte == 0).sum() / len(yte))          # flag everybody

        for s in STRATEGIES:
            model = fit_strategy(s, Xtr, ytr, rep)
            p_va = model.predict_proba(Xva)[:, 1]
            p_te = model.predict_proba(Xte)[:, 1]

            thr_val = THRESHOLDS[np.argmin(cost_curve(yva, p_va))]            # chosen on VALIDATION
            curve_te = cost_curve(yte, p_te)
            d = store[s]
            d["pr"].append(average_precision_score(yte, p_te))                # PR-AUC (average precision)
            d["roc"].append(roc_auc_score(yte, p_te))
            d["cost05"].append(expected_cost(yte, p_te, 0.5))
            d["cost_val"].append(expected_cost(yte, p_te, thr_val))
            d["thr_val"].append(thr_val)
            d["cost_oracle"].append(curve_te.min())                           # best possible on test (reference only)
            d["curves"].append(curve_te)
            pr_, rc_, _ = precision_recall_curve(yte, p_te)
            d["prec"].append(pr_); d["rec"].append(rc_)
        print(f"  repeat {rep + 1}/{N_REPEATS} done")

    # ------------------------------------------------------------ table
    ms = lambda v: f"{np.mean(v):.4f} +/- {np.std(v):.4f}"
    print("\n" + "=" * 118)
    print(f"{'Strategy':<15}{'PR-AUC':<18}{'ROC-AUC':<18}{'Cost @0.5':<18}{'Cost @val-thr':<18}{'val-thr':<10}{'oracle cost'}")
    print("-" * 118)
    for s in STRATEGIES:
        d = store[s]
        print(f"{s:<15}{ms(d['pr']):<18}{ms(d['roc']):<18}{ms(d['cost05']):<18}{ms(d['cost_val']):<18}"
              f"{np.mean(d['thr_val']):<10.3f}{np.mean(d['cost_oracle']):.4f}")
    print("=" * 118)
    print(f"Reference costs per sample: flag nobody = {np.mean(ref['all_neg']):.4f}, "
          f"flag everybody = {np.mean(ref['all_pos']):.4f}")
    print("Cost = expected cost per sample on TEST (lower is better). 'Cost @val-thr' uses the threshold chosen on\n"
          "validation (the honest number). 'oracle cost' picks the best threshold on test itself - optimistic, reference only.")

    best_cost = min(STRATEGIES, key=lambda s: np.mean(store[s]["cost_val"]))
    best_pr = max(STRATEGIES, key=lambda s: np.mean(store[s]["pr"]))
    base = np.mean(store["baseline"]["cost05"])
    print(f"\nBest PR-AUC: {best_pr}   |   Lowest expected cost at validated threshold: {best_cost}")
    print(f"Moving the threshold alone (baseline @0.5 -> baseline @val-thr): "
          f"{base:.4f} -> {np.mean(store['baseline']['cost_val']):.4f} per sample")

    print("""
HOW TO READ THIS
 * PR-AUC (average precision) ignores true negatives, so with 1:100 imbalance it is far more
   informative than ROC-AUC, which stays high even for mediocre models.
 * Resampling / class weights change the predicted probabilities (they are no longer calibrated to
   the real 1% base rate), so the default 0.5 threshold is wrong for them. That is why the threshold
   must be chosen from the business cost matrix, on validation data that keeps the original class ratio.
 * Ranking quality (PR-AUC) and decision cost are different questions - the best PR-AUC model is not
   automatically the cheapest one.
 * Never resample validation/test data; only the training data.
 * Check the +/- values: the test set holds only ~130 positives, so differences between strategies
   that are smaller than the std are NOT evidence that one is better (Task 6 covers proper tests).""")

    # ------------------------------------------------------------ plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
        for s in STRATEGIES:
            mean_curve = np.mean(store[s]["curves"], axis=0)
            ax[0].plot(THRESHOLDS, mean_curve, label=s)
            j = np.argmin(mean_curve)
            ax[0].scatter(THRESHOLDS[j], mean_curve[j], zorder=5)
        ax[0].axhline(np.mean(ref["all_neg"]), ls="--", c="grey", lw=1, label="flag nobody")
        ax[0].set_ylim(0, np.mean(ref["all_neg"]) * 1.15)
        ax[0].set_xlabel("decision threshold"); ax[0].set_ylabel("expected cost per sample (test)")
        ax[0].set_title(f"Cost curves (FN={COST_FN:g}, FP={COST_FP:g}); dots = minimum")
        ax[0].legend()

        grid = np.linspace(0, 1, 200)
        for s in STRATEGIES:
            precs = [np.interp(grid, r[::-1], p[::-1]) for p, r in zip(store[s]["prec"], store[s]["rec"])]
            ax[1].plot(grid, np.mean(precs, axis=0), label=f"{s} (AP={np.mean(store[s]['pr']):.3f})")
        ax[1].axhline(y0.mean(), ls="--", c="grey", lw=1, label="no-skill")
        ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision-recall curves (test)")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig("task3_cost_curves.png", dpi=150)
        print("\nSaved chart: task3_cost_curves.png")
    except ImportError:
        print("\n(matplotlib not installed - skipping charts)")


if __name__ == "__main__":
    main()
