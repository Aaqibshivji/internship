"""
Week 2 - Task 4: Calibration study
Evaluate the reliability of 5 models, apply Platt (sigmoid) and isotonic calibration, and report
Brier score and Expected Calibration Error (ECE) before and after.

Protocol (no leakage):
  train 40% -> fit the model
  calib 20% -> fit the calibrator (Platt or isotonic) on the model's scores
  test  40% -> report everything
Repeated over N_REPEATS seeds (mean +/- std). Reliability diagrams use repeat 0.

Platt scaling : p = sigmoid(a * score + b)           (2 parameters, smooth, low variance)
Isotonic      : p = monotone step function of score  (flexible, needs more data)

Run:  python task4_calibration.py
Needs: numpy, scikit-learn, matplotlib (optional, for the reliability diagrams)
"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

N_REPEATS = 3
N_BINS = 10


# ---------------------------------------------------------------- data
def make_data(seed):
    return make_classification(
        n_samples=30_000, n_features=20, n_informative=6, n_redundant=4,
        weights=[0.7, 0.3], flip_y=0.05, class_sep=0.8, n_clusters_per_class=3,
        random_state=seed)


# ---------------------------------------------------------------- metrics
def brier(y, p):
    return np.mean((p - y) ** 2)


def reliability_bins(y, p, n_bins=N_BINS):
    """Return (mean predicted prob, observed positive rate, count) per equal-width bin."""
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    conf, acc, cnt = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            conf.append(p[m].mean()); acc.append(y[m].mean()); cnt.append(m.sum())
    return np.array(conf), np.array(acc), np.array(cnt)


def ece(y, p, n_bins=N_BINS):
    """Expected Calibration Error: weighted mean |observed rate - mean predicted prob| over bins."""
    conf, acc, cnt = reliability_bins(y, p, n_bins)
    return np.sum(cnt * np.abs(acc - conf)) / cnt.sum()


# ---------------------------------------------------------------- models
class Scored:
    """Wraps a classifier so that .score(X) returns a raw score and .prob(X) the UNcalibrated
    probability-like output in [0,1] (LinearSVC has no probabilities -> min-max scaled margin)."""

    def __init__(self, name, model):
        self.name, self.model = name, model

    def fit(self, X, y):
        self.model.fit(X, y)
        if hasattr(self.model, "predict_proba"):
            self.uses_proba = True
        else:
            self.uses_proba = False
            d = self.model.decision_function(X)
            self.lo, self.hi = d.min(), d.max()
        return self

    def score(self, X):
        if self.uses_proba:
            return self.model.predict_proba(X)[:, 1]
        return self.model.decision_function(X)

    def prob(self, X):
        s = self.score(X)
        if self.uses_proba:
            return s
        return np.clip((s - self.lo) / (self.hi - self.lo), 0, 1)


def get_models(seed):
    return [
        Scored("LogisticReg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        Scored("NaiveBayes", GaussianNB()),
        Scored("RandomForest", RandomForestClassifier(n_estimators=200, min_samples_leaf=1, n_jobs=-1, random_state=seed)),
        Scored("LinearSVC", make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=20000, random_state=seed))),
        Scored("GradBoosting", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=seed)),
    ]


# ---------------------------------------------------------------- calibrators
def fit_platt(score_cal, y_cal, raw_prob_is_proba):
    """Platt scaling: logistic regression on the score (use the logit of probabilities)."""
    f = (lambda s: np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))) if raw_prob_is_proba else (lambda s: s)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(f(score_cal).reshape(-1, 1), y_cal)
    return lambda s: lr.predict_proba(f(s).reshape(-1, 1))[:, 1]


def fit_isotonic(score_cal, y_cal):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(score_cal, y_cal)
    return iso.predict


def main():
    names = [m.name for m in get_models(0)]
    res = {n: {"brier": {"raw": [], "platt": [], "iso": []}, "ece": {"raw": [], "platt": [], "iso": []}} for n in names}
    first = {}    # repeat-0 test predictions for plotting
    sample_size_exp = []

    for rep in range(N_REPEATS):
        X, y = make_data(rep)
        Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.6, stratify=y, random_state=rep)
        Xcal, Xte, ycal, yte = train_test_split(Xtmp, ytmp, test_size=2 / 3, stratify=ytmp, random_state=rep)

        for m in get_models(rep):
            m.fit(Xtr, ytr)
            s_cal, s_te = m.score(Xcal), m.score(Xte)
            raw = m.prob(Xte)
            platt = fit_platt(s_cal, ycal, m.uses_proba)(s_te)
            iso_fn = fit_isotonic(s_cal, ycal)
            iso = iso_fn(s_te)
            for key, p in [("raw", raw), ("platt", platt), ("iso", iso)]:
                res[m.name]["brier"][key].append(brier(yte, p))
                res[m.name]["ece"][key].append(ece(yte, p))
            if rep == 0:
                first[m.name] = (yte, raw, platt, iso)

            # extra: how does isotonic vs Platt behave with a SMALL calibration set? (RandomForest only)
            if m.name == "RandomForest":
                rng = np.random.default_rng(rep)
                for n_cal in [100, 300, 1000, len(ycal)]:
                    ix = rng.choice(len(ycal), n_cal, replace=False)
                    p_pl = fit_platt(s_cal[ix], ycal[ix], True)(s_te)
                    p_is = fit_isotonic(s_cal[ix], ycal[ix])(s_te)
                    sample_size_exp.append((n_cal, ece(yte, raw), ece(yte, p_pl), ece(yte, p_is)))
        print(f"  repeat {rep + 1}/{N_REPEATS} done")

    # ------------------------------------------------------------ tables
    ms = lambda v: f"{np.mean(v):.4f}+/-{np.std(v):.4f}"
    for metric, title in [("brier", "BRIER SCORE (lower is better)"), ("ece", f"EXPECTED CALIBRATION ERROR, {N_BINS} bins (lower is better)")]:
        print("\n" + "=" * 86)
        print(title)
        print(f"{'Model':<14}{'before':<20}{'after Platt':<20}{'after isotonic':<20}{'best'}")
        print("-" * 86)
        for n in names:
            r = res[n][metric]
            means = {k: np.mean(r[k]) for k in r}
            best = {"raw": "none (raw)", "platt": "Platt", "iso": "isotonic"}[min(means, key=means.get)]
            print(f"{n:<14}{ms(r['raw']):<20}{ms(r['platt']):<20}{ms(r['iso']):<20}{best}")
        print("=" * 86)

    print("\nCALIBRATION-SET SIZE EFFECT (RandomForest, test ECE, averaged over repeats)")
    print(f"{'n_calib':<10}{'raw':<10}{'Platt':<10}{'isotonic'}")
    for n_cal in sorted({r[0] for r in sample_size_exp}):
        rows = np.array([r[1:] for r in sample_size_exp if r[0] == n_cal])
        print(f"{n_cal:<10}{rows[:, 0].mean():<10.4f}{rows[:, 1].mean():<10.4f}{rows[:, 2].mean():.4f}")

    print("""
HOW TO READ THIS
 * Reliability diagram: if the model says 0.8 for a group of cases, about 80% should be positive.
   Points below the diagonal = over-confident, above = under-confident.
 * Typical patterns: Naive Bayes is over-confident (pushes probabilities to 0/1 because it assumes
   independent features); Random Forest is under-confident near 0 and 1 (averaging trees pulls
   probabilities away from 0/1 - low bins are over-predicted, high bins under-predicted); LinearSVC has no
   probabilities at all (the min-max scaled margin is badly uncalibrated); Logistic Regression is often
   close to calibrated, but here it is mildly over-confident at the top because the data are not linear;
   gradient boosting (log-loss objective) is already close to calibrated.
 * Platt assumes a sigmoid-shaped distortion (good for SVM, NB, small calibration sets); isotonic
   fits any monotone shape (good when you have lots of calibration data, can overfit when you don't).
 * Calibration fixes the PROBABILITIES, not the ranking: ROC-AUC barely changes. Calibrators must be
   fitted on data the model has not trained on, otherwise you calibrate to overfit scores.""")

    # ------------------------------------------------------------ plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 5, figsize=(21, 8), gridspec_kw={"height_ratios": [3, 1]}, sharex="col")
        for j, n in enumerate(names):
            yte, raw, platt, iso = first[n]
            ax = axes[0, j]
            ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
            for p, lab, style in [(raw, "before", "o-"), (platt, "Platt", "s-"), (iso, "isotonic", "^-")]:
                c, a, _ = reliability_bins(yte, p)
                ax.plot(c, a, style, ms=4, label=f"{lab} (ECE {ece(yte, p):.3f})")
            ax.set_title(n); ax.set_ylabel("observed positive rate" if j == 0 else ""); ax.legend(fontsize=7, loc="upper left")
            axes[1, j].hist(raw, bins=30, color="grey")
            axes[1, j].set_xlabel("mean predicted probability (before)"); axes[1, j].set_ylabel("count" if j == 0 else "")
        fig.suptitle("Reliability diagrams (test set, repeat 0) with histogram of uncalibrated predictions")
        fig.tight_layout()
        fig.savefig("task4_reliability.png", dpi=130)
        print("\nSaved chart: task4_reliability.png")
    except ImportError:
        print("\n(matplotlib not installed - skipping charts)")


if __name__ == "__main__":
    main()
