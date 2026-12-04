"""
Week 2 - Task 2: Split strategy experiment
Compare random, stratified, grouped and time-based splits on ONE dataset and show how
a leaky split inflates results.

Dataset: a simulated "patient visits" table (fully reproducible, no download needed).
  - 300 patients, 8-24 visits each (rows)
  - 4 static patient features (same for every visit of a patient -> act as a fingerprint)
  - 5 visit features
  - target depends on a hidden per-patient effect + visit features
  - the effect of feature x0 DRIFTS over time (concept drift)
So:  random / stratified splits put the same patient in train AND test  -> leakage
     grouped split keeps each patient entirely in train or test          -> honest for new patients
     time split trains on the past, tests on the future                  -> honest for deployment

Run:  python task2_split_strategies.py
Needs: numpy, scikit-learn  (matplotlib optional, for the bar chart)
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, StratifiedGroupKFold, TimeSeriesSplit
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
N_REPEATS = 3       # repeats for the shuffled strategies
N_FOLDS = 5


# ---------------------------------------------------------------- data
def make_data(seed=SEED, n_patients=300):
    rng = np.random.default_rng(seed)
    X_rows, y_rows, g_rows, t_rows = [], [], [], []
    for pid in range(n_patients):
        start = rng.uniform(0, 0.75)
        n_visits = rng.integers(8, 25)
        times = np.sort(start + rng.uniform(0, 0.25, n_visits))
        static = rng.normal(size=4)          # patient fingerprint
        patient_effect = rng.normal(0, 1.5)  # hidden, NOT a function of the fingerprint
        for t in times:
            x = rng.normal(size=5)
            w0 = 1.0 * (1 - 1.5 * t)         # drift: effect of x0 shrinks and flips sign
            logit = -1.2 + patient_effect + w0 * x[0] + 0.5 * x[1]
            y = rng.random() < 1 / (1 + np.exp(-logit))
            X_rows.append(np.r_[static, x])
            y_rows.append(int(y))
            g_rows.append(pid)
            t_rows.append(t)
    X, y = np.array(X_rows), np.array(y_rows)
    groups, time = np.array(g_rows), np.array(t_rows)
    order = np.argsort(time, kind="mergesort")   # sort rows chronologically
    return X[order], y[order], groups[order], time[order]


# ---------------------------------------------------------------- models
def get_models(seed):
    return {
        "RandomForest (can memorise)": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed),
        "LogisticReg (cannot memorise)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    }


# ---------------------------------------------------------------- split strategies
def get_splits(name, X, y, groups, time, rep):
    if name == "random":
        return list(KFold(N_FOLDS, shuffle=True, random_state=rep).split(X))
    if name == "stratified":
        return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=rep).split(X, y))
    if name == "grouped":
        return list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=rep).split(X, y, groups))
    if name == "time-based":
        return list(TimeSeriesSplit(N_FOLDS).split(X))   # rows already sorted by time
    if name == "group+time":
        # test = LATER patients; train = EARLIER patients, using only rows older than the test block
        pids = np.unique(groups)
        first_seen = np.array([time[groups == p].min() for p in pids])
        pids = pids[np.argsort(first_seen)]
        out = []
        for tr_p, te_p in TimeSeriesSplit(N_FOLDS).split(pids):
            te = np.where(np.isin(groups, pids[te_p]))[0]
            tr = np.where(np.isin(groups, pids[tr_p]) & (time < time[te].min()))[0]
            out.append((tr, te))
        return out
    raise ValueError(name)


def diagnostics(name, splits, groups, time):
    """How much leakage does this split contain?"""
    shared, future_leak, pos_rates = [], [], []
    for tr, te in splits:
        shared.append(len(set(groups[tr]) & set(groups[te])) / len(set(groups[te])))
        future_leak.append(np.mean(time[tr] > time[te].min()))   # train rows later than earliest test row
    return np.mean(shared), np.mean(future_leak)


def main():
    X, y, groups, time = make_data()
    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features, {len(np.unique(groups))} patients, "
          f"positive rate = {y.mean():.3f}\n")

    strategies = ["random", "stratified", "grouped", "time-based", "group+time"]
    results = {}   # (strategy, model) -> list of fold AUCs
    accs = {}
    diag = {}
    for s in strategies:
        reps = N_REPEATS if s in ("random", "stratified", "grouped") else 1
        all_splits = []
        for rep in range(reps):
            splits = get_splits(s, X, y, groups, time, rep)
            all_splits += splits
            for mname, model in get_models(rep).items():
                for tr, te in splits:
                    model.fit(X[tr], y[tr])
                    p = model.predict_proba(X[te])[:, 1]
                    results.setdefault((s, mname), []).append(roc_auc_score(y[te], p))
                    accs.setdefault((s, mname), []).append(accuracy_score(y[te], p >= 0.5))
        diag[s] = diagnostics(s, all_splits, groups, time)

    # ----------------------------------------------------------- report
    model_names = list(get_models(0).keys())
    print("=" * 96)
    print(f"{'Split':<12}", end="")
    for m in model_names:
        print(f"{m + ' ROC-AUC':<38}", end="")
    print()
    print("-" * 96)
    for s in strategies:
        print(f"{s:<12}", end="")
        for m in model_names:
            v = np.array(results[(s, m)])
            print(f"{v.mean():.3f} +/- {v.std():.3f}".ljust(38), end="")
        print()
    print("=" * 96)

    print("\nAccuracy (mean over folds):")
    for s in strategies:
        print(f"  {s:<12}" + "   ".join(f"{m.split()[0]}: {np.mean(accs[(s, m)]):.3f}" for m in model_names))

    print("\nLeakage diagnostics (averaged over folds):")
    print(f"  {'split':<12}{'% test patients also in train':<34}{'% train rows newer than earliest test row'}")
    for s in strategies:
        print(f"  {s:<12}{diag[s][0] * 100:>6.1f}%{'':<26}{diag[s][1] * 100:>6.1f}%")

    rf = model_names[0]
    inflation = np.mean(results[("random", rf)]) - np.mean(results[("grouped", rf)])
    gap_time = np.mean(results[("random", rf)]) - np.mean(results[("time-based", rf)])
    print(f"\nRandomForest inflation: random vs grouped = +{inflation:.3f} AUC, random vs time-based = +{gap_time:.3f} AUC")

    print("""
WHY THE NUMBERS DIFFER
 * random / stratified: rows from the same patient land in both train and test. The 4 static
   patient features are a fingerprint, so a flexible model (RandomForest) memorises "patient 17
   has a high hidden effect" and gets test rows right for the wrong reason. Score is inflated.
   Stratified only keeps the class ratio equal in each fold (lower variance); it does NOT fix leakage.
 * grouped: every patient is wholly in train or wholly in test -> estimates performance on NEW
   patients. But it still trains on future rows to predict past ones (see diagnostics), so drift is ignored.
 * time-based: train on the past, test on the future -> captures concept drift, but many test
   patients also appear in training, so patient memorisation still leaks through (partial inflation).
 * group+time: new patients AND the future. Closest to real deployment ("score patients who
   arrive next month"), and the least leaky of all five strategies.
 * LogisticRegression barely changes across splits because it cannot memorise patients - a control
   showing the inflation comes from leakage, not from the split itself. Note that the RandomForest
   looks better than LogisticReg under random splits but is no better (or worse) under leak-free ones:
   a leaky split can even pick the wrong model.
RULE: choose the split that mimics how the model will be used in production.""")

    # ----------------------------------------------------------- optional plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4.5))
        w = 0.35
        for k, m in enumerate(model_names):
            means = [np.mean(results[(s, m)]) for s in strategies]
            stds = [np.std(results[(s, m)]) for s in strategies]
            ax.bar(np.arange(len(strategies)) + k * w, means, w, yerr=stds, capsize=3, label=m)
        ax.set_xticks(np.arange(len(strategies)) + w / 2)
        ax.set_xticklabels(strategies)
        ax.set_ylabel("ROC-AUC")
        ax.set_ylim(0.4, 1.0)
        ax.set_title("Same model, same data - different split strategy")
        ax.legend()
        fig.tight_layout()
        fig.savefig("task2_split_comparison.png", dpi=150)
        print("\nSaved chart: task2_split_comparison.png")
    except ImportError:
        print("\n(matplotlib not installed - skipping chart: pip install matplotlib)")


if __name__ == "__main__":
    main()
