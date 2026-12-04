"""
Week 2 - Task 5: Slice and error analysis
Break one model's errors down by feature slices, find the 3 worst slices, propose and TEST fixes.

Dataset: simulated loan-default data (40,000 rows) with named, readable features. The generator plants
three weak spots (revealed at the END of the output so you can check the search found them).

Protocol (avoids fooling yourself):
  DEV (60%)  - slice discovery, using 5-fold OUT-OF-FOLD predictions of the baseline model
  TEST (40%) - never used for discovery. Used to (a) check the slices really are worse on new data
               and (b) evaluate fixes that were trained on DEV only.

Slice search: all 1-feature and 2-feature slices (numeric features cut into quantile bins).
Each slice is scored by how much its mean log-loss exceeds the rest of the data, with a conservative
lower confidence bound (z = 3.5, because thousands of slices are tested - multiple-comparison risk).
The worst slice is removed from the data and the search is repeated, so the 3 slices have different root causes.

Run:  python task5_slice_error_analysis.py
Needs: numpy, pandas, scikit-learn, (matplotlib optional)   ->  pip install pandas
"""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 0
N_BINS = 5            # quantile bins per numeric feature
MIN_SUPPORT = 300     # minimum rows in a slice (and in its complement)
Z = 3.5               # conservative bound because many slices are tested
SLICE_NUM = ["age", "income", "employment_years", "loan_amount", "debt_ratio",
             "credit_history_years", "late_payments"]
MODEL_NUM = ["age", "log_income", "employment_years", "log_loan", "debt_ratio",
             "credit_history_years", "late_payments"]
CAT = ["region", "home_ownership", "loan_purpose"]


# ====================================================================== data
def make_data(seed=SEED, n=40_000):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 76, n).astype(float)
    income = np.exp(rng.normal(10.8, 0.6, n))
    emp = (age - 18) * rng.uniform(0, 0.8, n)
    loan = np.exp(rng.normal(9.3, 0.7, n))
    debt = rng.beta(2, 5, n)
    cred = (age - 18) * rng.uniform(0.2, 0.9, n)
    late = rng.poisson(0.4 + 2.0 * debt).astype(float)
    region = rng.choice(list("ABCDE"), n, p=[.30, .30, .20, .17, .03])
    home = rng.choice(["rent", "mortgage", "own"], n, p=[.4, .4, .2])
    purpose = rng.choice(["car", "home_improvement", "education", "medical", "business"], n,
                         p=[.30, .30, .15, .20, .05])
    z = lambda v: (v - v.mean()) / v.std()
    inc_z, loan_z, debt_z, late_z, cred_z = z(np.log(income)), z(np.log(loan)), z(debt), z(late), z(cred)

    logit = (-1.9 + 1.0 * debt_z + 0.4 * late_z + 0.5 * loan_z - 0.6 * inc_z - 0.3 * cred_z
             + 0.3 * (home == "rent"))
    # ---- planted weak spots (a plain linear model cannot represent these) ----
    young_poor = (age < 30) & (income < np.median(income))
    business = purpose == "business"
    region_e = region == "E"
    logit = logit + young_poor * (-2.2 * debt_z)       # 1) debt effect flips sign for young, low-income
    logit = logit + business * (1.5 * inc_z)           # 2) income effect reverses for business loans
    logit = np.where(region_e, 0.3 * logit + rng.normal(0, 2.0, n), logit)  # 3) region E: mostly noise
    y = (rng.random(n) < expit(logit)).astype(int)

    df = pd.DataFrame(dict(age=age, income=income, employment_years=emp, loan_amount=loan, debt_ratio=debt,
                           credit_history_years=cred, late_payments=late, region=region,
                           home_ownership=home, loan_purpose=purpose))
    df["log_income"], df["log_loan"] = np.log(df.income), np.log(df.loan_amount)
    return df, y


# ====================================================================== slices
class Literal:
    """One condition: either feature == value, or lo < feature <= hi."""

    def __init__(self, feat, lo=None, hi=None, value=None):
        self.feat, self.lo, self.hi, self.value = feat, lo, hi, value

    def mask(self, df):
        x = df[self.feat].to_numpy()
        return (x == self.value) if self.value is not None else (x > self.lo) & (x <= self.hi)

    def __str__(self):
        f = lambda v: f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.2f}"
        if self.value is not None:
            return f"{self.feat}={self.value}"
        if np.isinf(self.lo):
            return f"{self.feat}<={f(self.hi)}"
        if np.isinf(self.hi):
            return f"{self.feat}>{f(self.lo)}"
        return f"{f(self.lo)}<{self.feat}<={f(self.hi)}"


def build_literals(dev):
    lits = []
    for c in SLICE_NUM:
        edges = np.unique(np.quantile(dev[c], np.linspace(0, 1, N_BINS + 1)[1:-1]))
        b = [-np.inf, *edges, np.inf]
        last = len(b) - 1
        for i in range(last + 1):
            for j in range(i + 1, last + 1):
                # single quantile bins, plus one-sided ranges (x <= edge, x > edge); not the whole range
                if (j == i + 1 or i == 0 or j == last) and not (i == 0 and j == last):
                    lits.append(Literal(c, lo=b[i], hi=b[j]))
    for c in CAT:
        lits += [Literal(c, value=v) for v in sorted(dev[c].unique())]
    return lits


def slice_mask(df, lits):
    m = np.ones(len(df), bool)
    for l in lits:
        m &= l.mask(df)
    return m


def slice_name(lits):
    return " AND ".join(str(l) for l in lits)


def _rank_slices(df, loss, literals):
    """Score every 1- and 2-feature slice by lower-bound excess log-loss vs the rest of df."""
    n = len(df)
    M = np.array([l.mask(df) for l in literals])
    cands = []

    def consider(mask, lits):
        n1 = int(mask.sum())
        if n1 < MIN_SUPPORT or n - n1 < MIN_SUPPORT:
            return
        a, b = loss[mask], loss[~mask]
        diff = a.mean() - b.mean()
        se = np.sqrt(a.var(ddof=1) / n1 + b.var(ddof=1) / (n - n1))
        cands.append(dict(lits=lits, n=n1, diff=diff, lb=diff - Z * se))

    for i, li in enumerate(literals):
        consider(M[i], (li,))
        for j in range(i + 1, len(literals)):
            if literals[j].feat != li.feat:
                consider(M[i] & M[j], (li, literals[j]))
    cands.sort(key=lambda c: -c["lb"])
    return cands


def find_worst_slices(df, loss, literals, k=3):
    """Greedy 'peeling': take the worst slice, REMOVE its rows, search again. This returns k slices with
    different root causes instead of k fragments of the same weakness."""
    active = np.ones(len(df), bool)
    chosen, first_round = [], None
    for _ in range(k):
        cands = _rank_slices(df[active].reset_index(drop=True), loss[active], literals)
        if first_round is None:
            first_round = cands
        if not cands or cands[0]["lb"] <= 0:
            break
        chosen.append(cands[0])
        active &= ~slice_mask(df, cands[0]["lits"])
    return chosen, first_round, len(first_round)


# ====================================================================== models
def make_linear(extra_cols=()):
    pre = ColumnTransformer([("num", StandardScaler(), MODEL_NUM + list(extra_cols)),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000))])


def make_hgb():
    pre = ColumnTransformer([("num", "passthrough", MODEL_NUM),
                             ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT)])
    return Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, random_state=0))])


def add_slice_features(df, slices, stats):
    """For every discovered slice: an indicator + indicator * each standardised numeric feature
    (lets a linear model fit a different intercept AND different slopes inside the slice)."""
    out, cols = df.copy(), []
    for k, lits in enumerate(slices):
        ind = slice_mask(df, lits).astype(float)
        out[f"s{k}_ind"] = ind
        cols.append(f"s{k}_ind")
        for c in MODEL_NUM:
            out[f"s{k}_x_{c}"] = ind * (df[c] - stats[c][0]) / stats[c][1]
            cols.append(f"s{k}_x_{c}")
    return out, cols


# ====================================================================== metrics
def row_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def summarize(y, p, mask=None):
    if mask is not None:
        y, p = y[mask], p[mask]
    pred = p >= 0.5
    return dict(n=len(y), rate=y.mean(), err=np.mean(pred != y), recall=(pred[y == 1].mean() if y.sum() else np.nan),
                loss=row_loss(y, p).mean())


def main():
    df, y = make_data()
    dev, test, ydev, ytest = train_test_split(df, y, test_size=0.4, stratify=y, random_state=SEED)
    dev, test = dev.reset_index(drop=True), test.reset_index(drop=True)
    print(f"Loan-default data: {len(df)} rows, default rate {y.mean():.3f}; DEV {len(dev)} / TEST {len(test)}")

    # ------------------------------------------------ baseline + discovery on DEV (out-of-fold)
    p_oof = cross_val_predict(make_linear(), dev, ydev, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                              method="predict_proba")[:, 1]
    loss_dev = row_loss(ydev, p_oof)
    base_dev = summarize(ydev, p_oof)
    print(f"\nBASELINE (logistic regression) on DEV, out-of-fold: log-loss {base_dev['loss']:.4f}, "
          f"error {base_dev['err']:.3f}, AUC {roc_auc_score(ydev, p_oof):.3f}")

    literals = build_literals(dev)
    chosen, cands, n_tested = find_worst_slices(dev, loss_dev, literals, k=3)
    print(f"\nSearched {n_tested} slices (1- and 2-feature, min support {MIN_SUPPORT}).")
    print("\nTOP 10 CANDIDATE SLICES BY LOWER-BOUND EXCESS LOG-LOSS (DEV)")
    print(f"{'#':<3}{'slice':<58}{'n':>6}{'excess loss':>13}{'lower bound':>13}")
    for i, c in enumerate(cands[:10], 1):
        print(f"{i:<3}{slice_name(c['lits']):<58}{c['n']:>6}{c['diff']:>13.3f}{c['lb']:>13.3f}")

    slices = [c["lits"] for c in chosen]
    print("\nTHE 3 WORST SLICES (found by peeling: worst slice removed, then search again)")
    print(f"{'slice':<58}{'set':<6}{'n':>6}{'default%':>10}{'error%':>9}{'recall%':>9}{'log-loss':>10}{'rest loss':>11}")

    # baseline fit on all DEV for TEST evaluation
    base = make_linear().fit(dev, ydev)
    p_test = base.predict_proba(test)[:, 1]
    for lits in slices:
        for name, d, yy, pp in [("DEV", dev, ydev, p_oof), ("TEST", test, ytest, p_test)]:
            m = slice_mask(d, lits)
            s, r = summarize(yy, pp, m), summarize(yy, pp, ~m)
            print(f"{slice_name(lits) if name == 'DEV' else '':<58}{name:<6}{s['n']:>6}{100 * s['rate']:>10.1f}"
                  f"{100 * s['err']:>9.1f}{100 * s['recall']:>9.1f}{s['loss']:>10.3f}{r['loss']:>11.3f}")
    print("(If TEST log-loss in the slice is also clearly above 'rest loss', the weakness replicates on unseen data.)")

    # ------------------------------------------------ fixes, trained on DEV, evaluated on TEST
    stats = {c: (dev[c].mean(), dev[c].std()) for c in MODEL_NUM}
    dev_f, extra = add_slice_features(dev, slices, stats)
    test_f, _ = add_slice_features(test, slices, stats)
    in_any_dev = np.any([slice_mask(dev, s) for s in slices], axis=0)
    w = np.where(in_any_dev, 3.0, 1.0)

    fits = {
        "0 baseline (LogReg)": p_test,
        "1 + slice features": make_linear(extra).fit(dev_f, ydev).predict_proba(test_f)[:, 1],
        "2 upweight slices x3": make_linear().fit(dev, ydev, clf__sample_weight=w).predict_proba(test)[:, 1],
        "3 gradient boosting": make_hgb().fit(dev, ydev).predict_proba(test)[:, 1],
    }
    test_masks = [slice_mask(test, s) for s in slices]
    rest_mask = ~np.any(test_masks, axis=0)
    cols = ["overall"] + [f"slice {i + 1}" for i in range(3)] + ["all other rows"]

    print("\nFIX EXPERIMENT - TEST log-loss (lower is better); models trained on DEV only")
    print(f"{'model':<24}" + "".join(f"{c:>16}" for c in cols) + f"{'AUC':>8}")
    table = {}
    for name, pp in fits.items():
        vals = [summarize(ytest, pp)["loss"]] + [summarize(ytest, pp, m)["loss"] for m in test_masks] + \
               [summarize(ytest, pp, rest_mask)["loss"]]
        table[name] = vals
        print(f"{name:<24}" + "".join(f"{v:>16.4f}" for v in vals) + f"{roc_auc_score(ytest, pp):>8.3f}")
    print("slices: " + " | ".join(f"{i + 1} = {slice_name(s)}" for i, s in enumerate(slices)))

    print("""
GROUND TRUTH (revealed now so you can check the search): the generator planted
  (a) young (<30), below-median income borrowers: the effect of debt ratio is REVERSED
  (b) loan_purpose = business: the effect of income is REVERSED
  (c) region = E: the outcome is mostly random noise (irreducible - no model can fix it)

HOW TO WRITE THE ERROR-ANALYSIS DOCUMENT
 1. Overall metrics hide slices: a model with good average loss can be far worse for a group.
 2. For each of the 3 slices give: definition, size, error/recall/log-loss vs the rest, and whether it
    replicates on TEST.
 3. Diagnose WHY (the model is misspecified for that group? too little data? noisy labels?) and match
    the fix to the diagnosis: slice features / a richer model for misspecification, more data or
    reweighting for scarcity, nothing but honesty (or better features) for irreducible noise.
 4. Excess loss is NOT the same as fixable loss. A slice with a ~50% default rate has high log-loss even
    for a perfect model (the outcome is genuinely uncertain). Use the stronger model (fix 3) as a yardstick:
    big drop = misspecification you can fix; small drop = mostly irreducible uncertainty or noise.
 5. Caveats: thousands of slices were searched. We used a conservative bound (z = 3.5, not a formal
    multiple-testing correction) and re-checked on TEST. Single split, so small differences
    (< ~0.01-0.02 log-loss) in the fix table should not be over-read.""")

    # ------------------------------------------------ plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 4.8))
        width = 0.2
        for k, (name, vals) in enumerate(table.items()):
            ax.bar(np.arange(len(cols)) + k * width, vals, width, label=name)
        ax.set_xticks(np.arange(len(cols)) + 1.5 * width)
        ax.set_xticklabels(cols)
        ax.set_ylabel("TEST log-loss")
        ax.set_title("Where does each model lose? (3 worst slices found on DEV)")
        ax.legend()
        fig.tight_layout()
        fig.savefig("task5_slices.png", dpi=150)
        print("\nSaved chart: task5_slices.png")
    except ImportError:
        print("\n(matplotlib not installed - skipping chart)")


if __name__ == "__main__":
    main()
