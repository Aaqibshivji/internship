"""Create artificial missingness with a known mechanism (Task 3).

MCAR  Missing Completely At Random : P(missing) is the same for every row.
MAR   Missing At Random            : P(missing) depends on ANOTHER, always-observed column (the 'driver').
MNAR  Missing Not At Random        : P(missing) depends on the column's OWN value (high values hide themselves).
Every mechanism is calibrated so the average missing rate equals the requested rate."""
import numpy as np, pandas as pd

TARGET_COLS = ["income", "tenure_months", "avg_basket"]                    # columns that receive missing values
DRIVERS = {"income": "age", "tenure_months": "num_orders", "avg_basket": "web_visits"}   # MAR drivers (never missing)
MECHANISMS = ["MCAR", "MAR", "MNAR"]

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def calibrated_probs(score, rate, slope=2.0):
    """P(missing) = sigmoid(a + slope*z). Bisection finds `a` so that mean(P) == rate."""
    z = (score - score.mean()) / score.std()
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(mid + slope * z).mean() < rate: lo = mid
        else: hi = mid
    return _sigmoid((lo + hi) / 2 + slope * z)

def make_masks(df, mechanism, rate, rng, cols=TARGET_COLS, drivers=DRIVERS):
    """Return a boolean DataFrame (True = this cell becomes missing)."""
    n, masks = len(df), {}
    for c in cols:
        if mechanism == "MCAR":   p = np.full(n, rate)
        elif mechanism == "MAR":  p = calibrated_probs(df[drivers[c]].to_numpy(float), rate)
        elif mechanism == "MNAR": p = calibrated_probs(df[c].to_numpy(float), rate)
        else: raise ValueError(mechanism)
        masks[c] = rng.random(n) < p
    return pd.DataFrame(masks, index=df.index)

def apply_missingness(df, mechanism, rate, seed, cols=TARGET_COLS, drivers=DRIVERS):
    rng = np.random.default_rng([seed, MECHANISMS.index(mechanism), int(round(rate * 100))])
    masks = make_masks(df, mechanism, rate, rng, cols, drivers)
    out = df.copy()
    for c in cols:
        out.loc[masks[c], c] = np.nan
    return out, masks

def diagnostics(df_true, masks, drivers=DRIVERS):
    """Proof that a mechanism behaves as claimed. Standardised mean difference (missing minus observed):
    ~0 means 'unrelated'. MAR -> driver column differs; MNAR -> the column's own value differs."""
    rows = []
    for c in masks.columns:
        m = masks[c].to_numpy()
        def smd(x):
            x = df_true[x].to_numpy(float)
            return (x[m].mean() - x[~m].mean()) / x.std()
        rows.append({"column": c, "missing_rate": round(m.mean(), 3),
                     "own_value_diff": round(smd(c), 2), "driver": drivers[c], "driver_diff": round(smd(drivers[c]), 2)})
    return pd.DataFrame(rows)
