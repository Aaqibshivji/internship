"""Task 6 - build a REFERENCE dataset and two new batches:
   batch_ok       drawn from the same distribution       -> the monitor must stay quiet (negative control)
   batch_shifted  with planted shifts                    -> the monitor must flag exactly these columns

Planted shifts in batch_shifted (answer key in data/planted_drift.json):
   income        log-mean +0.30 (customers earn ~35% more)       -> SEVERE expected
   num_orders    same mean, much larger spread                   -> shape change
   tenure_months 15% of values become missing                    -> missingness drift
   country       mix changes + a NEW category 'Brazil' (6%)      -> categorical drift / unseen category
   device        mild mix change (mobile up)                     -> moderate
Not shifted (must NOT be flagged): age (tiny +1 year wobble), avg_basket, plan
"""
import json, os
import numpy as np, pandas as pd

os.makedirs("data", exist_ok=True)
N_REF, N_BATCH = 20_000, 5_000

def make(n, seed, shifted=False):
    r = np.random.default_rng(seed)
    countries = ["Pakistan", "India", "United States", "United Kingdom", "Germany"]
    p_country = [0.30, 0.25, 0.20, 0.15, 0.10]
    p_device = [0.55, 0.35, 0.10]
    df = pd.DataFrame({
        "age": r.normal(41 if shifted else 40, 12, n).clip(18, 80).round().astype(int),
        "income": r.lognormal(10.8 + (0.30 if shifted else 0), 0.5, n).round(0),
        "tenure_months": r.gamma(2.0, 14.0, n).clip(1, 72).round(),
        "num_orders": (r.negative_binomial(2, 2 / (2 + 4), n) if shifted else r.poisson(4, n)),
        "avg_basket": r.lognormal(3.5, 0.6, n).round(2),
        "country": r.choice(countries, n, p=p_country),
        "device": r.choice(["mobile", "desktop", "tablet"], n, p=[0.75, 0.18, 0.07] if shifted else p_device),
        "plan": r.choice(["basic", "standard", "premium"], n, p=[0.5, 0.3, 0.2]),
    })
    if shifted:
        brazil = r.random(n) < 0.06
        df.loc[brazil, "country"] = "Brazil"
        df.loc[r.random(n) < 0.15, "tenure_months"] = np.nan
    return df

make(N_REF, 1).to_csv("data/reference.csv", index=False)
make(N_BATCH, 2).to_csv("data/batch_ok.csv", index=False)
make(N_BATCH, 3, shifted=True).to_csv("data/batch_shifted.csv", index=False)
json.dump({"must_flag": ["income", "num_orders", "tenure_months", "country", "device"],
           "must_not_flag": ["age", "avg_basket", "plan"]}, open("data/planted_drift.json", "w"), indent=2)
print(f"reference: {N_REF:,} rows   batch_ok: {N_BATCH:,}   batch_shifted: {N_BATCH:,}")
print("wrote data/reference.csv, batch_ok.csv, batch_shifted.csv, planted_drift.json")
