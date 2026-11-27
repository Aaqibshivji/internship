"""Task 5 - build a churn dataset with 3 PLANTED leakage patterns, already split into train / test.

Target: churned (1 = customer left within 30 days after the prediction date).
Prediction date: 2025-06-30  -> only information known on/before that date may be used as a feature.

Planted leaks (the detector has to find these without being told):
  1. TARGET PROXY        final_invoice_sent      - a flag the billing system sets when a customer leaves
  2. FUTURE INFORMATION  last_activity_date      - extracted AFTER the prediction date (retained customers have dates in the future)
  3. DUPLICATES ACROSS SPLIT  ~20% of customers appear twice (two extracts), then a plain random split puts the copies in train AND test

Writes: data/train.csv, data/test.csv, data/data_dictionary.json, data/planted_leaks.json (the answer key)
"""
import json, os
import numpy as np, pandas as pd

SEED, N = 42, 12_000
PREDICTION_DATE = pd.Timestamp("2025-06-30")
rng = np.random.default_rng(SEED)
os.makedirs("data", exist_ok=True)

# ------------------------------------------------------------------ honest features
tenure = np.clip(rng.gamma(2.0, 14.0, N), 1, 72).round().astype(int)
charges = rng.normal(70, 22, N).clip(15, 140).round(2)
tickets = rng.poisson(1.6, N)
session = rng.normal(45, 15, N).clip(2, 120).round(1)
plan = rng.choice(["basic", "standard", "premium"], N, p=[0.45, 0.35, 0.20])
country = rng.choice(["Pakistan", "India", "United States", "United Kingdom", "Germany", "Canada"], N)
payment = rng.choice(["card", "bank_transfer", "wallet"], N, p=[0.55, 0.25, 0.20])
signup = [(PREDICTION_DATE - pd.DateOffset(months=int(t))).strftime("%Y-%m-%d") for t in tenure]

logit = (-0.6 - 0.035 * tenure + 0.028 * (charges - 70) + 0.45 * tickets - 0.025 * (session - 45)
         + np.select([plan == "basic", plan == "premium"], [0.5, -0.5], 0.0)
         + np.where(payment == "wallet", 0.25, 0.0) + rng.normal(0, 0.6, N))
churned = (rng.random(N) < 1 / (1 + np.exp(-logit))).astype(int)

df = pd.DataFrame({"customer_id": np.arange(1, N + 1), "tenure_months": tenure, "monthly_charges": charges,
                   "support_tickets_90d": tickets, "avg_session_minutes": session, "plan": plan,
                   "country": country, "payment_method": payment, "signup_date": signup})

# ------------------------------------------------------------------ LEAK 1: target proxy (3% label noise)
flip = rng.random(N) < 0.03
df["final_invoice_sent"] = np.where(flip, 1 - churned, churned)

# ------------------------------------------------------------------ LEAK 2: future information
# retained customers: 70% have an activity date AFTER the prediction date; churned ones stop before it
days_after = rng.integers(1, 61, N)
days_before = rng.integers(0, 90, N)
retained_future = rng.random(N) < 0.70
offset = np.where(churned == 1, -days_before, np.where(retained_future, days_after, -rng.integers(0, 30, N)))
df["last_activity_date"] = [(PREDICTION_DATE + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in offset]
df["churned"] = churned

# ------------------------------------------------------------------ LEAK 3: duplicated rows across the split
dups = df.sample(frac=0.20, random_state=SEED)                    # second extract of 20% of customers
df = pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
df.insert(0, "record_id", np.arange(1, len(df) + 1))              # unique row id; customer_id repeats
test_mask = rng.random(len(df)) < 0.25                            # plain random split = the mistake
df[~test_mask].to_csv("data/train.csv", index=False)
df[test_mask].to_csv("data/test.csv", index=False)

with open("data/data_dictionary.json", "w") as f:
    json.dump({"target": "churned", "prediction_date": str(PREDICTION_DATE.date()),
               "row_id": "record_id", "entity_id": "customer_id",
               "date_columns": ["signup_date", "last_activity_date"]}, f, indent=2)
with open("data/planted_leaks.json", "w") as f:
    json.dump({"target_proxy": "final_invoice_sent", "future_information": "last_activity_date",
               "duplicates_across_split": "customer_id / identical rows in train and test"}, f, indent=2)
print(f"rows: {len(df):,}  train: {(~test_mask).sum():,}  test: {test_mask.sum():,}  churn rate: {df['churned'].mean():.1%}")
print("wrote data/train.csv, data/test.csv, data/data_dictionary.json, data/planted_leaks.json")
