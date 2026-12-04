"""Datasets for the Stage 3 analyses (all simulated locally: no downloads, fully reproducible).

* two heavily imbalanced datasets (>= 1:50) for the imbalance / calibration / threshold study
* a loan-default dataset with readable features and a sensitive attribute (sex), for the
  slice analysis and the Fairlearn check.  `sex` is NEVER given to the model as a feature,
  but it influences income and credit history (proxies), which is exactly how unfairness
  appears in real systems.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


def make_imbalanced_datasets(n=60000, seed=0):
    """Two rare-event problems with different structure. Returns {name: (X, y)}."""
    out = {}
    X, y = make_classification(n, 20, n_informative=8, n_redundant=4, weights=[0.99, 0.01],
                               flip_y=0.001, class_sep=1.6, n_clusters_per_class=2, random_state=seed + 11)
    out["fraud_1_in_100"] = (X, y)
    X, y = make_classification(n, 15, n_informative=6, n_redundant=2, weights=[0.982, 0.018],
                               flip_y=0.002, class_sep=1.3, n_clusters_per_class=3, random_state=seed + 12)
    out["rare_event_1_in_55"] = (X, y)
    return out


NUMERIC = ["age", "income", "loan_amount", "debt_ratio", "credit_years", "late_payments"]
CATEGORICAL = ["region", "purpose"]


def make_loan_data(n=20000, seed=0):
    """Returns (features DataFrame, y default flag, sensitive DataFrame with sex and age_band)."""
    rng = np.random.default_rng(seed)
    sex = rng.integers(0, 2, n)                                    # 0 = female, 1 = male
    age = np.clip(rng.normal(40, 12, n), 21, 70).round()
    income = np.exp(rng.normal(10.8, 0.5, n) - 0.35 * (sex == 0))  # structural pay gap
    credit_years = np.clip((age - 18) * rng.uniform(0.2, 0.8, n) - 7 * (sex == 0) * rng.uniform(0, 1, n), 0, 40).round(1)
    loan_amount = income * rng.uniform(0.2, 1.6, n)
    debt_ratio = np.clip(rng.beta(2, 5, n) * 1.2, 0, 1.2)
    late = rng.poisson(0.3 + 1.5 * debt_ratio)
    region = rng.choice(list("ABCDE"), n, p=[0.30, 0.25, 0.20, 0.15, 0.10])
    purpose = rng.choice(["car", "home", "business", "education", "medical"], n, p=[0.3, 0.25, 0.15, 0.2, 0.1])
    ratio = loan_amount / income
    young_low = (age < 32) & (income < np.median(income) * 0.9)
    logit = (-2.6 + 1.6 * (debt_ratio - 0.25) + 0.35 * late - 0.03 * credit_years + 0.5 * np.log(ratio)
             + 2.4 * young_low                                       # planted weakness 1 (an interaction)
             + 1.3 * ((purpose == "business") & (ratio > 1.0))       # planted weakness 2
             + np.where(region == "E", rng.normal(0, 1.8, n), 0.0))  # planted weakness 3: noisy, irreducible
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X = pd.DataFrame({"age": age, "income": income.round(0), "loan_amount": loan_amount.round(0),
                      "debt_ratio": debt_ratio.round(3), "credit_years": credit_years,
                      "late_payments": late, "region": region, "purpose": purpose})
    sens = pd.DataFrame({"sex": np.where(sex == 0, "female", "male"),
                         "age_band": pd.cut(age, [0, 29, 49, 100], labels=["<30", "30-49", "50+"]).astype(str)})
    return X, y, sens
