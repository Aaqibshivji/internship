"""Task 3 - create a COMPLETE (no missing values) customer dataset with a known target.
Features are correlated on purpose, so smart imputation has something to exploit.
Output: data/complete.csv  (6,000 rows).  Seeded -> identical every run."""
import os
import numpy as np, pandas as pd

def make_complete(n=6000, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(40, 12, n), 18, 75)
    income = np.exp(rng.normal(10.5 + 0.012 * (age - 40), 0.35))                 # ~ 36k, right-skewed
    tenure = np.maximum(1, (age - 18) * 12 * rng.uniform(0.05, 0.6, n))          # months as customer
    num_orders = rng.poisson(np.maximum(1, 2 + tenure / 24 + income / 40000)).astype(float)
    avg_basket = np.maximum(5, rng.normal(20 + income / 2000 + 2 * np.log1p(num_orders), 6))
    web_visits = rng.poisson(5 + 1.5 * num_orders).astype(float)
    annual_spend = (0.9 * num_orders * avg_basket + 0.002 * income + 3 * np.sqrt(tenure)
                    + 0.5 * web_visits + rng.normal(0, 60, n))
    return pd.DataFrame({"age": age.round(1), "income": income.round(0), "tenure_months": tenure.round(1),
                         "num_orders": num_orders, "avg_basket": avg_basket.round(2), "web_visits": web_visits,
                         "annual_spend": annual_spend.round(2)})

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = make_complete()
    assert df.isna().sum().sum() == 0
    df.to_csv("data/complete.csv", index=False)
    print(df.shape, "| missing cells:", int(df.isna().sum().sum()))
    print(df.describe().loc[["mean", "std", "min", "max"]].round(1).to_string())
    print("\nCorrelation with annual_spend:\n", df.corr()["annual_spend"].drop("annual_spend").round(2).to_string())
