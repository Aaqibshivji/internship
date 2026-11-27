"""Generate a reproducible synthetic 2M-row sales dataset (CSV + Parquet) and a small dimension table."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)          # fixed seed -> reproducible
N = 2_000_000
df = pd.DataFrame({
    "order_id": np.arange(N),
    "customer_id": rng.integers(0, 100_000, N),
    "category": rng.choice(["electronics","grocery","fashion","home","toys","sports"], N),
    "region": rng.choice(["north","south","east","west","central"], N),
    "amount": rng.gamma(2.0, 50.0, N).round(2),
    "quantity": rng.integers(1, 10, N),
    "order_date": pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, N), unit="D"),
    "rating": rng.normal(3.8, 1.0, N).clip(1, 5).round(1),
})
df.to_csv("data/sales.csv", index=False)
df.to_parquet("data/sales.parquet", index=False)
cust = pd.DataFrame({"customer_id": np.arange(100_000),
                     "segment": rng.choice(["bronze","silver","gold"], 100_000),
                     "age": rng.integers(18, 80, 100_000)})
cust.to_parquet("data/customers.parquet", index=False)
print(df.shape, cust.shape)
