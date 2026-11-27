"""Task 4 - build a deliberately BAD dataset (from the fixed one) to prove the contract fails loudly.
Seeded -> same violations every time. Writes data/bad/*_bad.csv and data/bad/injection_manifest.csv."""
import os
import numpy as np, pandas as pd
from datalens.ingest import SCENARIOS, read

rng = np.random.default_rng(11)
os.makedirs("data/bad", exist_ok=True)
c, o, p = (read(SCENARIOS["fixed"][t]) for t in ("customers", "orders", "products"))
manifest = []

def hit(df, table, col, n, value, problem):
    idx = rng.choice(len(df), n, replace=False)
    if not np.isscalar(value) or isinstance(value, str):
        df[col] = df[col].astype(object)
    df.iloc[idx, df.columns.get_loc(col)] = value
    manifest.append((table, col, problem, n))

# customers
hit(c, "customers", "customer_id", 5, int(c["customer_id"].iloc[0]), "duplicate primary key")
hit(c, "customers", "email", 20, "nobody.example.com", "email without @")
hit(c, "customers", "age", 8, 150, "impossible age")
hit(c, "customers", "age", 6, "twenty", "string in numeric column")
hit(c, "customers", "country", 12, "USA", "inconsistent category")
hit(c, "customers", "segment", 7, "platinum", "unknown category")
hit(c, "customers", "signup_date", 5, "2031-04-15", "future date")
hit(c, "customers", "name", 6, "  Ali Khan ", "stray whitespace")
# orders
hit(o, "orders", "order_id", 5, int(o["order_id"].iloc[0]), "duplicate primary key")
hit(o, "orders", "customer_id", 25, 9999, "orphan customer_id")
hit(o, "orders", "quantity", 10, -3, "negative quantity")
hit(o, "orders", "quantity", 8, 2.5, "fractional quantity")
hit(o, "orders", "unit_price", 12, -5.0, "negative price")
hit(o, "orders", "status", 9, "shipping", "unknown status")
hit(o, "orders", "order_date", 10, "31/12/2024", "wrong date format")
hit(o, "orders", "product_category", 11, "Gadgets", "unknown category")
hit(o, "orders", "quantity", 2000, np.nan, "null explosion (~10% extra missing)")
idx = rng.choice(len(o), 4, replace=False)
o.iloc[idx, o.columns.get_loc("quantity")] = 99; o.iloc[idx, o.columns.get_loc("unit_price")] = 9000.0
manifest.append(("orders", "quantity x unit_price", "line total above 50,000", 4))
# products
hit(p, "products", "product_id", 4, str(p["product_id"].iloc[0]), "duplicate primary key")
hit(p, "products", "product_id", 6, "X12", "bad id pattern")
hit(p, "products", "price", 5, -10.0, "negative price")
hit(p, "products", "stock", 7, -5, "negative stock")
hit(p, "products", "stock", 5, 12.5, "fractional stock")
hit(p, "products", "rating", 6, 7.0, "rating above 5")
hit(p, "products", "weight_kg", 4, 500.0, "impossible weight")
hit(p, "products", "category", 5, "Misc", "unknown category")
hit(p, "products", "product_name", 3, "", "empty name")

c.to_csv("data/bad/customers_bad.csv", index=False)
o.to_csv("data/bad/orders_bad.csv", index=False)
p.to_csv("data/bad/products_bad.csv", index=False)
pd.DataFrame(manifest, columns=["table", "column", "problem", "rows_affected"]).to_csv("data/bad/injection_manifest.csv", index=False)
print(f"injected {len(manifest)} kinds of violations -> data/bad/")
