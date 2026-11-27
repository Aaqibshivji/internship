"""Task 2 - generate 3 RAW datasets with injected problems.
Seeded, so you get exactly the same mess every time.
  data/raw/customers.csv  (~5.2k rows)   data/raw/orders.csv (~20.3k rows)   data/raw/products.json (~1k rows)
Injected problems: duplicates, mixed types, impossible values, inconsistent categories,
whitespace/case noise, mixed date formats, invalid emails, missing-value tokens."""
import json, os
import numpy as np, pandas as pd

rng = np.random.default_rng(7)
os.makedirs("data/raw", exist_ok=True)

def inject(vals, rules):
    """rules = [(probability, fn)]; each row gets at most one corruption (probability bands)."""
    r, out = rng.random(len(vals)), list(vals)
    for i, x in enumerate(r):
        lo = 0.0
        for p, fn in rules:
            if x < lo + p:
                out[i] = fn(out[i]); break
            lo += p
    return out

def mix_dates(ts, future_p=0.01):
    fmts = ["%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y", "%Y/%m/%d"]
    idx = rng.integers(0, 4, len(ts))
    out = [t.strftime(fmts[i]) for t, i in zip(ts, idx)]
    return inject(out, [(future_p, lambda _: f"{int(rng.integers(2028, 2035))}-0{int(rng.integers(1, 10))}-15"),
                        (0.01, lambda _: "not a date")])

def add_noise(s):  # whitespace / case noise
    return rng.choice([lambda x: x.upper(), lambda x: x.lower(), lambda x: f"  {x} ", lambda x: x + " "])(s)

# ---------------------------------------------------------------- 1. customers
N = 5000
first = np.array(["ali","sara","john","maria","ahmed","fatima","david","emma","omar","zoya","liam","noor"])
last = np.array(["khan","smith","garcia","ahmed","brown","ali","jones","hussain","miller","malik"])
fn, ln = rng.choice(first, N), rng.choice(last, N)
countries = ["United States","United Kingdom","Pakistan","Germany","India","Canada"]
country_var = {"United States": ["USA","U.S.A.","us","united states","United States of America"],
               "United Kingdom": ["UK","u.k.","great britain","england"],
               "Pakistan": ["PK","pakistan","PAK"], "Germany": ["DE","germany","Deutschland"],
               "India": ["india","IND"], "Canada": ["CA","canada","CAN"]}
cust = pd.DataFrame({
    "customer_id": [str(i) for i in range(1, N + 1)],
    "name": [f"{a.title()} {b.title()}" for a, b in zip(fn, ln)],
    "email": [f"{a}.{b}{i}@example.com" for i, (a, b) in enumerate(zip(fn, ln), 1)],
    "age": [str(a) for a in rng.integers(18, 81, N)],
    "country": rng.choice(countries, N),
    "signup_date": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 2000, N), unit="D"),
    "segment": rng.choice(["bronze", "silver", "gold"], N),
})
cust["signup_date"] = mix_dates(list(cust["signup_date"]))
cust["name"] = inject(cust["name"], [(0.10, add_noise)])
cust["segment"] = inject(cust["segment"], [(0.12, add_noise)])
cust["country"] = inject(cust["country"], [(0.30, lambda c: str(rng.choice(country_var[c])))])
cust["email"] = inject(cust["email"], [(0.02, lambda e: e.replace("@", "")), (0.02, lambda e: e.upper()), (0.02, lambda e: "")])
cust["age"] = inject(cust["age"], [
    (0.03, lambda a: str(rng.choice(["N/A", "unknown", "", "twenty five", "thirty"]))),
    (0.03, lambda a: f"{a}.0"), (0.02, lambda a: f"{a} years"),
    (0.01, lambda a: str(-int(rng.integers(1, 10)))), (0.01, lambda a: str(int(rng.choice([150, 250, 999]))))])
exact = cust.sample(150, random_state=1)
near = cust.sample(100, random_state=2).copy()
near["name"] = [f"  {n.upper()}  " for n in near["name"]]
near["country"] = [str(rng.choice(country_var[c])) if c in country_var else c for c in near["country"]]
cust = pd.concat([cust, exact, near]).sample(frac=1, random_state=3).reset_index(drop=True)
cust.to_csv("data/raw/customers.csv", index=False)

# ---------------------------------------------------------------- 2. orders
M = 20000
price = rng.uniform(5, 500, M).round(2)
orders = pd.DataFrame({
    "order_id": [str(i) for i in range(1, M + 1)],
    "customer_id": [str(c) for c in rng.integers(1, N + 1, M)],
    "product_category": rng.choice(["Electronics", "Grocery", "Fashion", "Home", "Toys"], M),
    "quantity": [str(q) for q in rng.integers(1, 10, M)],
    "unit_price": [str(p) for p in price],
    "order_date": pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 1050, M), unit="D"),
    "status": rng.choice(["shipped", "delivered", "pending", "cancelled"], M),
})
orders["order_date"] = mix_dates(list(orders["order_date"]))
orders["customer_id"] = inject(orders["customer_id"], [(0.01, lambda c: str(int(rng.integers(9000, 9500))))])  # orphans
cat_var = {"Electronics": ["electronics", "ELECTRONICS ", "Electronic", "elec"], "Grocery": ["grocery", " Groceries", "GROCERY"],
           "Fashion": ["fashion", "FASHION", "Fashion "], "Home": ["home", "HOME ", "Home & Garden"], "Toys": ["toys", "TOYS", "Toy"]}
orders["product_category"] = inject(orders["product_category"], [(0.35, lambda c: str(rng.choice(cat_var[c])))])
st_var = {"shipped": ["Shipped", "SHIPPED ", "shpd", "shiped"], "delivered": ["Delivered", "deliverd", "DELIVERED"],
          "pending": ["Pending", "pending ", "PENDING"], "cancelled": ["Cancelled", "canceled", "cancled"]}
orders["status"] = inject(orders["status"], [(0.35, lambda s: str(rng.choice(st_var[s])))])
orders["quantity"] = inject(orders["quantity"], [
    (0.02, lambda q: str(int(rng.choice([0, -1, -3])))), (0.01, lambda q: "9999"),
    (0.02, lambda q: str(rng.choice(["one", "two", "three", "five"]))), (0.01, lambda q: "N/A")])
orders["unit_price"] = inject(orders["unit_price"], [
    (0.20, lambda p: f"${float(p):,.2f}"), (0.02, lambda p: f"-{p}"), (0.01, lambda p: "N/A"), (0.01, lambda p: "free")])
orders = pd.concat([orders, orders.sample(300, random_state=4)]).sample(frac=1, random_state=5).reset_index(drop=True)
orders.to_csv("data/raw/orders.csv", index=False)

# ---------------------------------------------------------------- 3. products (JSON)
P = 1000
adj = ["Smart", "Classic", "Eco", "Pro", "Mini", "Ultra"]; noun = ["Lamp", "Speaker", "Bottle", "Jacket", "Robot", "Blender", "Backpack"]
pcat = ["Electronics", "Home", "Toys", "Fashion", "Grocery"]
prod = pd.DataFrame({
    "product_id": [f"P{i:04d}" for i in range(1, P + 1)],
    "product_name": [f"{rng.choice(adj)} {rng.choice(noun)}" for _ in range(P)],
    "category": rng.choice(pcat, P),
    "price": rng.uniform(3, 900, P).round(2),
    "stock": rng.integers(0, 500, P),
    "rating": rng.uniform(1, 5, P).round(1),
    "weight_kg": rng.gamma(2.0, 1.5, P).round(2),
})
pvar = {"Electronics": ["electronics", "ELECTRONICS", "Elec"], "Home": ["home", "Home & Garden", "HOME"],
        "Toys": ["toys", "Toy", "TOYS "], "Fashion": ["fashion", "FASHION"], "Grocery": ["grocery", "Groceries"]}
prod["category"] = inject(prod["category"], [(0.35, lambda c: str(rng.choice(pvar[c])))])
prod["product_name"] = inject(prod["product_name"], [(0.10, add_noise)])
price_l = inject([float(x) for x in prod["price"]], [(0.15, lambda p: f"${p:,.2f}"), (0.02, lambda p: "N/A"), (0.01, lambda p: -abs(p))])
stock_l = inject([int(x) for x in prod["stock"]], [(0.02, lambda s: -int(rng.integers(1, 50))), (0.03, lambda s: "out of stock"),
                                                    (0.02, lambda s: "ten"), (0.02, lambda s: f"{s} pcs")])
rating_l = inject([float(x) for x in prod["rating"]], [(0.02, lambda r: float(rng.choice([11, 50, -1]))), (0.02, lambda r: "")])
wt_l = inject([float(x) for x in prod["weight_kg"]], [(0.01, lambda w: 0.0), (0.01, lambda w: -w), (0.02, lambda w: f"{w} kg")])
recs = [{"product_id": a, "product_name": b, "category": c, "price": d, "stock": e, "rating": f, "weight_kg": g}
        for a, b, c, d, e, f, g in zip(prod["product_id"], prod["product_name"], prod["category"], price_l, stock_l, rating_l, wt_l)]
rs = np.random.default_rng(6)
dups = [dict(recs[i], product_name=str(recs[i]["product_name"]).upper()) for i in rs.choice(P, 40, replace=False)]
recs = recs + dups
recs = [recs[i] for i in rs.permutation(len(recs))]
with open("data/raw/products.json", "w") as f:
    json.dump(recs, f)
print(f"customers {len(cust)} rows | orders {len(orders)} rows | products {len(recs)} rows")
