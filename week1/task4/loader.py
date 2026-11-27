"""Loads the 3 tables for a scenario: raw | clean | fixed | bad."""
import json, os
import pandas as pd

SCENARIOS = {
    "raw":   {"customers": "data/raw/customers.csv", "orders": "data/raw/orders.csv", "products": "data/raw/products.json"},
    "clean": {t: f"data/clean/{t}_clean.csv" for t in ("customers", "orders", "products")},
    "fixed": {t: f"data/fixed/{t}_fixed.csv" for t in ("customers", "orders", "products")},
    "bad":   {t: f"data/bad/{t}_bad.csv" for t in ("customers", "orders", "products")},
}

def resolve(path):
    """Use ./path, else fall back to ../task2/path (so you do not have to copy the Task 2 data)."""
    for p in (path, os.path.join("..", "task2", path)):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{path} not found (looked here and in ../task2/). "
                            f"Copy task2/data/raw and task2/data/clean into task4/data/, "
                            f"and run apply_fixes.py / make_bad_data.py for the fixed and bad scenarios.")

def read(path):
    path = resolve(path)
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            return pd.DataFrame(json.load(f))
    return pd.read_csv(path)

def load(scenario):
    return {t: read(p) for t, p in SCENARIOS[scenario].items()}
