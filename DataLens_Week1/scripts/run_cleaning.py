"""Run the full Task 2 pipeline:  python run_cleaning.py
Reads data/raw/*, writes data/clean/*, reports/audit_log.csv, reports/cleaning_summary*.csv, reports/manifest.json
and proves determinism by running the whole pipeline twice and comparing SHA-256 hashes."""
import hashlib, json, os
import pandas as pd
from datalens.clean import ChangeLog, clean_customers, clean_orders, clean_products

def load_raw():
    csv = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
    with open("data/raw/products.json") as f:
        products = pd.DataFrame(json.load(f))
    return {"customers": csv("data/raw/customers.csv"), "orders": csv("data/raw/orders.csv"), "products": products}

def run_pipeline():
    raw, log = load_raw(), ChangeLog()
    clean = {"customers": clean_customers(raw["customers"], log), "orders": clean_orders(raw["orders"], log),
             "products": clean_products(raw["products"], log)}
    return raw, clean, log.to_frame()

def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def fingerprint(clean, audit):
    h = {k: sha(v.to_csv(index=False, lineterminator="\n")) for k, v in clean.items()}
    h["audit_log"] = sha(audit.to_csv(index=False, lineterminator="\n"))
    return h

if __name__ == "__main__":
    os.makedirs("data/clean", exist_ok=True); os.makedirs("reports", exist_ok=True)
    raw, clean, audit = run_pipeline()
    for name, df in clean.items():
        df.to_csv(f"data/clean/{name}_clean.csv", index=False, lineterminator="\n")
    audit.to_csv("reports/audit_log.csv", index=False, lineterminator="\n")

    # ---- summaries
    rows = []
    for ds in clean:
        a = audit[audit.dataset == ds]
        rows.append({"dataset": ds, "rows_in": len(raw[ds]), "rows_out": len(clean[ds]),
                     "rows_dropped": int((a.action == "row_dropped").sum()),
                     "rows_altered": int(a.loc[a.action != "row_dropped", "row_id"].nunique()),
                     "cells_changed": int((a.action != "row_dropped").sum()),
                     "nulls_introduced": int((a.action == "nullified").sum())})
    summary = pd.DataFrame(rows); summary.to_csv("reports/cleaning_summary.csv", index=False)
    by_rule = audit.groupby(["dataset", "rule", "action"]).size().reset_index(name="count").sort_values(["dataset", "count"], ascending=[True, False])
    by_rule.to_csv("reports/cleaning_summary_by_rule.csv", index=False)

    # ---- determinism proof: run everything a second time and compare hashes
    h1 = fingerprint(clean, audit)
    _, clean2, audit2 = run_pipeline()
    h2 = fingerprint(clean2, audit2)
    ok = h1 == h2
    with open("reports/manifest.json", "w") as f:
        json.dump({"sha256": h1, "deterministic_rerun_identical": ok}, f, indent=2)

    print(summary.to_string(index=False)); print()
    print(by_rule.groupby("dataset").head(6).to_string(index=False)); print()
    print("Distinct categories after cleaning:")
    print("  customers.country   :", sorted(clean["customers"].country.dropna().unique()))
    print("  orders.status       :", sorted(clean["orders"].status.dropna().unique()))
    print("  orders.category     :", sorted(clean["orders"].product_category.dropna().unique()))
    print("  products.category   :", sorted(clean["products"].category.dropna().unique()))
    print("\nDETERMINISM CHECK:", "PASS (two runs are byte-identical)" if ok else "FAIL")
