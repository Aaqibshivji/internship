"""Task 4 - the 'fixed pipeline': repair what the contract found in the Task 2 output.

Finding: the cleaned orders contain orders whose customer_id does not exist in customers (orphans).
Fix:     quarantine them (never silently delete) and log every one.
Writes:  data/fixed/*_fixed.csv, data/fixed/quarantine_orders.csv, reports/fix_log.csv
"""
import os
import pandas as pd
from datalens.ingest import SCENARIOS, read

os.makedirs("data/fixed", exist_ok=True); os.makedirs("reports", exist_ok=True)
customers, orders, products = (read(SCENARIOS["clean"][t]) for t in ("customers", "orders", "products"))

orphan = ~orders["customer_id"].isin(customers["customer_id"])
quarantined, kept = orders[orphan], orders[~orphan]

customers.to_csv("data/fixed/customers_fixed.csv", index=False)
products.to_csv("data/fixed/products_fixed.csv", index=False)
kept.to_csv("data/fixed/orders_fixed.csv", index=False)
quarantined.to_csv("data/fixed/quarantine_orders.csv", index=False)

log = quarantined[["source_row_id", "order_id", "customer_id"]].assign(
    rule="orphan_customer_quarantined", action="row_moved_to_quarantine")
log.to_csv("reports/fix_log.csv", index=False)
print(f"orders in: {len(orders):,}  kept: {len(kept):,}  quarantined (orphan customer_id): {len(quarantined):,}")
print("wrote data/fixed/*_fixed.csv, data/fixed/quarantine_orders.csv, reports/fix_log.csv")
