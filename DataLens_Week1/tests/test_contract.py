"""Unit tests for the contract (no Pandera needed): python test_contract.py"""
import pandas as pd, numpy as np
from datalens import checks as C

def tables():
    return {
        "customers": pd.DataFrame({"customer_id": [1, 2, 3], "name": ["Ali Khan", "Sara Brown", "Zoya Malik"],
            "email": ["a@x.com", "s@x.com", "z@x.com"], "age": [30, 45.0, 60], "country": ["Pakistan", "India", "Canada"],
            "signup_date": ["2021-01-05", "2022-02-06", "2023-03-07"], "segment": ["gold", "silver", "bronze"]}),
        "orders": pd.DataFrame({"order_id": [1, 2, 3], "customer_id": [1, 2, 3], "product_category": ["Toys", "Home", "Fashion"],
            "quantity": [1.0, 2, 3], "unit_price": [10.0, 20, 30], "order_date": ["2024-01-01", "2024-02-02", "2024-03-03"],
            "status": ["shipped", "pending", "delivered"]}),
        "products": pd.DataFrame({"product_id": ["P0001", "P0002", "P0003"], "product_name": ["Mini Lamp", "Pro Robot", "Ultra Bag"],
            "category": ["Toys", "Home", "Fashion"], "price": [5.0, 6, 7], "stock": [1.0, 2, 3], "rating": [4.5, 3.0, 5.0],
            "weight_kg": [1.0, 2, 3]}),
    }

def failed(t):
    out = {}
    for c in C.CHECKS:
        bad = C.failing_rows(c, t)
        if bad is not None and bad.any():
            out[c.name] = int(bad.sum())
    return out

def test_registry():
    assert len(C.CHECKS) >= 25, len(C.CHECKS)
    assert len({c.name for c in C.CHECKS}) == len(C.CHECKS)
    assert {"type", "range", "uniqueness", "referential", "business"} <= {c.kind for c in C.CHECKS}

def test_valid_data_passes_everything():
    assert failed(tables()) == {}

def test_duplicate_key():
    t = tables(); t["orders"].loc[1, "order_id"] = 1
    assert failed(t) == {"orders.order_id.unique": 2}

def test_orphan_customer():
    t = tables(); t["orders"].loc[0, "customer_id"] = 999
    assert failed(t) == {"orders.customer_id.exists_in_customers": 1}

def test_type_violation_string_in_numeric():
    t = tables(); t["customers"]["age"] = t["customers"]["age"].astype(object); t["customers"].loc[0, "age"] = "twenty"
    f = failed(t)
    assert "customers.age.is_number" in f and "customers.age.range_18_100" in f

def test_ranges_and_domains():
    t = tables(); t["products"].loc[0, "rating"] = 7.0; t["customers"].loc[1, "country"] = "USA"
    t["orders"].loc[2, "unit_price"] = -1.0
    f = failed(t)
    assert "products.rating.range_1_5" in f and "customers.country.allowed_values" in f and "orders.unit_price.range_0_10000" in f

def test_future_date_and_format():
    t = tables(); t["orders"].loc[0, "order_date"] = "2031-01-01"; t["orders"].loc[1, "order_date"] = "31/12/2024"
    f = failed(t)
    assert f["orders.order_date.business_window"] == 2 and f["orders.order_date.iso_format"] == 1

def test_null_rate_threshold():
    t = tables(); t["orders"].loc[0, "quantity"] = np.nan          # 1 of 3 missing = 33% > 10%
    assert failed(t) == {"orders.quantity.null_rate": 1}

def test_business_rule_line_total():
    t = tables(); t["orders"].loc[0, "quantity"] = 99; t["orders"].loc[0, "unit_price"] = 9000.0
    assert failed(t) == {"orders.quantity.line_total_max": 1}

def test_missing_column_detected():
    t = tables(); t["customers"] = t["customers"].drop(columns=["email"])
    assert C.failing_rows(next(c for c in C.CHECKS if c.name == "customers.email.valid_format"), t) is None

if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn(); print("PASS", fn.__name__)
    print(f"All {len(tests)} tests passed")
