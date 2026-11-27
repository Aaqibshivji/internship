"""Unit tests for the cleaning module.  Run:  python test_cleaning.py   (or: pytest)"""
import pandas as pd
from datalens.clean import (ChangeLog, r_number, r_date, r_date_range, r_email, r_map, COUNTRY_MAP, chain, r_range,
                      drop_duplicates, clean_customers, clean_orders, clean_products)
from scripts.run_cleaning import run_pipeline, fingerprint

def test_numbers():
    f = r_number("float")
    assert f("$1,200.50") == (1200.5, "currency_symbol_removed")
    assert f("N/A") == (None, "missing_token_to_null")
    assert f("free") == (None, "unparseable_to_null")
    assert f("4.2 kg") == (4.2, "unit_suffix_removed")
    i = r_number("int")
    assert i("34.0") == (34, "numeric_normalized")
    assert i("twenty five") == (25, "word_to_number")
    assert i("3.5") == (None, "non_integer_to_null")
    assert r_number("int", extra={"out of stock": 0})("Out of stock") == (0, "business_rule_mapped")

def test_range_credits_range_rule():
    f = chain(r_number("int"), r_range(0, 120, "age_out_of_range"))
    assert f("250") == (None, "age_out_of_range")
    assert f("-5") == (None, "age_out_of_range")
    assert f("40") == (40, None)

def test_dates():
    assert r_date("15/04/2023") == ("2023-04-15", "date_standardized")
    assert r_date("Apr 15, 2023") == ("2023-04-15", "date_standardized")
    assert r_date("2023-04-15") == "2023-04-15"
    assert r_date("not a date") == (None, "unparseable_date_to_null")
    assert r_date_range("2031-01-15") == (None, "impossible_date_nullified")
    assert r_date_range("1999-12-31") == (None, "impossible_date_nullified")
    assert r_date_range("2024-06-01") == "2024-06-01"

def test_email_and_map():
    assert r_email("bad.example.com") == (None, "invalid_email_nullified")
    assert r_email("A@B.COM") == ("a@b.com", "case_normalized")
    assert r_map(COUNTRY_MAP)("U.S.A.") == ("United States", "category_standardized")

def test_duplicates_keep_first_and_log():
    df = pd.DataFrame({"_row_id": [1, 2, 3], "id": [7, 8, 7], "v": ["a", "b", "a"]})
    log = ChangeLog(); out = drop_duplicates(df, "id", "t", log)
    assert out["_row_id"].tolist() == [1, 2]
    rec = log.to_frame().iloc[0]
    assert rec.row_id == 3 and rec.rule == "exact_duplicate_row" and "row 1" in rec.note

def test_no_impossible_values_survive():
    _, clean, _ = run_pipeline()
    c, o, p = clean["customers"], clean["orders"], clean["products"]
    assert c.age.dropna().between(0, 120).all() and c.customer_id.is_unique
    assert o.quantity.dropna().between(1, 1000).all() and o.unit_price.dropna().gt(0).all() and o.order_id.is_unique
    assert p.rating.dropna().between(1, 5).all() and p.stock.dropna().ge(0).all() and p.product_id.is_unique
    assert c.signup_date.dropna().le("2026-11-27").all() and o.order_date.dropna().le("2026-11-27").all()

def test_every_change_is_logged_and_deterministic():
    raw, clean, audit = run_pipeline()
    for ds in clean:   # rows in = rows out + rows dropped
        assert len(raw[ds]) == len(clean[ds]) + (audit[(audit.dataset == ds) & (audit.action == "row_dropped")]).shape[0]
    assert audit.old_value.ne(audit.new_value).all()          # nothing logged that did not change
    assert fingerprint(clean, audit) == fingerprint(*run_pipeline()[1:])

if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print("PASS", t.__name__)
    print(f"\nAll {len(tests)} tests passed")
