"""Task 4 - the DATA CONTRACT, written as a registry of checks.

Every check is a small pure-pandas function:   fn(series, ctx) -> boolean Series (True = row passes)
 - nulls pass value checks (missing values are policed by the not-null / null-rate checks instead)
 - ctx["tables"] gives access to the other tables (needed for referential integrity / business rules)

contract.py turns this registry into Pandera schemas. Keeping the logic here (without Pandera)
means the same checks can be unit-tested and reused (e.g. by DataLens later).
"""
import numbers
from dataclasses import dataclass
from typing import Callable

import pandas as pd

# ------------------------------------------------------------------ contract configuration
REFERENCE_DATE = pd.Timestamp("2025-12-31")      # fixed (not "today") so results are reproducible
COUNTRIES = ["United States", "United Kingdom", "Pakistan", "Germany", "India", "Canada"]
SEGMENTS = ["bronze", "silver", "gold"]
STATUSES = ["pending", "shipped", "delivered", "cancelled"]
CATEGORIES = ["Electronics", "Fashion", "Home", "Toys", "Grocery"]
EMAIL_RE = r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$"
ISO_DATE_RE = r"^\d{4}-\d{2}-\d{2}$"
PRODUCT_ID_RE = r"^P\d{4}$"

COLUMNS = {
    "customers": ["source_row_id", "customer_id", "name", "email", "age", "country", "signup_date", "segment"],
    "orders": ["source_row_id", "order_id", "customer_id", "product_category", "quantity", "unit_price",
               "order_date", "status"],
    "products": ["source_row_id", "product_id", "product_name", "category", "price", "stock", "rating",
                 "weight_kg"],
}
OPTIONAL_COLUMNS = {"source_row_id"}             # added by the Task 2 pipeline; absent in raw files


# ------------------------------------------------------------------ helpers
def _b(x):                      # boolean Series, NA -> False
    return x.fillna(False).astype(bool)

def _num(s):
    return pd.to_numeric(s, errors="coerce")

def _str(s):
    return s.astype("string")

def _dates(s):
    return pd.to_datetime(_str(s), format="%Y-%m-%d", errors="coerce")


# ------------------------------------------------------------------ check factories
def not_null():
    return lambda s, ctx: ~s.isna()

def unique():
    return lambda s, ctx: ~s.duplicated(keep=False) | s.isna()

def is_number():
    def f(s, ctx):
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            return pd.Series(True, index=s.index)
        return s.isna() | s.map(lambda v: isinstance(v, numbers.Number) and not isinstance(v, bool))
    return f

def integer_valued():
    def f(s, ctx):
        v = _num(s)
        return s.isna() | (v.notna() & ((v % 1) == 0))
    return f

def num_range(lo, hi, lo_inclusive=True):
    def f(s, ctx):
        v = _num(s)
        return s.isna() | ((v >= lo) if lo_inclusive else (v > lo)) & (v <= hi)
    return f

def max_one_decimal():
    def f(s, ctx):
        v = _num(s) * 10
        return s.isna() | ((v - v.round()).abs() < 1e-6)
    return f

def in_set(values):
    return lambda s, ctx: s.isna() | s.isin(values)

def matches(pattern):
    return lambda s, ctx: s.isna() | _b(_str(s).str.match(pattern))

def clean_text():
    """Non-empty and no leading/trailing whitespace."""
    def f(s, ctx):
        t = _str(s)
        return s.isna() | (_b(t == t.str.strip()) & _b(t.str.len() > 0))
    return f

def iso_date():
    return lambda s, ctx: s.isna() | (_b(_str(s).str.match(ISO_DATE_RE)) & _dates(s).notna())

def date_between(lo, hi):
    return lambda s, ctx: s.isna() | _b((_dates(s) >= pd.Timestamp(lo)) & (_dates(s) <= pd.Timestamp(hi)))

def null_rate_max(threshold):
    """If the column's null rate is above the threshold, every null row is reported."""
    def f(s, ctx):
        if s.isna().mean() <= threshold:
            return pd.Series(True, index=s.index)
        return ~s.isna()
    return f

def exists_in(table, column):
    def f(s, ctx):
        ref = _num(ctx["tables"][table][column]).dropna()
        return s.isna() | _b(_num(s).isin(set(ref)))
    return f

def value_exists_in(table, column):
    return lambda s, ctx: s.isna() | s.isin(set(ctx["tables"][table][column].dropna()))

def line_total_max(limit):
    def f(s, ctx):
        o = ctx["tables"]["orders"]
        total = _num(o["quantity"]) * _num(o["unit_price"])
        return total.isna() | (total <= limit)
    return f

def order_not_before_signup():
    def f(s, ctx):
        c, o = ctx["tables"]["customers"], ctx["tables"]["orders"]
        signup = _dates(c["signup_date"]).copy()
        signup.index = _num(c["customer_id"])
        signup = signup[~signup.index.duplicated()]
        sd = _num(o["customer_id"]).map(signup)
        od = _dates(o["order_date"])
        return sd.isna() | od.isna() | _b(od >= sd)
    return f


# ------------------------------------------------------------------ the registry
@dataclass(frozen=True)
class Check:
    name: str
    table: str
    column: str
    kind: str          # completeness | type | uniqueness | range | format | domain | referential | business
    description: str
    fn: Callable
    severity: str = "error"      # "error" fails the run; "warn" is reported but does not fail it


CHECKS: list = []

def add(table, column, slug, kind, description, fn, severity="error"):
    CHECKS.append(Check(f"{table}.{column}.{slug}", table, column, kind, description, fn, severity))

# ---- customers
add("customers", "customer_id", "not_null", "completeness", "customer_id is never missing", not_null())
add("customers", "customer_id", "is_number", "type", "customer_id is numeric (no strings)", is_number())
add("customers", "customer_id", "unique", "uniqueness", "customer_id is unique (primary key)", unique())
add("customers", "customer_id", "positive", "range", "customer_id >= 1", num_range(1, 10**9))
add("customers", "name", "clean_text", "format", "name is non-empty with no leading/trailing spaces", clean_text())
add("customers", "email", "valid_format", "format", "email looks like name@domain.tld", matches(EMAIL_RE))
add("customers", "email", "unique", "uniqueness", "email is unique per customer", unique())
add("customers", "email", "null_rate", "completeness", "at most 10% of emails missing", null_rate_max(0.10))
add("customers", "age", "is_number", "type", "age is numeric (no strings like 'twenty')", is_number())
add("customers", "age", "range_18_100", "range", "age between 18 and 100", num_range(18, 100))
add("customers", "age", "null_rate", "completeness", "at most 10% of ages missing", null_rate_max(0.10))
add("customers", "country", "allowed_values", "domain", f"country is one of {COUNTRIES}", in_set(COUNTRIES))
add("customers", "segment", "allowed_values", "domain", f"segment is one of {SEGMENTS}", in_set(SEGMENTS))
add("customers", "signup_date", "iso_format", "format", "signup_date is a real YYYY-MM-DD date", iso_date())
add("customers", "signup_date", "business_window", "business", "signup between 2020-01-01 and the reference date (no future signups)", date_between("2020-01-01", REFERENCE_DATE))
add("customers", "signup_date", "null_rate", "completeness", "at most 5% of signup dates missing", null_rate_max(0.05))

# ---- orders
add("orders", "order_id", "not_null", "completeness", "order_id is never missing", not_null())
add("orders", "order_id", "unique", "uniqueness", "order_id is unique (primary key)", unique())
add("orders", "customer_id", "exists_in_customers", "referential", "every order's customer_id exists in customers", exists_in("customers", "customer_id"))
add("orders", "product_category", "allowed_values", "domain", f"category is one of {CATEGORIES}", in_set(CATEGORIES))
add("orders", "product_category", "exists_in_products", "referential", "order category exists in products.category", value_exists_in("products", "category"))
add("orders", "quantity", "is_number", "type", "quantity is numeric", is_number())
add("orders", "quantity", "integer_valued", "type", "quantity is a whole number", integer_valued())
add("orders", "quantity", "range_1_100", "range", "quantity between 1 and 100", num_range(1, 100))
add("orders", "quantity", "null_rate", "completeness", "at most 10% of quantities missing", null_rate_max(0.10))
add("orders", "unit_price", "is_number", "type", "unit_price is numeric", is_number())
add("orders", "unit_price", "range_0_10000", "range", "unit_price > 0 and <= 10,000", num_range(0, 10_000, lo_inclusive=False))
add("orders", "unit_price", "null_rate", "completeness", "at most 10% of prices missing", null_rate_max(0.10))
add("orders", "status", "allowed_values", "domain", f"status is one of {STATUSES}", in_set(STATUSES))
add("orders", "order_date", "iso_format", "format", "order_date is a real YYYY-MM-DD date", iso_date())
add("orders", "order_date", "business_window", "business", "orders between 2023-01-01 and the reference date (no future orders)", date_between("2023-01-01", REFERENCE_DATE))
add("orders", "order_date", "null_rate", "completeness", "at most 5% of order dates missing", null_rate_max(0.05))
add("orders", "quantity", "line_total_max", "business", "quantity x unit_price <= 50,000 per order line", line_total_max(50_000))
add("orders", "order_date", "not_before_signup", "business", "order is not dated before the customer signed up (WARNING only)", order_not_before_signup(), severity="warn")

# ---- products
add("products", "product_id", "not_null", "completeness", "product_id is never missing", not_null())
add("products", "product_id", "unique", "uniqueness", "product_id is unique (primary key)", unique())
add("products", "product_id", "pattern", "format", "product_id looks like P0000", matches(PRODUCT_ID_RE))
add("products", "product_name", "clean_text", "format", "product_name is non-empty with no stray spaces", clean_text())
add("products", "category", "allowed_values", "domain", f"category is one of {CATEGORIES}", in_set(CATEGORIES))
add("products", "price", "is_number", "type", "price is numeric (no '$' strings)", is_number())
add("products", "price", "range_0_10000", "range", "price > 0 and <= 10,000", num_range(0, 10_000, lo_inclusive=False))
add("products", "price", "null_rate", "completeness", "at most 10% of prices missing", null_rate_max(0.10))
add("products", "stock", "integer_valued", "type", "stock is a whole number", integer_valued())
add("products", "stock", "non_negative", "range", "stock >= 0", num_range(0, 10**7))
add("products", "rating", "range_1_5", "range", "rating between 1 and 5", num_range(1, 5))
add("products", "rating", "one_decimal", "format", "rating has at most one decimal place", max_one_decimal())
add("products", "rating", "null_rate", "completeness", "at most 10% of ratings missing", null_rate_max(0.10))
add("products", "weight_kg", "range_0_50", "range", "weight > 0 and <= 50 kg", num_range(0, 50, lo_inclusive=False))


# ------------------------------------------------------------------ plain-pandas evaluator
def failing_rows(check, tables):
    """Boolean Series of rows that FAIL this check, or None if the column is missing."""
    df = tables[check.table]
    if check.column not in df.columns:
        return None
    ok = _b(check.fn(df[check.column], {"tables": tables}))
    return ~ok
