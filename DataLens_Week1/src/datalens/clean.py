"""Deterministic cleaning module with a cell-level audit log (Task 2).

Principles
  * Deterministic: no randomness, no today(), no unordered iteration -> same input = byte-identical output.
  * Every change is logged: dataset, source row, column, rule, action, old value, new value.
  * Impossible values are set to NULL (never silently 'fixed'); imputing them is Task 3's job.
  * Row IDs in the log are the 1-based position of the row in the RAW file / record list.
"""
from __future__ import annotations
import re
from datetime import date, datetime
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ config
REFERENCE_DATE = date(2026, 11, 27)      # fixed on purpose (never date.today()) -> reproducible
MIN_DATE = date(2000, 1, 1)
MISSING_TOKENS = {"", "n/a", "na", "null", "none", "nan", "unknown", "-", "--", "?"}
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y", "%Y/%m/%d"]

COUNTRY_MAP = {
    "usa": "United States", "u.s.a.": "United States", "us": "United States", "united states": "United States",
    "united states of america": "United States",
    "uk": "United Kingdom", "u.k.": "United Kingdom", "united kingdom": "United Kingdom",
    "great britain": "United Kingdom", "england": "United Kingdom",
    "pakistan": "Pakistan", "pk": "Pakistan", "pak": "Pakistan",
    "germany": "Germany", "de": "Germany", "deutschland": "Germany",
    "india": "India", "ind": "India", "canada": "Canada", "ca": "Canada", "can": "Canada"}
CATEGORY_MAP = {
    "electronics": "Electronics", "electronic": "Electronics", "elec": "Electronics",
    "grocery": "Grocery", "groceries": "Grocery", "fashion": "Fashion",
    "home": "Home", "home & garden": "Home", "home and garden": "Home",
    "toys": "Toys", "toy": "Toys"}
STATUS_MAP = {
    "shipped": "shipped", "shpd": "shipped", "shiped": "shipped",
    "delivered": "delivered", "deliverd": "delivered",
    "pending": "pending", "cancelled": "cancelled", "canceled": "cancelled", "cancled": "cancelled"}

ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")

# ------------------------------------------------------------------ audit log
def _is_null(v) -> bool:
    if v is None or v is pd.NA:
        return True
    if isinstance(v, str):
        return False
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False

def _s(v) -> str:
    return "" if _is_null(v) else str(v)

class ChangeLog:
    COLUMNS = ["dataset", "row_id", "column", "rule", "action", "old_value", "new_value", "note"]
    def __init__(self):
        self.rows = []
    def add(self, dataset, row_id, column, rule, action, old, new, note=""):
        self.rows.append((dataset, int(row_id), column, rule, action, _s(old), _s(new), note))
    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.COLUMNS)

# ------------------------------------------------------------------ cell-level rules (return value or (value, rule_tag))
def r_text(v):
    if v is None or _is_null(v):
        return None
    s = " ".join(str(v).split())
    if s.lower() in MISSING_TOKENS:
        return None, "missing_token_to_null"
    return (s, "whitespace_normalized") if s != str(v) else s

def chain(*fns):
    def run(v):
        tag = None
        for f in fns:
            res = f(v)
            v, t = res if isinstance(res, tuple) else (res, None)
            if v is None:
                tag = t or tag          # the rule that nullified the value gets the credit
                break
            tag = tag or t
        return v, tag
    return run

def r_title(v):
    if v is None: return None
    t = v.title(); return (t, "case_normalized") if t != v else v

def r_lower(v):
    if v is None: return None
    t = v.lower(); return (t, "case_normalized") if t != v else v

def r_upper(v):
    if v is None: return None
    t = v.upper(); return (t, "case_normalized") if t != v else v

def r_map(mapping):
    def f(v):
        if v is None: return None
        key = v.lower()
        return (mapping[key], "category_standardized") if key in mapping and mapping[key] != v else v
    return f

def r_email(v):
    if v is None: return None
    s = v.lower()
    if not EMAIL_RE.fullmatch(s):
        return None, "invalid_email_nullified"
    return (s, "case_normalized") if s != v else s

def _words_to_int(t):
    parts = [p for p in re.split(r"[\s-]+", t) if p]
    if len(parts) == 1 and parts[0] in ONES: return ONES[parts[0]]
    if len(parts) == 1 and parts[0] in TENS: return TENS[parts[0]]
    if len(parts) == 2 and parts[0] in TENS and parts[1] in ONES and 1 <= ONES[parts[1]] <= 9:
        return TENS[parts[0]] + ONES[parts[1]]
    return None

def r_number(kind="float", extra=None):
    """Parse messy numbers: '$1,200.50', '34.0', '34 years', 'twenty five', '4.2 kg', 'N/A'."""
    def f(v):
        if v is None or _is_null(v): return None
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            val, tag = float(v), None
        else:
            s = str(v).strip().lower()
            if extra and s in extra: val, tag = float(extra[s]), "business_rule_mapped"
            elif s in MISSING_TOKENS: return None, "missing_token_to_null"
            else:
                t = s.replace("$", "").replace(",", "").replace("usd", "").strip()
                m = re.fullmatch(r"([-+]?\d+(?:\.\d+)?)\s*(years?|yrs?|y|pcs|units?|kg)", t)
                if re.fullmatch(r"[-+]?\d+(\.\d+)?", t):
                    val, tag = float(t), ("currency_symbol_removed" if t != s else "numeric_normalized")
                elif m:
                    val, tag = float(m.group(1)), "unit_suffix_removed"
                elif _words_to_int(t) is not None:
                    val, tag = float(_words_to_int(t)), "word_to_number"
                else:
                    return None, "unparseable_to_null"
        if kind == "int":
            if val != int(val): return None, "non_integer_to_null"
            val = int(val)
        if tag == "numeric_normalized" and str(val) == str(v).strip():
            tag = None                  # already clean, nothing to report
        if tag == "numeric_normalized" and str(val) == str(v).strip():
            tag = None                      # value was already clean -> nothing to log
        return (val, tag) if tag else val
    return f

def r_range(lo, hi, rule):
    def f(v):
        if v is None: return None
        return (None, rule) if (v < lo or v > hi) else v
    return f

def r_date(v):
    if v is None or _is_null(v): return None
    s = str(v).strip()
    if s.lower() in MISSING_TOKENS: return None, "missing_token_to_null"
    for fmt in DATE_FORMATS:
        try:
            iso = datetime.strptime(s, fmt).date().isoformat()
            return iso if iso == s else (iso, "date_standardized")
        except ValueError:
            continue
    return None, "unparseable_date_to_null"

def r_date_range(v):
    if v is None: return None
    d = date.fromisoformat(v)
    return (None, "impossible_date_nullified") if (d > REFERENCE_DATE or d < MIN_DATE) else v

# ------------------------------------------------------------------ engine
def apply_rule(df, col, fn, ds, log, default_rule):
    out = []
    for rid, old in zip(df["_row_id"].tolist(), df[col].tolist()):
        res = fn(old)
        new, tag = res if isinstance(res, tuple) else (res, None)
        new = None if _is_null(new) else new
        if _s(old) != _s(new):
            log.add(ds, rid, col, tag or default_rule, "nullified" if new is None else "standardized", old, new)
        out.append(new)
    df[col] = out

def drop_missing_key(df, key, ds, log):
    keep = []
    for rid, k in zip(df["_row_id"].tolist(), df[key].tolist()):
        if k is None:
            log.add(ds, rid, key, "missing_key_row_dropped", "row_dropped", "", "", "primary key is missing")
        keep.append(k is not None)
    return df[pd.Series(keep, index=df.index)]

def drop_duplicates(df, key, ds, log):
    seen, keep, cols = {}, [], [c for c in df.columns if c != "_row_id"]
    for rid, k, vals in zip(df["_row_id"].tolist(), df[key].tolist(), df[cols].astype(object).where(df[cols].notna(), None).values.tolist()):
        if k in seen:
            first_id, first_vals = seen[k]
            same = [_s(a) for a in vals] == [_s(b) for b in first_vals]
            log.add(ds, rid, key, "exact_duplicate_row" if same else "duplicate_key_keep_first", "row_dropped", k, "",
                    f"duplicate of source row {first_id}")
            keep.append(False)
        else:
            seen[k] = (rid, vals); keep.append(True)
    return df[pd.Series(keep, index=df.index)]

def _finish(df, int_cols):
    df = df.drop(columns=[]).rename(columns={"_row_id": "source_row_id"}).reset_index(drop=True)
    for c in int_cols:
        df[c] = pd.array(df[c].tolist(), dtype="Int64")
    return df

def _prep(raw):
    df = raw.copy().reset_index(drop=True)
    df.insert(0, "_row_id", range(1, len(df) + 1))
    return df

# ------------------------------------------------------------------ dataset pipelines
def clean_customers(raw, log):
    ds, df = "customers", _prep(raw)
    for col, fn, rule in [
        ("customer_id", r_number("int"), "id_normalized"),
        ("name", chain(r_text, r_title), "name_normalized"),
        ("email", chain(r_text, r_email), "email_normalized"),
        ("age", chain(r_number("int"), r_range(0, 120, "age_out_of_range")), "age_normalized"),
        ("country", chain(r_text, r_map(COUNTRY_MAP)), "country_normalized"),
        ("signup_date", chain(r_date, r_date_range), "date_normalized"),
        ("segment", chain(r_text, r_lower), "segment_normalized")]:
        apply_rule(df, col, fn, ds, log, rule)
    df = drop_missing_key(df, "customer_id", ds, log)
    df = drop_duplicates(df, "customer_id", ds, log)
    return _finish(df, ["customer_id", "age"])

def clean_orders(raw, log):
    ds, df = "orders", _prep(raw)
    for col, fn, rule in [
        ("order_id", r_number("int"), "id_normalized"),
        ("customer_id", r_number("int"), "id_normalized"),
        ("product_category", chain(r_text, r_map(CATEGORY_MAP)), "category_normalized"),
        ("quantity", chain(r_number("int"), r_range(1, 1000, "quantity_out_of_range")), "quantity_normalized"),
        ("unit_price", chain(r_number("float"), r_range(0.01, 100000, "price_out_of_range")), "price_normalized"),
        ("order_date", chain(r_date, r_date_range), "date_normalized"),
        ("status", chain(r_text, r_map(STATUS_MAP)), "status_normalized")]:
        apply_rule(df, col, fn, ds, log, rule)
    df = drop_missing_key(df, "order_id", ds, log)
    df = drop_duplicates(df, "order_id", ds, log)
    return _finish(df, ["order_id", "customer_id", "quantity"])

def clean_products(raw, log):
    ds, df = "products", _prep(raw)
    for col, fn, rule in [
        ("product_id", chain(r_text, r_upper), "id_normalized"),
        ("product_name", chain(r_text, r_title), "name_normalized"),
        ("category", chain(r_text, r_map(CATEGORY_MAP)), "category_normalized"),
        ("price", chain(r_number("float"), r_range(0.01, 100000, "price_out_of_range")), "price_normalized"),
        ("stock", chain(r_number("int", extra={"out of stock": 0}), r_range(0, 1_000_000, "stock_out_of_range")), "stock_normalized"),
        ("rating", chain(r_number("float"), r_range(1, 5, "rating_out_of_range")), "rating_normalized"),
        ("weight_kg", chain(r_number("float"), r_range(0.001, 500, "weight_out_of_range")), "weight_normalized")]:
        apply_rule(df, col, fn, ds, log, rule)
    df = drop_missing_key(df, "product_id", ds, log)
    df = drop_duplicates(df, "product_id", ds, log)
    return _finish(df, ["stock"])
