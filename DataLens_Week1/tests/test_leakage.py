"""Unit tests for the leakage detector: python test_leakage.py   (no data files needed)"""
import numpy as np, pandas as pd
from datalens import leakage as L

META = {"target": "y", "prediction_date": "2025-06-30", "row_id": "rid", "entity_id": "eid", "date_columns": ["d"]}

def frame(n=1500, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    y = (x + r.normal(scale=2.0, size=n) > 0).astype(int)         # weak honest signal
    return pd.DataFrame({"rid": np.arange(n), "eid": np.arange(n), "x": x, "noise": r.normal(size=n),
                         "d": ["2025-01-15"] * n, "y": y})

def test_honest_columns_not_flagged():
    df = frame(); assert L.detect_leakage(df.iloc[:1000], df.iloc[1000:], META) == []

def test_target_proxy_flagged():
    df = frame(); df["proxy"] = df["y"]
    f = L.detect_target_proxy(df, META)
    assert [x.column for x in f] == ["proxy"] and f[0].severity == "CRITICAL"

def test_proxy_by_name_only_is_medium():
    df = frame(); df["refund_total"] = np.random.default_rng(1).normal(size=len(df))
    f = L.detect_target_proxy(df, META)
    assert len(f) == 1 and f[0].severity == "MEDIUM"

def test_future_dates_flagged():
    df = frame(); df.loc[:300, "d"] = "2025-08-01"                 # 20% after the prediction date
    f = L.detect_future_information(df, META)
    assert len(f) == 1 and f[0].column == "d" and f[0].severity == "CRITICAL"

def test_future_name_flagged():
    df = frame(); df["tickets_next_30d"] = 1
    assert any(x.column == "tickets_next_30d" for x in L.detect_future_information(df, META))

def test_duplicates_across_split_flagged():
    df = frame(); train, test = df.iloc[:1000].copy(), df.iloc[1000:].copy()
    dup = train.iloc[:100].copy(); dup["rid"] += 10_000            # same entity + same features, new row id
    test = pd.concat([test, dup], ignore_index=True)
    f = L.detect_split_duplicates(train, test, META)
    assert {x.column for x in f} == {"(rows)", "eid"}

def test_resplit_removes_overlap():
    df = frame(); dup = df.iloc[:200].copy(); dup["rid"] += 10_000
    full = pd.concat([df, dup], ignore_index=True)
    tr, te = L.resplit(full.iloc[:1000], full.iloc[1000:], META)
    assert not set(tr["eid"]) & set(te["eid"]) and len(tr) + len(te) == len(df)
    assert L.detect_split_duplicates(tr, te, META) == []

def test_apply_fixes_drops_leaky_columns():
    df = frame(); df["proxy"] = df["y"]
    tr, te = df.iloc[:1000], df.iloc[1000:]
    tr2, te2, dropped = L.apply_fixes(tr, te, L.detect_leakage(tr, te, META), META)
    assert dropped == ["proxy"] and "proxy" not in tr2.columns

if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn(); print("PASS", fn.__name__)
    print(f"All {len(tests)} tests passed")
