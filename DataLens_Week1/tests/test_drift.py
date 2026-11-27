"""Unit tests for the drift monitor: python test_drift.py   (no data files needed)"""
import numpy as np, pandas as pd
from datalens import drift as D

R = np.random.default_rng(0)

def test_psi_identical_is_near_zero():
    a = pd.Series(R.normal(size=20000)); b = pd.Series(R.normal(size=5000))
    assert D.psi_numeric(a, b) < 0.02

def test_psi_shift_is_large():
    a = pd.Series(R.normal(size=20000)); b = pd.Series(R.normal(1.0, 1.0, 5000))
    assert D.psi_numeric(a, b) > 0.25

def test_psi_categorical_and_unseen():
    a = pd.Series(["x"] * 800 + ["y"] * 200); b = pd.Series(["x"] * 500 + ["y"] * 200 + ["z"] * 300)
    assert D.psi_categorical(a, b) > 0.25

def test_psi_ignores_nans_and_handles_constant_column():
    a = pd.Series([1.0] * 100); b = pd.Series([1.0] * 90 + [np.nan] * 10)
    assert D.psi_numeric(a, b) < 0.01

def test_no_drift_gives_ok():
    ref = pd.DataFrame({"x": R.normal(size=20000), "c": R.choice(["a", "b"], 20000)})
    cur = pd.DataFrame({"x": R.normal(size=5000), "c": R.choice(["a", "b"], 5000)})
    assert D.overall_level(D.analyze(ref, cur)) == "OK"

def test_mean_shift_is_severe():
    ref = pd.DataFrame({"x": R.normal(size=20000)}); cur = pd.DataFrame({"x": R.normal(1.0, 1.0, 5000)})
    rows = D.analyze(ref, cur)
    assert rows[0]["severity"] == "SEVERE" and D.overall_level(rows) == "CRITICAL"

def test_significant_but_tiny_shift_is_ignored():
    """With big samples KS p-values are always tiny; the monitor must look at effect size too."""
    ref = pd.DataFrame({"x": R.normal(0, 1, 200000)}); cur = pd.DataFrame({"x": R.normal(0.03, 1, 200000)})
    r = D.analyze(ref, cur)[0]
    assert r["ks_p"] < 0.01 and r["severity"] == "NONE"

def test_missingness_drift():
    ref = pd.DataFrame({"x": R.normal(size=10000)}); cur = pd.DataFrame({"x": R.normal(size=5000)})
    cur.loc[:900, "x"] = np.nan                                   # ~18% missing
    r = D.analyze(ref, cur)[0]
    assert r["severity"] == "SEVERE" and "missing" in r["reasons"]

def test_unseen_category():
    ref = pd.DataFrame({"c": R.choice(["a", "b", "c"], 10000)}); cur = pd.DataFrame({"c": R.choice(["a", "b", "c"], 5000)})
    cur.loc[:400, "c"] = "NEW"
    r = D.analyze(ref, cur)[0]
    assert r["unseen_share"] > 0.05 and r["severity"] == "SEVERE"

def test_html_report_written(tmp="reports_test.html"):
    import os
    ref = pd.DataFrame({"x": R.normal(size=5000)}); cur = pd.DataFrame({"x": R.normal(1, 1, 2000)})
    D.write_html_report(D.analyze(ref, cur), ref, cur, tmp)
    txt = open(tmp, encoding="utf-8").read(); os.remove(tmp)
    assert "CRITICAL" in txt and "data:image/png;base64" in txt

if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn(); print("PASS", fn.__name__)
    print(f"All {len(tests)} tests passed")
