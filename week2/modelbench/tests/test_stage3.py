import itertools

import numpy as np
import pandas as pd

from modelbench import fairness, imbalance, slices
from modelbench.analysis_data import CATEGORICAL, NUMERIC, make_imbalanced_datasets, make_loan_data


def test_best_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.05).astype(int)
    s = np.clip(rng.normal(0.1 + 0.5 * y, 0.2), 0, 1)
    thr, cost = imbalance.best_threshold(y, s, 50, 1)
    cands = np.r_[np.unique(s), s.max() + 1]
    brute = min(imbalance.cost_per_1000(y, s >= t, 50, 1) for t in cands)
    assert abs(cost - brute) < 1e-9
    assert abs(imbalance.cost_per_1000(y, s >= thr, 50, 1) - cost) < 1e-9


def test_cost_matrix_arithmetic():
    y = np.array([1, 1, 0, 0, 0])
    pred = np.array([1, 0, 1, 0, 0])      # 1 TP, 1 FN, 1 FP
    assert imbalance.cost_per_1000(y, pred, 50, 1) == (50 + 1) / 5 * 1000


def test_ece_perfect_and_bad():
    rng = np.random.default_rng(1)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)           # perfectly calibrated by construction
    assert imbalance.ece_binary(y, p) < 0.02
    assert imbalance.ece_binary(y, np.clip(p * 0.3, 0, 1)) > 0.15


def test_imbalanced_datasets_are_at_least_1_in_50():
    for name, (X, y) in make_imbalanced_datasets(30000).items():
        assert (len(y) - y.sum()) / y.sum() >= 49, name


def test_calibrators_fit_on_calibration_only_and_repair_smote():
    X, y = make_imbalanced_datasets(30000)["fraud_1_in_100"]
    (Xtr, ytr), (Xca, yca), (Xva, yva), (Xte, yte) = imbalance.split4(X, y, 0)
    sizes = np.array([len(Xtr), len(Xca), len(Xva), len(Xte)])
    assert sizes.sum() == len(X) and np.allclose(sizes / len(X), [0.5, 0.15, 0.15, 0.2], atol=0.01)
    m = imbalance.make_strategy("smote", 0).fit(Xtr, ytr)
    raw = m.predict_proba(Xte)[:, 1]
    f = imbalance.fit_calibrator("platt", m.predict_proba(Xca)[:, 1], yca)
    assert imbalance.ece_binary(yte, f(raw)) < imbalance.ece_binary(yte, raw) / 5   # SMOTE distorts probabilities


def test_discretize_applies_learned_edges_to_new_data():
    df = pd.DataFrame({"a": np.arange(100.0), "c": ["x", "y"] * 50})
    e = slices.learn_edges(df, ["a"])
    d = slices.discretize(df, ["a"], ["c"], e)
    assert d["a"].nunique() == 4
    new = slices.discretize(pd.DataFrame({"a": [-5.0, 1000.0], "c": ["x", "y"]}), ["a"], ["c"], e)
    assert new["a"].iloc[0] == d["a"].iloc[0] and new["a"].iloc[1] == d["a"].iloc[-1]


def test_slice_finder_recovers_planted_slice_and_ignores_tiny_ones():
    rng = np.random.default_rng(0)
    n = 6000
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.choice(list("xyz"), n)})
    y = (rng.random(n) < 0.3).astype(int)
    proba = np.full(n, 0.3)
    bad = (df.a > 0.7) & (df.c == "x")
    proba[bad] = np.where(y[bad] == 1, 0.02, 0.98)        # model is confidently wrong only here
    tiny = np.arange(n) < 5
    proba[tiny] = np.where(y[tiny] == 1, 0.001, 0.999)    # 5 rows of huge loss: must not win
    edges = slices.learn_edges(df, ["a", "b"])
    disc = slices.discretize(df, ["a", "b"], ["c"], edges)
    res = slices.find_slices(disc, y, proba, min_support=100)
    top = slices.top_distinct(res, disc, k=1).iloc[0]
    assert dict(top["slice"]).get("c") == "x" and "a" in dict(top["slice"]) and top["support"] >= 100


def test_top_distinct_returns_different_root_causes():
    X, y, _ = make_loan_data(8000, 0)
    from modelbench.stage3 import loan_model
    m = loan_model().fit(X.iloc[:4000], y[:4000])
    Xv, yv = X.iloc[4000:], y[4000:]
    edges = slices.learn_edges(Xv, NUMERIC)
    disc = slices.discretize(Xv, NUMERIC, CATEGORICAL, edges)
    res = slices.find_slices(disc, yv, m.predict_proba(Xv)[:, 1], min_support=100)
    top = slices.top_distinct(res, disc, k=3)
    lits = [set(s) for s in top["slice"]]
    assert all(not (a & b) for a, b in itertools.combinations(lits, 2))


def test_fairness_detects_gap_and_mitigation_reduces_it():
    rng = np.random.default_rng(0)
    n = 6000
    g = rng.choice(["a", "b"], n)
    x = rng.normal(size=n) + 0.8 * (g == "b")            # group b has a shifted feature (proxy)
    y = (rng.random(n) < 1 / (1 + np.exp(-(x - 1.0 * (g == "b") * 0)))).astype(int)
    X = pd.DataFrame({"x": x})
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression().fit(X[:3000], y[:3000])
    sv, st = pd.DataFrame({"g": g[3000:4500]}), pd.DataFrame({"g": g[4500:]})
    summ, _ = fairness.fairness_study(m, X[3000:4500], y[3000:4500], sv, X[4500:], y[4500:], st, "g")
    assert summ.iloc[0]["equalized_odds_diff"] > 0.1
    assert summ.loc["ThresholdOptimizer: equalized odds", "equalized_odds_diff"] < summ.iloc[0]["equalized_odds_diff"]


def test_loan_data_has_sensitive_gap_but_sex_is_not_a_feature():
    X, y, s = make_loan_data(8000, 0)
    assert "sex" not in X.columns
    assert X.groupby(s["sex"]).income.mean()["female"] < X.groupby(s["sex"]).income.mean()["male"]


def test_stage3_end_to_end_tiny(tmp_path):
    from modelbench.stage3 import run_stage3
    p = run_stage3(str(tmp_path), seeds=1, n=12000, n_loans=6000)
    txt = open(p, encoding="utf-8").read()
    for key in ["## A.", "## B.", "## C.", "Fairlearn", "ThresholdOptimizer", "fraud_1_in_100", "rare_event_1_in_55"]:
        assert key in txt
    assert (tmp_path / "slices.png").exists()
