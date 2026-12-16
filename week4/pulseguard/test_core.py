"""Run with: pytest"""
import numpy as np
import pandas as pd
import pytest

from core import TYPES, Scorer, simulate


@pytest.fixture(scope="module")
def customers():
    return pd.DataFrame({"customer_id": [1, 2], "segment": ["A", "B"],
                         "avg_basket": [20.0, 200.0], "txn_per_month": [25.0, 5.0]})


@pytest.fixture(scope="module")
def scorer(customers):
    return Scorer("robust_z", per_segment=True).fit(simulate(customers, 4000, seed=1))


def event(**changes):
    base = {"customer_id": 1, "segment": "A", "amount": 20.0,
            "gap_hours": 29.0, "distance_km": 5.0}
    return {**base, **changes}


def score(scorer, e):
    return scorer.score(pd.DataFrame([e]))[0]


def test_simulator_injects_all_types(customers):
    df = simulate(customers, 3000, anomaly_episodes=6, seed=2)
    assert set(df.type) == {"normal", *TYPES}
    assert df[df.episode >= 0].groupby("episode").customer_id.nunique().max() == 1


def test_same_seed_same_stream(customers):
    pd.testing.assert_frame_equal(simulate(customers, 500, seed=5), simulate(customers, 500, seed=5))


@pytest.mark.parametrize("change", [{"amount": 200.0}, {"gap_hours": 0.5},
                                    {"distance_km": 500.0}])
def test_anomalies_score_higher(scorer, change):
    assert score(scorer, event(**change)) > 1 > score(scorer, event())


def test_segment_context_matters(scorer):
    assert score(scorer, event(amount=200.0)) > score(scorer, event(segment="B", amount=200.0))


def test_explanation_names_the_cause(scorer):
    top = scorer.explain(event(distance_km=500.0))[0]
    assert top["feature"] == "distance_km" and np.isfinite(top["deviation"])
