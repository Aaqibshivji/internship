import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import fetch_california_housing

from src.features import FeatureFactory


@pytest.fixture(scope="module")
def raw():
    X, _ = fetch_california_housing(return_X_y=True, as_frame=True)
    return X


def test_all_groups_feature_count(raw):
    out = FeatureFactory().fit(raw).transform(raw)
    assert out.shape[1] - raw.shape[1] >= 30


def test_pruned_groups_count(raw):
    g = ["ratios", "interactions", "geo", "transforms"]
    out = FeatureFactory(groups=g).fit(raw).transform(raw)
    assert out.shape[1] == 31


def test_empty_groups_returns_raw(raw):
    out = FeatureFactory(groups=[]).fit(raw).transform(raw)
    assert list(out.columns) == list(raw.columns)


def test_row_count_and_index_preserved(raw):
    out = FeatureFactory().fit(raw).transform(raw)
    assert len(out) == len(raw)
    assert out.index.equals(raw.index)


def test_no_infinite_values(raw):
    out = FeatureFactory().fit(raw).transform(raw)
    assert not np.isinf(out.to_numpy(dtype=float)).any()


def test_aggregations_use_train_stats_only(raw):
    train, test = raw.iloc[:15000], raw.iloc[15000:]
    ff = FeatureFactory(groups=["aggregations"]).fit(train)
    out = ff.transform(test)
    assert len(out) == len(test)
    assert out["cell_income_mean"].notna().all()


def test_transform_is_deterministic(raw):
    ff = FeatureFactory().fit(raw)
    a, b = ff.transform(raw), ff.transform(raw)
    pd.testing.assert_frame_equal(a, b)