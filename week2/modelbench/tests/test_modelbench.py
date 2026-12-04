"""Run with:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from modelbench.algorithms import ALGORITHM_NAMES, get_algorithm
from modelbench.metrics import compute_metrics, ece_top_label
from modelbench.runner import run_pair
from modelbench.scratch import ScratchCART, ScratchLogisticRegression


def _bc():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), ytr, yte


@pytest.mark.parametrize("C", [0.01, 1.0, 100.0])
def test_scratch_logreg_matches_sklearn(C):
    Xtr, Xte, ytr, _ = _bc()
    mine = ScratchLogisticRegression(C=C, tol=1e-10).fit(Xtr, ytr)
    ref = LogisticRegression(C=C, tol=1e-10, max_iter=10000).fit(Xtr, ytr)
    assert np.max(np.abs(mine.predict_proba(Xte)[:, 1] - ref.predict_proba(Xte)[:, 1])) < 1e-3
    assert np.mean(mine.predict(Xte) == ref.predict(Xte)) == 1.0


def test_scratch_cart_agrees_with_sklearn():
    Xtr, Xte, ytr, _ = _bc()
    mine = ScratchCART(max_depth=4).fit(Xtr, ytr)
    ref = DecisionTreeClassifier(max_depth=4, random_state=0).fit(Xtr, ytr)
    assert np.mean(mine.predict(Xte) == ref.predict(Xte)) >= 0.95


def test_scratch_models_are_sklearn_compatible():
    for est in (ScratchCART(max_depth=3), ScratchLogisticRegression(C=2.0)):
        c = clone(est)
        assert c.get_params() == est.get_params()


def test_ece_perfect_and_overconfident():
    classes = np.array([0, 1])
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert ece_top_label(y, perfect, classes) == pytest.approx(0.0)
    wrong = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])      # 100% confident, 0% correct
    assert ece_top_label(y, wrong, classes) == pytest.approx(1.0)


def test_metrics_keys_and_ranges():
    classes = np.array([0, 1, 2])
    y = np.array([0, 1, 2, 0, 1, 2])
    proba = np.full((6, 3), 0.1) + 0.7 * np.eye(3)[y]
    m = compute_metrics(y, proba, classes)
    assert set(m) == {"accuracy", "f1_macro", "pr_auc", "log_loss", "ece"}
    assert m["accuracy"] == 1.0


def test_every_algorithm_builds_and_fits():
    X, y = make_classification(200, 6, n_informative=4, n_classes=3, n_clusters_per_class=1, random_state=0)
    for name in ALGORITHM_NAMES:
        est, space = get_algorithm(name, seed=0, n_train=150, n_features=6)
        est.fit(X, y)
        assert est.predict_proba(X).shape == (200, 3), name
        assert space, name


def test_runner_smoke_and_identical_splits():
    X, y = make_classification(150, 5, random_state=0)
    cfg = dict(seed=1, outer_splits=3, outer_repeats=1, inner_splits=2, budget=2, tuning_metric="accuracy")
    a = pd.DataFrame(run_pair("toy", X, y, "NaiveBayes", cfg))
    b = pd.DataFrame(run_pair("toy", X, y, "LogReg_scratch", cfg))
    assert len(a) == 3 and (a.n_test.values == b.n_test.values).all()      # same outer folds for all algorithms
    assert a.accuracy.between(0, 1).all() and a.ece.between(0, 1).all()


def test_same_seed_is_reproducible():
    X, y = make_classification(120, 5, random_state=2)
    cfg = dict(seed=7, outer_splits=3, outer_repeats=1, inner_splits=2, budget=3, tuning_metric="accuracy")
    r1 = pd.DataFrame(run_pair("toy", X, y, "KNN", cfg)).accuracy.values
    r2 = pd.DataFrame(run_pair("toy", X, y, "KNN", cfg)).accuracy.values
    assert np.allclose(r1, r2)
