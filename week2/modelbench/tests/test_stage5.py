import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from modelbench.learning import diagnose, modal_params, run_learning_curves, summarize_curves
from modelbench.recommend import benchmark_meta, leave_one_out, meta_features, recommend
from modelbench.sensitivity import bootstrap_winner, leave_one_out_winners, multiplicity, rank_table


def _raw():
    rows = []
    # d_small prefers A, d_big prefers B; C is always worst
    for ds, acc in [("d_small", {"A": .9, "B": .8, "C": .5}), ("d_small2", {"A": .88, "B": .79, "C": .5}),
                    ("d_big", {"A": .7, "B": .95, "C": .5}), ("d_big2", {"A": .72, "B": .93, "C": .5})]:
        for a, v in acc.items():
            for f in range(3):
                rows.append(dict(dataset=ds, algorithm=a, fold=f, accuracy=v + 0.001 * f, best_params="{}"))
    return pd.DataFrame(rows)


def _meta():
    return pd.DataFrame({"d_small": dict(n_samples=100, n_features=5, n_classes=2, minority_share=.5),
                         "d_small2": dict(n_samples=120, n_features=6, n_classes=2, minority_share=.5),
                         "d_big": dict(n_samples=10000, n_features=50, n_classes=2, minority_share=.5),
                         "d_big2": dict(n_samples=9000, n_features=40, n_classes=2, minority_share=.5)}).T.astype(float)


def test_meta_features():
    X, y = make_classification(200, 7, weights=[0.8, 0.2], random_state=0)
    m = meta_features(X, y)
    assert m["n_samples"] == 200 and m["n_features"] == 7 and m["n_classes"] == 2 and abs(m["minority_share"] - 0.2) < 0.03


def test_recommender_follows_similar_datasets():
    small = recommend(_raw(), _meta(), dict(n_samples=110, n_features=5, n_classes=2, minority_share=.5), k=2)
    big = recommend(_raw(), _meta(), dict(n_samples=9500, n_features=45, n_classes=2, minority_share=.5), k=2)
    assert small["top"] == "A" and big["top"] == "B"
    assert set(small["neighbours"].dataset) == {"d_small", "d_small2"}


def test_recommender_warns_on_categorical_and_excludes_dataset():
    q = dict(n_samples=110, n_features=5, n_classes=2, minority_share=.5, pct_categorical=0.4)
    assert any("categorical" in n for n in recommend(_raw(), _meta(), q, k=2)["notes"])
    r = recommend(_raw(), _meta(), q, k=2, exclude_dataset="d_small")
    assert "d_small" not in set(r["neighbours"].dataset)


def test_leave_one_out_scores_each_dataset():
    L, summ = leave_one_out(_raw(), _meta(), ks=(1,))
    assert set(L.dataset) == {"d_small", "d_small2", "d_big", "d_big2"}
    row = summ.set_index("method").loc["kNN meta-features (k=1)"]
    assert row.mean_rank == 1.0 and row.mean_regret < 1e-9          # neighbour of each dataset has the same winner


def test_diagnosis_rules():
    assert diagnose(0.2, 0.02, 0).startswith("high variance, still improving")
    assert diagnose(0.2, 0.0, 0).startswith("high variance, plateaued")
    assert diagnose(0.01, 0.0, 0.2).startswith("high bias")
    assert diagnose(0.01, 0.0, 0.0) == "converged, well matched"


def test_modal_params_and_learning_curves_run():
    X, y = make_classification(300, 6, n_informative=4, random_state=0)
    raw = pd.DataFrame({"dataset": ["d"] * 3, "algorithm": ["DecisionTree_sklearn"] * 3,
                        "best_params": ['{"clf__max_depth": 3}', '{"clf__max_depth": 3}', '{"clf__max_depth": 8}']})
    assert modal_params(raw, "d", "DecisionTree_sklearn") == {"clf__max_depth": 3}
    assert modal_params(raw, "d", "nope") == {}
    c = run_learning_curves({"d": (X, y)}, ["d"], ["DecisionTree_sklearn", "KNN"], raw, fractions=(0.1, 0.5, 1.0), n_splits=3, n_jobs=1)
    assert set(c.columns) >= {"train_acc", "val_acc", "fraction", "n_train"} and len(c) == 2 * 3 * 3
    assert c.groupby(["algorithm", "fold"]).n_train.apply(lambda s: s.is_monotonic_increasing).all()   # bigger fraction -> more rows
    s = summarize_curves(c)
    assert len(s) == 2 and (s.val_full > 0.5).all() and s.diagnosis.notna().all()


def test_sensitivity_bootstrap_and_loo():
    R = rank_table(_raw())
    assert R.loc["d_small", "A"] == 1 and R.loc["d_big", "B"] == 1 and (R["C"] == 3).all()
    bw = bootstrap_winner(R, n_boot=300)
    assert abs(bw.p_best.sum() - 1) < 1e-9 and bw.algorithm.iloc[-1] == "C" and bw.set_index("algorithm").loc["C", "p_best"] == 0
    assert len(leave_one_out_winners(R)) == 4


def test_multiplicity_counts():
    m = multiplicity(10, ["accuracy", "ece"])
    assert m["pairs_per_metric"] == 45 and m["total_tests"] == 90 and abs(m["expected_false_uncorrected"] - 4.5) < 1e-9
