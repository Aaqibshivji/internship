from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modelbench import leaderboard as lb

ROOT = Path(__file__).resolve().parents[1]


def _raw():
    rows = []
    for ds, accs, eces in [("d1", {"A": 0.9, "B": 0.8, "C": 0.7}, {"A": 0.05, "B": 0.02, "C": 0.10}),
                           ("d2", {"A": 0.6, "B": 0.9, "C": 0.5}, {"A": 0.04, "B": 0.03, "C": 0.09})]:
        for a in accs:
            for f in range(5):
                rows.append(dict(dataset=ds, algorithm=a, fold=f, accuracy=accs[a] + 0.001 * f, ece=eces[a],
                                 fit_time_s=1.0, predict_ms_per_1000=2.0, f1_macro=accs[a], pr_auc=accs[a], log_loss=0.3,
                                 tune_time_s=1.0))
    return pd.DataFrame(rows)


def test_leaderboard_ranks_higher_better_metric():
    r = lb.leaderboard(_raw(), "accuracy").set_index("algorithm")
    # d1: A1 B2 C3 ; d2: B1 A2 C3  ->  A 1.5, B 1.5, C 3.0
    assert (r.loc["A", "avg_rank"], r.loc["B", "avg_rank"], r.loc["C", "avg_rank"]) == (1.5, 1.5, 3.0)
    assert r.loc["A", "wins"] == 1 and r.loc["B", "wins"] == 1 and r.loc["C", "wins"] == 0
    assert list(lb.leaderboard(_raw(), "accuracy").algorithm)[-1] == "C"


def test_leaderboard_direction_for_lower_is_better_metric():
    r = lb.leaderboard(_raw(), "ece").set_index("algorithm")
    assert r.loc["B", "avg_rank"] == 1.0 and r.loc["C", "avg_rank"] == 3.0     # lowest ECE ranks first
    assert r.loc["B", "wins"] == 2


def test_filters_by_dataset_and_algorithm():
    b = lb.leaderboard(_raw(), "accuracy", datasets=["d1"], algorithms=["A", "C"])
    assert set(b.algorithm) == {"A", "C"} and b.set_index("algorithm").loc["A", "avg_rank"] == 1.0


def test_fold_ci_contains_mean():
    ci = lb.fold_ci(_raw(), "d1", "accuracy")
    assert ((ci["low"] <= ci["mean"]) & (ci["mean"] <= ci["high"])).all() and (ci.n_folds == 5).all()


def test_report_section_and_image_split():
    md = "# T\n## accuracy  (x)\nabc\n## f1_macro\ndef\n## Limitations\nz"
    assert lb.report_section(md, "accuracy").startswith("## accuracy") and "def" not in lb.report_section(md, "accuracy")
    parts = lb.split_markdown_images("hello ![a](x.png) world")
    assert parts == [("text", "hello "), ("image", "x.png"), ("text", " world")]


def test_mlflow_logging(tmp_path):
    import mlflow
    from modelbench.tracking import log_results
    res = tmp_path / "results"
    res.mkdir()
    _raw().to_csv(res / "raw_results.csv", index=False)
    (res / "run_metadata.json").write_text('{"config": {"seed": 1, "budget": 3}, "python": "3.12"}')
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    rid = log_results(str(res), uri, "t")
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["t"])
    assert len(runs) == 4                                   # 1 parent + 3 algorithms
    child = runs[runs["tags.mlflow.runName"] == "B"].iloc[0]
    assert abs(child["metrics.avg_rank_accuracy"] - 1.5) < 1e-9 and "metrics.accuracy__d1" in runs.columns
    assert runs[runs.run_id == rid].iloc[0]["params.config.seed"] == "1"


@pytest.mark.skipif(not (ROOT / "results" / "raw_results.csv").exists(), reason="no results yet")
def test_streamlit_app_runs_for_every_metric():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    for m in lb.METRICS:
        at.sidebar.selectbox[0].set_value(m).run()
        assert not at.exception, m
