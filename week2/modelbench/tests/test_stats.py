import numpy as np
import pandas as pd
import pytest
from scipy import stats

from modelbench.stats import (cliques, friedman_iman_davenport, holm, nemenyi_cd, rank_matrix, run_analysis,
                              score_matrix)


def test_holm_matches_hand_computation():
    # sorted p = .01,.02,.04 -> 3*.01=.03, 2*.02=.04, 1*.04=.04 ; monotone enforced
    assert np.allclose(holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])
    assert np.all(holm([0.5, 0.6]) <= 1.0)


def test_rank_matrix_higher_is_better_and_ties():
    S = np.array([[0.9, 0.8, 0.8], [0.1, 0.5, 0.9]])
    R = rank_matrix(S)
    assert np.allclose(R[0], [1, 2.5, 2.5]) and np.allclose(R[1], [3, 2, 1])


def test_friedman_matches_scipy():
    rng = np.random.default_rng(0)
    S = rng.normal(size=(12, 5)) + np.arange(5) * 0.4
    chi2, p, F, pF = friedman_iman_davenport(rank_matrix(S))
    ref = stats.friedmanchisquare(*S.T)
    assert chi2 == pytest.approx(ref.statistic, rel=1e-9) and p == pytest.approx(ref.pvalue, rel=1e-9)
    assert pF < p        # Iman-Davenport is less conservative


def test_nemenyi_cd_matches_demsar_table():
    cd, q = nemenyi_cd(k=9, N=13)
    assert q == pytest.approx(3.102, abs=2e-3)               # Demsar (2006), Table 5, alpha = 0.05, k = 9
    assert cd == pytest.approx(3.102 * np.sqrt(9 * 10 / (6 * 13)), abs=5e-3)


def test_cliques():
    assert cliques(np.array([1.0, 1.5, 2.0, 5.0, 5.2]), cd=1.2) == [(0, 2), (3, 4)]      # (1, 2) is a subset of (0, 2) and is dropped


def _fake_results(n_datasets=8, algos=("A", "B", "C", "D"), folds=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_datasets):
        base = rng.uniform(0.6, 0.9)
        for a, name in enumerate(algos):
            for f in range(folds):
                acc = base + 0.04 * (len(algos) - a) + rng.normal(0, 0.005)
                rows.append(dict(dataset=f"d{d}", algorithm=name, fold=f, accuracy=acc, f1_macro=acc, pr_auc=acc, ece=1 - acc))
    return pd.DataFrame(rows)


def test_end_to_end_report(tmp_path):
    df = _fake_results()
    csv = tmp_path / "raw.csv"
    df.to_csv(csv, index=False)
    report = run_analysis(str(csv), str(tmp_path / "out"), metrics=("accuracy", "ece"))
    assert "H0 rejected" in report and "Limitations" in report
    assert (tmp_path / "out" / "cd_diagram_accuracy.png").exists()
    # ECE is lower-is-better: algorithm A (highest accuracy => lowest ece) must rank first
    tbl = pd.read_csv(tmp_path / "out" / "avg_ranks_ece.csv")
    assert tbl.algorithm.iloc[0] == "A"


def test_incomplete_datasets_are_excluded():
    df = _fake_results()
    df = df[~((df.dataset == "d0") & (df.algorithm == "D"))]
    S, dropped = score_matrix(df, "accuracy")
    assert dropped == ["d0"] and "d0" not in S.index


def test_lower_is_better_winner_text(tmp_path):
    df = _fake_results(n_datasets=12, algos=("A", "B", "C"))        # A has highest accuracy => lowest ece
    csv = tmp_path / "raw.csv"
    df.to_csv(csv, index=False)
    report = run_analysis(str(csv), str(tmp_path / "o"), metrics=("ece",))
    assert "A better than C" in report and "C better than A" not in report
