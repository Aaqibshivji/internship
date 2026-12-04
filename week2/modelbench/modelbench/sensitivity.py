"""Numbers behind the limitations section: how much do the conclusions depend on WHICH datasets were chosen,
and how many chances for a false positive did the analysis create?"""
import os

import numpy as np
import pandas as pd

REAL = ["iris", "wine", "breast_cancer", "digits"]


def rank_table(raw, metric="accuracy"):
    P = raw.groupby(["dataset", "algorithm"])[metric].mean().unstack("algorithm")
    lower = metric in {"log_loss", "ece", "tune_time_s", "fit_time_s", "predict_ms_per_1000"}
    return P.rank(axis=1, ascending=lower, method="average")


def bootstrap_winner(R, n_boot=5000, seed=0):
    """Resample the datasets with replacement; return P(algorithm has the best average rank) and a rank interval."""
    rng = np.random.default_rng(seed)
    A = R.to_numpy()
    wins = np.zeros(A.shape[1])
    mr = np.empty((n_boot, A.shape[1]))
    for b in range(n_boot):
        m = A[rng.integers(0, len(A), len(A))].mean(0)
        mr[b] = m
        best = np.flatnonzero(m == m.min())
        wins[best] += 1 / len(best)                         # ties share the win
    return pd.DataFrame({"algorithm": R.columns, "p_best": wins / n_boot, "avg_rank": A.mean(0),
                         "rank_lo": np.percentile(mr, 2.5, axis=0), "rank_hi": np.percentile(mr, 97.5, axis=0)}
                        ).sort_values("avg_rank").reset_index(drop=True)


def subset_ranks(R, groups):
    """Average rank of every algorithm within named dataset subsets (shows selection bias)."""
    out = {name: R.loc[[d for d in ds if d in R.index]].mean() for name, ds in groups.items()}
    return pd.DataFrame(out).sort_values(list(out)[0])


def leave_one_out_winners(R):
    """Overall winner after removing each dataset in turn."""
    return pd.DataFrame([dict(removed=d, winner=R.drop(index=d).mean().idxmin(), avg_rank=R.drop(index=d).mean().min())
                         for d in R.index])


def multiplicity(k_algos, metrics, stats_dir=None, alpha=0.05):
    """How many pairwise tests were run, how many false positives are expected if every null were true and nothing was
    corrected, and (if the Holm tables exist) how many pairs were significant per metric."""
    per = k_algos * (k_algos - 1) // 2
    total = per * len(metrics)
    sig = {}
    if stats_dir:
        for m in metrics:
            f = os.path.join(stats_dir, f"pairwise_holm_{m}.csv")
            if os.path.exists(f):
                d = pd.read_csv(f)
                sig[m] = (int(d.significant.sum()), int((d.raw_p < alpha).sum()), len(d))
    return dict(pairs_per_metric=per, total_tests=total, expected_false_uncorrected=total * alpha, significant=sig)
