"""Task 6: static vs adaptive Half-Space Trees when normal behaviour drifts."""
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from river import anomaly

from task5_streaming import FEATURES, SEED, WARMUP, make_stream, scale

DRIFT_START, DRIFT_LEN = 15_000, 3_000


def add_drift(df):
    """Normal spending and travel rise gradually, then stay high."""
    df = df.copy()
    ramp = np.clip((np.arange(len(df)) - DRIFT_START) / DRIFT_LEN, 0, 1)
    normal = (df.type == "normal").to_numpy()
    for col, factor in [("amount", 3.0), ("distance_km", 4.0)]:
        df.loc[normal, col] *= 1 + (factor - 1) * ramp[normal]
    return df


def run(X, adaptive, quantile=0.97, history=2000, refresh=100):
    model = anomaly.HalfSpaceTrees(n_trees=25, height=8, window_size=1000, seed=SEED)
    recent = deque(maxlen=history)
    alerts = np.zeros(len(X), dtype=bool)
    threshold = np.inf
    for i, row in enumerate(X):
        x = dict(zip(FEATURES, row))
        score = model.score_one(x)
        if i >= WARMUP:
            alerts[i] = score > threshold
        if i < WARMUP or adaptive:
            model.learn_one(x)
        if i >= WARMUP // 2:
            recent.append(score)
        # static: threshold set once. adaptive: recalculated from recent scores
        if i == WARMUP - 1 or (adaptive and i >= WARMUP and i % refresh == 0):
            threshold = np.quantile(recent, quantile)
    return alerts


def main():
    df = add_drift(make_stream())
    X = scale(df)
    normal = (df.type == "normal").to_numpy()
    idx = np.arange(len(df))
    periods = {"before_drift": (WARMUP, DRIFT_START),
               "during_drift": (DRIFT_START, DRIFT_START + DRIFT_LEN),
               "after_drift": (DRIFT_START + DRIFT_LEN, len(df))}
    rows, curves = [], {}
    for name, adaptive in [("static", False), ("adaptive", True)]:
        alerts = run(X, adaptive)
        curves[name] = pd.Series(np.where(normal, alerts, np.nan)).rolling(1000, min_periods=200).mean() * 1000
        for period, (a, b) in periods.items():
            part = (idx >= a) & (idx < b)
            episodes = df[part & ~normal].assign(alert=alerts[part & ~normal]).groupby("episode").alert.any()
            rows.append({"detector": name, "period": period,
                         "false_alarms_per_1000": 1000 * alerts[part & normal].mean(),
                         "episodes_caught": f"{episodes.sum()}/{len(episodes)}",
                         "anomaly_recall": alerts[part & ~normal].mean()})
    res = pd.DataFrame(rows).round(3)
    res.to_csv("drift_results.csv", index=False)
    print(res.to_string(index=False))

    plt.figure(figsize=(10, 4))
    for name, c in curves.items():
        plt.plot(c, label=name)
    plt.axvspan(DRIFT_START, DRIFT_START + DRIFT_LEN, alpha=0.2, color="grey", label="drift")
    plt.xlim(WARMUP, len(df))
    plt.xlabel("event")
    plt.ylabel("false alarms per 1,000")
    plt.legend()
    plt.tight_layout()
    plt.savefig("drift_plot.png", dpi=150)


if __name__ == "__main__":
    main()
