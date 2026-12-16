"""Task 5: Half-Space Trees on a simulated transaction stream with 3 anomaly types."""
import numpy as np
import pandas as pd
from river import anomaly
from sklearn.metrics import average_precision_score

SEED = 42
N, WARMUP, EPISODE_LEN, PER_TYPE = 30_000, 5_000, 20, 10
FEATURES = ["amount", "gap_seconds", "distance_km"]
TYPES = ["amount_spike", "rapid_fire", "location_jump"]
# fixed log-scale limits, so every feature maps into [0, 1] as Half-Space Trees expects
LOW = np.log1p([0, 0, 0])
HIGH = np.log1p([5000, 3600, 5000])


def make_stream(seed=SEED):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "amount": rng.lognormal(np.log(40), 0.6, N),
        "gap_seconds": rng.lognormal(np.log(300), 0.7, N),
        "distance_km": rng.lognormal(np.log(5), 0.8, N),
        "type": "normal",
        "episode": -1,
    })
    # non-overlapping episodes, spread evenly after the warm-up period
    n_ep = PER_TYPE * len(TYPES)
    slot = (N - WARMUP) // n_ep
    kinds = rng.permutation(TYPES * PER_TYPE)
    for e, kind in enumerate(kinds):
        start = WARMUP + e * slot + rng.integers(0, slot - EPISODE_LEN)
        i = df.index[start:start + EPISODE_LEN]
        if kind == "amount_spike":
            df.loc[i, "amount"] = rng.lognormal(np.log(900), 0.4, EPISODE_LEN)
        elif kind == "rapid_fire":
            df.loc[i, "gap_seconds"] = rng.lognormal(np.log(4), 0.5, EPISODE_LEN)
        else:
            df.loc[i, "distance_km"] = rng.lognormal(np.log(1200), 0.5, EPISODE_LEN)
        df.loc[i, "type"] = kind
        df.loc[i, "episode"] = e
    return df


def scale(df):
    return np.clip((np.log1p(df[FEATURES].to_numpy()) - LOW) / (HIGH - LOW), 0, 1)


def run_detector(X):
    model = anomaly.HalfSpaceTrees(n_trees=25, height=8, window_size=1000, seed=SEED)
    scores = np.zeros(len(X))
    for i, row in enumerate(X):
        x = dict(zip(FEATURES, row))
        scores[i] = model.score_one(x)  # score first, then learn
        model.learn_one(x)
    return scores


def evaluate(df, scores, quantile):
    # threshold comes from the second half of the warm-up (no labels used)
    threshold = np.quantile(scores[WARMUP // 2:WARMUP], quantile)
    live = df.iloc[WARMUP:].assign(alert=scores[WARMUP:] > threshold)
    normal = live[live.type == "normal"]
    rows = []
    for kind in TYPES:
        delays, total = [], 0
        for _, ep in live[live.type == kind].groupby("episode"):
            total += 1
            hits = np.flatnonzero(ep.alert.to_numpy())
            if len(hits):
                delays.append(hits[0] + 1)  # events until first alert
        rows.append({"quantile": quantile, "type": kind,
                     "episodes_caught": f"{len(delays)}/{total}",
                     "mean_delay_events": np.mean(delays) if delays else np.nan,
                     "false_alarms_per_1000": 1000 * normal.alert.mean()})
    return rows


def main():
    df = make_stream()
    scores = run_detector(scale(df))
    df.assign(score=scores).to_csv("stream_scored.csv", index=False)

    y = (df.type != "normal").to_numpy()[WARMUP:]
    s = scores[WARMUP:]
    k = y.sum()
    print(f"PR-AUC: {average_precision_score(y, s):.3f} (random = {y.mean():.3f})")
    print(f"Precision at k={k}: {y[np.argsort(s)[::-1][:k]].mean():.3f}\n")

    res = pd.DataFrame([r for q in (0.98, 0.99, 0.999) for r in evaluate(df, scores, q)])
    res = res.round(2)
    res.to_csv("streaming_results.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
