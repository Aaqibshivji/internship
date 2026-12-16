"""Compare methods (global vs per segment), choose one on validation, evaluate on test."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from core import Scorer, simulate

EVENTS_PER_DAY = 10_000  # assumed traffic for the alert-fatigue analysis


def metrics(df, scores, threshold):
    y = (df.type != "normal").to_numpy()
    k = y.sum()
    alert = scores > threshold
    delays, total = [], 0
    for _, ep in df.assign(alert=alert)[y].groupby("episode"):
        total += 1
        hits = np.flatnonzero(ep.alert.to_numpy())
        if len(hits):
            delays.append(hits[0] + 1)
    return {"pr_auc": average_precision_score(y, scores),
            "p_at_k": y[np.argsort(scores)[::-1][:k]].mean(),
            "episodes": f"{len(delays)}/{total}",
            "mean_delay": np.mean(delays) if delays else np.nan,
            "false_per_1000": 1000 * alert[~y].mean(),
            "alerts_per_day": EVENTS_PER_DAY * alert.mean()}


def main():
    customers = pd.read_csv("customers_segmented.csv")
    train = simulate(customers, 20_000, seed=1)  # assumed anomaly-free
    valid = simulate(customers, 15_000, anomaly_episodes=30, seed=2)
    test = simulate(customers, 30_000, anomaly_episodes=60, seed=3)

    rows, scorers = [], {}
    for method in ["robust_z", "iforest", "knn", "ocsvm"]:
        for per_segment in (False, True):
            sc = Scorer(method, per_segment).fit(train)
            thr = np.quantile(sc.score(train), 0.995)
            mode = "segment" if per_segment else "global"
            scorers[method, mode] = sc
            rows.append({"method": method, "mode": mode,
                         **metrics(valid, sc.score(valid), thr)})
    comp = pd.DataFrame(rows).round(3)
    comp.to_csv("detector_comparison.csv", index=False)
    print("=== Validation: global vs segment-aware ===\n" + comp.to_string(index=False))

    best = comp.loc[comp.pr_auc.idxmax()]
    sc = scorers[best.method, best["mode"]]
    print(f"\nProduction detector (highest validation PR-AUC): {best.method}, {best['mode']}")

    base, scores = sc.score(train), sc.score(test)
    fatigue = pd.DataFrame([
        {"train_quantile": str(q), "threshold": np.quantile(base, q),
         **metrics(test, scores, np.quantile(base, q))}
        for q in (0.99, 0.995, 0.999)]).round(3)
    fatigue.to_csv("alert_fatigue.csv", index=False)
    print(f"\n=== Test set, alerts per day at {EVENTS_PER_DAY} events/day ===\n"
          + fatigue.to_string(index=False))

    threshold = float(np.quantile(base, 0.995))
    joblib.dump({"scorer": sc, "threshold": threshold}, "model.joblib")
    hit = test[(test.type != "normal") & (scores > threshold)].iloc[0]
    print(f"\n=== Example alert explanation ({hit.type}, {hit.segment}) ===")
    print(pd.DataFrame(sc.explain(hit.to_dict())).to_string(index=False))


if __name__ == "__main__":
    main()
