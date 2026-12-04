"""Ask the recommender.   python recommend_algorithm.py --n 5000 --d 20 --classes 2 --minority 0.05
Or from your own CSV:    python recommend_algorithm.py --csv mydata.csv --target label"""
import argparse

import pandas as pd

from modelbench.recommend import meta_features, recommend

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, help="rows"), ap.add_argument("--d", type=int, help="features")
    ap.add_argument("--classes", type=int, default=2), ap.add_argument("--minority", type=float, default=0.5, help="share of the rarest class")
    ap.add_argument("--categorical", type=float, default=0.0, help="share of categorical features (0-1)")
    ap.add_argument("--csv"), ap.add_argument("--target")
    ap.add_argument("--metric", default="accuracy"), ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--raw", default="results/raw_results.csv")
    a = ap.parse_args()
    if a.csv:
        df = pd.read_csv(a.csv)
        y = df[a.target]
        X = df.drop(columns=[a.target])
        q = meta_features(X.to_numpy(), y.to_numpy())
        q["pct_categorical"] = float(X.select_dtypes(exclude="number").shape[1] / max(1, X.shape[1]))
    else:
        if not (a.n and a.d):
            ap.error("give --n and --d (or --csv and --target)")
        q = dict(n_samples=a.n, n_features=a.d, n_classes=a.classes, minority_share=a.minority, pct_categorical=a.categorical)
    from modelbench.datasets import load_datasets
    from modelbench.recommend import benchmark_meta
    r = recommend(pd.read_csv(a.raw), benchmark_meta(load_datasets()), q, a.metric, a.k)
    print(r["text"].replace("**", ""))
    for n in r["notes"]:
        print("Note:", n)
    print("\n", r["table"].round(3).to_string(index=False))
