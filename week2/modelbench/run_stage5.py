"""ModelBench stage 5:  python run_stage5.py          (learning curves + recommender + limitations, ~2-4 min)
                       python run_stage5.py --quick   (2 datasets, 3 folds, 4 sizes: ~1 min)
Writes results/stage5/ : stage5_report.md, learning-curve PNGs and CSV tables."""
import argparse

from modelbench.stage5 import CURVE_DATASETS, run_stage5

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/stage5")
    ap.add_argument("--raw", default="results/raw_results.csv")
    ap.add_argument("--datasets", nargs="+", default=CURVE_DATASETS, help="datasets for learning curves")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    kw = dict(datasets=a.datasets, n_splits=a.folds, n_jobs=a.n_jobs)
    if a.quick:
        kw.update(datasets=["noisy_linear", "xor_8d"], n_splits=3, n_boot=500, fractions=(0.1, 0.3, 0.6, 1.0))
    print("Report:", run_stage5(a.out, a.raw, **kw))
