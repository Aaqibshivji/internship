"""ModelBench stage 3:  python run_stage3.py          (full, ~5-8 min)
                       python run_stage3.py --quick   (small, ~1 min)
Writes results/stage3/ : stage3_report.md, figures, CSV tables."""
import argparse

from modelbench.stage3 import run_stage3

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/stage3")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n", type=int, default=60000, help="rows per imbalanced dataset")
    ap.add_argument("--n-loans", type=int, default=20000)
    ap.add_argument("--cost-fn", type=float, default=50.0, help="cost of a missed positive")
    ap.add_argument("--cost-fp", type=float, default=1.0, help="cost of a false alarm")
    ap.add_argument("--quick", action="store_true", help="2 seeds, 20000 rows: fast sanity run")
    ap.add_argument("--only", choices=["imbalance", "slices"], help="run just one part")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.n, a.n_loans = 2, 20000, 10000
    parts = (a.only,) if a.only else ("imbalance", "slices")
    p = run_stage3(a.out, a.seeds, a.n, a.n_loans, a.cost_fn, a.cost_fp, parts)
    print(f"\nDone. Report: {p}")
