"""ModelBench stage 2:  python analyze_results.py   ->  results/stats/ (tables, figures, stats_report.md)"""
import argparse

from modelbench.stats import run_analysis

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/raw_results.csv")
    ap.add_argument("--out", default="results/stats")
    ap.add_argument("--metrics", nargs="+", default=["accuracy", "f1_macro", "pr_auc", "ece"])
    a = ap.parse_args()
    print(run_analysis(a.results, a.out, a.metrics))
    print(f"\nSaved to {a.out}/ : stats_report.md, avg_ranks_*.csv, pairwise_holm_*.csv, summary_by_dataset.csv, cd_diagram_*.png, rank_heatmap_*.png")
