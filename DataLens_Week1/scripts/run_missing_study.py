"""Task 3 - Missing-value study.   python run_study.py [--seeds 3] [--quick]
For each mechanism (MCAR/MAR/MNAR) x missing rate x imputation strategy x seed:
   1. inject missingness into a complete dataset   2. fit the imputer on TRAIN rows only
   3. train a random forest on imputed train data  4. measure test RMSE/MAE and imputation error
Outputs -> reports/ : study_results.csv, study_summary.csv, diagnostics.csv, 3 PNG charts, conclusions.md"""
import argparse, os, time, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from datalens.impute import MECHANISMS, TARGET_COLS, apply_missingness, diagnostics
warnings.filterwarnings("ignore")

FEATURES = ["age", "income", "tenure_months", "num_orders", "avg_basket", "web_visits"]
TARGET = "annual_spend"
STRATEGIES = ["mean", "median", "knn", "iterative"]
RATES = [0.1, 0.3, 0.5]

class ScaledKNN:
    """KNN imputation on standardised features (otherwise 'income' would dominate the distance)."""
    def __init__(self, k=5):
        self.sc, self.knn = StandardScaler(), KNNImputer(n_neighbors=k)
    def fit(self, X):
        self.knn.fit(self.sc.fit_transform(X)); return self
    def transform(self, X):
        return self.sc.inverse_transform(self.knn.transform(self.sc.transform(X)))

def make_imputer(name, seed):
    if name == "mean":      return SimpleImputer(strategy="mean")
    if name == "median":    return SimpleImputer(strategy="median")
    if name == "knn":       return ScaledKNN(5)
    if name == "iterative": return IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=seed)
    raise ValueError(name)

def make_model(seed):
    return RandomForestRegressor(n_estimators=80, min_samples_leaf=5, max_depth=14, n_jobs=-1, random_state=seed)

def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))

def run(df, seeds, rates, log=print):
    rows, diag_rows, cols_idx = [], [], [FEATURES.index(c) for c in TARGET_COLS]
    for seed in range(seeds):
        tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=0.25, random_state=seed)
        y_tr, y_te = df[TARGET].to_numpy()[tr_idx], df[TARGET].to_numpy()[te_idx]
        X_true = df[FEATURES].to_numpy(float)
        oracle = make_model(seed).fit(X_true[tr_idx], y_tr).predict(X_true[te_idx])
        base = {"seed": seed, "oracle_rmse": rmse(y_te, oracle), "oracle_mae": float(mean_absolute_error(y_te, oracle))}
        for mech in MECHANISMS:
            for rate in rates:
                dfm, masks = apply_missingness(df[FEATURES], mech, rate, seed)
                if seed == 0:
                    d = diagnostics(df, masks); d.insert(0, "rate", rate); d.insert(0, "mechanism", mech); diag_rows.append(d)
                X_miss, M = dfm.to_numpy(float), masks.to_numpy()
                M_full = np.zeros_like(X_miss, dtype=bool); M_full[:, cols_idx] = M
                for strat in STRATEGIES:
                    t0 = time.perf_counter()
                    imp = make_imputer(strat, seed).fit(X_miss[tr_idx])
                    Xtr, Xte = imp.transform(X_miss[tr_idx]), imp.transform(X_miss[te_idx])
                    pred = make_model(seed).fit(Xtr, y_tr).predict(Xte)
                    mte = M_full[te_idx]                                       # imputation accuracy on masked TEST cells
                    nrmse = np.mean([np.sqrt(np.mean((Xte[mte[:, j], j] - X_true[te_idx][mte[:, j], j]) ** 2)) / X_true[:, j].std()
                                     for j in cols_idx if mte[:, j].any()])
                    rows.append({**base, "mechanism": mech, "rate": rate, "strategy": strat, "rmse": rmse(y_te, pred),
                                 "mae": float(mean_absolute_error(y_te, pred)), "imputation_nrmse": float(nrmse),
                                 "seconds": round(time.perf_counter() - t0, 2)})
                log(f"seed {seed} | {mech:4s} | rate {rate:.1f} done")
    return pd.DataFrame(rows), pd.concat(diag_rows, ignore_index=True)

def summarise(res):
    s = res.groupby(["mechanism", "rate", "strategy"]).agg(
        rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), mae=("mae", "mean"),
        imputation_nrmse=("imputation_nrmse", "mean"), oracle_rmse=("oracle_rmse", "mean"), seconds=("seconds", "mean")).reset_index()
    s["rmse_increase_pct"] = ((s["rmse"] / s["oracle_rmse"] - 1) * 100).round(1)
    return s.round(4)

def make_charts(res, summ, out="reports"):
    colors = {"mean": "#4C72B0", "median": "#8172B3", "knn": "#DD8452", "iterative": "#55A868"}
    oracle = res.groupby("seed")["oracle_rmse"].first().mean()
    for metric, ylabel, fname, title in [("rmse", "Test RMSE (lower = better)", "chart1_downstream_error.png", "Downstream model error"),
                                         ("imputation_nrmse", "Imputation error (NRMSE)", "chart2_imputation_error.png", "How close are the imputed values to the truth?")]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
        for ax, mech in zip(axes, MECHANISMS):
            for strat in STRATEGIES:
                d = summ[(summ.mechanism == mech) & (summ.strategy == strat)].sort_values("rate")
                ax.plot(d["rate"] * 100, d[metric], marker="o", label=strat, color=colors[strat])
            if metric == "rmse": ax.axhline(oracle, ls="--", color="grey", label="complete data")
            ax.set_title(mech); ax.set_xlabel("% of values missing"); ax.grid(alpha=.3)
        axes[0].set_ylabel(ylabel); axes[0].legend(); fig.suptitle(title); plt.tight_layout()
        plt.savefig(f"{out}/{fname}", dpi=150); plt.close()
    piv = summ.pivot_table(index="strategy", columns=["mechanism", "rate"], values="rmse_increase_pct").reindex(STRATEGIES)
    fig, ax = plt.subplots(figsize=(11, 3.6)); im = ax.imshow(piv.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{m}\n{int(r*100)}%" for m, r in piv.columns])
    ax.set_yticks(range(len(piv))); ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]): ax.text(j, i, f"{piv.values[i, j]:.0f}%", ha="center", va="center", fontsize=9)
    ax.set_title("% increase in test RMSE vs. the complete-data model (lower = better)"); fig.colorbar(im, ax=ax)
    plt.tight_layout(); plt.savefig(f"{out}/chart3_heatmap_rmse_increase.png", dpi=150); plt.close()

def write_conclusions(summ, res, path):
    L = ["# Task 3 - Findings (generated automatically from study_results.csv)\n",
         f"Complete-data model RMSE: **{res.groupby('seed')['oracle_rmse'].first().mean():.1f}** "
         f"(mean of {res.seed.nunique()} seeds). Percentages below are RMSE increase vs. that baseline.\n",
         "## Best strategy per mechanism and missing rate (lowest downstream RMSE)\n", "| Mechanism | Rate | Best strategy | RMSE | +% vs complete | Worst strategy | +% vs complete |", "|---|---|---|---|---|---|---|"]
    for mech in MECHANISMS:
        for rate in sorted(summ.rate.unique()):
            d = summ[(summ.mechanism == mech) & (summ.rate == rate)].sort_values("rmse")
            b, w = d.iloc[0], d.iloc[-1]
            L.append(f"| {mech} | {int(rate*100)}% | {b.strategy} | {b.rmse:.1f} | {b.rmse_increase_pct:+.1f}% | {w.strategy} | {w.rmse_increase_pct:+.1f}% |")
    L += ["\n## Average over all rates\n", "| Mechanism | " + " | ".join(STRATEGIES) + " |", "|---|" + "---|" * len(STRATEGIES)]
    for mech in MECHANISMS:
        d = summ[summ.mechanism == mech].groupby("strategy")["rmse_increase_pct"].mean()
        L.append(f"| {mech} | " + " | ".join(f"{d[s]:+.1f}%" for s in STRATEGIES) + " |")
    L += ["\n## Imputation accuracy (NRMSE of imputed vs true values, lower = better), averaged over rates\n",
          "| Mechanism | " + " | ".join(STRATEGIES) + " |", "|---|" + "---|" * len(STRATEGIES)]
    for mech in MECHANISMS:
        d = summ[summ.mechanism == mech].groupby("strategy")["imputation_nrmse"].mean()
        L.append(f"| {mech} | " + " | ".join(f"{d[s]:.3f}" for s in STRATEGIES) + " |")
    t = summ.groupby("strategy")["seconds"].mean()
    L += ["\n## Cost: average seconds per run (imputation + model)\n", "| " + " | ".join(STRATEGIES) + " |", "|" + "---|" * len(STRATEGIES),
          "| " + " | ".join(f"{t[s]:.2f}" for s in STRATEGIES) + " |"]
    open(path, "w").write("\n".join(L) + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs("reports", exist_ok=True)
    if not os.path.exists("data/complete.csv"):
        from datalens.make_complete_data import make_complete; os.makedirs("data", exist_ok=True); make_complete().to_csv("data/complete.csv", index=False)
    df = pd.read_csv("data/complete.csv"); assert df.isna().sum().sum() == 0, "study needs a COMPLETE dataset"
    rates, seeds = ([0.3], 1) if a.quick else (RATES, a.seeds)
    t0 = time.time(); res, diag = run(df, seeds, rates)
    summ = summarise(res)
    res.round(4).to_csv("reports/study_results.csv", index=False); summ.to_csv("reports/study_summary.csv", index=False)
    diag.to_csv("reports/diagnostics.csv", index=False)
    make_charts(res, summ); write_conclusions(summ, res, "reports/conclusions.md")
    print("\n=== Mechanism sanity check (seed 0, 30% missing) - proves MCAR/MAR/MNAR behave as defined ===")
    print(diag[diag.rate == (0.3 if 0.3 in rates else rates[0])].to_string(index=False))
    print("\n=== Test RMSE (mean over seeds); complete-data RMSE =", round(res.groupby('seed')['oracle_rmse'].first().mean(), 1), "===")
    print(summ.pivot_table(index="strategy", columns=["mechanism", "rate"], values="rmse").reindex(STRATEGIES).round(1).to_string())
    print("\n=== % RMSE increase vs complete data ===")
    print(summ.pivot_table(index="strategy", columns=["mechanism", "rate"], values="rmse_increase_pct").reindex(STRATEGIES).round(1).to_string())
    print(f"\nFinished in {time.time()-t0:.0f}s. Charts + tables in reports/")
