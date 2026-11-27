"""Task 5 - run the leakage detective end to end:
   1) detect the 3 planted leaks   2) measure the inflated metric   3) fix   4) re-measure   5) write the report

    python make_leakage_data.py     (once)
    python run_leakage.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from datalens import leakage as L

os.makedirs("reports", exist_ok=True)
meta = json.load(open("data/data_dictionary.json"))
planted = json.load(open("data/planted_leaks.json"))
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
features = lambda df: [c for c in df.columns if c not in (meta["target"], meta["row_id"], meta["entity_id"])]
PROXY, FUTURE = planted["target_proxy"], planted["future_information"]
HONEST = [c for c in features(train) if c not in (PROXY, FUTURE)]

# ------------------------------------------------------------------ 1. detect
findings = L.detect_leakage(train, test, meta)
risky = L.risky_columns(findings)
print("DETECTED LEAKAGE")
for f in findings:
    print(f"  [{f.severity:<8}] {f.kind:<18} {f.column:<20} {f.evidence}")
found_proxy = any(f.kind == "target_proxy" and f.column == PROXY and f.severity == "CRITICAL" for f in findings)
found_future = any(f.kind == "future_information" and f.column == FUTURE for f in findings)
found_dups = any(f.kind == "split_duplicates" and f.severity == "CRITICAL" for f in findings)
print(f"\nPlanted leaks found: {sum([found_proxy, found_future, found_dups])}/3 "
      f"(proxy={found_proxy}, future={found_future}, duplicates={found_dups})")
print("Ranked risky columns:", [(r['column'], r['severity']) for r in risky])

# ------------------------------------------------------------------ 2. measure the effect of each leak
clean_tr, clean_te = L.resplit(train, test, meta)            # no duplicates across the split
experiments = [
    ("1. Honest features, clean split",            clean_tr, clean_te, HONEST,                "clean"),
    ("2. + target proxy only",                     clean_tr, clean_te, HONEST + [PROXY],      "leak"),
    ("3. + future information only",               clean_tr, clean_te, HONEST + [FUTURE],     "leak"),
    ("4. + duplicates across split only",          train,    test,     HONEST,                "leak"),
    ("5. ALL THREE LEAKS (before fix)",            train,    test,     features(train),       "leak"),
]
rows = [dict(experiment=n, kind=k, **L.evaluate(tr, te, cols, meta)) for n, tr, te, cols, k in experiments]

# ------------------------------------------------------------------ 3. fix using ONLY what the detector found
fixed_tr, fixed_te, dropped = L.apply_fixes(train, test, findings, meta)
fixed_tr.to_csv("data/fixed_train.csv", index=False); fixed_te.to_csv("data/fixed_test.csv", index=False)
rows.append(dict(experiment="6. AFTER FIX (detector-guided)", kind="clean", **L.evaluate(fixed_tr, fixed_te, features(fixed_tr), meta)))
res = pd.DataFrame(rows).round(4)
res.to_csv("reports/leakage_experiments.csv", index=False)
pd.DataFrame([f.__dict__ for f in findings]).to_csv("reports/leakage_findings.csv", index=False)

# ------------------------------------------------------------------ 4. control: detector on the fixed data must be quiet
control = L.detect_leakage(fixed_tr, fixed_te, meta)
print(f"\nFIX: dropped columns {dropped}; train {len(train):,}->{len(fixed_tr):,}, test {len(test):,}->{len(fixed_te):,} "
      f"(duplicates removed, re-split by {meta['entity_id']})")
print(f"CONTROL: detector on fixed data finds {len(control)} issues ->", "CLEAN" if not control else control)
print("\n" + res.to_string(index=False))
before, after = res.iloc[4]["auc"], res.iloc[5]["auc"]
print(f"\nAUC before fix: {before:.3f}   after fix: {after:.3f}   inflation removed: {before - after:+.3f}")

# ------------------------------------------------------------------ 5. chart
fig, ax = plt.subplots(figsize=(9, 4.5))
colors = ["#2a9d8f" if k == "clean" else "#e76f51" for k in res["kind"]]
ax.barh(res["experiment"][::-1], res["auc"][::-1], color=colors[::-1])
for i, v in enumerate(res["auc"][::-1]):
    ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlim(0.5, 1.05); ax.set_xlabel("Test ROC-AUC"); ax.set_title("Inflated metric from leakage vs honest metric")
ax.axvline(res.iloc[5]["auc"], color="grey", ls="--", lw=0.8)
plt.tight_layout(); plt.savefig("reports/leakage_metrics.png", dpi=150); plt.close()

# ------------------------------------------------------------------ 6. markdown report
md = ["# Leakage report", "",
      f"Task: predict `{meta['target']}` as of {meta['prediction_date']}. Model: random forest. Metric: test ROC-AUC.", "",
      "## What the detector found", "", "| Severity | Pattern | Column | Evidence |", "|---|---|---|---|"]
md += [f"| {f.severity} | {f.kind} | {f.column} | {f.evidence} |" for f in findings]
md += ["", f"Planted leaks found: **{sum([found_proxy, found_future, found_dups])}/3**.", "",
       "## Ranked risky columns", "", "| Rank | Column | Severity | Reasons |", "|---|---|---|---|"]
md += [f"| {i} | {r['column']} | {r['severity']} | {', '.join(r['reasons'])} |" for i, r in enumerate(risky, 1)]
md += ["", "## Inflated vs honest metric", "", "| Experiment | AUC | Accuracy |", "|---|---|---|"]
md += [f"| {r.experiment} | {r.auc:.3f} | {r.accuracy:.3f} |" for r in res.itertuples()]
md += ["", f"Before the fix the model scored AUC **{before:.3f}**. After removing {dropped}, dropping duplicate rows and "
           f"re-splitting by `{meta['entity_id']}`, it scores **{after:.3f}**. The difference is leakage, not skill.", "",
       "![metrics](leakage_metrics.png)", "",
       "## Fix applied", "", f"- Dropped columns: {', '.join(dropped)}",
       f"- Removed duplicate rows (identical features) and re-split so no `{meta['entity_id']}` is in both train and test",
       f"- Control: detector on the fixed data reports {len(control)} issues.", "",
       "## Limits", "",
       "- `last_activity_date` is flagged twice: it is both a near-perfect predictor and dated after the prediction date.",
       "- A strong single feature is not always leakage. A human has to decide; the detector ranks, it does not judge.",
       "- Thresholds (AUC 0.85 / 0.95, 1% future dates, 1% duplicate share) are configurable at the top of `leakage_detector.py`."]
open("reports/leakage_report.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\nwrote reports/leakage_report.md, leakage_metrics.png, leakage_experiments.csv, leakage_findings.csv")
print("LEAKAGE CHECK:", "PASS" if (found_proxy and found_future and found_dups and not control) else "REVIEW")
