"""Task 6 - drift report generator.

  python run_drift.py                                   demo: reference vs batch_ok and batch_shifted
  python run_drift.py --reference A.csv --current B.csv  any two CSV files (exit code 1 if status is CRITICAL)
"""
import argparse, json, os, sys
import pandas as pd
from datalens import drift as D

os.makedirs("reports", exist_ok=True)


def evidently_report(reference, current, path):
    """Optional extra: Evidently's own HTML drift report. Works with old (<0.7) and new (>=0.7) Evidently APIs."""
    try:
        import evidently  # noqa: F401
    except ImportError:
        return "skipped (evidently not installed: pip install evidently)"
    try:
        try:                                                    # new API (0.7+)
            from evidently import Report
            from evidently.presets import DataDriftPreset
            Report([DataDriftPreset()]).run(current, reference).save_html(path)
        except ImportError:                                     # old API (0.4 - 0.6)
            from evidently.report import Report
            from evidently.metric_preset import DataDriftPreset
            rep = Report(metrics=[DataDriftPreset()])
            rep.run(reference_data=reference, current_data=current)
            rep.save_html(path)
        return f"written to {path}"
    except Exception as e:                                      # never let the optional report break the pipeline
        return f"failed ({type(e).__name__}: {str(e)[:120]})"


def run(reference, current, name):
    rows = D.analyze(reference, current)
    level = D.overall_level(rows)
    D.write_html_report(rows, reference, current, f"reports/drift_report_{name}.html", title=f"Drift report: {name}")
    ev = evidently_report(reference, current, f"reports/evidently_{name}.html")
    print(f"\n=== {name}: {level}   ({sum(r['severity']=='SEVERE' for r in rows)} severe, "
          f"{sum(r['severity']=='MODERATE' for r in rows)} moderate, {sum(r['severity']=='NONE' for r in rows)} stable)")
    for r in rows:
        print(f"  {r['column']:<14} {r['severity']:<9} PSI={r['psi']:.3f}  KS D={r['ks_stat'] if r['ks_stat']==r['ks_stat'] else float('nan'):.3f}  "
              f"missing {r['null_ref']:.1%}->{r['null_cur']:.1%}  {r['reasons']}")
    print(f"  HTML report: reports/drift_report_{name}.html   Evidently: {ev}")
    return rows, level


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference"); ap.add_argument("--current")
    a = ap.parse_args()
    if a.reference and a.current:                                # generic mode
        rows, level = run(pd.read_csv(a.reference), pd.read_csv(a.current), os.path.splitext(os.path.basename(a.current))[0])
        sys.exit(1 if level == "CRITICAL" else 0)

    ref = pd.read_csv("data/reference.csv")
    key = json.load(open("data/planted_drift.json"))
    summary, outcome = [], {}
    for batch in ("batch_ok", "batch_shifted"):
        rows, level = run(ref, pd.read_csv(f"data/{batch}.csv"), batch)
        outcome[batch] = (rows, level)
        summary += [{"batch": batch, **{k: v for k, v in r.items()}} for r in rows]
    pd.DataFrame(summary).round(4).to_csv("reports/drift_summary.csv", index=False)

    flagged = set(D.drifted(outcome["batch_shifted"][0]))
    missed, false_alarms = sorted(set(key["must_flag"]) - flagged), sorted(flagged & set(key["must_not_flag"]))
    quiet = outcome["batch_ok"][1] == "OK"
    print(f"\nPlanted drift found: {len(set(key['must_flag']) & flagged)}/{len(key['must_flag'])}   missed: {missed}   false alarms: {false_alarms}")
    print(f"Negative control (batch_ok) status: {outcome['batch_ok'][1]}")
    print("wrote reports/drift_summary.csv and reports/drift_report_*.html")
    print("DRIFT CHECK:", "PASS" if not missed and not false_alarms and quiet else "REVIEW")
