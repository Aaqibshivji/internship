"""Task 4 - run the contract on all 4 scenarios and write the reports.

  raw   -> must FAIL   (the untouched messy data)
  clean -> must FAIL   (Task 2 output: still has orphan orders - the contract catches it)
  fixed -> must PASS   (after apply_fixes.py)
  bad   -> must FAIL   (deliberately corrupted; proves the contract fails loudly)
"""
import os
import pandas as pd
from datalens.contract import run_contract, summarize, engine_cross_check, write_contract_doc
from datalens.ingest import load

EXPECTED = {"raw": "FAIL", "clean": "FAIL", "fixed": "PASS", "bad": "FAIL"}
os.makedirs("reports", exist_ok=True)
write_contract_doc("reports/data_contract.md")

all_results, overview, ok = [], [], True
for scenario, expected in EXPECTED.items():
    tables = load(scenario)
    res = run_contract(tables, scenario)
    all_results.append(res)
    s = summarize(res)
    actual = "FAIL" if s["failed"] else "PASS"
    match = actual == expected
    ok &= match
    mism = engine_cross_check(tables, res)
    overview.append(dict(scenario=scenario, expected=expected, actual=actual, **s,
                         rows=sum(len(t) for t in tables.values()), pandas_engine_agrees=not mism))
    print(f"\n=== {scenario.upper():5s}  {actual}  (expected {expected}: {'OK' if match else 'UNEXPECTED'})  "
          f"{s['passed']}/{s['checks']} checks passed, {s['violations']:,} violating cells/rows")
    for r in res[res["status"] == "FAIL"].sort_values("n_failed", ascending=False).head(12).itertuples():
        print(f"   FAIL {r.check:<45} {r.n_failed:>6,}   {r.example[:60]}")
    n_more = max(0, s["failed"] - 12)
    if n_more:
        print(f"   ... and {n_more} more failing checks (see reports/validation_{scenario}.csv)")
    for r in res[res["status"] == "WARN"].itertuples():
        print(f"   WARN {r.check:<45} {r.n_failed:>6,}   (warning only)")
    if mism:
        print(f"   !! plain-pandas engine disagrees with Pandera on: {mism}")
    res.to_csv(f"reports/validation_{scenario}.csv", index=False)

full = pd.concat(all_results, ignore_index=True)
failing = full[full["status"] == "FAIL"]
failing.groupby("scenario").head(5).to_csv("reports/failure_samples.csv", index=False)
ov = pd.DataFrame(overview)
ov.to_csv("reports/validation_overview.csv", index=False)
print("\n" + ov.to_string(index=False))
print("\nEXPECTED OUTCOMES:", "ALL AS EXPECTED" if ok else "SOMETHING DIFFERENT - send me this output")
