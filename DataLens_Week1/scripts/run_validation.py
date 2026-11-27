"""Validate ONE scenario and fail loudly (exit code 1) on violations - this is what CI would call.
    python run_validation.py raw | clean | fixed | bad
"""
import sys
import pandas as pd
from datalens.contract import run_contract, enforce, summarize, DataContractViolation
from datalens.ingest import SCENARIOS, load

scenario = sys.argv[1] if len(sys.argv) > 1 else "fixed"
if scenario not in SCENARIOS:
    sys.exit(f"usage: python run_validation.py {' | '.join(SCENARIOS)}")
results = run_contract(load(scenario), scenario)
s = summarize(results)
print(f"[{scenario}] {s['checks']} checks: {s['passed']} passed, {s['failed']} failed, {s['warned']} warnings")
for r in results[results["status"] == "WARN"].itertuples():
    print(f"  WARN {r.check}: {r.n_failed} rows")
try:
    enforce(results)
except DataContractViolation as e:
    print(f"\n{'!' * 70}\n{e}\n{'!' * 70}", file=sys.stderr)
    sys.exit(1)
print(f"[{scenario}] DATA CONTRACT PASSED")
