"""Task 4 - Pandera data contract built from the check registry in checks.py.

    results = run_contract(tables)      # tables = {"customers": df, "orders": df, "products": df}
    enforce(results)                    # raises DataContractViolation if any 'error' check failed
"""
import pandas as pd

try:
    import pandera.pandas as pa          # pandera >= 0.24
except ImportError:                      # older pandera
    import pandera as pa
from pandera.errors import SchemaErrors

from datalens import checks as C


class DataContractViolation(Exception):
    """Raised (loudly) when the data breaks the contract."""


def _wrap(fn, ctx):
    def run(s):
        return C._b(fn(s, ctx))
    return run


def build_schema(table, tables):
    ctx = {"tables": tables}
    columns = {}
    for col in C.COLUMNS[table]:
        pchecks = [pa.Check(_wrap(c.fn, ctx), name=c.name, ignore_na=False)
                   for c in C.CHECKS if c.table == table and c.column == col and c.severity == "error"]
        columns[col] = pa.Column(checks=pchecks, nullable=True, required=col not in C.OPTIONAL_COLUMNS)
    return pa.DataFrameSchema(columns, strict=True, name=table)      # strict: unexpected columns fail too


def _example(values, index, k=3):
    return "; ".join(f"row {i}: {str(v)[:30]!r}" for i, v in list(zip(index, values))[:k])


def run_contract(tables, scenario=""):
    """Validate all tables. Returns one result row per check (PASS / FAIL / WARN)."""
    rows = []
    for table, df in tables.items():
        try:
            build_schema(table, tables).validate(df, lazy=True)
            fc = None
        except SchemaErrors as e:
            fc = e.failure_cases
        known = {c.name for c in C.CHECKS if c.table == table}
        if fc is not None:   # some Pandera versions label failures with the message instead of the name
            fc = fc.copy()
            descs = [c.description for c in C.CHECKS]
            by_desc = {c.description: c.name for c in C.CHECKS if descs.count(c.description) == 1}
            fc["check"] = fc["check"].map(lambda x: by_desc.get(x, x))
        for c in [c for c in C.CHECKS if c.table == table]:
            if c.column not in df.columns:
                status, n, ex = "FAIL", len(df), "column is missing"
            elif c.severity == "warn":
                bad = C.failing_rows(c, tables)
                n = int(bad.sum()); status = "WARN" if n else "PASS"
                ex = _example(df.loc[bad, c.column].head(3), df.index[bad][:3]) if n else ""
            else:
                sub = fc[fc["check"] == c.name] if fc is not None else []
                n = len(sub); status = "FAIL" if n else "PASS"
                ex = _example(sub["failure_case"], sub["index"]) if n else ""
            rows.append(dict(scenario=scenario, table=table, check=c.name, kind=c.kind, severity=c.severity,
                             status=status, n_failed=n, n_rows=len(df), example=ex, description=c.description))
        if fc is not None:                      # structural problems (missing / unexpected columns, ...)
            for chk_name, sub in fc[~fc["check"].isin(known)].groupby("check"):
                rows.append(dict(scenario=scenario, table=table, check=f"{table}.<schema>.{chk_name}", kind="schema",
                                 severity="error", status="FAIL", n_failed=len(sub), n_rows=len(df),
                                 example=_example(sub["failure_case"], sub["index"]), description="schema structure"))
    return pd.DataFrame(rows)


def engine_cross_check(tables, results):
    """Independent plain-pandas run of the same registry; returns checks where it disagrees with Pandera."""
    disagree = []
    for c in C.CHECKS:
        if c.severity != "error":
            continue
        bad = C.failing_rows(c, tables)
        engine_fail = True if bad is None else bool(bad.any())
        pandera_fail = (results.loc[results["check"] == c.name, "status"] == "FAIL").any()
        if engine_fail != pandera_fail:
            disagree.append(c.name)
    return disagree


def summarize(results):
    err = results[results["severity"] == "error"]
    return dict(checks=len(results), passed=int((results["status"] == "PASS").sum()),
                failed=int((results["status"] == "FAIL").sum()), warned=int((results["status"] == "WARN").sum()),
                violations=int(err.loc[err["status"] == "FAIL", "n_failed"].sum()))


def enforce(results):
    """Fail loudly: raise if any error-level check failed."""
    failed = results[results["status"] == "FAIL"]
    if len(failed):
        lines = [f"  - {r.check}: {r.n_failed} violations  ({r.example})" for r in failed.itertuples()]
        raise DataContractViolation(f"DATA CONTRACT VIOLATED - {len(failed)} check(s) failed:\n" + "\n".join(lines))


def write_contract_doc(path):
    """Human-readable contract documentation (generated from the same registry, so it never drifts)."""
    lines = ["# Data contract", "",
             f"{len(C.CHECKS)} checks over 3 tables. `error` checks fail the pipeline; `warn` checks are reported only.", "",
             "| # | Table.column | Check | Kind | Severity | Rule |", "|---|---|---|---|---|---|"]
    for i, c in enumerate(C.CHECKS, 1):
        lines.append(f"| {i} | {c.table}.{c.column} | `{c.name.split('.', 2)[2]}` | {c.kind} | {c.severity} | {c.description} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")