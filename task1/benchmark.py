"""Task 1 - Performance audit: Pandas vs Polars vs DuckDB on 5 operations.
Each (tool, operation, repeat) runs in a FRESH subprocess so memory numbers are not polluted."""
import sys, json, time, threading, subprocess, statistics, os
import psutil

OPS = ["1_read_csv", "2_filter_select", "3_groupby_agg", "4_join_agg", "5_sort"]
TOOLS = ["pandas", "polars", "duckdb"]
CSV, PQ, CUST = "data/sales.csv", "data/sales.parquet", "data/customers.parquet"

def run_op(tool, op):
    if tool == "pandas":
        import pandas as pd
        if op == "1_read_csv":      return pd.read_csv(CSV, parse_dates=["order_date"])
        df = pd.read_parquet(PQ)
        if op == "2_filter_select": return df.loc[(df.amount > 200) & (df.region == "north"), ["order_id","customer_id","amount"]]
        if op == "3_groupby_agg":   return df.groupby(["category","region"]).agg(total=("amount","sum"), avg=("amount","mean"), n=("order_id","count"))
        if op == "4_join_agg":
            c = pd.read_parquet(CUST)
            return df.merge(c, on="customer_id").groupby("segment")["amount"].mean()
        if op == "5_sort":          return df.sort_values(["customer_id","amount"], ascending=[True, False])
    if tool == "polars":
        import polars as pl
        if op == "1_read_csv":      return pl.read_csv(CSV, try_parse_dates=True)
        lf = pl.scan_parquet(PQ)                      # lazy: optimizer pushes projections/filters
        if op == "2_filter_select": return lf.filter((pl.col("amount") > 200) & (pl.col("region") == "north")).select("order_id","customer_id","amount").collect()
        if op == "3_groupby_agg":   return lf.group_by("category","region").agg(pl.col("amount").sum().alias("total"), pl.col("amount").mean().alias("avg"), pl.len().alias("n")).collect()
        if op == "4_join_agg":      return lf.join(pl.scan_parquet(CUST), on="customer_id").group_by("segment").agg(pl.col("amount").mean()).collect()
        if op == "5_sort":          return lf.sort(["customer_id","amount"], descending=[False, True]).collect()
    if tool == "duckdb":
        import duckdb
        con = duckdb.connect()
        if op == "1_read_csv":      return con.execute(f"CREATE TABLE t AS SELECT * FROM read_csv_auto('{CSV}')").fetchall()
        q = {
          "2_filter_select": f"SELECT order_id, customer_id, amount FROM '{PQ}' WHERE amount > 200 AND region = 'north'",
          "3_groupby_agg":   f"SELECT category, region, SUM(amount) total, AVG(amount) avg, COUNT(*) n FROM '{PQ}' GROUP BY 1,2",
          "4_join_agg":      f"SELECT c.segment, AVG(s.amount) FROM '{PQ}' s JOIN '{CUST}' c USING (customer_id) GROUP BY 1",
          "5_sort":          f"SELECT * FROM '{PQ}' ORDER BY customer_id, amount DESC",
        }[op]
        rel = con.sql(q)                              # materialise result as Arrow table
        return rel.to_arrow_table() if hasattr(rel, 'to_arrow_table') else rel.arrow()

def child(tool, op):
    import importlib; importlib.import_module({"pandas":"pandas","polars":"polars","duckdb":"duckdb"}[tool])
    p = psutil.Process(os.getpid()); base = p.memory_info().rss; peak = [base]; stop = threading.Event()
    def sampler():
        while not stop.is_set():
            peak[0] = max(peak[0], p.memory_info().rss); time.sleep(0.005)
    th = threading.Thread(target=sampler); th.start()
    t0 = time.perf_counter(); res = run_op(tool, op); dt = time.perf_counter() - t0
    peak[0] = max(peak[0], p.memory_info().rss); stop.set(); th.join()
    print(json.dumps({"time_s": dt, "peak_mb": (peak[0]-base)/1e6}))

if __name__ == "__main__":
    if len(sys.argv) == 3: child(*sys.argv[1:]); sys.exit()
    REPS, rows = 3, []
    for op in OPS:
        for tool in TOOLS:
            r = [json.loads(subprocess.run([sys.executable, __file__, tool, op], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]) for _ in range(REPS)]
            rows.append({"operation": op, "tool": tool,
                         "time_s": round(statistics.median(x["time_s"] for x in r), 3),
                         "peak_mem_mb": round(max(x["peak_mb"] for x in r))})
            print(rows[-1], flush=True)
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv("reports/benchmark_results.csv", index=False)
    print(df.pivot(index="operation", columns="tool", values=["time_s","peak_mem_mb"]).to_string())