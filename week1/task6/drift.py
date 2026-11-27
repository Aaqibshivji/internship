"""Task 6 - drift monitor: PSI + KS + Wasserstein + missingness + unseen categories, with severity levels.

    rows = analyze(reference_df, current_df)       # one dict per column
    level = overall_level(rows)                    # OK | WARNING | CRITICAL
    write_html_report(rows, reference_df, current_df, "report.html", title="...")

Severity per column = the worst of these signals (thresholds are at the top and configurable):
  PSI        < 0.10 none | 0.10-0.25 MODERATE | >= 0.25 SEVERE            (the industry rule of thumb)
  KS         needs p < 0.01 AND statistic D >= 0.10 MODERATE / >= 0.20 SEVERE   (p alone is useless with big samples)
  Nulls      share of missing values rises >= 5 points MODERATE / >= 10 points SEVERE
  Unseen     share of values in categories never seen in reference >= 1% MODERATE / >= 5% SEVERE
"""
import base64, html, io
import numpy as np, pandas as pd
from scipy import stats

PSI_MODERATE, PSI_SEVERE = 0.10, 0.25
KS_D_MODERATE, KS_D_SEVERE, KS_P = 0.10, 0.20, 0.01
NULL_MODERATE, NULL_SEVERE = 0.05, 0.10
UNSEEN_MODERATE, UNSEEN_SEVERE = 0.01, 0.05
EPS = 1e-4
LEVELS = ["NONE", "MODERATE", "SEVERE"]


# ------------------------------------------------------------------ metrics
def _psi(p, q):
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))

def psi_numeric(ref, cur, bins=10):
    """PSI with bin edges from reference quantiles. NaNs are ignored here (missingness is tracked separately)."""
    ref, cur = pd.Series(ref).dropna().to_numpy(float), pd.Series(cur).dropna().to_numpy(float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return psi_categorical(pd.Series(ref), pd.Series(cur))
    edges[0], edges[-1] = -np.inf, np.inf
    return _psi(np.histogram(ref, edges)[0] / len(ref), np.histogram(cur, edges)[0] / len(cur))

def psi_categorical(ref, cur):
    ref, cur = pd.Series(ref).dropna().astype(str), pd.Series(cur).dropna().astype(str)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    cats = sorted(set(ref) | set(cur))
    p = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    q = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi(p, q)

def _is_numeric(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique() > 2

def _level(value, moderate, severe):
    return 2 if value >= severe else 1 if value >= moderate else 0


# ------------------------------------------------------------------ per-column analysis
def analyze_column(name, ref, cur):
    numeric = _is_numeric(ref)
    null_ref, null_cur = float(ref.isna().mean()), float(cur.isna().mean())
    row = dict(column=name, type="numeric" if numeric else "categorical", psi=np.nan, ks_stat=np.nan, ks_p=np.nan,
               wasserstein_norm=np.nan, null_ref=null_ref, null_cur=null_cur, unseen_share=0.0)
    reasons, level = [], 0
    if numeric:
        r, c = ref.dropna().astype(float), cur.dropna().astype(float)
        row["psi"] = psi_numeric(r, c)
        if len(r) and len(c):
            ks = stats.ks_2samp(r, c)
            row["ks_stat"], row["ks_p"] = float(ks.statistic), float(ks.pvalue)
            row["wasserstein_norm"] = float(stats.wasserstein_distance(r, c) / (r.std() or 1.0))
    else:
        row["psi"] = psi_categorical(ref, cur)
        seen = set(ref.dropna().astype(str))
        c = cur.dropna().astype(str)
        row["unseen_share"] = float((~c.isin(seen)).mean()) if len(c) else 0.0
    # --- turn signals into severity
    if not np.isnan(row["psi"]):
        l = _level(row["psi"], PSI_MODERATE, PSI_SEVERE)
        if l: reasons.append(f"PSI {row['psi']:.3f}")
        level = max(level, l)
    if numeric and not np.isnan(row["ks_stat"]) and row["ks_p"] < KS_P:
        l = _level(row["ks_stat"], KS_D_MODERATE, KS_D_SEVERE)
        if l: reasons.append(f"KS D={row['ks_stat']:.3f}")
        level = max(level, l)
    l = _level(null_cur - null_ref, NULL_MODERATE, NULL_SEVERE)
    if l: reasons.append(f"missing {null_ref:.1%} -> {null_cur:.1%}")
    level = max(level, l)
    l = _level(row["unseen_share"], UNSEEN_MODERATE, UNSEEN_SEVERE)
    if l: reasons.append(f"{row['unseen_share']:.1%} unseen categories")
    level = max(level, l)
    row["severity"], row["reasons"] = LEVELS[level], "; ".join(reasons)
    return row

def analyze(reference, current):
    cols = [c for c in reference.columns if c in current.columns]
    return [analyze_column(c, reference[c], current[c]) for c in cols]

def overall_level(rows):
    sev = [r["severity"] for r in rows]
    return "CRITICAL" if "SEVERE" in sev else "WARNING" if "MODERATE" in sev else "OK"

def drifted(rows):
    return [r["column"] for r in rows if r["severity"] != "NONE"]


# ------------------------------------------------------------------ HTML report
COLORS = {"NONE": "#2a9d8f", "MODERATE": "#e9a23b", "SEVERE": "#d1495b", "OK": "#2a9d8f", "WARNING": "#e9a23b", "CRITICAL": "#d1495b"}

def _plot(name, ref, cur, numeric):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    if numeric:
        r, c = ref.dropna(), cur.dropna()
        lo, hi = np.nanpercentile(r, 0.5), np.nanpercentile(r, 99.5)
        bins = np.linspace(lo, hi, 30)
        ax.hist(r.clip(lo, hi), bins=bins, density=True, alpha=0.55, label="reference", color="#4a6fa5")
        ax.hist(c.clip(lo, hi), bins=bins, density=True, alpha=0.55, label="current", color="#d1495b")
    else:
        cats = sorted(set(ref.dropna().astype(str)) | set(cur.dropna().astype(str)))
        p = ref.dropna().astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
        q = cur.dropna().astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
        x = np.arange(len(cats))
        ax.bar(x - 0.2, p.values, 0.4, label="reference", color="#4a6fa5")
        ax.bar(x + 0.2, q.values, 0.4, label="current", color="#d1495b")
        ax.set_xticks(x); ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=7)
    ax.set_title(name, fontsize=9); ax.legend(fontsize=7); ax.tick_params(labelsize=7)
    plt.tight_layout()
    buf = io.BytesIO(); plt.savefig(buf, format="png", dpi=110); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()

def write_html_report(rows, reference, current, path, title="Drift report"):
    level = overall_level(rows)
    n_sev = sum(r["severity"] == "SEVERE" for r in rows); n_mod = sum(r["severity"] == "MODERATE" for r in rows)
    fmt = lambda v, d=3: "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
    body = []
    for r in sorted(rows, key=lambda r: (-LEVELS.index(r["severity"]), -(0 if np.isnan(r["psi"]) else r["psi"]))):
        body.append(f"<tr><td>{html.escape(r['column'])}</td><td>{r['type']}</td>"
                    f"<td><b style='color:{COLORS[r['severity']]}'>{r['severity']}</b></td><td>{fmt(r['psi'])}</td>"
                    f"<td>{fmt(r['ks_stat'])}</td><td>{fmt(r['wasserstein_norm'])}</td>"
                    f"<td>{r['null_ref']:.1%} &rarr; {r['null_cur']:.1%}</td><td>{r['unseen_share']:.1%}</td>"
                    f"<td>{html.escape(r['reasons'])}</td></tr>")
    figs = []
    for r in rows:
        if r["severity"] != "NONE":
            img = _plot(r["column"], reference[r["column"]], current[r["column"]], r["type"] == "numeric")
            figs.append(f"<img src='data:image/png;base64,{img}' alt='{html.escape(r['column'])}'>")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:2rem;max-width:1100px}}
.badge{{display:inline-block;padding:.4rem 1rem;border-radius:6px;color:#fff;font-weight:700;background:{COLORS[level]}}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}}th,td{{border:1px solid #ccc;padding:.35rem .5rem;text-align:left}}
th{{background:#f0f0f5}}img{{margin:.4rem}}.note{{color:#555;font-size:.85rem}}</style></head><body>
<h1>{html.escape(title)}</h1>
<p>Overall status: <span class="badge">{level}</span></p>
<p><b>{len(rows)}</b> columns checked &middot; <b style="color:{COLORS['SEVERE']}">{n_sev} severe</b> &middot;
<b style="color:{COLORS['MODERATE']}">{n_mod} moderate</b> &middot; {len(rows) - n_sev - n_mod} stable.
Reference: {len(reference):,} rows. Current: {len(current):,} rows.</p>
<table><tr><th>Column</th><th>Type</th><th>Severity</th><th>PSI</th><th>KS D</th><th>Wasserstein (/std)</th>
<th>Missing</th><th>Unseen cat.</th><th>Why</th></tr>{''.join(body)}</table>
<h2>Distributions of drifted columns</h2>{''.join(figs) or '<p>No drifted columns.</p>'}
<p class="note">Thresholds: PSI 0.10 / 0.25; KS D 0.10 / 0.20 (with p &lt; 0.01); missing +5 / +10 points; unseen categories 1% / 5%.
PSI uses 10 reference-quantile bins. Severity is the worst signal per column; overall status is the worst column.</p>
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
