"""Slice-based error analysis.

Slices = one- and two-feature subgroups (numeric features cut into quartiles learned on the DISCOVERY set).
A slice is ranked by how much its per-row log-loss exceeds the loss of the rest of the data, using the lower
bound of a 95% confidence interval (so tiny, lucky slices do not win), with a minimum support, and a
Benjamini-Hochberg correction because thousands of slices are tested.  The best slices are then
re-measured on a separate REPLICATION set the search never saw."""
import itertools

import numpy as np
import pandas as pd
from scipy import stats


def learn_edges(df, num_cols, q=4):
    return {c: np.unique(np.quantile(df[c], np.linspace(0, 1, q + 1)[1:-1])) for c in num_cols}


def discretize(df, num_cols, cat_cols, edges):
    out = pd.DataFrame(index=df.index)
    for c in num_cols:
        e = edges[c]
        b = np.searchsorted(e, df[c].to_numpy(), side="right")
        names = [f"<={e[0]:.4g}"] + [f"({e[i - 1]:.4g},{e[i]:.4g}]" for i in range(1, len(e))] + [f">{e[-1]:.4g}"]
        out[c] = np.array(names, dtype=object)[b]
    for c in cat_cols:
        out[c] = df[c].astype(str).to_numpy()
    return out


def slice_mask(disc, slc):
    m = np.ones(len(disc), bool)
    for feat, level in slc:
        m &= (disc[feat].to_numpy() == level)
    return m


def per_row_logloss(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def slice_stats(mask, loss, err):
    n_in = int(mask.sum())
    if n_in < 2 or n_in > len(mask) - 2:
        return None
    a, b = loss[mask], loss[~mask]
    diff = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    return dict(support=n_in, support_frac=n_in / len(mask), error_rate=err[mask].mean(), error_rate_rest=err[~mask].mean(),
                logloss=a.mean(), logloss_rest=b.mean(), excess_logloss=diff,
                excess_lcb95=diff - 1.96 * se, p_value=p)


def _bh(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p, float)
    prev = 1.0
    for rank, i in zip(range(len(p), 0, -1), order[::-1]):
        prev = min(prev, p[i] * len(p) / rank)
        adj[i] = prev
    return adj


def find_slices(disc, y, proba, min_support=150, max_order=2, threshold=0.5):
    loss = per_row_logloss(y, proba)
    err = ((proba >= threshold).astype(int) != y).astype(float)
    feats = list(disc.columns)
    lits = {f: sorted(disc[f].unique()) for f in feats}
    rows = []
    for order in range(1, max_order + 1):
        for fs in itertools.combinations(feats, order):
            for levels in itertools.product(*[lits[f] for f in fs]):
                slc = tuple(zip(fs, levels))
                m = slice_mask(disc, slc)
                if m.sum() < min_support:
                    continue
                st = slice_stats(m, loss, err)
                if st:
                    rows.append(dict(slice=slc, **st))
    df = pd.DataFrame(rows)
    df["q_value_BH"] = _bh(df["p_value"].to_numpy())
    return df.sort_values("excess_lcb95", ascending=False).reset_index(drop=True)


def top_distinct(df, disc, k=3, max_overlap=0.5, min_excess=0.0):
    """Greedy top-k slices; skip a slice if it shares a (feature, level) condition with an already chosen one
    or overlaps it strongly (Jaccard), so the k slices describe different root causes, not three views of one."""
    chosen, masks, used = [], [], set()
    for _, r in df.iterrows():
        if r["excess_lcb95"] <= min_excess:
            break
        m = slice_mask(disc, r["slice"])
        if used & set(r["slice"]):
            continue
        if any((m & mm).sum() / max(1, (m | mm).sum()) > max_overlap for mm in masks):
            continue
        chosen.append(r)
        masks.append(m)
        used |= set(r["slice"])
        if len(chosen) == k:
            break
    return pd.DataFrame(chosen).reset_index(drop=True)


def describe(slc):
    return " AND ".join(f"{f} {lv}" for f, lv in slc)


def replicate(top, disc_test, y, proba, threshold=0.5):
    loss = per_row_logloss(y, proba)
    err = ((proba >= threshold).astype(int) != y).astype(float)
    rows = []
    for _, r in top.iterrows():
        st = slice_stats(slice_mask(disc_test, r["slice"]), loss, err)
        rows.append(dict(slice=describe(r["slice"]), **({} if st is None else st)))
    return pd.DataFrame(rows)
