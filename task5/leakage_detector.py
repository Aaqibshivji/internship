"""Task 5 - leakage detector. Three detectors, one ranked list of risky columns.

  1. target_proxy      a single feature that predicts the target almost perfectly on its own (cross-validated AUC)
                       + suspicious names (final / cancel / refund / outcome ...)
  2. future_information  date columns with values AFTER the prediction date + suspicious names (after / next_ / future ...)
  3. split_duplicates  identical feature rows (and the same entity id) present in BOTH train and test

    findings = detect_leakage(train, test, meta)      # list[Finding], most severe first
    train2, test2, dropped = apply_fixes(train, test, findings, meta)
"""
import re
from dataclasses import dataclass

import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, cross_val_predict, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

PROXY_AUC_CRITICAL, PROXY_AUC_HIGH = 0.95, 0.85
FUTURE_SHARE_CRITICAL, FUTURE_SHARE_HIGH = 0.10, 0.01
DUP_SHARE_CRITICAL = 0.01
PROXY_NAME_HINT = re.compile(r"final|cancel|refund|outcome|result|terminat|closed", re.I)
FUTURE_NAME_HINT = re.compile(r"after|next_|future|post_|upcoming|following", re.I)
SEVERITY_RANK = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1, "LOW": 0}


@dataclass
class Finding:
    kind: str          # target_proxy | future_information | split_duplicates
    column: str        # column name, or "(rows)" for split problems
    severity: str
    score: float
    evidence: str


# ------------------------------------------------------------------ helpers
def _feature_cols(df, meta):
    skip = {meta["target"], meta["row_id"], meta["entity_id"]}
    return [c for c in df.columns if c not in skip]

def _to_numeric_frame(s, col, meta):
    """One column -> numeric frame a tree can use (dates -> days from prediction date, text -> one-hot)."""
    if col in meta["date_columns"]:
        days = (pd.to_datetime(s, errors="coerce") - pd.Timestamp(meta["prediction_date"])).dt.days
        return days.fillna(-9999).to_frame(col)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(s.median()).to_frame(col)
    return pd.get_dummies(s.astype("string").fillna("missing"), prefix=col, dtype=float)

def single_feature_auc(df, col, meta):
    X = _to_numeric_frame(df[col], col, meta)
    y = df[meta["target"]]
    model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=25, random_state=0)
    p = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return roc_auc_score(y, p)

def _row_hashes(df, meta):
    return pd.util.hash_pandas_object(df[_feature_cols(df, meta)].astype("string").fillna(""), index=False)


# ------------------------------------------------------------------ detector 1: target proxy
def detect_target_proxy(train, meta):
    out = []
    for col in _feature_cols(train, meta):
        auc = single_feature_auc(train, col, meta)
        hint = bool(PROXY_NAME_HINT.search(col))
        if auc >= PROXY_AUC_CRITICAL:
            sev = "CRITICAL"
        elif auc >= PROXY_AUC_HIGH:
            sev = "HIGH"
        elif hint:
            sev = "MEDIUM"
        else:
            continue
        ev = f"alone it predicts the target with cross-validated AUC {auc:.3f}"
        if hint:
            ev += "; name suggests it is recorded after the outcome"
        out.append(Finding("target_proxy", col, sev, round(auc, 4), ev))
    return out


# ------------------------------------------------------------------ detector 2: future information
def detect_future_information(train, meta):
    out, cutoff = [], pd.Timestamp(meta["prediction_date"])
    for col in _feature_cols(train, meta):
        hint = bool(FUTURE_NAME_HINT.search(col))
        share = 0.0
        if col in meta["date_columns"]:
            d = pd.to_datetime(train[col], errors="coerce")
            share = float((d > cutoff).mean())
        if share >= FUTURE_SHARE_CRITICAL:
            sev = "CRITICAL"
        elif share >= FUTURE_SHARE_HIGH:
            sev = "HIGH"
        elif hint:
            sev = "MEDIUM"
        else:
            continue
        ev = f"{share:.1%} of values are dated after the prediction date {meta['prediction_date']}" if share else "name suggests it describes the future"
        if hint and share:
            ev += "; name also suggests the future"
        out.append(Finding("future_information", col, sev, round(share, 4), ev))
    return out


# ------------------------------------------------------------------ detector 3: duplicates across the split
def detect_split_duplicates(train, test, meta):
    out = []
    train_hashes = set(_row_hashes(train, meta))
    share_rows = float(_row_hashes(test, meta).isin(train_hashes).mean())
    entity_share = float(test[meta["entity_id"]].isin(set(train[meta["entity_id"]])).mean())
    if share_rows > 0:
        sev = "CRITICAL" if share_rows >= DUP_SHARE_CRITICAL else "HIGH"
        out.append(Finding("split_duplicates", "(rows)", sev, round(share_rows, 4),
                           f"{share_rows:.1%} of test rows have an identical copy (all feature values) in train"))
    if entity_share > 0:
        sev = "CRITICAL" if entity_share >= DUP_SHARE_CRITICAL else "HIGH"
        out.append(Finding("split_duplicates", meta["entity_id"], sev, round(entity_share, 4),
                           f"{entity_share:.1%} of test rows belong to a {meta['entity_id']} that also appears in train"))
    return out


def detect_leakage(train, test, meta):
    findings = detect_target_proxy(train, meta) + detect_future_information(train, meta) + detect_split_duplicates(train, test, meta)
    return sorted(findings, key=lambda f: (-SEVERITY_RANK[f.severity], -f.score))

def risky_columns(findings):
    """Ranked list of columns (one row per column; a column flagged twice keeps its worst severity + both reasons)."""
    rows = {}
    for f in findings:
        if f.kind == "split_duplicates":      # a split problem, not a column to drop
            continue
        r = rows.setdefault(f.column, {"column": f.column, "severity": f.severity, "reasons": [], "score": f.score})
        if SEVERITY_RANK[f.severity] > SEVERITY_RANK[r["severity"]]:
            r["severity"] = f.severity
        r["reasons"].append(f.kind)
        r["score"] = max(r["score"], f.score)
    return sorted(rows.values(), key=lambda r: (-SEVERITY_RANK[r["severity"]], -r["score"]))


# ------------------------------------------------------------------ the fix
def resplit(train, test, meta, drop=(), test_size=0.25, seed=42):
    """Merge, drop the given columns, remove duplicate rows, re-split by entity (no customer in both sets)."""
    full = pd.concat([train, test], ignore_index=True).drop(columns=list(drop))
    full = full.loc[~_row_hashes(full, meta).duplicated()].reset_index(drop=True)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(splitter.split(full, groups=full[meta["entity_id"]]))
    return full.iloc[tr_idx].reset_index(drop=True), full.iloc[te_idx].reset_index(drop=True)

def apply_fixes(train, test, findings, meta, test_size=0.25, seed=42):
    """Drop CRITICAL/HIGH leaking columns, remove duplicate rows, re-split by entity."""
    drop = sorted({f.column for f in findings
                   if f.column != "(rows)" and f.kind in ("target_proxy", "future_information")
                   and SEVERITY_RANK[f.severity] >= SEVERITY_RANK["HIGH"]})
    tr, te = resplit(train, test, meta, drop, test_size, seed)
    return tr, te, drop


# ------------------------------------------------------------------ model evaluation
def _design(df, cols, meta):
    parts = [_to_numeric_frame(df[c], c, meta) for c in cols]
    return pd.concat(parts, axis=1)

def evaluate(train, test, cols, meta, seed=42):
    Xtr, Xte = _design(train, cols, meta), _design(test, cols, meta)
    Xtr, Xte = Xtr.align(Xte, join="left", axis=1, fill_value=0)
    model = RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=-1).fit(Xtr, train[meta["target"]])
    p = model.predict_proba(Xte)[:, 1]
    return dict(auc=roc_auc_score(test[meta["target"]], p), accuracy=accuracy_score(test[meta["target"]], p > 0.5))
