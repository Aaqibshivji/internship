import numpy as np
import pandas as pd

CATS = ["item_id", "dept_id", "cat_id", "store_id", "state_id", "event_name_1"]

def add_features(df, min_lag=28):
    """min_lag must be >= forecast horizon, otherwise future sales leak in."""
    df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True).copy()
    g = df.groupby("unique_id")["y"]
    for extra in [0, 7, 14, 28]:
        df[f"lag_{extra}"] = g.shift(min_lag + extra)
    past = df.groupby("unique_id")["y"].shift(min_lag).groupby(df.unique_id)
    for w in [7, 28, 91]:
        df[f"mean_{w}"] = past.transform(lambda s: s.rolling(w).mean())
    df["std_28"] = past.transform(lambda s: s.rolling(28).std())
    price = df.groupby("unique_id")["sell_price"]
    df["price_change"] = df.sell_price / price.shift(7) - 1
    df["price_vs_year"] = df.sell_price / price.transform(
        lambda s: s.rolling(365, min_periods=1).mean())
    df["snap"] = np.select(
        [df.state_id == "CA", df.state_id == "TX"],
        [df.snap_CA, df.snap_TX], default=df.snap_WI)
    for c in CATS:
        df[c] = df[c].astype("category")
    return df

def feature_cols(df):
    drop = ["unique_id", "ds", "y", "d", "wm_yr_wk", "snap_CA", "snap_TX", "snap_WI"]
    return [c for c in df.columns if c not in drop]
