import lightgbm as lgb
import pandas as pd
import streamlit as st
from features import add_features, feature_cols

st.set_page_config(page_title="DecisionIQ explain", layout="wide")
st.title("Forecast drivers and price what-if")

@st.cache_resource(show_spinner="Training the model (first time only)...")
def build():
    raw = pd.read_parquet("data.parquet")
    feats = add_features(raw)
    cols = feature_cols(feats)
    cut = feats.ds.max() - pd.Timedelta(days=28)
    tr = feats[(feats.ds <= cut) & (feats.ds > cut - pd.Timedelta(days=730))]
    params = dict(objective="tweedie", tweedie_variance_power=1.1, learning_rate=0.03,
                  num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, seed=42, verbosity=-1)
    return raw, feats, cols, cut, lgb.train(params, lgb.Dataset(tr[cols], tr.y), 600)

raw, feats, cols, cut, model = build()
store = st.sidebar.selectbox("Store", sorted(raw.store_id.unique()))
item = st.sidebar.selectbox("Product", sorted(raw[raw.store_id == store].item_id.unique()))
change = st.sidebar.slider("Price change (%)", -30, 30, 0, 5)
uid = f"{item}_{store}"

base = feats[(feats.unique_id == uid) & (feats.ds > cut)]
series = raw[raw.unique_id == uid].copy()
series.loc[series.ds > cut, "sell_price"] *= 1 + change / 100
new = add_features(series)
for c in cols:
    if feats[c].dtype.name == "category":
        new[c] = new[c].astype(feats[c].dtype)
new = new[new.ds > cut]

before, after = model.predict(base[cols]), model.predict(new[cols])
a, b, c = st.columns(3)
a.metric("28-day forecast, current price", f"{before.sum():.1f}")
b.metric("28-day forecast, new price", f"{after.sum():.1f}", f"{after.sum() - before.sum():+.1f}")
c.metric("Average price", f"${new.sell_price.mean():.2f}")
st.line_chart(pd.DataFrame({"current price": before, "new price": after},
                           index=base.ds.to_numpy()))
st.caption("The model learned associations, so this is not proof of what a price change causes.")

st.subheader("What drives one day's forecast (SHAP)")
day = st.selectbox("Date", list(new.ds), format_func=lambda d: d.strftime("%d %b %Y"))
row = new[new.ds == day]
contrib = model.predict(row[cols], pred_contrib=True)[0][:-1]   # last value is the baseline
top = pd.DataFrame({"feature": cols, "value": row[cols].iloc[0].astype(str).to_numpy(),
                    "effect": contrib}).sort_values("effect", key=abs, ascending=False).head(8)
st.bar_chart(top.set_index("feature").effect, horizontal=True)
st.dataframe(top, hide_index=True)
st.caption("Effects are on the log scale: positive raises the forecast, negative lowers it.")
