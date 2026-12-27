import pandas as pd
import streamlit as st
from core import load, recommend

st.set_page_config(page_title="DecisionIQ", layout="wide")
st.title("DecisionIQ: demand forecast and replenishment")

data, recs = st.cache_data(load)()

store = st.sidebar.selectbox("Store", sorted(data.store_id.unique()))
item = st.sidebar.selectbox("Product", sorted(data[data.store_id == store].item_id.unique()))
uid = f"{item}_{store}"
r = recs[recs.unique_id == uid].set_index("ds").sort_index()
date = st.sidebar.select_slider("Order date", options=list(r.index[:-2]),
                                value=r.index[-3], format_func=lambda d: d.strftime("%d %b %Y"))
on_hand = st.sidebar.number_input("Units on hand", 0, 10000, 0)
on_order = st.sidebar.number_input("Units already on order", 0, 10000, 0)

row = r.loc[date]
result = recommend(row, on_hand, on_order)
a, b, c, d = st.columns(4)
a.metric("Recommended order", f"{result['order_quantity']} units")
b.metric("3-day demand forecast", f"{row.forecast_3day:.1f}")
c.metric("95% interval", f"{row.lo95:.1f} to {row.hi95:.1f}")
d.metric("Expected 3-day cost", f"${result['expected_cost']:.2f}")
st.caption("Expected cost covers ordering, holding and shortage. It excludes expiry waste.")

sales = data[data.unique_id == uid].set_index("ds").y
window = r.loc[date - pd.Timedelta(days=45):date]

st.subheader("3-day demand forecast with intervals")
chart = window[["forecast_3day", "lo80", "hi80", "lo95", "hi95"]].copy()
chart["actual"] = sales.rolling(3).sum().shift(-2).reindex(chart.index)
chart.loc[chart.index > date - pd.Timedelta(days=3), "actual"] = None   # not known yet
st.line_chart(chart)

st.subheader("Recent daily sales")
st.bar_chart(sales[(sales.index < date) & (sales.index >= date - pd.Timedelta(days=60))])

st.subheader("Cost breakdown")
st.table(pd.DataFrame([result]))
