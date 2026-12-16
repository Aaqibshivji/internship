"""Live dashboard: streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st

from core import simulate

BATCH = 20


@st.cache_resource
def load():
    bundle = joblib.load("model.joblib")
    customers = pd.read_csv("customers_segmented.csv")
    stream = simulate(customers, 6000, anomaly_episodes=40, seed=7)
    stream["score"] = bundle["scorer"].score(stream)
    return bundle, stream


bundle, stream = load()
st.set_page_config(page_title="PulseGuard", layout="wide")
st.title("PulseGuard: live anomaly monitor")
threshold = st.sidebar.slider("Alert threshold", 0.5, 3.0, float(bundle["threshold"]), 0.05)
running = st.sidebar.toggle("Stream running")
st.session_state.setdefault("pos", 200)
if st.sidebar.button("Restart stream"):
    st.session_state.pos = 200


@st.fragment(run_every=1 if running else None)
def live():
    if running:
        st.session_state.pos = min(st.session_state.pos + BATCH, len(stream))
    seen = stream.iloc[:st.session_state.pos]
    alerts = seen[seen.score > threshold]
    a, b, c = st.columns(3)
    a.metric("Events processed", len(seen))
    b.metric("Alerts", len(alerts))
    c.metric("Alerts per 1,000", f"{1000 * len(alerts) / len(seen):.1f}")

    st.subheader("Scores (last 300 events)")
    st.line_chart(seen[["score"]].tail(300).assign(threshold=threshold))

    left, right = st.columns([3, 1])
    left.subheader("Latest alerts")
    cols = ["customer_id", "segment", "amount", "gap_hours", "distance_km", "score", "type"]
    left.dataframe(alerts[cols].tail(10).iloc[::-1].round(2), hide_index=True)
    right.subheader("Events by segment")
    right.dataframe(seen.segment.value_counts())

    if len(alerts):
        st.subheader("Why the latest alert fired")
        event = alerts.iloc[-1].to_dict()
        st.write(f"Customer {event['customer_id']} ({event['segment']})")
        st.dataframe(pd.DataFrame(bundle["scorer"].explain(event)), hide_index=True)


live()
