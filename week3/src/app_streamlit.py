import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.features import FeatureFactory

ART = Path(__file__).resolve().parents[1] / "artifacts"


@st.cache_resource
def load():
    model = joblib.load(ART / "catboost_final.joblib")
    meta = json.load(open(ART / "model_meta.json"))
    return model, meta


model, meta = load()

st.title("California Housing Price Predictor")
st.caption("CatBoost model with 31 engineered features. Prices are median house values.")

c1, c2 = st.columns(2)
with c1:
    med_inc = st.slider("Median income (x $10k)", 0.5, 15.0, 4.0, 0.1)
    house_age = st.slider("House age (years)", 1, 52, 25)
    ave_rooms = st.slider("Average rooms", 1.0, 15.0, 5.5, 0.1)
    ave_bedrms = st.slider("Average bedrooms", 0.5, 5.0, 1.1, 0.1)
with c2:
    population = st.number_input("Population", 3, 40000, 1400)
    ave_occup = st.slider("Average occupants", 1.0, 10.0, 3.0, 0.1)
    lat = st.slider("Latitude", 32.5, 42.0, 34.05, 0.01)
    lon = st.slider("Longitude", -124.5, -114.0, -118.24, 0.01)

raw = pd.DataFrame([{
    "MedInc": med_inc, "HouseAge": house_age, "AveRooms": ave_rooms,
    "AveBedrms": ave_bedrms, "Population": population, "AveOccup": ave_occup,
    "Latitude": lat, "Longitude": lon,
}])
feats = FeatureFactory(groups=meta["groups"]).fit(raw).transform(raw)[meta["feature_columns"]]
price = float(model.predict(feats)[0]) * 100000

st.metric("Predicted median house value", f"${price:,.0f}")
st.caption(f"Typical model error (RMSE) is about ${meta['test_rmse'] * 100000:,.0f}.")

with st.expander("Show engineered features"):
    st.dataframe(feats.T.rename(columns={0: "value"}))