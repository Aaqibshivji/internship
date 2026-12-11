import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features import FeatureFactory

ART = Path(__file__).resolve().parents[1] / "artifacts"
model = joblib.load(ART / "catboost_final.joblib")
meta = json.load(open(ART / "model_meta.json"))
FEATURES = meta["feature_columns"]
GROUPS = meta["groups"]

app = FastAPI(title="TabularPro California Housing API", version="1.0")


class HouseInput(BaseModel):
    MedInc: float = Field(..., gt=0, le=20, description="Median income (tens of thousands USD)")
    HouseAge: float = Field(..., ge=1, le=100, description="Median house age in years")
    AveRooms: float = Field(..., gt=0, le=150, description="Average rooms per household")
    AveBedrms: float = Field(..., gt=0, le=40, description="Average bedrooms per household")
    Population: float = Field(..., gt=0, le=50000, description="Block group population")
    AveOccup: float = Field(..., gt=0, le=1500, description="Average occupants per household")
    Latitude: float = Field(..., ge=32, le=42, description="Latitude (California)")
    Longitude: float = Field(..., ge=-125, le=-114, description="Longitude (California)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.984, "AveBedrms": 1.0238,
                "Population": 322, "AveOccup": 2.5556, "Latitude": 37.88, "Longitude": -122.23,
            }
        }
    }


class Prediction(BaseModel):
    predicted_price_100k_usd: float
    predicted_price_usd: float


@app.get("/health")
def health():
    return {"status": "ok", "n_features": len(FEATURES), "model_test_rmse": meta["test_rmse"]}


@app.post("/predict", response_model=Prediction)
def predict(item: HouseInput):
    raw = pd.DataFrame([item.model_dump()])
    feats = FeatureFactory(groups=GROUPS).fit(raw).transform(raw)[FEATURES]
    p = float(model.predict(feats)[0])
    return Prediction(predicted_price_100k_usd=round(p, 4), predicted_price_usd=round(p * 100000, 2))