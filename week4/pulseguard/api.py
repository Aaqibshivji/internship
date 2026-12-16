"""PulseGuard scoring service: uvicorn api:app --reload"""
from collections import deque

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

bundle = joblib.load("model.joblib")
scorer = bundle["scorer"]
state = {"threshold": bundle["threshold"]}
alerts = deque(maxlen=500)  # recent alerts, kept in memory only
app = FastAPI(title="PulseGuard")


class Event(BaseModel):
    customer_id: int
    segment: str
    amount: float = Field(ge=0, allow_inf_nan=False)
    gap_hours: float = Field(ge=0, allow_inf_nan=False)
    distance_km: float = Field(ge=0, allow_inf_nan=False)


class Threshold(BaseModel):
    value: float = Field(gt=0, allow_inf_nan=False)


@app.post("/score")
def score(event: Event):
    if event.segment not in scorer.models:
        raise HTTPException(422, f"segment must be one of {sorted(scorer.models)}")
    data = event.model_dump()
    value = float(scorer.score(pd.DataFrame([data]))[0])
    result = {"score": round(value, 3), "threshold": state["threshold"],
              "alert": value > state["threshold"]}
    if result["alert"]:
        result["explanation"] = scorer.explain(data)
        alerts.append({**data, **result})
    return result


@app.put("/threshold")
def set_threshold(t: Threshold):
    state["threshold"] = t.value
    return state


@app.get("/alerts")
def get_alerts(limit: int = 20):
    return list(alerts)[::-1][:max(limit, 0)]
