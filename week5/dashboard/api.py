import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from core import load, recommend

app = FastAPI(title="DecisionIQ API")
_, recs = load()
table = recs.set_index(["unique_id", "ds"]).sort_index()

def find(store: str, item: str, date: str):
    try:
        return table.loc[(f"{item}_{store}", pd.Timestamp(date))]
    except (KeyError, ValueError):
        raise HTTPException(404, "No forecast for that store, item and date")

@app.get("/forecast")
def forecast(store: str, item: str, date: str):
    row = find(store, item, date)
    return {"store": store, "item": item, "order_date": date, "horizon_days": 3,
            "forecast": round(float(row.forecast_3day), 2),
            "interval_80": [round(float(row.lo80), 2), round(float(row.hi80), 2)],
            "interval_95": [round(float(row.lo95), 2), round(float(row.hi95), 2)]}

@app.get("/recommend")
def recommendation(store: str, item: str, date: str,
                   on_hand: int = Query(0, ge=0), on_order: int = Query(0, ge=0)):
    row = find(store, item, date)
    return {"store": store, "item": item, "order_date": date,
            **recommend(row, on_hand, on_order)}
