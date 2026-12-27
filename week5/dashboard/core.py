import numpy as np
import pandas as pd

COST_SHARE, HOLD_RATE, ORDER_COST, PERIOD = 0.70, 0.01, 0.10, 3

def load():
    data = pd.read_parquet("data.parquet", columns=["unique_id", "store_id", "item_id", "ds", "y"])
    recs = pd.read_parquet("recommendations.parquet")
    return data, recs

def recommend(row, on_hand, on_order=0):
    position = on_hand + on_order
    order = int(np.ceil(row.order_up_to - position)) if position < row.reorder_point else 0
    # approximate the 3-day demand distribution from the forecast quantiles
    values = np.maximum.accumulate([row.lo95, row.lo80, row.forecast_3day, row.hi80, row.hi95])
    u = (np.arange(1000) + 0.5) / 1000
    demand = np.interp(u, [0.025, 0.1, 0.5, 0.9, 0.975], values)
    available = position + order
    left = np.maximum(available - demand, 0).mean()
    short = np.maximum(demand - available, 0).mean()
    unit = COST_SHARE * row.price
    costs = {"ordering": ORDER_COST * (order > 0),
             "holding": left * unit * HOLD_RATE * PERIOD,
             "shortage": short * (row.price - unit)}
    return {"order_quantity": order,
            "expected_cost": round(float(sum(costs.values())), 3),
            "expected_units_short": round(float(short), 2),
            **{f"{k}_cost": round(float(v), 3) for k, v in costs.items()}}
