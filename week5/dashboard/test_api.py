from fastapi.testclient import TestClient
from api import app

client = TestClient(app)
Q = {"store": "CA_1", "item": "FOODS_1_018", "date": "2016-05-20"}

def test_forecast():
    r = client.get("/forecast", params=Q).json()
    lo95, hi95 = r["interval_95"]
    assert lo95 <= r["forecast"] <= hi95

def test_recommend():
    assert client.get("/recommend", params=Q).json()["order_quantity"] > 0
    full = client.get("/recommend", params={**Q, "on_hand": 500}).json()
    assert full["order_quantity"] == 0

def test_bad_input():
    assert client.get("/forecast", params={**Q, "item": "NOPE"}).status_code == 404
    assert client.get("/recommend", params={**Q, "on_hand": -1}).status_code == 422
