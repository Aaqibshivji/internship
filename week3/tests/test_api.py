from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)
GOOD = {"MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.984, "AveBedrms": 1.0238,
        "Population": 322, "AveOccup": 2.5556, "Latitude": 37.88, "Longitude": -122.23}


def test_health():
    assert client.get("/health").json()["n_features"] == 31


def test_predict_ok():
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert 0.1 < r.json()["predicted_price_100k_usd"] < 6


def test_rejects_bad_latitude():
    assert client.post("/predict", json={**GOOD, "Latitude": 99}).status_code == 422


def test_rejects_missing_field():
    bad = {k: v for k, v in GOOD.items() if k != "MedInc"}
    assert client.post("/predict", json=bad).status_code == 422