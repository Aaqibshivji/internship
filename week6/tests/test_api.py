import os

os.environ["API_KEY"] = "test-key"

from fastapi.testclient import TestClient

from services.app import app

client = TestClient(app)
person = {
    "age": 39, "education-num": 13, "capital-gain": 2174, "capital-loss": 0,
    "hours-per-week": 40, "marital-status": "Never-married",
    "relationship": "Not-in-family", "race": "White", "sex": "Male",
}


def post(body, key="test-key"):
    return client.post("/predict", json=body, headers={"x-api-key": key})


def test_valid_request():
    assert post(person).status_code == 200


def test_wrong_key():
    assert post(person, "wrong").status_code == 401


def test_extra_field():
    assert post({**person, "extra": 1}).status_code == 422