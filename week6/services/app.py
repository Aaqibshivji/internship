import json
import logging
import os
import time

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("api")


app = FastAPI(title="MLForge")
model = joblib.load("models/champion.joblib")

class Person(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: int = Field(ge=17, le=100)
    education_num: int = Field(alias="education-num", ge=1, le=16)
    capital_gain: int = Field(alias="capital-gain", ge=0)
    capital_loss: int = Field(alias="capital-loss", ge=0)
    hours_per_week: int = Field(alias="hours-per-week", ge=1, le=99)
    workclass: str = "Unknown"
    marital_status: str = Field(alias="marital-status")
    occupation: str = "Unknown"
    relationship: str
    race: str
    sex: str = Field(pattern="^(Male|Female)$")
    native_country: str = Field(alias="native-country", default="Unknown")


def check_key(x_api_key: str = Header()):
    if x_api_key != os.environ["API_KEY"]:
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", dependencies=[Depends(check_key)])
def predict(person: Person):
    start = time.perf_counter()
    row = pd.DataFrame([person.model_dump(by_alias=True)])
    probability = float(model.predict_proba(row)[0, 1])
    result = {"income_over_50k": probability >= 0.5, "probability": probability}
    latency = (time.perf_counter() - start) * 1000
    logger.info(json.dumps({**result, "latency_ms": round(latency, 2)}))
    return result