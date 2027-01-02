import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml

from pipelines.train_pipeline import evaluate, featurize, train, validate

with open("configs/train.yaml") as file:
    cfg = yaml.safe_load(file)
cfg["validation"]["min_rows"] = 1000

df = validate.fn(pd.read_csv("tests/fixtures/sample.csv"), cfg)
X_train, X_test, y_train, y_test = featurize.fn(df, cfg)
model = train.fn(X_train, y_train, cfg)
metrics = evaluate.fn(model, X_test, y_test, cfg)
print(metrics)

if (metrics["f1"] < cfg["ci"]["min_f1"]
        or metrics["fairness_gap"] > cfg["ci"]["max_fairness_gap"]):
    sys.exit("BLOCKED: model failed the evaluation gate")

if os.getenv("CI"):
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/champion.joblib")
print("PASSED")