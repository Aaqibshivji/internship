import time

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder


@task(cache_policy=NO_CACHE)
def ingest(cfg):
    return pd.read_csv(cfg["data"]["path"])


@task(cache_policy=NO_CACHE)
def validate(df, cfg):
    rules = cfg["validation"]
    columns = cfg["features"]["numeric"] + cfg["features"]["categorical"]
    missing = set(columns + [cfg["data"]["target"]]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if len(df) < rules["min_rows"]:
        raise ValueError(f"Too few rows: {len(df)}")
    if df[columns].isna().mean().max() > rules["max_missing_fraction"]:
        raise ValueError("Too many missing values")
    if not df["age"].between(*rules["age_range"]).all():
        raise ValueError("Age out of range")
    if not df["hours-per-week"].between(*rules["hours_range"]).all():
        raise ValueError("Hours out of range")
    if df[cfg["data"]["target"]].nunique() != 2:
        raise ValueError("Target must have two classes")
    return df


@task(cache_policy=NO_CACHE)
def featurize(df, cfg):
    data = cfg["data"]
    X = df[cfg["features"]["numeric"] + cfg["features"]["categorical"]]
    y = (df[data["target"]] == data["positive_label"]).astype(int)
    return train_test_split(
        X, y, test_size=data["test_size"], random_state=data["seed"], stratify=y
    )


@task(cache_policy=NO_CACHE)
def train(X_train, y_train, cfg):
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Unknown"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    preprocess = ColumnTransformer(
        [("cat", categorical, cfg["features"]["categorical"])],
        remainder="passthrough",
    )
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", HistGradientBoostingClassifier(
            **cfg["model"], random_state=cfg["data"]["seed"])),
    ])
    return model.fit(X_train, y_train)


@task(cache_policy=NO_CACHE)
def evaluate(model, X_test, y_test, cfg):
    predictions = model.predict(X_test)
    groups = X_test[cfg["fairness"]["group_column"]]
    recalls = [
        recall_score(y_test[groups == g], predictions[groups == g])
        for g in groups.unique()
    ]
    times = []
    for i in range(100):
        start = time.perf_counter()
        model.predict(X_test.iloc[[i]])
        times.append((time.perf_counter() - start) * 1000)
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        "fairness_gap": max(recalls) - min(recalls),
        "latency_p95_ms": float(np.percentile(times, 95)),
    }


@task(cache_policy=NO_CACHE)
def register(model, metrics, X_test, cfg):
    settings = cfg["mlflow"]
    mlflow.set_tracking_uri(settings["tracking_uri"])
    mlflow.set_experiment(settings["experiment"])
    with mlflow.start_run():
        mlflow.log_params(cfg["model"])
        mlflow.log_metrics(metrics)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_test.head(5),
            registered_model_name=settings["model_name"],
            serialization_format="cloudpickle",
        )
    version = info.registered_model_version
    MlflowClient().set_registered_model_alias(
        settings["model_name"], "challenger", version
    )
    return version


@flow(name="training-pipeline", log_prints=True)
def training_pipeline(config_path="configs/train.yaml"):
    with open(config_path) as file:
        cfg = yaml.safe_load(file)
    df = validate(ingest(cfg), cfg)
    X_train, X_test, y_train, y_test = featurize(df, cfg)
    model = train(X_train, y_train, cfg)
    metrics = evaluate(model, X_test, y_test, cfg)
    version = register(model, metrics, X_test, cfg)
    print("Metrics:", metrics)
    print("Registered version:", version)


if __name__ == "__main__":
    training_pipeline()