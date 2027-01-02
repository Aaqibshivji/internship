import json
from datetime import datetime
from pathlib import Path

import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

with open("configs/train.yaml") as file:
    cfg = yaml.safe_load(file)

rules = cfg["promotion"]
name = cfg["mlflow"]["model_name"]
client = MlflowClient(tracking_uri=cfg["mlflow"]["tracking_uri"])


def metrics_of(version):
    return client.get_run(version.run_id).data.metrics


candidate = client.get_model_version_by_alias(name, "challenger")
new = metrics_of(candidate)

try:
    champion = client.get_model_version_by_alias(name, "champion")
except MlflowException:
    champion = None

checks = {
    "fairness": new["fairness_gap"] <= rules["max_fairness_gap"],
    "latency": new["latency_p95_ms"] <= rules["max_latency_p95_ms"],
}
if champion:
    old = metrics_of(champion)
    metric = rules["metric"]
    checks["beats_champion"] = new[metric] >= old[metric] + rules["min_margin"]

promoted = all(checks.values())
if promoted:
    client.set_registered_model_alias(name, "champion", candidate.version)

decision = {
    "time": datetime.now().isoformat(timespec="seconds"),
    "candidate": candidate.version,
    "previous_champion": champion.version if champion else None,
    "checks": checks,
    "metrics": new,
    "decision": "PROMOTED" if promoted else "REJECTED",
}
Path("reports").mkdir(exist_ok=True)
with open("reports/decisions.jsonl", "a") as file:
    file.write(json.dumps(decision) + "\n")
print(json.dumps(decision, indent=2))