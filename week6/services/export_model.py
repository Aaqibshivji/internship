from importlib.metadata import version
from pathlib import Path

import joblib
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/income-classifier@champion")
Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/champion.joblib")

packages = ["numpy", "scipy", "scikit-learn", "pandas", "joblib",
            "fastapi", "uvicorn", "pydantic", "python-dotenv", "mlflow"]
Path("requirements-api.txt").write_text(
    "".join(f"{p}=={version(p)}\n" for p in packages))
print("Exported model and requirements-api.txt")