import mlflow
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/income-classifier@champion")

df = pd.read_csv("data/adult.csv")
features = df[list(model.feature_names_in_)]
df["probability"] = model.predict_proba(features)[:, 1]
df.to_csv("data/predictions.csv", index=False)
print(f"Scored {len(df)} rows -> data/predictions.csv")