from pathlib import Path

from sklearn.datasets import fetch_openml

folders = [
    "src", "pipelines", "services", "tests",
    "monitoring", "configs", "data",
]
for folder in folders:
    Path(folder).mkdir(parents=True, exist_ok=True)

print("Downloading data...")
df = fetch_openml("adult", version=2, as_frame=True).frame
df.to_csv("data/adult.csv", index=False)

print("Shape:", df.shape)
print("\nColumns and types:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())
print("\nTarget:\n", df["class"].value_counts())
print("\nSex:\n", df["sex"].value_counts())