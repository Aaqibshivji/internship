from pathlib import Path

import pandas as pd

Path("tests/fixtures").mkdir(parents=True, exist_ok=True)
df = pd.read_csv("data/adult.csv").sample(5000, random_state=42)
df.to_csv("tests/fixtures/sample.csv", index=False)