import pandas as pd
import pytest
import yaml

from pipelines.train_pipeline import validate


def load():
    with open("configs/train.yaml") as file:
        cfg = yaml.safe_load(file)
    cfg["validation"]["min_rows"] = 1000
    return pd.read_csv("tests/fixtures/sample.csv"), cfg


def test_good_data_passes():
    df, cfg = load()
    validate.fn(df, cfg)


def test_bad_age_is_rejected():
    df, cfg = load()
    df.loc[df.index[0], "age"] = 500
    with pytest.raises(ValueError):
        validate.fn(df, cfg)