import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureFactory(BaseEstimator, TransformerMixin):
    """Builds engineered features in named groups. Pass `groups` to include only some."""

    ALL_GROUPS = ["ratios", "interactions", "geo", "binning", "transforms", "aggregations"]

    def __init__(self, groups=None):
        self.groups = groups

    def fit(self, X, y=None):
        g = self.groups if self.groups is not None else self.ALL_GROUPS
        X = X.copy()
        if "aggregations" in g:
            X["lat_bin"] = (X["Latitude"] * 2).round() / 2
            X["lon_bin"] = (X["Longitude"] * 2).round() / 2
            X["cell"] = X["lat_bin"].astype(str) + "_" + X["lon_bin"].astype(str)
            self.cell_stats_ = X.groupby("cell").agg(
                cell_income_mean=("MedInc", "mean"),
                cell_income_std=("MedInc", "std"),
                cell_age_mean=("HouseAge", "mean"),
                cell_pop_sum=("Population", "sum"),
                cell_count=("MedInc", "size"),
            )
            self.global_stats_ = self.cell_stats_.mean()
        self.fitted_groups_ = g
        return self

    def transform(self, X):
        g = self.fitted_groups_
        X = X.copy()
        out = X.copy()

        if "ratios" in g:
            out["rooms_per_person"] = X["AveRooms"] / X["AveOccup"]
            out["bedroom_ratio"] = X["AveBedrms"] / X["AveRooms"]
            out["pop_per_room"] = X["Population"] / (X["AveRooms"] * X["AveOccup"] + 1e-6)
            out["income_per_room"] = X["MedInc"] / X["AveRooms"]
            out["income_per_occup"] = X["MedInc"] / X["AveOccup"]

        if "interactions" in g:
            out["inc_x_age"] = X["MedInc"] * X["HouseAge"]
            out["inc_x_rooms"] = X["MedInc"] * X["AveRooms"]
            out["lat_x_lon"] = X["Latitude"] * X["Longitude"]
            out["age_x_rooms"] = X["HouseAge"] * X["AveRooms"]
            out["inc_x_occup"] = X["MedInc"] * X["AveOccup"]

        if "geo" in g:
            cities = {
                "la": (34.05, -118.24),
                "sf": (37.77, -122.42),
                "sd": (32.72, -117.16),
                "sj": (37.34, -121.89),
            }
            dists = []
            for name, (la, lo) in cities.items():
                d = np.sqrt((X["Latitude"] - la) ** 2 + (X["Longitude"] - lo) ** 2)
                out[f"dist_{name}"] = d
                dists.append(d)
            out["dist_nearest_city"] = np.minimum.reduce(dists)
            out["dist_coast_proxy"] = np.abs(X["Longitude"] + 0.9 * (X["Latitude"] - 32) - (-117.2 - 6.0))
            out["rot_45_x"] = X["Latitude"] * np.cos(np.pi / 4) + X["Longitude"] * np.sin(np.pi / 4)
            out["rot_45_y"] = X["Longitude"] * np.cos(np.pi / 4) - X["Latitude"] * np.sin(np.pi / 4)

        if "binning" in g:
            out["inc_bin"] = pd.qcut(X["MedInc"], 10, labels=False, duplicates="drop")
            out["age_bin"] = pd.cut(X["HouseAge"], [0, 10, 20, 30, 40, 60], labels=False)
            out["occup_high"] = (X["AveOccup"] > 4).astype(int)
            out["rooms_high"] = (X["AveRooms"] > 8).astype(int)

        if "transforms" in g:
            out["log_pop"] = np.log1p(X["Population"])
            out["log_occup"] = np.log1p(X["AveOccup"])
            out["log_inc"] = np.log1p(X["MedInc"])
            out["sqrt_rooms"] = np.sqrt(X["AveRooms"].clip(lower=0))
            out["inc_sq"] = X["MedInc"] ** 2

        if "aggregations" in g:
            lat_bin = (X["Latitude"] * 2).round() / 2
            lon_bin = (X["Longitude"] * 2).round() / 2
            cell = lat_bin.astype(str) + "_" + lon_bin.astype(str)
            stats = self.cell_stats_.reindex(cell.values)
            stats = stats.fillna(self.global_stats_)
            stats.index = X.index
            for c in stats.columns:
                out[c] = stats[c]
            out["inc_vs_cell"] = X["MedInc"] - out["cell_income_mean"]
            out["age_vs_cell"] = X["HouseAge"] - out["cell_age_mean"]

        return out.replace([np.inf, -np.inf], np.nan)