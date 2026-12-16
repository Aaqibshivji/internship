"""PulseGuard core: transaction simulator, detectors and the production scorer."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM

SEED = 42
FEATURES = ["amount", "gap_hours", "distance_km"]
TYPES = ["amount_spike", "rapid_fire", "location_jump"]


def simulate(customers, n, anomaly_episodes=0, seed=SEED):
    """Each event is compared with the habits of the customer who made it."""
    rng = np.random.default_rng(seed)
    c = customers.iloc[rng.integers(0, len(customers), n)].reset_index(drop=True)
    df = pd.DataFrame({
        "customer_id": c.customer_id, "segment": c.segment,
        "amount": c.avg_basket * rng.lognormal(0, 0.4, n),
        "gap_hours": 720 / c.txn_per_month * rng.lognormal(0, 0.5, n),
        "distance_km": rng.lognormal(np.log(5), 0.8, n),
        "type": "normal", "episode": -1,
    })
    if anomaly_episodes:
        length, slot = 10, n // anomaly_episodes
        for e in range(anomaly_episodes):
            kind = TYPES[e % 3]
            start = e * slot + rng.integers(0, slot - length)
            i = df.index[start:start + length]
            # an episode is one customer's account misbehaving
            df.loc[i, ["customer_id", "segment"]] = df.loc[i[0], ["customer_id", "segment"]].values
            who = c.iloc[i[0]]
            df.loc[i, "amount"] = who.avg_basket * rng.lognormal(0, 0.4, length)
            df.loc[i, "gap_hours"] = 720 / who.txn_per_month * rng.lognormal(0, 0.5, length)
            if kind == "amount_spike":
                df.loc[i, "amount"] *= rng.uniform(4, 8, length)
            elif kind == "rapid_fire":
                df.loc[i, "gap_hours"] *= rng.uniform(0.02, 0.1, length)
            else:
                df.loc[i, "distance_km"] = rng.lognormal(np.log(300), 0.5, length)
            df.loc[i, "type"], df.loc[i, "episode"] = kind, e
    return df


def features(df):
    return np.log1p(df[FEATURES].to_numpy(dtype=float))


class Detector:
    """One method, with scores rescaled: 0 = typical, 1 = 99th percentile of training."""

    def __init__(self, method):
        self.method = method

    def fit(self, X):
        self.med = np.median(X, axis=0)
        self.mad = np.median(np.abs(X - self.med), axis=0) * 1.4826 + 1e-9
        Z = self._z(X)
        sample = Z[np.random.default_rng(SEED).choice(len(Z), min(len(Z), 3000), replace=False)]
        if self.method == "iforest":
            self.model = IsolationForest(n_estimators=200, random_state=SEED).fit(Z)
        elif self.method == "knn":
            self.model = NearestNeighbors(n_neighbors=10).fit(sample)
        elif self.method == "ocsvm":
            self.model = OneClassSVM(nu=0.05).fit(sample)
        raw = self._raw(X)
        self.center = np.median(raw)
        self.spread = np.quantile(raw, 0.99) - self.center
        return self

    def _z(self, X):
        return (X - self.med) / self.mad

    def _raw(self, X):
        Z = self._z(X)
        if self.method == "iforest":
            return -self.model.score_samples(Z)
        if self.method == "knn":
            return self.model.kneighbors(Z)[0][:, -1]
        if self.method == "ocsvm":
            return -self.model.decision_function(Z)
        return np.abs(Z).max(axis=1)  # robust z-score

    def score(self, X):
        return (self._raw(X) - self.center) / self.spread


class Scorer:
    """Global or per-segment detectors behind one interface."""

    def __init__(self, method, per_segment):
        self.method, self.per_segment = method, per_segment

    def fit(self, df):
        groups = df.groupby("segment") if self.per_segment else [("all", df)]
        self.models = {name: Detector(self.method).fit(features(g)) for name, g in groups}
        return self

    def score(self, df):
        X = features(df)
        if not self.per_segment:
            return self.models["all"].score(X)
        out = np.zeros(len(df))
        for name, model in self.models.items():
            mask = (df.segment == name).to_numpy()
            if mask.any():
                out[mask] = model.score(X[mask])
        return out

    def explain(self, event):
        """Feature-wise deviation from what is usual for this event's segment."""
        model = self.models[event["segment"] if self.per_segment else "all"]
        x = features(pd.DataFrame([event]))
        z = model._z(x)[0]
        usual = np.expm1(model.med)
        order = np.argsort(-np.abs(z))
        return [{"feature": FEATURES[j], "value": round(float(event[FEATURES[j]]), 2),
                 "usual": round(float(usual[j]), 2), "deviation": round(float(z[j]), 1)}
                for j in order]
