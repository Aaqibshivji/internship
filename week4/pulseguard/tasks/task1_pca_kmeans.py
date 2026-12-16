"""Task 1: PCA (via SVD) and K-Means++ in NumPy, verified against scikit-learn."""
import time
import numpy as np
from sklearn.cluster import KMeans as SKKMeans
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA as SKPCA
from sklearn.metrics import adjusted_rand_score

SEED = 42


class PCA:
    def __init__(self, n_components):
        self.k = n_components

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        _, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        var = S**2 / (len(X) - 1)
        self.components_ = Vt[:self.k]
        self.explained_variance_ratio_ = var[:self.k] / var.sum()
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_

    def reconstruction_error(self, X):
        """Per-row squared error, usable as an anomaly score."""
        return ((X - self.inverse_transform(self.transform(X))) ** 2).sum(axis=1)


def sq_dists(X, C):
    """Squared distances via ||x||^2 - 2x.c + ||c||^2 (memory efficient)."""
    d = (X**2).sum(1)[:, None] - 2 * X @ C.T + (C**2).sum(1)[None, :]
    return np.maximum(d, 0)


def kmeans_pp_init(X, k, rng):
    """Pick each new center with probability proportional to D(x)^2."""
    centers = [X[rng.integers(len(X))]]
    closest = sq_dists(X, np.array(centers)).ravel()
    for _ in range(1, k):
        idx = rng.choice(len(X), p=closest / closest.sum())
        centers.append(X[idx])
        closest = np.minimum(closest, sq_dists(X, X[idx][None, :]).ravel())
    return np.array(centers)


class KMeans:
    def __init__(self, k, max_iter=300, tol=1e-8, seed=SEED):
        self.k, self.max_iter, self.tol, self.seed = k, max_iter, tol, seed

    def fit(self, X, init=None):
        rng = np.random.default_rng(self.seed)
        C = kmeans_pp_init(X, self.k, rng) if init is None else init.copy()
        for self.n_iter_ in range(1, self.max_iter + 1):
            labels = sq_dists(X, C).argmin(axis=1)
            counts = np.bincount(labels, minlength=self.k)
            sums = np.zeros_like(C)
            np.add.at(sums, labels, X)
            # keep the old center if a cluster becomes empty
            new_C = np.where(counts[:, None] > 0,
                             sums / np.maximum(counts, 1)[:, None], C)
            shift = ((new_C - C) ** 2).sum()
            C = new_C
            if shift <= self.tol:
                break
        d = sq_dists(X, C)
        self.cluster_centers_ = C
        self.labels_ = d.argmin(axis=1)
        self.inertia_ = d.min(axis=1).sum()
        return self


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def main():
    X, _ = make_blobs(n_samples=100_000, n_features=10, centers=5,
                      cluster_std=2.0, random_state=SEED)

    print("=== PCA (100k x 10, 3 components) ===")
    ours, t1 = timed(lambda: PCA(3).fit(X))
    sk, t2 = timed(lambda: SKPCA(3, svd_solver="full").fit(X))
    ev_diff = np.abs(ours.explained_variance_ratio_ - sk.explained_variance_ratio_).max()
    # components may differ only by sign, so compare |cosine similarity|
    cos = np.abs((ours.components_ * sk.components_).sum(axis=1))
    print("Explained variance ratio (ours):", ours.explained_variance_ratio_.round(4))
    print(f"Max explained variance difference: {ev_diff:.2e}")
    print("Component |cosine|:", cos.round(6))
    print(f"Time  ours: {t1:.3f}s | sklearn: {t2:.3f}s")

    print("\n=== K-Means, same initial centers (correctness) ===")
    init = kmeans_pp_init(X, 5, np.random.default_rng(SEED))
    a = KMeans(5).fit(X, init=init)
    b = SKKMeans(5, init=init, n_init=1, tol=0, algorithm="lloyd").fit(X)
    print(f"Inertia ours: {a.inertia_:.2f} | sklearn: {b.inertia_:.2f}")
    print(f"ARI between labels: {adjusted_rand_score(a.labels_, b.labels_):.6f}")

    print("\n=== K-Means++, own initialization (runtime, 5 seeds) ===")
    for name, make in [
        ("ours", lambda s: KMeans(5, seed=s).fit(X)),
        ("sklearn", lambda s: SKKMeans(5, n_init=1, random_state=s).fit(X)),
    ]:
        runs = [timed(lambda s=s: make(s)) for s in range(5)]
        times = [t for _, t in runs]
        inertias = [m.inertia_ for m, _ in runs]
        print(f"{name:8s} time {np.mean(times):.3f}±{np.std(times):.3f}s | "
              f"best inertia {min(inertias):.0f} | worst {max(inertias):.0f}")


if __name__ == "__main__":
    main()