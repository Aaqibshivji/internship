"""From-scratch (NumPy-only) algorithms, wrapped with the scikit-learn estimator API so that they can be
cloned, tuned and cross-validated exactly like library models.  Verified against scikit-learn in tests/."""
import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin


class ScratchLogisticRegression(ClassifierMixin, BaseEstimator):
    """Binary logistic regression with L2 penalty (same objective as scikit-learn's), Newton's method with
    backtracking line search.  min  mean(logloss) + 0.5 * lam * ||w||^2,  lam = 1/(C n);  intercept unpenalised.
    For multiclass use OneVsRestClassifier(ScratchLogisticRegression())."""

    def __init__(self, C=1.0, max_iter=100, tol=1e-8):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("ScratchLogisticRegression is binary; wrap it in OneVsRestClassifier.")
        t = (y == self.classes_[1]).astype(float)
        n, d = X.shape
        Xb = np.c_[np.ones(n), X]
        lam = 1.0 / (self.C * n)
        pen = np.r_[0.0, np.ones(d)]

        def objective(th):
            z = Xb @ th
            return np.mean(np.logaddexp(0.0, z) - t * z) + 0.5 * lam * np.sum((pen * th) ** 2)

        th = np.zeros(d + 1)
        for it in range(self.max_iter):
            p = expit(Xb @ th)
            grad = Xb.T @ (p - t) / n + lam * pen * th
            H = Xb.T @ (Xb * (p * (1 - p))[:, None]) / n + np.diag(lam * pen) + 1e-10 * np.eye(d + 1)
            step = np.linalg.solve(H, grad)
            f0, s = objective(th), 1.0
            while s > 1e-8 and objective(th - s * step) > f0 + 1e-12:
                s /= 2.0
            th = th - s * step
            if np.linalg.norm(s * step) < self.tol:
                break
        self.n_iter_ = it + 1
        self.intercept_, self.coef_ = th[0], th[1:]
        return self

    def predict_proba(self, X):
        p1 = expit(np.asarray(X, float) @ self.coef_ + self.intercept_)
        return np.c_[1.0 - p1, p1]

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


class ScratchCART(ClassifierMixin, BaseEstimator):
    """CART classification tree: Gini impurity, binary threshold splits found by scanning cumulative class
    counts over every midpoint between distinct sorted feature values."""

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _best_split(self, X, y):
        n, d = X.shape
        K = self.n_classes_
        best_j, best_thr, best_w = None, None, np.inf
        onehot = np.eye(K)[y]
        total = onehot.sum(0)
        n_left = np.arange(1, n)
        n_right = n - n_left
        for j in range(d):
            order = np.argsort(X[:, j], kind="mergesort")
            xs = X[order, j]
            left = np.cumsum(onehot[order], axis=0)[:-1]
            right = total - left
            g_left = 1.0 - np.sum((left / n_left[:, None]) ** 2, axis=1)
            g_right = 1.0 - np.sum((right / n_right[:, None]) ** 2, axis=1)
            weighted = (n_left * g_left + n_right * g_right) / n
            valid = (xs[1:] != xs[:-1]) & (n_left >= self.min_samples_leaf) & (n_right >= self.min_samples_leaf)
            if not valid.any():
                continue
            weighted = np.where(valid, weighted, np.inf)
            i = int(np.argmin(weighted))
            if weighted[i] < best_w - 1e-12:
                best_w, best_j, best_thr = weighted[i], j, (xs[i] + xs[i + 1]) / 2.0
        return best_j, best_thr

    def _grow(self, X, y, depth):
        counts = np.bincount(y, minlength=self.n_classes_)
        node = {"counts": counts, "leaf": True}
        n = len(y)
        if (counts.max() == n or n < self.min_samples_split or
                (self.max_depth is not None and depth >= self.max_depth)):
            return node
        j, thr = self._best_split(X, y)
        if j is None:
            return node
        mask = X[:, j] <= thr
        node.update(leaf=False, feature=j, threshold=thr,
                    left=self._grow(X[mask], y[mask], depth + 1),
                    right=self._grow(X[~mask], y[~mask], depth + 1))
        return node

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.root_ = self._grow(X, y_idx, 0)
        return self

    def _leaf_counts(self, x):
        node = self.root_
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["counts"]

    def predict_proba(self, X):
        out = np.array([self._leaf_counts(x) for x in np.asarray(X, float)], float)
        return out / out.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
