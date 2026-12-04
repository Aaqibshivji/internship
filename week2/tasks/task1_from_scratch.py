"""
Week 2 - Task 1: Algorithms from scratch (NumPy only) + verification vs Scikit-learn

Implements:
  1. LinearRegressionClosedForm  (least squares / normal equations)
  2. LinearRegressionGD          (batch gradient descent, MSE)
  3. LogisticRegressionL2        (L2-regularised, Newton or gradient descent)
  4. DecisionTreeCART            (Gini impurity, binary threshold splits)

Run:  python task1_from_scratch.py
Needs: numpy, scipy, scikit-learn
"""
import time
import numpy as np
from scipy.special import expit  # numerically stable sigmoid
from sklearn.datasets import load_diabetes, load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier


# ----------------------------------------------------------------------
# 1. Linear regression - closed form
# ----------------------------------------------------------------------
class LinearRegressionClosedForm:
    """theta = argmin ||y - X theta||^2, solved with least squares (robust to singular X'X)."""

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        Xb = np.c_[np.ones(len(X)), X]
        theta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
        self.intercept_, self.coef_ = theta[0], theta[1:]
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


# ----------------------------------------------------------------------
# 2. Linear regression - gradient descent
# ----------------------------------------------------------------------
class LinearRegressionGD:
    """Batch gradient descent on MSE. Features are standardised internally so a single
    learning rate works, and the parameters are mapped back to the original scale."""

    def __init__(self, lr=0.2, n_iter=200_000, tol=1e-12):
        self.lr, self.n_iter, self.tol = lr, n_iter, tol

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, d = X.shape
        mu, sigma = X.mean(0), X.std(0)
        sigma[sigma == 0] = 1.0
        Xs = (X - mu) / sigma
        w, b = np.zeros(d), 0.0
        self.loss_history_ = []
        for i in range(self.n_iter):
            err = Xs @ w + b - y
            gw, gb = Xs.T @ err / n, err.mean()
            w -= self.lr * gw
            b -= self.lr * gb
            if i % 100 == 0:
                self.loss_history_.append(0.5 * np.mean(err ** 2))
            if np.sqrt(gw @ gw + gb ** 2) < self.tol:
                break
        self.n_iter_ = i + 1
        # undo standardisation
        self.coef_ = w / sigma
        self.intercept_ = b - np.sum(w * mu / sigma)
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


# ----------------------------------------------------------------------
# 3. Logistic regression with L2 regularisation
# ----------------------------------------------------------------------
class LogisticRegressionL2:
    """Binary logistic regression, same objective as sklearn:
         min_w  C * sum_i logloss_i + 0.5 * ||w||^2      (intercept not penalised)
       which is divided by (C*n) internally:  mean(logloss) + 0.5 * lam * ||w||^2, lam = 1/(C n).
       solver = 'newton' (exact, fast) or 'gd' (plain gradient descent)."""

    def __init__(self, C=1.0, solver="newton", lr=0.5, max_iter=None, tol=1e-10):
        self.C, self.solver, self.lr, self.tol = C, solver, lr, tol
        self.max_iter = max_iter or (100 if solver == "newton" else 100_000)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)
        assert len(self.classes_) == 2, "binary only"
        y01 = (y == self.classes_[1]).astype(float)
        n, d = X.shape
        Xb = np.c_[np.ones(n), X]
        lam = 1.0 / (self.C * n)
        pen = np.r_[0.0, np.ones(d)]           # do not penalise the intercept
        theta = np.zeros(d + 1)
        self.loss_history_ = []

        for it in range(self.max_iter):
            p = expit(Xb @ theta)
            grad = Xb.T @ (p - y01) / n + lam * pen * theta
            loss = -np.mean(y01 * np.log(p + 1e-15) + (1 - y01) * np.log(1 - p + 1e-15)) \
                   + 0.5 * lam * np.sum((pen * theta) ** 2)
            self.loss_history_.append(loss)
            if self.solver == "newton":
                W = p * (1 - p)
                H = Xb.T @ (Xb * W[:, None]) / n + np.diag(lam * pen) + 1e-12 * np.eye(d + 1)
                step = np.linalg.solve(H, grad)
            else:
                step = self.lr * grad
            theta -= step
            if np.linalg.norm(step) < self.tol:
                break
        self.n_iter_ = it + 1
        self.intercept_, self.coef_ = theta[0], theta[1:]
        return self

    def predict_proba(self, X):
        p1 = expit(np.asarray(X, float) @ self.coef_ + self.intercept_)
        return np.c_[1 - p1, p1]

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


# ----------------------------------------------------------------------
# 4. CART decision tree (classification, Gini)
# ----------------------------------------------------------------------
class DecisionTreeCART:
    """Greedy binary tree. At each node, for every feature, sort values and scan all
    midpoints between distinct neighbours using cumulative class counts; pick the split
    with the lowest weighted child Gini impurity."""

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    @staticmethod
    def _gini(counts):
        n = counts.sum()
        return 1.0 - np.sum((counts / n) ** 2)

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
            valid = (xs[1:] != xs[:-1]) & (n_left >= self.min_samples_leaf) \
                    & (n_right >= self.min_samples_leaf)
            if not valid.any():
                continue
            weighted = np.where(valid, weighted, np.inf)
            i = int(np.argmin(weighted))
            if weighted[i] < best_w - 1e-12:
                best_w, best_j = weighted[i], j
                best_thr = (xs[i] + xs[i + 1]) / 2.0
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

    def get_depth(self, node=None):
        node = node or self.root_
        return 0 if node["leaf"] else 1 + max(self.get_depth(node["left"]), self.get_depth(node["right"]))

    def get_n_leaves(self, node=None):
        node = node or self.root_
        return 1 if node["leaf"] else self.get_n_leaves(node["left"]) + self.get_n_leaves(node["right"])


# ----------------------------------------------------------------------
# Verification tests
# ----------------------------------------------------------------------
RESULTS = []


def report(name, passed, detail):
    RESULTS.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name:<52} {detail}")


def test_linear_regression():
    print("\n=== LINEAR REGRESSION (diabetes dataset) ===")
    X, y = load_diabetes(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
    sk = LinearRegression().fit(Xtr, ytr)

    cf = LinearRegressionClosedForm().fit(Xtr, ytr)
    d_pred = np.max(np.abs(cf.predict(Xte) - sk.predict(Xte)))
    d_coef = np.max(np.abs(cf.coef_ - sk.coef_))
    report("Closed form vs sklearn (predictions)", d_pred < 1e-6, f"max |diff| = {d_pred:.2e}")
    report("Closed form vs sklearn (coefficients)", d_coef < 1e-6, f"max |diff| = {d_coef:.2e}")

    t = time.time()
    gd = LinearRegressionGD().fit(Xtr, ytr)
    d_pred = np.max(np.abs(gd.predict(Xte) - sk.predict(Xte)))
    d_coef = np.max(np.abs(gd.coef_ - sk.coef_))
    report("Gradient descent vs sklearn (predictions)", d_pred < 1e-2,
           f"max |diff| = {d_pred:.2e}  ({gd.n_iter_} iters, {time.time()-t:.1f}s)")
    report("Gradient descent vs sklearn (coefficients)", d_coef < 1e-1, f"max |diff| = {d_coef:.2e}")
    print(f"       final GD training loss (0.5*MSE) = {gd.loss_history_[-1]:.4f}")
    return gd


def test_logistic():
    print("\n=== LOGISTIC REGRESSION + L2 (breast cancer dataset) ===")
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

    for C in [100.0, 1.0, 0.01]:
        sk = LogisticRegression(C=C, tol=1e-10, max_iter=10_000).fit(Xtr, ytr)
        mine = LogisticRegressionL2(C=C, solver="newton").fit(Xtr, ytr)
        d_coef = np.max(np.abs(mine.coef_ - sk.coef_.ravel()))
        d_prob = np.max(np.abs(mine.predict_proba(Xte)[:, 1] - sk.predict_proba(Xte)[:, 1]))
        agree = np.mean(mine.predict(Xte) == sk.predict(Xte))
        ok = d_coef < 1e-3 and d_prob < 1e-4 and agree == 1.0
        report(f"Newton, C={C:<6} vs sklearn", ok,
               f"coef diff={d_coef:.1e}, proba diff={d_prob:.1e}, label agreement={agree:.3f}")

    # gradient-descent version
    C = 1.0
    sk = LogisticRegression(C=C, tol=1e-10, max_iter=10_000).fit(Xtr, ytr)
    gd = LogisticRegressionL2(C=C, solver="gd", lr=0.5, tol=1e-9).fit(Xtr, ytr)
    d_prob = np.max(np.abs(gd.predict_proba(Xte)[:, 1] - sk.predict_proba(Xte)[:, 1]))
    agree = np.mean(gd.predict(Xte) == sk.predict(Xte))
    report("Gradient descent, C=1.0 vs sklearn", d_prob < 1e-3 and agree >= 0.99,
           f"proba diff={d_prob:.1e}, label agreement={agree:.3f}, {gd.n_iter_} iters")

    # L2 should shrink weights as C decreases
    norms = [np.linalg.norm(LogisticRegressionL2(C=c).fit(Xtr, ytr).coef_) for c in [100, 1, 0.01]]
    report("L2 shrinks weights as C decreases", norms[0] > norms[1] > norms[2],
           f"||w|| for C=100,1,0.01: {norms[0]:.2f}, {norms[1]:.2f}, {norms[2]:.2f}")


def test_tree():
    print("\n=== CART DECISION TREE (breast cancer + synthetic 3-class) ===")
    # NOTE: datasets with many tied feature values (e.g. iris) can make two correct CART
    # implementations pick different-but-equally-good splits, so we use continuous data.
    synth = lambda return_X_y=True: make_classification(
        n_samples=600, n_features=8, n_informative=5, n_redundant=1, n_classes=3, random_state=1)
    for name, loader in [("breast_cancer", load_breast_cancer), ("synthetic_3class", synth)]:
        X, y = loader(return_X_y=True)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        for depth in [2, 4, None]:
            sk = DecisionTreeClassifier(criterion="gini", max_depth=depth, random_state=0).fit(Xtr, ytr)
            mine = DecisionTreeCART(max_depth=depth).fit(Xtr, ytr)
            agree = np.mean(mine.predict(Xte) == sk.predict(Xte))
            acc_m, acc_s = np.mean(mine.predict(Xte) == yte), sk.score(Xte, yte)
            same_shape = (mine.get_depth() == sk.get_depth()) and (mine.get_n_leaves() == sk.get_n_leaves())
            # pass if predictions agree, OR the trees have the same size and the same accuracy
            # (deep nodes can differ through float32 rounding / tie-breaking in sklearn)
            ok = agree >= 0.97 or (same_shape and abs(acc_m - acc_s) <= 0.02)
            report(f"{name}, max_depth={depth}", ok,
                   f"agreement={agree:.3f}, acc mine/sk={acc_m:.3f}/{acc_s:.3f}, "
                   f"depth {mine.get_depth()}/{sk.get_depth()}, leaves {mine.get_n_leaves()}/{sk.get_n_leaves()}"
                   f"{'' if same_shape else '  (shape differs - tie-breaking)'}")


if __name__ == "__main__":
    np.random.seed(0)
    test_linear_regression()
    test_logistic()
    test_tree()
    print(f"\nSUMMARY: {sum(RESULTS)}/{len(RESULTS)} checks passed")
