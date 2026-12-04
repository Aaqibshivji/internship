"""Algorithm registry with PER-DATASET search spaces and one FIXED tuning budget for everybody.

Every algorithm is a Pipeline([... , ("clf", estimator)]).  The search space may depend on the dataset
(size, dimensionality) - e.g. KNN's k is capped by the training size, the SVM gamma range scales with 1/d.
The number of configurations tried per algorithm is the same (cfg["budget"], via RandomizedSearchCV)."""
from scipy.stats import loguniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .scratch import ScratchCART, ScratchLogisticRegression

ALGORITHM_NAMES = ["LogReg_sklearn", "LogReg_scratch", "CART_scratch", "DecisionTree_sklearn", "KNN",
                   "SVM_RBF", "NaiveBayes", "RandomForest", "HistGB", "MLP"]


def _scaled(clf):
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def get_algorithm(name, seed, n_train, n_features):
    """Return (estimator, search_space) for one algorithm on a dataset of this size."""
    tree_space = {"clf__max_depth": [2, 3, 5, 8, 12, None], "clf__min_samples_leaf": [1, 2, 5, 10, 20]}
    if name == "LogReg_sklearn":
        return _scaled(LogisticRegression(max_iter=3000)), {"clf__C": loguniform(1e-3, 1e2)}
    if name == "LogReg_scratch":
        return _scaled(OneVsRestClassifier(ScratchLogisticRegression())), {"clf__estimator__C": loguniform(1e-3, 1e2)}
    if name == "CART_scratch":
        return Pipeline([("clf", ScratchCART())]), dict(tree_space)
    if name == "DecisionTree_sklearn":
        return Pipeline([("clf", DecisionTreeClassifier(random_state=seed))]), dict(tree_space)
    if name == "KNN":
        ks = [k for k in (1, 3, 5, 7, 11, 15, 25) if k <= max(1, n_train // 3)]
        return _scaled(KNeighborsClassifier()), {"clf__n_neighbors": ks, "clf__weights": ["uniform", "distance"]}
    if name == "SVM_RBF":
        # SVC has no native probabilities (probability=True is deprecated): Platt-scale via CalibratedClassifierCV
        svc = CalibratedClassifierCV(SVC(random_state=seed), method="sigmoid", cv=3, ensemble=False)
        return _scaled(svc), {"clf__estimator__C": loguniform(1e-1, 1e3),
                              "clf__estimator__gamma": loguniform(0.05 / n_features, 20.0 / n_features)}
    if name == "NaiveBayes":
        return Pipeline([("clf", GaussianNB())]), {"clf__var_smoothing": loguniform(1e-11, 1e-2)}
    if name == "RandomForest":
        return Pipeline([("clf", RandomForestClassifier(n_estimators=200, random_state=seed))]), {
            "clf__max_features": ["sqrt", 0.5, 1.0], "clf__min_samples_leaf": [1, 2, 5],
            "clf__max_depth": [None, 6, 12]}
    if name == "HistGB":
        return Pipeline([("clf", HistGradientBoostingClassifier(max_iter=150, random_state=seed))]), {
            "clf__learning_rate": loguniform(0.02, 0.3), "clf__max_leaf_nodes": [8, 15, 31],
            "clf__l2_regularization": loguniform(1e-4, 1.0)}
    if name == "MLP":
        return _scaled(MLPClassifier(max_iter=500, random_state=seed)), {
            "clf__hidden_layer_sizes": [(32,), (64,), (64, 32)], "clf__alpha": loguniform(1e-5, 1e-1)}
    raise ValueError(f"unknown algorithm {name}")
