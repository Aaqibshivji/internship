"""Benchmark datasets: 4 real (scikit-learn built-ins) + 9 simulated with known structure.
Everything is generated locally and deterministically, so results are reproducible without downloads."""
import numpy as np
from sklearn.datasets import (load_breast_cancer, load_digits, load_iris, load_wine,
                              make_circles, make_classification, make_moons)


def load_datasets():
    rng = np.random.default_rng(0)
    D = {}
    for name, loader in [("iris", load_iris), ("wine", load_wine),
                         ("breast_cancer", load_breast_cancer), ("digits", load_digits)]:
        D[name] = loader(return_X_y=True)
    D["linear_easy"] = make_classification(1000, 10, n_informative=5, class_sep=1.5, random_state=1)
    D["noisy_linear"] = make_classification(1500, 15, n_informative=6, flip_y=0.15, class_sep=0.8, random_state=2)
    D["moons"] = make_moons(1000, noise=0.25, random_state=3)
    D["circles"] = make_circles(1000, noise=0.15, factor=0.5, random_state=4)
    D["many_irrelevant"] = make_classification(800, 60, n_informative=5, n_redundant=0, class_sep=1.0, random_state=5)
    D["imbalanced_70_30"] = make_classification(2000, 12, n_informative=5, weights=[0.7, 0.3], flip_y=0.03, random_state=6)
    D["multiclass_5"] = make_classification(1500, 15, n_informative=8, n_classes=5, n_clusters_per_class=1, random_state=7)
    Xx = rng.normal(size=(1000, 8))
    D["xor_8d"] = (Xx, (Xx[:, 0] * Xx[:, 1] > 0).astype(int))
    D["small_n"] = make_classification(120, 20, n_informative=6, class_sep=1.0, random_state=9)
    return {k: (np.asarray(X, float), np.asarray(y)) for k, (X, y) in D.items()}
