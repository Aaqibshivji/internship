"""Fairness check with Fairlearn on the loan dataset.

Positive prediction = "flagged high-risk / loan denied".  The model never sees `sex`, but income and
credit history act as proxies.  We measure group gaps (MetricFrame), then try Fairlearn's post-processing
ThresholdOptimizer (equalized odds and demographic parity) and report the accuracy cost of each."""
import numpy as np
import pandas as pd
from fairlearn.metrics import (MetricFrame, demographic_parity_difference, equalized_odds_difference,
                               false_positive_rate, selection_rate, true_positive_rate)
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score

from .imbalance import best_threshold  # noqa: F401  (re-exported for convenience)


def group_table(y, pred, sens):
    mf = MetricFrame(metrics={"selection_rate": selection_rate, "TPR": true_positive_rate, "FPR": false_positive_rate,
                              "accuracy": accuracy_score,
                              "precision": lambda a, b: precision_score(a, b, zero_division=0)},
                     y_true=y, y_pred=pred, sensitive_features=sens)
    return mf.by_group


def gaps(y, pred, sens):
    return dict(demographic_parity_diff=demographic_parity_difference(y, pred, sensitive_features=sens),
                equalized_odds_diff=equalized_odds_difference(y, pred, sensitive_features=sens),
                accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred))


def balanced_acc_threshold(y, p):
    ts = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 97)))
    return float(ts[np.argmax([balanced_accuracy_score(y, p >= t) for t in ts])])


def fairness_study(model, Xva, yva, sva, Xte, yte, ste, attribute, seed=0):
    """`model` is fitted. Threshold + mitigators are fitted on validation; everything is reported on test."""
    pva, pte = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
    t = balanced_acc_threshold(yva, pva)
    results = {"baseline (one global threshold)": (pte >= t).astype(int)}
    for cons, label in [("equalized_odds", "ThresholdOptimizer: equalized odds"),
                        ("demographic_parity", "ThresholdOptimizer: demographic parity")]:
        to = ThresholdOptimizer(estimator=model, constraints=cons, objective="balanced_accuracy_score",
                                prefit=True, predict_method="predict_proba")
        to.fit(Xva, yva, sensitive_features=sva[attribute])
        results[label] = np.asarray(to.predict(Xte, sensitive_features=ste[attribute], random_state=seed)).astype(int)
    summary = pd.DataFrame({k: gaps(yte, v, ste[attribute]) for k, v in results.items()}).T
    by_group = {k: group_table(yte, v, ste[attribute]) for k, v in results.items()}
    return summary, by_group
