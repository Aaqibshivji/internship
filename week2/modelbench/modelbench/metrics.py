"""Evaluation metrics: accuracy, macro-F1, PR-AUC (average precision), log-loss and
top-label Expected Calibration Error (ECE)."""
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss
from sklearn.preprocessing import label_binarize


def ece_top_label(y_true, proba, classes, n_bins=10):
    conf = proba.max(1)
    correct = classes[proba.argmax(1)] == y_true
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def pr_auc(y_true, proba, classes):
    if len(classes) == 2:
        return float(average_precision_score(y_true == classes[1], proba[:, 1]))
    Y = label_binarize(y_true, classes=classes)
    return float(np.mean([average_precision_score(Y[:, k], proba[:, k]) for k in range(len(classes))]))


def compute_metrics(y_true, proba, classes):
    pred = classes[proba.argmax(1)]
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1_macro": float(f1_score(y_true, pred, average="macro")),
        "pr_auc": pr_auc(y_true, proba, classes),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-12, 1), labels=classes)),
        "ece": ece_top_label(y_true, proba, classes),
    }
