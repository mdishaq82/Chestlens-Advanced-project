import numpy as np
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)
from .common import LABELS


def cutoffs(y, scores):
    limits = []
    for i in range(y.shape[1]):
        p, r, t = precision_recall_curve(y[:, i], scores[:, i])
        f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
        limits.append(float(t[np.argmax(f)]))
    return limits


def counts(y, scores, threshold):
    actual = np.asarray(y, dtype=bool)
    pred = np.asarray(scores) >= threshold
    return {
        "tp": int((pred & actual).sum()),
        "fp": int((pred & ~actual).sum()),
        "tn": int((~pred & ~actual).sum()),
        "fn": int((~pred & actual).sum()),
    }


def describe(y, scores, thresholds):
    per = {}
    for i, label in enumerate(LABELS):
        c = counts(y[:, i], scores[:, i], thresholds[i])
        tp, fp, tn, fn = (c[k] for k in ("tp", "fp", "tn", "fn"))
        per[label] = {
            **c,
            "threshold": float(thresholds[i]),
            "positives": tp + fn,
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "specificity": tn / max(1, tn + fp),
            "accuracy": (tp + tn) / len(y),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "auroc": float(roc_auc_score(y[:, i], scores[:, i])),
            "ap": float(average_precision_score(y[:, i], scores[:, i])),
        }
    return {
        "findings": per,
        "macro_ap": float(np.mean([v["ap"] for v in per.values()])),
        "macro_auroc": float(np.mean([v["auroc"] for v in per.values()])),
    }
