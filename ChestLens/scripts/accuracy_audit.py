"""Quantify the validation-accuracy operating point and its held-out tradeoff."""
import json
import numpy as np
from sklearn.metrics import accuracy_score
from src.chestlens.common import ART, LABELS

def main():
    saved = np.load(ART / "predictions.npz")
    y_val = saved["validation_labels"]
    s_val = saved["validation_scores"]
    y_test = saved["test_labels"]
    s_test = saved["test_scores"]

    results = {}
    for index, label in enumerate(LABELS):
        thresholds = np.r_[0.0, np.unique(s_val[:, index]), 1.0]
        candidates = []
        for threshold in thresholds:
            predicted = s_val[:, index] >= threshold
            accuracy = accuracy_score(y_val[:, index], predicted)
            recall = float(predicted[y_val[:, index] == 1].mean())
            candidates.append((accuracy, recall, float(threshold)))

        # Accuracy is the requested objective. If it ties, retain the more
        # sensitive threshold selected using validation data alone.
        best_accuracy = max(row[0] for row in candidates)
        chosen = max(
            (row for row in candidates if np.isclose(row[0], best_accuracy)),
            key=lambda row: (row[1], -row[2]),
        )
        threshold = chosen[2]
        actual = y_test[:, index].astype(bool)
        predicted = s_test[:, index] >= threshold
        tp = int((actual & predicted).sum())
        fp = int((~actual & predicted).sum())
        tn = int((~actual & ~predicted).sum())
        fn = int((actual & ~predicted).sum())

        results[label] = {
            "threshold": threshold,
            "validation_accuracy": float(chosen[0]),
            "validation_recall": float(chosen[1]),
            "test_accuracy": (tp + tn) / len(actual),
            "test_precision": tp / max(1, tp + fp),
            "test_recall": tp / max(1, tp + fn),
            "test_specificity": tn / max(1, tn + fp),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "positives": tp + fn,
        }

    report = {
        "selection": (
            "Maximize per-finding accuracy on validation data. "
            "Break ties using higher validation recall."
        ),
        "evaluation": "Untouched held-out test patients",
        "findings": results,
        "macro_test_accuracy": float(
            np.mean([row["test_accuracy"] for row in results.values()])
        ),
        "macro_test_recall": float(
            np.mean([row["test_recall"] for row in results.values()])
        ),
        "macro_test_precision": float(
            np.mean([row["test_precision"] for row in results.values()])
        ),
        "macro_test_specificity": float(
            np.mean([row["test_specificity"] for row in results.values()])
        ),
    }
    path = ART / "accuracy_operating_point.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    metrics = json.loads((ART / "metrics.json").read_text())
    metrics["accuracy_operating_point"] = report
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
