"""Patient-cluster bootstrap of paired, fixed test predictions."""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from src.chestlens.common import ART, SEED


def main(repeats=300):
    saved = np.load(ART / "predictions.npz")
    ids = (
        pd.read_csv(ART / "cohort.csv")
        .query("split == 'test'")
        .sort_values("index")
        .patient_id.to_numpy()
    )
    patients, inverse = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(SEED)
    records = []
    for _ in range(repeats):
        draw = rng.integers(0, len(patients), len(patients))
        w = np.bincount(draw, minlength=len(patients))[inverse]
        y = saved["test_labels"]
        positives = w @ y
        if (positives == 0).any() or (positives == w.sum()).any():
            continue
        a = average_precision_score(
            y, saved["test_scores"], sample_weight=w, average="macro"
        )
        b = average_precision_score(
            y, saved["baseline_test_scores"], sample_weight=w, average="macro"
        )
        records.append([a, b, a - b])
    interval = np.percentile(records, [2.5, 97.5], axis=0).T
    output = dict(
        zip(
            ["dense_macro_ap", "baseline_macro_ap", "paired_difference"],
            interval.tolist(),
        )
    )
    output.update(
        {
            "method": "Patient-cluster percentile bootstrap; all scans for a selected patient travel together.",
            "repetitions": len(records),
            "seed": SEED,
        }
    )
    (ART / "bootstrap.json").write_text(json.dumps(output, indent=2))
    print(output)


if __name__ == "__main__":
    main()
