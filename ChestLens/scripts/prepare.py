"""Materialize a reproducible patient-separated cohort and audit its membership."""

import csv
import hashlib
import io
import json
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scripts.fetch import checksum
from src.chestlens.common import ART, DATA, LABELS, SIZE, grayscale


def assign_split(source, patient):
    if source.startswith("test-"):
        return "test"
    key = hashlib.sha256(f"chestlens-v1:{patient}".encode()).digest()
    return "validation" if int.from_bytes(key[:4], "big") % 100 < 17 else "train"


def main():
    spec = json.loads((DATA / "sources.json").read_text())
    splits = {s: [] for s in ("train", "validation", "test")}
    owners, seen_ids, seen_pixels = {}, set(), set()
    record = []
    duplicates = 0
    for name, meta in sorted(spec["files"].items()):
        path = DATA / "raw" / name
        if checksum(path) != meta["sha256"]:
            raise ValueError(f"Source integrity failure for {name}")
        shard = pq.ParquetFile(path)
        for batch in shard.iter_batches(
            batch_size=16,
            columns=["image", "label_names", "image_id", "patient_id", "view_position"],
        ):
            for row in batch.to_pylist():
                pid, iid = str(row["patient_id"]), str(row["image_id"])
                split = assign_split(name, pid)
                if owners.setdefault(pid, split) != split:
                    raise ValueError("Patient appears in multiple partitions")
                if iid in seen_ids:
                    raise ValueError("Duplicate image ID")
                seen_ids.add(iid)
                with Image.open(io.BytesIO(row["image"]["bytes"])) as img:
                    pixels = grayscale(img)
                digest = hashlib.sha256(pixels.tobytes()).hexdigest()
                if digest in seen_pixels:
                    duplicates += 1
                    continue
                seen_pixels.add(digest)
                labels = [int(label in row["label_names"]) for label in LABELS]
                index = len(splits[split])
                splits[split].append((pixels, labels))
                record.append([split, index, iid, pid, row["view_position"], *labels])
        print(f"Read {name}", flush=True)
    if len(splits["train"]) < 5000:
        raise ValueError("At least 5,000 unique training scans are required")
    ART.mkdir(exist_ok=True)
    report = {
        "image_size": SIZE,
        "labels": LABELS,
        "duplicate_pixel_arrays_removed": duplicates,
        "splits": {},
    }
    for split, items in splits.items():
        x = np.stack([i[0] for i in items])
        y = np.asarray([i[1] for i in items], dtype=np.uint8)
        if np.any(y.sum(0) == 0) or np.any(y.sum(0) == len(y)):
            raise ValueError(f"Both classes required for every finding in {split}")
        np.save(DATA / f"{split}_x.npy", x)
        np.save(DATA / f"{split}_y.npy", y)
        members = [r for r in record if r[0] == split]
        report["splits"][split] = {
            "images": len(y),
            "patients": len({r[3] for r in members}),
            "positive": dict(zip(LABELS, y.sum(0).tolist())),
            "views": dict(Counter(r[4] for r in members)),
        }
    with (ART / "cohort.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "index", "image_id", "patient_id", "view", *LABELS])
        w.writerows(record)
    (ART / "cohort.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
