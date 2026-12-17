"""Export equivalent browser inference, example scans and model evidence."""

import gzip
import hashlib
import io
import json
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image
from src.chestlens.common import ART, DATA, LABELS, ROOT, SEED, SIZE
from src.chestlens.model import ChestNet, gray_batch


class Export(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net.scores_maps(x)


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False))


def main():
    torch.set_num_threads(2)
    model = ChestNet()
    model.load_state_dict(
        torch.load(ART / "model.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    public = ROOT / "public/research"
    public.mkdir(parents=True, exist_ok=True)
    stats = json.loads((ART / "metrics.json").read_text())
    stats["uncertainty"] = json.loads((ART / "bootstrap.json").read_text())
    stats["accuracy_operating_point"] = json.loads(
        (ART / "accuracy_operating_point.json").read_text()
    )
    saved = np.load(ART / "predictions.npz")
    x = np.load(DATA / "test_x.npy", mmap_mode="r")
    y = saved["test_labels"]
    manifest = (
        pd.read_csv(ART / "cohort.csv")
        .query("split == 'test'")
        .sort_values("index")
        .reset_index(drop=True)
    )
    # Choose cases from labels before looking at predictions. Use a different patient for each.
    rng = np.random.default_rng(SEED)
    cases = []
    used = set()
    for mask in [y.sum(1) == 0, *[y[:, i] == 1 for i in range(len(LABELS))]]:
        candidates = rng.permutation(np.flatnonzero(mask))
        idx = next(
            int(j) for j in candidates if int(manifest.iloc[j].patient_id) not in used
        )
        row = manifest.iloc[idx]
        used.add(int(row.patient_id))
        image_name = f"case-{len(cases) + 1}.png"
        Image.fromarray(x[idx]).save(public / image_name)
        inp = gray_batch(x[idx : idx + 1])
        with torch.no_grad():
            scores, maps = model.scores_maps(inp)
        np.testing.assert_allclose(
            scores[0].numpy(), saved["test_scores"][idx], atol=1e-4
        )
        cases.append(
            {
                "name": f"Case {len(cases) + 1:02}",
                "file": image_name,
                "source_id": str(row.image_id),
                "view": row["view"],
                "labels": [l for l, b in zip(LABELS, y[idx]) if b],
                "scores": scores[0].tolist(),
                "maps": maps[0].tolist(),
            }
        )
    write_json(public / "cases.json", cases)
    write_json(public / "summary.json", stats)
    write_json(public / "accuracy-operating-point.json", stats["accuracy_operating_point"])
    write_json(
        public / "validation.json",
        {
            "labels": saved["validation_labels"].tolist(),
            "scores": saved["validation_scores"].tolist(),
        },
    )
    buf = io.BytesIO()
    torch.onnx.export(
        Export(model),
        inp,
        buf,
        input_names=["gray"],
        output_names=["scores", "maps"],
        opset_version=17,
        dynamo=False,
    )
    binary = buf.getvalue()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    session = ort.InferenceSession(binary, so, providers=["CPUExecutionProvider"])
    worst = 0.0
    for case in cases:
        with Image.open(public / case["file"]) as im:
            arr = np.asarray(im)[None, None, :, :].astype(np.float32) / 255
        out = session.run(None, {"gray": arr})
        for actual, expected in zip(out, [case["scores"], case["maps"]]):
            worst = max(worst, float(np.max(np.abs(actual[0] - expected))))
            np.testing.assert_allclose(actual[0], expected, atol=1e-4)
    packed = gzip.compress(binary, compresslevel=3, mtime=0)
    names = []
    for offset in range(0, len(packed), 8_000_000):
        part = f"weights-{len(names) + 1}.bin"
        (public / part).write_bytes(packed[offset : offset + 8_000_000])
        names.append(part)
    write_json(
        public / "model.json",
        {
            "parts": names,
            "sha256": hashlib.sha256(binary).hexdigest(),
            "size": SIZE,
            "labels": LABELS,
            "onnx_validation_max_abs_difference": worst,
        },
    )
    write_json(ROOT / "public/runtime.json", {"engine": "browser"})
    print(
        f"Verified ONNX scores and heatmaps for {len(cases)} real scans; maximum absolute difference {worst:.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
