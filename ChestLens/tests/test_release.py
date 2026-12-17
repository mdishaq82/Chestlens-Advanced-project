import gzip
import hashlib
import io
import json
import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from sklearn.metrics import average_precision_score
from backend.app import app, MAX_BYTES
from src.chestlens.common import ART, LABELS, ROOT, grayscale
from src.chestlens.evaluation import cutoffs, counts
from src.chestlens.model import ChestNet, gray_batch

RESEARCH = ROOT / "public/research"


def load_file(name):
    return json.loads((RESEARCH / name).read_text())


def test_release_cohort_is_patient_disjoint_and_large_enough():
    c = pd.read_csv(ART / "cohort.csv")
    assert c.image_id.is_unique and c.groupby("patient_id").split.nunique().max() == 1
    assert (c.split == "train").sum() >= 5000
    for split, r in load_file("summary.json")["cohort"]["splits"].items():
        selected = c[c.split == split]
        assert (len(selected), selected.patient_id.nunique()) == (
            r["images"],
            r["patients"],
        )
        assert selected[LABELS].sum().to_dict() == r["positive"]


def test_rebuild_metrics_and_validation_thresholds_from_saved_predictions():
    s = load_file("summary.json")
    v = load_file("validation.json")
    p = np.load(ART / "predictions.npz")
    assert np.array_equal(p["validation_labels"], v["labels"])
    assert np.allclose(p["validation_scores"], v["scores"])
    thresholds = cutoffs(p["validation_labels"], p["validation_scores"])
    for i, label in enumerate(LABELS):
        reported = s["dense"]["findings"][label]
        assert thresholds[i] == pytest.approx(reported["threshold"])
        assert counts(
            p["test_labels"][:, i], p["test_scores"][:, i], thresholds[i]
        ) == {k: reported[k] for k in ("tp", "fp", "tn", "fn")}
        assert average_precision_score(
            p["test_labels"][:, i], p["test_scores"][:, i]
        ) == pytest.approx(reported["ap"])
    assert s["uncertainty"]["repetitions"] >= 250


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_api_prediction_matches_saved_case(client):
    case = load_file("cases.json")[0]
    response = client.post(
        "/api/predict",
        content=(RESEARCH / case["file"]).read_bytes(),
        headers={"Content-Type": "image/png"},
    )
    assert response.status_code == 200
    np.testing.assert_allclose(response.json()["scores"], case["scores"], atol=1e-4)
    np.testing.assert_allclose(response.json()["maps"], case["maps"], atol=1e-4)
    assert client.get("/api/health").json()["ready"]
    assert client.get("/runtime.json").json()["engine"] == "api"


@pytest.mark.parametrize(
    ("payload", "mime", "status"),
    [
        (b"invalid", "image/png", 422),
        (b"abc", "text/plain", 415),
        (bytes(MAX_BYTES + 1), "image/png", 413),
    ],
)
def test_invalid_uploads(client, payload, mime, status):
    assert (
        client.post(
            "/api/predict", content=payload, headers={"Content-Type": mime}
        ).status_code
        == status
    )


def test_too_small_image(client):
    buffer = io.BytesIO()
    Image.new("L", (15, 15)).save(buffer, format="PNG")
    assert (
        client.post(
            "/api/predict",
            content=buffer.getvalue(),
            headers={"Content-Type": "image/png"},
        ).status_code
        == 422
    )


def test_map_matches_autograd_gradcam():
    torch.set_num_threads(2)
    m = ChestNet().eval()
    m.load_state_dict(
        torch.load(ART / "model.pt", weights_only=True, map_location="cpu")
    )
    with Image.open(RESEARCH / "case-1.png") as im:
        x = gray_batch(grayscale(im)[None])
    feature = m.activations(m.encode(x))
    logit = m.classify(feature)[0, 2]
    grad = torch.autograd.grad(logit, feature)[0].mean((2, 3), keepdim=True)
    cam = (grad * feature).sum(1).clamp_min(0)
    cam = (cam - cam.min()) / (cam.max() - cam.min()).clamp_min(1e-8)
    with torch.no_grad():
        _, maps = m.scores_maps(x)
    torch.testing.assert_close(maps[0, 2], cam[0], atol=1e-5, rtol=1e-4)


def test_exported_model_infers_all_review_cases():
    meta = load_file("model.json")
    binary = gzip.decompress(
        b"".join((RESEARCH / name).read_bytes() for name in meta["parts"])
    )
    assert hashlib.sha256(binary).hexdigest() == meta["sha256"]
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    session = ort.InferenceSession(
        binary, sess_options=opt, providers=["CPUExecutionProvider"]
    )
    for case in load_file("cases.json"):
        with Image.open(RESEARCH / case["file"]) as im:
            x = grayscale(im)[None, None].astype("float32") / 255
        sc, mp = session.run(None, {"gray": x})
        np.testing.assert_allclose(sc[0], case["scores"], atol=1e-4)
        np.testing.assert_allclose(mp[0], case["maps"], atol=1e-4)
