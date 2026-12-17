"""Inference API and same-origin dashboard. Uploads are processed in RAM."""

import io
import os
import threading
from contextlib import asynccontextmanager
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from src.chestlens.common import ART, ROOT, grayscale
from src.chestlens.model import ChestNet, gray_batch

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000


def decode(content):
    try:
        with Image.open(io.BytesIO(content)) as im:
            if im.format not in {"PNG", "JPEG"}:
                raise HTTPException(415, "Use a PNG or JPEG chest image.")
            if (
                im.width * im.height > MAX_PIXELS
                or min(im.size) < 32
                or getattr(im, "n_frames", 1) != 1
            ):
                raise HTTPException(
                    422,
                    "Use one still image between 32 pixels per side and 16 megapixels.",
                )
            return grayscale(im)
    except (
        Image.DecompressionBombError,
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as e:
        raise HTTPException(422, "Image could not be decoded.") from e


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(int(os.getenv("CHESTLENS_THREADS", "2")))
    model = ChestNet()
    model.load_state_dict(
        torch.load(ART / "model.pt", map_location="cpu", weights_only=True)
    )
    app.state.model = model.eval()
    app.state.slot = threading.BoundedSemaphore(2)
    yield


app = FastAPI(title="ChestLens Research API", version="1.0", lifespan=lifespan)


@app.get("/api/health")
def health():
    return {"ready": True, "model": "DenseNet121", "findings": 4}


@app.get("/runtime.json")
def runtime():
    return {"engine": "api"}


@app.post("/api/predict")
async def predict(request: Request):
    if request.headers.get("content-type", "").split(";")[0] not in {
        "image/png",
        "image/jpeg",
        "application/octet-stream",
    }:
        raise HTTPException(415, "Send a PNG or JPEG as the binary request body.")
    if not request.app.state.slot.acquire(blocking=False):
        raise HTTPException(429, "The model is busy. Try again shortly.")
    try:
        buffer = bytearray()
        async for piece in request.stream():
            if len(buffer) + len(piece) > MAX_BYTES:
                raise HTTPException(413, "Maximum upload size is 8 MiB.")
            buffer.extend(piece)

        def infer():
            inp = gray_batch(decode(buffer)[None])
            with torch.inference_mode():
                scores, maps = request.app.state.model.scores_maps(inp)
            return {"scores": scores[0].tolist(), "maps": maps[0].tolist()}

        return await run_in_threadpool(infer)
    finally:
        request.app.state.slot.release()


bundle = ROOT / "frontend/dist"
if bundle.is_dir():
    app.mount("/", StaticFiles(directory=bundle, html=True), name="workbench")
