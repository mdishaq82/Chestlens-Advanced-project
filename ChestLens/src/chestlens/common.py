from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ART = ROOT / "artifacts"
LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Pneumothorax"]
SIZE = 160
SEED = 42


def grayscale(image):
    return np.asarray(
        ImageOps.exif_transpose(image)
        .convert("L")
        .resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    ).copy()
