"""Train the baseline and DenseNet, select solely on validation, then evaluate test once."""

import argparse
import json
import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score
from src.chestlens.common import ART, DATA, LABELS, SEED, SIZE
from src.chestlens.baseline import descriptors, fit_baseline
from src.chestlens.evaluation import cutoffs, describe
from src.chestlens.model import ChestNet, gray_batch


def batches(n, size):
    for start in range(0, n, size):
        yield slice(start, min(n, start + size))


@torch.no_grad()
def cache_trunk(net, images, batch, device):
    net.trunk.eval()
    chunks = []
    for s in batches(len(images), batch):
        chunks.append(net.encode(gray_batch(images[s]).to(device)).cpu())
    return torch.cat(chunks)


@torch.no_grad()
def score_tail(net, cache, batch, device):
    net.eval()
    return torch.cat(
        [
            net.classify(net.activations(cache[s].to(device))).sigmoid().cpu()
            for s in batches(len(cache), batch)
        ]
    ).numpy()


def train(epochs, batch, threads, device):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    clock = time.monotonic()
    x = {
        s: np.load(DATA / f"{s}_x.npy", mmap_mode="r")
        for s in ("train", "validation", "test")
    }
    y = {s: np.load(DATA / f"{s}_y.npy") for s in x}
    if len(x["train"]) < 5000:
        raise ValueError("Requires at least 5,000 training scans")
    index = pd.read_csv(ART / "cohort.csv")
    for s in x:
        subset = index[index.split == s].sort_values("index")
        if not np.array_equal(subset[LABELS].values, y[s]) or len(subset) != len(x[s]):
            raise ValueError("Cohort manifest and prepared arrays disagree")
    if (
        index.groupby("patient_id").split.nunique().max() != 1
        or index.image_id.duplicated().any()
    ):
        raise ValueError("Cohort integrity check failed")
    train_labels = torch.tensor(y["train"], dtype=torch.float32)
    freq = train_labels.sum(0)
    weight = ((len(train_labels) - freq) / freq).sqrt().to(device)
    net = ChestNet(pretrained=True).to(device)
    print(f"Encoding training and validation images on {device}", flush=True)
    train_z = cache_trunk(net, x["train"], batch, device)
    val_z = cache_trunk(net, x["validation"], batch, device)
    print("Training final dense block, normalization and head", flush=True)
    opt = torch.optim.AdamW(
        [
            {"params": net.tail.parameters(), "lr": 0.00012},
            {"params": net.head.parameters(), "lr": 0.0008},
        ],
        weight_decay=0.001,
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    history = []
    best = -1.0
    pending = ART / "candidate.tmp"
    for epoch in range(1, epochs + 1):
        net.tail.train()
        net.head.train()
        order = torch.randperm(len(train_z))
        losses = 0.0
        for s in batches(len(order), batch):
            ids = order[s]
            z, targets = train_z[ids].to(device), train_labels[ids].to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net.classify(net.activations(z)), targets)
            loss.backward()
            opt.step()
            losses += loss.item() * len(ids)
        val_scores = score_tail(net, val_z, batch, device)
        ap = float(
            average_precision_score(y["validation"], val_scores, average="macro")
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": losses / len(train_z),
                "validation_macro_ap": ap,
            }
        )
        print(history[-1], flush=True)
        if ap > best:
            best = ap
            best_epoch = epoch
            torch.save(net.state_dict(), pending)
    net.load_state_dict(torch.load(pending, map_location=device, weights_only=True))
    val_scores = score_tail(net, val_z, batch, device)
    thresholds = cutoffs(y["validation"], val_scores)
    del train_z, val_z
    test_scores = score_tail(
        net, cache_trunk(net, x["test"], batch, device), batch, device
    )
    feat = {s: descriptors(a) for s, a in x.items()}
    baseline, bval, btest = fit_baseline(
        feat["train"], y["train"], feat["validation"], feat["test"]
    )
    bcut = cutoffs(y["validation"], bval)
    summary = {
        "dataset": "NIH ChestX-ray14",
        "labels": LABELS,
        "image_size": SIZE,
        "seed": SEED,
        "batch_size": batch,
        "epochs": epochs,
        "selected_epoch": best_epoch,
        "device": device,
        "torch": str(torch.__version__),
        "cohort": json.loads((ART / "cohort.json").read_text()),
        "history": history,
        "selection": "Highest validation macro average precision; per-label threshold maximizes validation F1.",
        "dense": describe(y["test"], test_scores, thresholds),
        "baseline": describe(y["test"], btest, bcut),
        "views": {},
    }
    group = index[index.split == "test"].sort_values("index")["view"].to_numpy()
    for view in ("AP", "PA"):
        keep = group == view
        if (
            keep.sum()
            and np.all(y["test"][keep].sum(0) > 0)
            and np.all(y["test"][keep].sum(0) < keep.sum())
        ):
            summary["views"][view] = {
                "n": int(keep.sum()),
                "performance": describe(y["test"][keep], test_scores[keep], thresholds),
            }
    np.savez(ART / "baseline.npz", **baseline)
    np.savez_compressed(
        ART / "predictions.npz",
        test_scores=test_scores,
        test_labels=y["test"],
        validation_scores=val_scores,
        validation_labels=y["validation"],
        baseline_test_scores=btest,
    )
    summary["training_and_evaluation_seconds"] = round(time.monotonic() - clock, 1)
    (ART / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    pending.replace(ART / "model.pt")
    print(
        "Test macro AP:",
        summary["dense"]["macro_ap"],
        "baseline:",
        summary["baseline"]["macro_ap"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    if min(a.epochs, a.batch, a.threads) < 1:
        p.error("Positive arguments required")
    train(a.epochs, a.batch, a.threads, a.device)
