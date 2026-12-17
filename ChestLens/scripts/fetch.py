"""Download and verify the four pinned NIH-derived Parquet shards."""

import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def checksum(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def fetch(name, spec, base):
    target = RAW / name
    if target.exists() and checksum(target) == spec["sha256"]:
        return target
    partial = target.with_suffix(".part")
    for attempt in range(4):
        try:
            start = partial.stat().st_size if partial.exists() else 0
            if start < spec["bytes"]:
                req = urllib.request.Request(
                    base + name, headers={"Range": f"bytes={start}-"} if start else {}
                )
                with urllib.request.urlopen(req, timeout=120) as response:
                    append = start > 0 and response.status == 206
                    if append and not response.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {start}-"):
                        raise ValueError("Unexpected resume offset")
                    with partial.open("ab" if append else "wb") as dest:
                        while chunk := response.read(1024 * 1024):
                            dest.write(chunk)
            if partial.stat().st_size != spec["bytes"]:
                raise IOError("Incomplete download")
            if checksum(partial) != spec["sha256"]:
                partial.unlink()
                raise IOError("Checksum mismatch")
            partial.replace(target)
            print(f"Verified {name}", flush=True)
            return target
        except (OSError, ValueError) as exc:
            if attempt == 3:
                raise
            print(f"Retrying {name}: {exc}", flush=True)
            time.sleep(2**attempt)


def main():
    sources = json.loads((ROOT / "data/sources.json").read_text())
    base = f"https://huggingface.co/datasets/{sources['dataset']}/resolve/{sources['revision']}/data/"
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs = [
            executor.submit(fetch, name, spec, base)
            for name, spec in sources["files"].items()
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
