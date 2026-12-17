"""Create a new Docker Space and upload only the reviewed deployment files."""

import argparse
import re
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", help="Your Hugging Face username/new-space-name")
    p.add_argument(
        "--public", action="store_true", help="Allow unauthenticated visitors"
    )
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", args.repo):
        p.error("Expected username/new-space-name")
    if not (ROOT / "artifacts/model.pt").exists():
        p.error("Extract the complete release first")
    api = HfApi()
    # A name collision stops before uploading anything into an existing Space.
    api.create_repo(
        args.repo,
        repo_type="space",
        space_sdk="docker",
        private=not args.public,
        exist_ok=False,
    )
    api.upload_folder(
        repo_id=args.repo,
        repo_type="space",
        folder_path=str(ROOT),
        allow_patterns=[
            "README.md",
            "Dockerfile",
            ".dockerignore",
            "requirements.txt",
            "src/**",
            "backend/**",
            "frontend/package*.json",
            "frontend/src/**",
            "frontend/licenses/**",
            "frontend/index.html",
            "frontend/vite.config.js",
            "public/**",
            "artifacts/model.pt",
        ],
        ignore_patterns=["**/__pycache__/**", "**/*.pyc"],
        commit_message="Deploy the measured ChestLens research release",
    )
    print("Build and runtime logs:", f"https://huggingface.co/spaces/{args.repo}")


if __name__ == "__main__":
    main()
