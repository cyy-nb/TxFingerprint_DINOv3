"""Download the gated DINOv3 ViT-S/16 checkpoint into the project directory."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO = "facebook/dinov3-vits16-pretrain-lvd1689m"
DEFAULT_DEST = PROJECT_ROOT / "models" / "facebook" / "dinov3-vits16-pretrain-lvd1689m"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument(
        "--token",
        default=None,
        help="Hugging Face access token; defaults to HF_TOKEN or the local login cache",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface-hub is missing; install the full project extras first", file=sys.stderr)
        return 1

    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    token = args.token or os.environ.get("HF_TOKEN")
    try:
        snapshot_download(
            repo_id=args.repo_id,
            local_dir=str(dest),
            token=token,
            allow_patterns=[
                "*.json",
                "*.md",
                "*.txt",
                "*.safetensors",
                "*.bin",
                "*.model",
                "*.py",
                "*.jinja",
            ],
        )
    except Exception as exc:
        print(
            "DINOv3 download failed. The model is gated: accept its license on "
            "Hugging Face, then run `hf auth login` (or set HF_TOKEN).",
            file=sys.stderr,
        )
        print(f"Details: {exc}", file=sys.stderr)
        return 2

    weights = sorted(dest.glob("*.safetensors")) + sorted(dest.glob("*.bin"))
    if not weights:
        print(f"download finished but no weight file was found under {dest}", file=sys.stderr)
        return 3
    print(f"backbone ready: {dest}")
    print(f"weights: {weights[0].name} ({weights[0].stat().st_size / 2**20:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
