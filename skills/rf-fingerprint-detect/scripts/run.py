"""Run the fingerprint detection stage: featurize -> train, with checks.

Every condition is validated against the shared contract before training. A
partial cache is rejected rather than silently truncated to whatever rows
happen to exist.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def project_root() -> Path:
    """Locate the experiment repository from an env var or by walking upward."""
    override = os.environ.get("RFFI_PROJECT_ROOT")
    if override:
        return Path(override).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (
            parent / "scripts" / "tx_fingerprint"
        ).is_dir():
            return parent
    return Path.cwd().resolve()


ROOT = project_root()
TX = ROOT / "scripts" / "tx_fingerprint"


def contracts_validate() -> Path:
    """Prefer the sibling skill that ships next to this one.

    Installed skills live outside the repository, so the project copy may not
    exist. Fall back to it only when there is no sibling contract skill.
    """
    sibling = (
        Path(__file__).resolve().parents[2]
        / "rf-fingerprint-contracts"
        / "scripts"
        / "validate.py"
    )
    if sibling.is_file():
        return sibling
    return ROOT / "skills" / "rf-fingerprint-contracts" / "scripts" / "validate.py"


VALIDATE = contracts_validate()
CONDITIONS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")
FORMAL_DATA = "datasets/tx_fingerprint/token_2048_3000scene.h5"
FORMAL_CHECKPOINTS = "work/tx_fingerprint/token_checkpoints"


def resolve(path: str) -> Path:
    """Send an absolute path through unchanged; anchor a relative one."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def guard_checkpoint_target(args) -> None:
    """Refuse to overwrite formal checkpoints from a non-formal dataset.

    A smoke run previously replaced the formal AWGN checkpoint because the
    checkpoint directory was hard-coded. Keep that from happening again.
    """
    if Path(args.checkpoint_dir).as_posix().rstrip("/") != FORMAL_CHECKPOINTS:
        return
    if Path(args.data).as_posix().rstrip("/") == FORMAL_DATA:
        return
    if args.allow_formal_checkpoint:
        print(
            "warning: writing formal checkpoint directory from "
            f"{args.data}; --allow-formal-checkpoint was passed"
        )
        return
    raise SystemExit(
        f"refusing to write {FORMAL_CHECKPOINTS} from {args.data}. "
        "Pass --checkpoint-dir for smoke runs, or --allow-formal-checkpoint "
        "if you really mean to replace the formal checkpoints."
    )


def run(script: Path, args: list[str]) -> None:
    command = [sys.executable, str(script), *args]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def validate_cache(args, condition: str) -> None:
    command = [
        sys.executable,
        str(VALIDATE),
        "cache",
        str(resolve(args.cache_dir)),
        "--condition",
        condition,
    ]
    if not args.allow_partial:
        command += ["--data", str(resolve(args.data))]
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(
            f"cache for {condition} failed validation; "
            "re-run featurize or pass --allow-partial for a smoke test only"
        )


def featurize(args, condition: str) -> None:
    cmd = [
        "--data",
        args.data,
        "--condition",
        condition,
        "--backbone",
        args.backbone,
        "--image-size",
        str(args.image_size),
        "--batch-size",
        str(args.batch_size),
        "--out-dir",
        args.cache_dir,
    ]
    if args.overwrite:
        cmd.append("--overwrite")
    if args.resume:
        cmd.append("--resume")
    run(TX / "21_extract_tokens.py", cmd)


def train(args, conditions: list[str]) -> None:
    cmd = [
        "--data",
        args.data,
        "--cache-dir",
        args.cache_dir,
        "--checkpoint-dir",
        args.checkpoint_dir,
        "--conditions",
        ",".join(conditions),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.train_batch_size),
        "--target-pfa",
        str(args.target_pfa),
        "--seed",
        str(args.seed),
        "--out",
        args.out,
    ]
    if args.token_stride != 1:
        cmd += ["--token-stride", str(args.token_stride)]
    run(TX / "22_token_cross_attention.py", cmd)


def check_result(path: Path) -> None:
    run(VALIDATE, ["result", str(path)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["featurize", "train", "all", "validate"])
    parser.add_argument(
        "--data", default="datasets/tx_fingerprint/token_2048_3000scene.h5"
    )
    parser.add_argument("--cache-dir", default="work/tx_fingerprint/token_cache")
    parser.add_argument(
        "--checkpoint-dir",
        default="work/tx_fingerprint/token_checkpoints",
        help="override this for smoke tests so formal checkpoints are not replaced",
    )
    parser.add_argument(
        "--backbone", default="models/facebook/dinov3-vits16-pretrain-lvd1689m"
    )
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--token-stride", type=int, default=1)
    parser.add_argument("--target-pfa", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--out", default="results/tx_fingerprint/token_cross_attention/all_channels.json"
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="smoke tests only: skip coverage and pairing checks",
    )
    parser.add_argument(
        "--allow-formal-checkpoint",
        action="store_true",
        help="permit a non-formal dataset to write the formal checkpoint directory",
    )
    args = parser.parse_args()

    conditions = [c for c in args.conditions.split(",") if c]
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown conditions: {unknown}")

    if args.stage in ("train", "all"):
        guard_checkpoint_target(args)

    if args.stage in ("featurize", "all"):
        for condition in conditions:
            featurize(args, condition)
    if args.stage in ("train", "all", "validate"):
        for condition in conditions:
            validate_cache(args, condition)
    if args.stage in ("train", "all"):
        train(args, conditions)
        check_result(ROOT / args.out)

    if args.stage == "validate":
        print(f"OK all {len(conditions)} cache(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
