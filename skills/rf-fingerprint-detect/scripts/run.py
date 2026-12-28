"""Run the fingerprint detection stage: featurize -> train or reuse, with checks.

Every condition is validated against the shared contract before training. A
partial cache is rejected rather than silently truncated to whatever rows
happen to exist.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from txfpdinov3.channel_conditions import ordered_conditions, parse_conditions


def project_root() -> Path:
    """Locate the experiment repository from an env var or by walking upward."""
    override = os.environ.get("RFFI_PROJECT_ROOT")
    if override:
        return Path(override).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "scripts" / "tx_fingerprint").is_dir():
            return parent
    return Path.cwd().resolve()


ROOT = project_root()
TX = ROOT / "scripts" / "tx_fingerprint"


def contracts_validate() -> Path:
    """Prefer the sibling skill that ships next to this one.

    Installed skills live outside the repository, so the project copy may not
    exist. Fall back to it only when there is no sibling contract skill.
    """
    sibling = Path(__file__).resolve().parents[2] / "rf-fingerprint-contracts" / "scripts" / "validate.py"
    if sibling.is_file():
        return sibling
    return ROOT / "skills" / "rf-fingerprint-contracts" / "scripts" / "validate.py"


VALIDATE = contracts_validate()
FORMAL_DATA = "datasets/tx_fingerprint/token_2048_3000scene.h5"
FORMAL_CHECKPOINTS = "work/tx_fingerprint/token_checkpoints"
MODEL_MODES = ("train_new", "use_formal_3000")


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
        print(f"warning: writing formal checkpoint directory from {args.data}; --allow-formal-checkpoint was passed")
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
            f"cache for {condition} failed validation; re-run featurize or pass --allow-partial for a smoke test only"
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


def check_formal_checkpoints(checkpoint_root: Path, conditions: list[str]) -> None:
    missing = [
        str(checkpoint_root / f"{condition}.pt")
        for condition in conditions
        if not (checkpoint_root / f"{condition}.pt").is_file()
    ]
    if missing:
        raise SystemExit(f"formal checkpoints are missing: {missing}")


def evaluate_with_formal_checkpoints(args, conditions: list[str]) -> None:
    predict = Path(__file__).resolve().with_name("predict.py")
    checkpoint_root = resolve(args.formal_checkpoint_dir)
    check_formal_checkpoints(checkpoint_root, conditions)

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.parent / f".formal_inference_{uuid.uuid4().hex}"
    temporary.mkdir()
    try:
        pieces = []
        protocols = []
        for condition in conditions:
            checkpoint = checkpoint_root / f"{condition}.pt"
            piece = Path(temporary) / f"{condition}.json"
            cmd = [
                "--data",
                args.data,
                "--cache-dir",
                args.cache_dir,
                "--checkpoint",
                str(checkpoint),
                "--condition",
                condition,
                "--target-pfa",
                str(args.target_pfa),
                "--eval-batch-size",
                str(args.batch_size),
                "--out",
                str(piece),
            ]
            if args.token_stride != 1:
                cmd += ["--token-stride", str(args.token_stride)]
            run(predict, cmd)
            payload = json.loads(piece.read_text(encoding="utf-8"))
            pieces.append(payload["conditions"][condition])
            protocols.append(payload["protocol"])
    finally:
        shutil.rmtree(temporary, ignore_errors=True)

    protocol = dict(protocols[0])
    protocol.pop("checkpoint", None)
    protocol.update(
        {
            "fusion": "two-way token cross-attention",
            "mode": "inference-only from formal 3000-sample checkpoints",
            "checkpoints": {
                condition: str((checkpoint_root / f"{condition}.pt").as_posix()) for condition in conditions
            },
            "conditions": conditions,
            "training_reused": True,
        }
    )
    combined = {"conditions": dict(zip(conditions, pieces, strict=True)), "protocol": protocol}
    out.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"wrote {out}")


def check_result(path: Path) -> None:
    run(VALIDATE, ["result", str(path)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["featurize", "train", "all", "validate"])
    parser.add_argument("--data", default="datasets/tx_fingerprint/token_2048_3000scene.h5")
    parser.add_argument("--cache-dir", default="work/tx_fingerprint/token_cache")
    parser.add_argument(
        "--checkpoint-dir",
        default="work/tx_fingerprint/token_checkpoints",
        help="override this for smoke tests so formal checkpoints are not replaced",
    )
    parser.add_argument("--backbone", default="models/facebook/dinov3-vits16-pretrain-lvd1689m")
    parser.add_argument("--conditions", default="all", help="all dataset conditions, or a comma-separated subset")
    parser.add_argument("--model-mode", choices=MODEL_MODES, default="train_new")
    parser.add_argument("--formal-checkpoint-dir", default=FORMAL_CHECKPOINTS)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--token-stride", type=int, default=1)
    parser.add_argument("--target-pfa", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--out", default="results/tx_fingerprint/token_cross_attention/all_channels.json")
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

    import h5py

    try:
        with h5py.File(resolve(args.data), "r") as handle:
            available = ordered_conditions(handle["condition"].asstr()[:])
        conditions = available if args.conditions == "all" else list(parse_conditions(args.conditions))
        if not conditions:
            parser.error("the dataset contains no channel conditions")
        missing = set(conditions).difference(available)
        if missing:
            parser.error(f"conditions absent from the dataset: {sorted(missing)}")
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    if args.stage in ("train", "all") and args.model_mode == "train_new":
        guard_checkpoint_target(args)
    if args.stage == "train" and args.model_mode != "train_new":
        raise SystemExit("--model-mode use_formal_3000 supports the 'all' or 'validate' stage, not 'train'")
    if args.stage == "all" and args.model_mode == "use_formal_3000":
        check_formal_checkpoints(resolve(args.formal_checkpoint_dir), conditions)

    if args.stage in ("featurize", "all"):
        for condition in conditions:
            featurize(args, condition)
    if args.stage in ("train", "all", "validate"):
        for condition in conditions:
            validate_cache(args, condition)
    if args.stage in ("train", "all") and args.model_mode == "train_new":
        train(args, conditions)
        check_result(ROOT / args.out)
    elif args.stage == "all" and args.model_mode == "use_formal_3000":
        evaluate_with_formal_checkpoints(args, conditions)
        check_result(ROOT / args.out)

    if args.stage == "validate":
        print(f"OK all {len(conditions)} cache(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
