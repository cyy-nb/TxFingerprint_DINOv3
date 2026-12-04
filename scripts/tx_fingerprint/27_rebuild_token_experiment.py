"""Rebuild the five-channel token experiment end to end.

Why this exists: the 2026-11-29/30 formal runs scored validation and test with
dropout still active. The code is fixed, but the frozen token caches are gone and
the published numbers must be regenerated.

Stages per condition, run serially to stay inside 6 GB of VRAM:
  extract -> validate cache -> train 3 epochs -> validate result
Then the five per-condition results are aggregated.

Every step is resumable:
  * extraction reuses a completed cache and continues a preallocated one
  * training is skipped when a result JSON for that condition already exists
  * aggregation only reads finished per-condition JSON files

Run it in the background and poll the log; do not run two instances at once.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TX = ROOT / "scripts" / "tx_fingerprint"
VALIDATE = ROOT / "skills" / "rf-fingerprint-contracts" / "scripts" / "validate.py"
CONDITIONS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")


def log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def run(script: Path, args: list[str]) -> None:
    command = [sys.executable, str(script), *args]
    log("RUN " + " ".join(command))
    started = time.perf_counter()
    subprocess.run(command, cwd=ROOT, check=True)
    log(f"DONE in {(time.perf_counter() - started) / 60:.1f} min")


def cache_complete(cache_dir: Path, condition: str, data: Path) -> bool:
    meta = cache_dir / f"{condition}_meta.json"
    if not meta.exists():
        return False
    try:
        payload = json.loads(meta.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if payload.get("complete") is not True:
        return False
    check = subprocess.run(
        [
            sys.executable,
            str(VALIDATE),
            "cache",
            str(cache_dir),
            "--condition",
            condition,
            "--data",
            str(data),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        log(f"{condition} cache not usable:\n{check.stdout.strip()}")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default="datasets/tx_fingerprint/token_2048_3000scene.h5"
    )
    parser.add_argument("--cache-dir", default="work/tx_fingerprint/token_cache")
    parser.add_argument(
        "--checkpoint-dir", default="work/tx_fingerprint/token_checkpoints"
    )
    parser.add_argument(
        "--result-dir", default="results/tx_fingerprint/token_cross_attention"
    )
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--target-pfa", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--stage",
        choices=["all", "extract", "train", "aggregate"],
        default="all",
    )
    args = parser.parse_args()

    data = ROOT / args.data
    cache_dir = ROOT / args.cache_dir
    checkpoint_dir = ROOT / args.checkpoint_dir
    result_dir = ROOT / args.result_dir
    conditions = [c for c in args.conditions.split(",") if c]

    if not data.exists():
        raise SystemExit(f"dataset missing: {data}")
    if args.stage in ("all", "extract"):
        subprocess.run(
            [sys.executable, str(VALIDATE), "dataset", str(data)],
            cwd=ROOT,
            check=True,
        )

    started = time.perf_counter()
    for index, condition in enumerate(conditions, start=1):
        log(f"=== {condition} ({index}/{len(conditions)}) ===")

        if args.stage in ("all", "extract"):
            if cache_complete(cache_dir, condition, data):
                log(f"{condition}: cache already complete, skipping extraction")
            else:
                run(
                    TX / "21_extract_tokens.py",
                    [
                        "--data",
                        args.data,
                        "--condition",
                        condition,
                        "--batch-size",
                        str(args.batch_size),
                        "--out-dir",
                        args.cache_dir,
                        "--resume",
                    ],
                )
                if not cache_complete(cache_dir, condition, data):
                    raise SystemExit(f"{condition}: cache failed validation after extraction")

        if args.stage in ("all", "train"):
            result_path = result_dir / f"{condition}.json"
            if result_path.exists():
                log(f"{condition}: result exists at {result_path}, skipping training")
            else:
                run(
                    TX / "22_token_cross_attention.py",
                    [
                        "--data",
                        args.data,
                        "--cache-dir",
                        args.cache_dir,
                        "--checkpoint-dir",
                        args.checkpoint_dir,
                        "--conditions",
                        condition,
                        "--epochs",
                        str(args.epochs),
                        "--target-pfa",
                        str(args.target_pfa),
                        "--seed",
                        str(args.seed),
                        "--out",
                        f"{args.result_dir}/{condition}.json",
                    ],
                )
                run(VALIDATE, ["result", str(result_path)])

    if args.stage in ("all", "aggregate"):
        missing = [
            c for c in conditions if not (result_dir / f"{c}.json").exists()
        ]
        if missing:
            raise SystemExit(f"cannot aggregate, missing results: {missing}")
        targets = [str(result_dir / f"{c}.json") for c in conditions]
        run(TX / "24_aggregate_token_results.py", [])
        run(VALIDATE, ["result", str(result_dir / "all_channels.json")])
        log(f"aggregated: {targets}")

    log(f"ALL DONE in {(time.perf_counter() - started) / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
