"""Build the transmitter fingerprint dataset: QPSK pool -> impaired captures.

Thin orchestration over the existing experiment scripts. Scientific logic stays
in ``scripts/tx_fingerprint/20_build_qpsk_pool.py`` and
``scripts/tx_fingerprint/01_generate_dataset.py``; this wrapper only resolves
paths, checks preconditions, and validates the produced artifact.
"""

from __future__ import annotations

import argparse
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
    """Prefer the sibling skill that ships next to this one."""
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


def run(script: Path, args: list[str]) -> None:
    command = [sys.executable, str(script), *args]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def resolve(path: str) -> Path:
    """Resolve a CLI path against the project root unless it is absolute."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def pool_rows(path: Path) -> int:
    import h5py

    with h5py.File(path, "r") as handle:
        return int(handle["iq"].shape[0])


def build_pool(args) -> None:
    pool = resolve(args.pool)
    if pool.exists() and pool_rows(pool) >= args.scenes and not args.force:
        print(f"reusing source pool {pool} ({pool_rows(pool)} waveforms)")
        return
    run(
        TX / "20_build_qpsk_pool.py",
        [
            "--base",
            str(resolve(args.base_pool)),
            "--count",
            str(args.scenes),
            "--length",
            "4096",
            "--seed",
            str(args.pool_seed),
            "--out",
            str(resolve(args.pool)),
        ],
    )


def build_dataset(args) -> None:
    dataset = resolve(args.dataset)
    if dataset.exists() and not args.force:
        print(f"reusing dataset {dataset}; pass --force to regenerate")
    else:
        run(
            TX / "01_generate_dataset.py",
            [
                "--clean",
                str(resolve(args.pool)),
                "--length",
                str(args.length),
                "--scenes",
                str(args.scenes),
                "--snr-db",
                str(args.snr_db),
                "--tau-rms-us",
                str(args.tau_rms_us),
                "--taps",
                str(args.taps),
                "--k-dbs",
                args.k_dbs,
                *(["--profile", str(resolve(args.profile))] if args.profile else []),
                "--seed",
                str(args.dataset_seed),
                "--out",
                str(resolve(args.dataset)),
            ],
        )
    run(VALIDATE, ["dataset", str(dataset)])


def validate_k_dbs(value: str) -> list[float]:
    """Reject partially supported K values before any artifact is touched."""
    try:
        parsed = [float(item) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise SystemExit(f"--k-dbs must be a comma-separated numeric list: {value!r}") from exc
    if parsed != [0.0, 6.0, 12.0]:
        raise SystemExit(
            "the published contract supports exactly Rician K=0,6,12 dB; "
            "custom K values require a new contract version"
        )
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["pool", "dataset", "all"],
        help="pool builds base waveforms; dataset builds impaired captures",
    )
    parser.add_argument(
        "--base-pool",
        default="datasets/tx_fingerprint/source_qpsk_iq_len4096.h5",
    )
    parser.add_argument(
        "--pool", default="datasets/tx_fingerprint/source_qpsk_iq_len4096_3000.h5"
    )
    parser.add_argument(
        "--dataset", default="datasets/tx_fingerprint/token_2048_3000scene.h5"
    )
    parser.add_argument("--scenes", type=int, default=3000)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--tau-rms-us", type=float, default=5.0)
    parser.add_argument("--taps", type=int, default=20)
    parser.add_argument(
        "--k-dbs",
        default="0,6,12",
        help="fixed published conditions; only 0,6,12 is accepted",
    )
    parser.add_argument("--pool-seed", type=int, default=20261128)
    parser.add_argument("--dataset-seed", type=int, default=20261122)
    parser.add_argument(
        "--profile",
        help="versioned transmitter impairment JSON; omit for qpsk_nominal_v1",
    )
    parser.add_argument("--force", action="store_true", help="overwrite existing artifacts")
    args = parser.parse_args()
    validate_k_dbs(args.k_dbs)

    if args.stage in ("pool", "all"):
        build_pool(args)
    if args.stage in ("dataset", "all"):
        build_dataset(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
