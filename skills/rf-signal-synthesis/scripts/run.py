"""Build the transmitter fingerprint dataset: source pool -> impaired captures.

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
from hashlib import sha256
from pathlib import Path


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
    """Prefer the sibling skill that ships next to this one."""
    sibling = Path(__file__).resolve().parents[2] / "rf-fingerprint-contracts" / "scripts" / "validate.py"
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


def pool_digest(path: Path) -> str:
    """Hash the waveform matrix so reuse cannot silently pick up another pool."""
    import h5py

    digest = sha256()
    with h5py.File(path, "r") as handle:
        iq = handle["iq"]
        for start in range(0, iq.shape[0], 128):
            digest.update(iq[start : start + 128].tobytes(order="C"))
    return digest.hexdigest()


def require_pool(path: Path, scenes: int) -> None:
    if not path.is_file():
        raise SystemExit(
            f"source pool missing: {path}; run stage 'pool' first (use --fresh for an independent custom pool)"
        )
    rows = pool_rows(path)
    if rows < scenes:
        raise SystemExit(
            f"source pool has {rows} unique waveforms but {scenes} scenes were "
            "requested; build a larger pool with stage 'pool' or reduce --scenes"
        )


def pool_provenance(path: Path) -> str | None:
    import json

    digest = pool_digest(path)
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        return digest

    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read source pool metadata {sidecar}: {exc}") from exc
    recorded = metadata.get("waveform_sha256")
    if recorded is not None and recorded != digest:
        raise SystemExit(f"source pool checksum does not match {sidecar}; rebuild the pool")
    return digest


def pool_modulation(path: Path) -> str:
    import h5py

    with h5py.File(path, "r") as handle:
        return str(handle.attrs.get("modulation", "qpsk")).lower()


def build_pool(args) -> None:
    pool = resolve(args.pool)
    modulation = getattr(args, "modulation", "qpsk")
    wanted = args.pool_scenes if args.pool_scenes is not None else args.scenes
    if pool.exists() and not args.force:
        rows = pool_rows(pool)
        if rows != wanted:
            raise SystemExit(
                f"source pool {pool} has {rows} waveforms, requested {wanted}; "
                "pass --pool-scenes to accept that capacity, choose another "
                "--pool, or add --force to rebuild"
            )
        raise SystemExit(
            f"source pool already exists: {pool}; choose a new --pool path "
            "for independent generation, or explicitly use --force to rebuild"
        )
    if pool.exists() and args.force:
        print(f"rebuilding source pool {pool} with {wanted} waveforms")
    run(
        TX / "20_build_qpsk_pool.py",
        [
            "--fresh",
            "--count",
            str(wanted),
            "--length",
            "4096",
            "--seed",
            str(args.pool_seed),
            "--modulation",
            modulation,
            "--out",
            str(resolve(args.pool)),
        ],
    )
    pool_provenance(pool)


def build_dataset(args) -> None:
    dataset = resolve(args.dataset)
    pool = resolve(args.pool)
    modulation = getattr(args, "modulation", "qpsk")
    require_pool(pool, args.scenes)
    actual_modulation = pool_modulation(pool)
    if actual_modulation != modulation:
        raise SystemExit(f"source pool modulation is {actual_modulation!r}, but --modulation requested {modulation!r}")
    source_digest = pool_provenance(pool)
    if dataset.exists() and not args.force:
        raise SystemExit(
            f"dataset already exists: {dataset}; choose a new --dataset path or explicitly use --force to regenerate"
        )
    else:
        run(
            TX / "01_generate_dataset.py",
            [
                "--clean",
                str(pool),
                "--modulation",
                modulation,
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
                *(["--source-pool-sha256", source_digest] if source_digest is not None else []),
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
            "the published contract supports exactly Rician K=0,6,12 dB; custom K values require a new contract version"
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
        "--pool",
        help="source pool path; defaults to datasets/tx_fingerprint/source_<modulation>_iq_len4096_<scenes>.h5",
    )
    parser.add_argument(
        "--pool-scenes",
        type=int,
        help=("required pool capacity; defaults to --scenes when building or reusing a pool"),
    )
    parser.add_argument("--dataset", default="datasets/tx_fingerprint/token_2048_3000scene.h5")
    parser.add_argument(
        "--modulation",
        default="qpsk",
        help="one TorchSig constellation key per dataset, for example qpsk, bpsk, 16qam",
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
    parser.add_argument(
        "--fresh",
        action="store_true",
        default=True,
        help="independent generation is always enabled; retained for CLI compatibility",
    )
    parser.add_argument("--force", action="store_true", help="overwrite existing artifacts")
    args = parser.parse_args()
    args.modulation = args.modulation.strip().lower()
    if args.pool is None:
        capacity = args.pool_scenes if args.pool_scenes is not None else args.scenes
        args.pool = f"datasets/tx_fingerprint/source_{args.modulation}_iq_len4096_{capacity}.h5"
    validate_k_dbs(args.k_dbs)
    if args.pool_scenes is not None and args.pool_scenes < args.scenes:
        raise SystemExit("--pool-scenes must be at least --scenes")

    if args.stage in ("pool", "all"):
        build_pool(args)
    if args.stage in ("dataset", "all"):
        build_dataset(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
