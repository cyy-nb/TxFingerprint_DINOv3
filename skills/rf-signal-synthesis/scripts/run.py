"""Build the transmitter fingerprint dataset: source pool -> impaired captures.

Thin orchestration over the existing experiment scripts. Scientific logic stays
in ``scripts/tx_fingerprint/20_build_qpsk_pool.py`` and
``scripts/tx_fingerprint/01_generate_dataset.py``; this wrapper only resolves
paths, checks preconditions, and validates the produced artifact.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from hashlib import file_digest, sha256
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
                *(["--dataset-conditions", args.dataset_conditions] if args.dataset_conditions is not None
                  else [f"--k-dbs={args.k_dbs}"]),
                *(["--profile", str(resolve(args.profile))] if args.profile else []),
                *(["--source-pool-sha256", source_digest] if source_digest is not None else []),
                "--seed",
                str(args.dataset_seed),
                "--out",
                str(resolve(args.dataset)),
            ],
        )
    run(VALIDATE, ["dataset", str(dataset)])


def build_from_sig53(args) -> None:
    from txfpdinov3.data.sig53_source import PROVENANCE_FILE, read_selection, write_pool, write_provenance

    pool = resolve(args.pool)
    dataset = resolve(args.dataset)
    provenance = dataset.parent / PROVENANCE_FILE
    outputs = (pool, pool.with_suffix(".json"), dataset, dataset.with_suffix(".json"), provenance)
    source_root = resolve(args.sig53_root).resolve()
    if any(path.resolve().is_relative_to(source_root) for path in outputs):
        raise SystemExit("Sig53 outputs must be outside the read-only dataset directory")
    if not args.force and any(path.exists() for path in outputs):
        raise SystemExit("Sig53 outputs already exist; use a new run directory")
    matrix, source = read_selection(
        source_root, args.scenes, args.length, args.pool_seed, getattr(args, "modulation", "qpsk"),
        indices=getattr(args, "sig53_indices", None),
    )
    if args.sig53_selection != source["selection_sha256"]:
        raise SystemExit("Sig53 source selection changed after preflight; create a new plan")
    write_pool(pool, matrix, source)
    build_dataset(args)
    write_provenance(dataset, source, provenance)
    metadata_path = dataset.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["baseband_source"] = {key: value for key, value in source.items() if key != "samples"}
    with provenance.open("rb") as stream:
        metadata["provenance"] = {
            "path": provenance.name, "rows": metadata["counts"]["captures"],
            "sha256": file_digest(stream, "sha256").hexdigest(),
        }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    from txfpdinov3.channel_conditions import parse_conditions, parse_k_dbs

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
    channel_args = parser.add_mutually_exclusive_group()
    channel_args.add_argument(
        "--k-dbs",
        default="0,6,12",
        help="distinct Rician K values in dB, e.g. --k-dbs=-3,3.5,9; default: 0,6,12",
    )
    channel_args.add_argument("--dataset-conditions", help="exact comma-separated channel conditions")
    parser.add_argument("--pool-seed", type=int, default=20261128)
    parser.add_argument("--sig53-root", help="read a local clean Sig53 LMDB instead of synthesizing baseband")
    parser.add_argument("--sig53-selection", help="SHA-256 returned by the Sig53 pipeline preflight")
    parser.add_argument("--sig53-indices", type=lambda value: tuple(map(int, value.split(","))),
                        help="comma-separated original Sig53 row indices, one per scene")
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
    try:
        if args.dataset_conditions is not None:
            parse_conditions(args.dataset_conditions)
        else:
            parse_k_dbs(args.k_dbs)
    except ValueError as error:
        parser.error(str(error))
    if args.pool_scenes is not None and args.pool_scenes < args.scenes:
        raise SystemExit("--pool-scenes must be at least --scenes")

    if args.sig53_root or args.sig53_selection or args.sig53_indices is not None:
        if not args.sig53_root or not args.sig53_selection or args.stage != "all":
            parser.error("Sig53 requires stage all, a source root, and a preflight selection hash")
        try:
            build_from_sig53(args)
        except (OSError, ValueError) as error:
            parser.exit(1, f"Sig53: {error}\n")
        return 0

    if args.stage in ("pool", "all"):
        build_pool(args)
    if args.stage in ("dataset", "all"):
        build_dataset(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
