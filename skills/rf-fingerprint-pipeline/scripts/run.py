"""Execute the fixed transmitter-fingerprint experiment DAG."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from txfpdinov3.channel_conditions import (
    DEFAULT_CONDITIONS, DEFAULT_K_DBS, condition_k_dbs, condition_names, parse_conditions, parse_k_dbs,
)


CONDITIONS = condition_names(DEFAULT_K_DBS)
PRESETS = {
    "smoke": {
        "scenes": 20,
        "conditions": ("awgn",),
        "epochs": 1,
        "model_mode": "train_new",
        "fresh": True,
        "modulation": "qpsk",
    },
    "formal": {
        "scenes": 3000,
        "conditions": CONDITIONS,
        "epochs": 3,
        "model_mode": "train_new",
        "fresh": True,
        "modulation": "qpsk",
    },
}
REQUIRED_PACKAGES = ("numpy", "h5py", "torch", "sklearn", "matplotlib", "torchsig")
SMALL_ARTIFACT_LIMIT = 64 * 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def project_root() -> Path:
    override = os.environ.get("RFFI_PROJECT_ROOT")
    if override:
        return Path(override).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "scripts" / "tx_fingerprint").is_dir():
            return parent
    return Path.cwd().resolve()


ROOT = project_root()
SKILLS = ROOT / "skills"


@dataclass(frozen=True)
class PipelineConfig:
    preset: str
    scenes: int
    conditions: tuple[str, ...]
    epochs: int
    fresh: bool
    modulation: str
    run_root: Path
    profile: Path | None
    force: bool
    resume: bool
    dry_run: bool
    model_mode: str = "train_new"
    sig53_root: str | None = None
    sig53_selection: str | None = None
    sig53_indices: tuple[int, ...] | None = None
    sig53_length: int = 2048
    pool_seed: int = 20261128
    k_dbs: tuple[float, ...] = DEFAULT_K_DBS
    dataset_conditions: tuple[str, ...] | None = None

    @property
    def generated_conditions(self) -> tuple[str, ...]:
        return self.dataset_conditions or condition_names(self.k_dbs)


@dataclass(frozen=True)
class Step:
    step_id: str
    skill: str
    description: str
    command: list[str]


@dataclass(frozen=True)
class Paths:
    pool: Path
    dataset: Path
    images: Path
    cache: Path
    checkpoints: Path
    result: Path
    report: Path
    logs: Path
    manifest: Path
    execution_summary: Path


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def paths_for(config: PipelineConfig) -> Paths:
    root = config.run_root
    return Paths(
        pool=root / "source_pool.h5",
        dataset=root / "dataset.h5",
        images=root / "iq_images",
        cache=root / "token_cache",
        checkpoints=root / "checkpoints",
        result=root / "result" / "all_channels.json",
        report=root / "report",
        logs=root / "logs",
        manifest=root / "run_manifest.json",
        execution_summary=root / "execution_summary.md",
    )


def script(name: str, relative: str) -> Path:
    return SKILLS / name / "scripts" / relative


def skill_command(path: Path, *args: str) -> list[str]:
    return [sys.executable, str(path), *map(str, args)]


def build_plan(config: PipelineConfig) -> list[Step]:
    if not config.fresh and not config.sig53_root:
        raise ValueError("Only independent source generation is supported; fresh must be true.")
    paths = paths_for(config)
    synth = script("rf-signal-synthesis", "run.py")
    contracts = script("rf-fingerprint-contracts", "validate.py")
    imaging = script("rf-iq-imaging", "render.py")
    detect = script("rf-fingerprint-detect", "run.py")
    report = script("rf-report", "report.py")

    synthesis_args = [
        "all",
        "--scenes",
        str(config.scenes),
        "--pool",
        str(paths.pool),
        "--dataset",
        str(paths.dataset),
        "--modulation",
        config.modulation,
    ]
    dataset_validation = ["dataset", str(paths.dataset)]
    if config.sig53_root:
        synthesis_args.extend([
            "--sig53-root", config.sig53_root, "--pool-seed", str(config.pool_seed),
            "--length", str(config.sig53_length),
        ])
        if config.sig53_indices is not None:
            synthesis_args.extend(["--sig53-indices", ",".join(map(str, config.sig53_indices))])
        if config.sig53_selection:
            synthesis_args.extend(["--sig53-selection", config.sig53_selection])
            dataset_validation.extend([
                "--sig53-pool", str(paths.pool), "--sig53-selection", config.sig53_selection,
            ])
    elif config.fresh:
        synthesis_args.append("--fresh")
        if config.pool_seed != 20261128:
            synthesis_args.extend(["--pool-seed", str(config.pool_seed)])
    if config.profile is not None:
        synthesis_args.extend(["--profile", str(config.profile)])
    if config.dataset_conditions is not None:
        synthesis_args.extend(["--dataset-conditions", ",".join(config.dataset_conditions)])
    elif config.k_dbs != DEFAULT_K_DBS:
        synthesis_args.append("--k-dbs=" + ",".join(map(str, config.k_dbs)))
    if config.force:
        synthesis_args.append("--force")

    detection_args = [
        "all",
        "--data",
        str(paths.dataset),
        "--cache-dir",
        str(paths.cache),
        "--checkpoint-dir",
        str(paths.checkpoints),
        "--conditions",
        ",".join(config.conditions),
        "--model-mode",
        config.model_mode,
        "--epochs",
        str(config.epochs),
        "--out",
        str(paths.result),
    ]
    if config.force:
        detection_args.append("--overwrite")
    if config.resume:
        detection_args.append("--resume")
    report_args = [str(paths.result), "--out-dir", str(paths.report), "--metrics", "auc,pd"]
    if config.sig53_root:
        report_args.extend(["--sig53-dataset-metadata", str(paths.dataset.with_suffix(".json"))])

    detection_description = (
        "Extract frozen DINOv3 tokens, reuse the formal 3000-scene checkpoints, and score the test split."
        if config.model_mode == "use_formal_3000"
        else "Extract frozen DINOv3 tokens, train the detector, and score the test split."
    )
    image_condition = "all" if config.generated_conditions != DEFAULT_CONDITIONS else config.conditions[0]
    return [
        Step(
            "signal_synthesis",
            "rf-signal-synthesis",
            "Generate the paired IQ dataset and validate it at the stage boundary.",
            skill_command(synth, *synthesis_args),
        ),
        Step(
            "validate_dataset",
            "rf-fingerprint-contracts",
            "Revalidate the dataset before imaging and detection consume it.",
            skill_command(contracts, *dataset_validation),
        ),
        Step(
            "image_check",
            "rf-iq-imaging",
            "Verify deterministic fixed-scale image rendering.",
            skill_command(
                imaging,
                "check",
                "--data",
                str(paths.dataset),
                "--condition",
                image_condition,
            ),
        ),
        Step(
            "image_export",
            "rf-iq-imaging",
            "Export three IQ previews per selected imaging condition.",
            skill_command(
                imaging,
                "export",
                "--data",
                str(paths.dataset),
                "--condition",
                image_condition,
                "--rows",
                "0",
                "1",
                "2",
                "--out-dir",
                str(paths.images),
            ),
        ),
        Step(
            "fingerprint_detect",
            "rf-fingerprint-detect",
            detection_description,
            skill_command(detect, *detection_args),
        ),
        Step(
            "validate_result",
            "rf-fingerprint-contracts",
            "Validate per-condition metrics before reporting.",
            skill_command(contracts, "result", str(paths.result)),
        ),
        Step(
            "report",
            "rf-report",
            "Render markdown tables, combined JSON, and heatmaps.",
            skill_command(report, *report_args),
        ),
        Step(
            "validate_report",
            "rf-fingerprint-contracts",
            "Validate the combined report artifact.",
            skill_command(contracts, "result", str(paths.report / "combined.json")),
        ),
    ]


def build_config(args) -> PipelineConfig:
    preset = PRESETS[args.preset]
    scenes = args.scenes if args.scenes is not None else preset["scenes"]
    dataset_conditions = getattr(args, "dataset_conditions", None)
    if dataset_conditions is not None:
        dataset_conditions = parse_conditions(dataset_conditions)
        available = dataset_conditions
        k_dbs = condition_k_dbs(available)
    else:
        k_dbs = parse_k_dbs(args.k_dbs) if args.k_dbs is not None else DEFAULT_K_DBS
        available = condition_names(k_dbs)
    if args.conditions == "all" or (args.conditions is None and available != DEFAULT_CONDITIONS):
        conditions = available
    else:
        conditions = parse_conditions(args.conditions) if args.conditions is not None else preset["conditions"]
    missing = set(conditions).difference(available)
    if missing:
        raise ValueError(f"detection conditions absent from the planned dataset: {sorted(missing)}")
    epochs = args.epochs if args.epochs is not None else preset["epochs"]
    model_mode = args.model_mode or preset["model_mode"]
    run_root = (
        resolve_path(args.run_root)
        if args.run_root
        else ROOT / "output" / "codex_pipeline" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.preset}"
    )
    profile = resolve_path(args.profile) if args.profile else None
    modulation = (args.modulation or preset["modulation"]).strip().lower()
    return PipelineConfig(
        preset=args.preset,
        scenes=scenes,
        conditions=conditions,
        epochs=epochs,
        model_mode=model_mode,
        fresh=preset["fresh"] and not args.sig53_root,
        modulation=modulation,
        run_root=run_root,
        profile=profile,
        force=args.force,
        resume=args.resume,
        dry_run=args.dry_run,
        sig53_root=str(resolve_path(args.sig53_root)) if args.sig53_root else None,
        sig53_selection=args.sig53_selection,
        sig53_indices=getattr(args, "sig53_indices", None),
        sig53_length=getattr(args, "sig53_length", None) or 2048,
        pool_seed=args.pool_seed,
        k_dbs=k_dbs,
        dataset_conditions=dataset_conditions,
    )


def package_presence(*, sig53: bool = False) -> dict[str, bool]:
    import importlib.util

    packages = tuple("lmdb" if sig53 and name == "torchsig" else name for name in REQUIRED_PACKAGES)
    return {name: importlib.util.find_spec(name) is not None for name in packages}


def preflight(config: PipelineConfig) -> dict:
    paths = paths_for(config)
    required_scripts = [
        script("rf-signal-synthesis", "run.py"),
        script("rf-fingerprint-contracts", "validate.py"),
        script("rf-iq-imaging", "render.py"),
        script("rf-fingerprint-detect", "run.py"),
        script("rf-report", "report.py"),
    ]
    missing_scripts = [str(path) for path in required_scripts if not path.is_file()]
    packages = package_presence(sig53=bool(config.sig53_root))
    missing_packages = [name for name, present in packages.items() if not present]
    backbone = ROOT / "models" / "facebook" / "dinov3-vits16-pretrain-lvd1689m"
    backbone_files = (backbone / "config.json", backbone / "model.safetensors")
    missing_backbone = [str(path) for path in backbone_files if not path.is_file()]
    if config.profile is not None and not config.profile.is_file():
        missing_scripts.append(str(config.profile))

    output_parent = next(parent for parent in config.run_root.parents if parent.is_dir())
    free_bytes = shutil.disk_usage(output_parent).free
    failures = []
    if missing_scripts:
        failures.append(f"missing required files: {missing_scripts}")
    if missing_packages:
        failures.append(f"missing package specs: {missing_packages}")
    if missing_backbone:
        failures.append(f"missing backbone files: {missing_backbone}")
    if config.preset == "formal" and free_bytes < 120 * 1024**3:
        failures.append("formal preset needs at least 120 GiB free disk space")
    if config.generated_conditions != DEFAULT_CONDITIONS or (config.sig53_root and config.preset != "formal"):
        token_bytes = config.scenes * len(config.conditions) * 7 * 2 * 784 * 384 * 2
        iq_bytes = config.scenes * len(config.generated_conditions) * 7 * 2048 * 8
        if free_bytes < token_bytes + iq_bytes:
            failures.append("insufficient disk space for the IQ dataset and token cache")
    if config.model_mode == "use_formal_3000":
        checkpoint_root = ROOT / "work" / "tx_fingerprint" / "token_checkpoints"
        missing_checkpoints = [
            str(checkpoint_root / f"{condition}.pt")
            for condition in config.conditions
            if not (checkpoint_root / f"{condition}.pt").is_file()
        ]
        if missing_checkpoints:
            failures.append(f"missing formal checkpoints: {missing_checkpoints}")

    return {
        "python": sys.executable,
        "platform": platform.platform(),
        "project_root": str(ROOT),
        "packages_present": packages,
        "backbone_files_present": not missing_backbone,
        "free_disk_gib": round(free_bytes / 1024**3, 2),
        "paths": {key: str(value) for key, value in asdict(paths).items()},
        "failures": failures,
        "passed": not failures,
    }


def artifact_record(path: Path) -> dict:
    record = {"path": str(path), "exists": path.exists()}
    if not path.is_file():
        return record
    stat = path.stat()
    record.update({"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    if stat.st_size <= SMALL_ARTIFACT_LIMIT:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        record["sha256"] = digest.hexdigest()
    else:
        record["sha256"] = None
        record["sha256_note"] = "skipped for artifact larger than 64 MiB"
    return record


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def stream_command(command: list[str], log_path: Path) -> int:
    environment = os.environ.copy()
    environment["RFFI_PROJECT_ROOT"] = str(ROOT)
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUNBUFFERED"] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return process.wait()


def expected_artifacts(step: Step, paths: Paths) -> list[Path]:
    if step.step_id == "signal_synthesis":
        artifacts = [paths.pool, paths.dataset]
        if "--sig53-root" in step.command:
            artifacts.extend([paths.pool.with_suffix(".json"), paths.dataset.with_suffix(".json"),
                              paths.dataset.parent / "sig53_provenance.csv"])
        return artifacts
    if step.step_id == "image_export":
        return sorted(paths.images.glob("*.png"))
    if step.step_id == "fingerprint_detect":
        return [paths.result]
    if step.step_id == "report":
        return [
            paths.report / "report.md",
            paths.report / "combined.json",
            *sorted(paths.report.glob("*.png")),
        ]
    return []


def run_pipeline(config: PipelineConfig, plan: list[Step]) -> dict:
    paths = paths_for(config)
    if paths.manifest.exists() and not (config.force or config.resume):
        raise SystemExit(f"run manifest already exists at {paths.manifest}; use a new --run-root, --resume, or --force")
    paths.logs.mkdir(parents=True, exist_ok=True)
    check = preflight(config)
    manifest = {
        "schema_version": 1,
        "status": "running",
        "preset": config.preset,
        "started_at": utc_now(),
        "finished_at": None,
        "project_root": str(ROOT),
        "run_root": str(config.run_root),
        "config": {
            "scenes": config.scenes,
            "conditions": list(config.conditions),
            "k_dbs": list(config.k_dbs),
            "dataset_conditions": list(config.generated_conditions),
            "epochs": config.epochs,
            "model_mode": config.model_mode,
            "fresh": config.fresh,
            "modulation": config.modulation,
            "profile": str(config.profile) if config.profile else None,
            "force": config.force,
            "resume": config.resume,
            "sig53_root": config.sig53_root,
            "sig53_selection": config.sig53_selection,
        },
        "preflight": check,
        "dag": [
            {
                "order": index,
                "step_id": step.step_id,
                "skill": step.skill,
                "description": step.description,
            }
            for index, step in enumerate(plan, start=1)
        ],
        "steps": [],
        "contract_checks": {},
        "artifacts": {},
        "failure": None,
    }
    write_json(paths.manifest, manifest)
    if not check["passed"]:
        manifest["status"] = "failed"
        manifest["failure"] = {"step_id": "preflight", "message": check["failures"]}
        manifest["finished_at"] = utc_now()
        write_json(paths.manifest, manifest)
        return manifest

    for index, step in enumerate(plan, start=1):
        log_path = paths.logs / f"{index:02d}_{step.step_id}.log"
        started_at = utc_now()
        started = time.perf_counter()
        print(f"\n=== [{index}/{len(plan)}] {step.step_id} ===", flush=True)
        exit_code = stream_command(step.command, log_path)
        elapsed = time.perf_counter() - started
        artifacts = [artifact_record(path) for path in expected_artifacts(step, paths)]
        missing = [item["path"] for item in artifacts if not item["exists"]]
        if step.step_id == "image_export" and len(artifacts) < 3:
            missing.append(f"{paths.images}/*.png (need at least 3)")
        if step.step_id == "report" and not list(paths.report.glob("*.png")):
            missing.append(f"{paths.report}/*.png (need at least 1 heatmap)")
        step_record = {
            "order": index,
            "step_id": step.step_id,
            "skill": step.skill,
            "command": step.command,
            "started_at": started_at,
            "finished_at": utc_now(),
            "duration_seconds": round(elapsed, 3),
            "exit_code": exit_code,
            "log": str(log_path),
            "artifacts": artifacts,
            "missing_expected_artifacts": missing,
        }
        manifest["steps"].append(step_record)
        if step.skill == "rf-fingerprint-contracts":
            manifest["contract_checks"][step.step_id] = exit_code == 0
        write_json(paths.manifest, manifest)
        if exit_code != 0:
            manifest["status"] = "failed"
            manifest["failure"] = {
                "step_id": step.step_id,
                "exit_code": exit_code,
                "log": str(log_path),
                "message": "stage command failed",
            }
            manifest["finished_at"] = utc_now()
            write_json(paths.manifest, manifest)
            return manifest
        if missing:
            manifest["status"] = "failed"
            manifest["failure"] = {
                "step_id": step.step_id,
                "exit_code": exit_code,
                "log": str(log_path),
                "message": f"expected artifacts missing: {missing}",
            }
            manifest["finished_at"] = utc_now()
            write_json(paths.manifest, manifest)
            return manifest

    final_paths = [
        paths.dataset,
        paths.result,
        paths.report / "report.md",
        paths.report / "combined.json",
        *sorted(paths.images.glob("*.png")),
        *sorted(paths.report.glob("*.png")),
    ]
    manifest["artifacts"] = {str(path): artifact_record(path) for path in dict.fromkeys(final_paths)}
    all_contracts_passed = all(manifest["contract_checks"].values()) and len(manifest["contract_checks"]) == 3
    all_present = all(record["exists"] for record in manifest["artifacts"].values())
    enough_images = len(list(paths.images.glob("*.png"))) >= 3
    enough_heatmaps = len(list(paths.report.glob("*.png"))) >= 1
    if not all_contracts_passed or not all_present or not enough_images or not enough_heatmaps:
        manifest["status"] = "failed"
        manifest["failure"] = {
            "step_id": "final_verification",
            "message": "artifact or contract verification failed",
            "all_contracts_passed": all_contracts_passed,
            "all_artifacts_present": all_present,
            "image_previews_at_least_three": enough_images,
            "report_heatmaps_at_least_one": enough_heatmaps,
        }
    else:
        manifest["status"] = "completed"
    manifest["finished_at"] = utc_now()
    write_json(paths.manifest, manifest)
    return manifest


def write_execution_summary(config: PipelineConfig, manifest: dict) -> None:
    paths = paths_for(config)
    lines = [
        "# RF Fingerprint Pipeline Execution",
        "",
        f"- Status: `{manifest['status']}`",
        f"- Preset: `{config.preset}`",
        f"- Run root: `{config.run_root}`",
        f"- Started: `{manifest['started_at']}`",
        f"- Finished: `{manifest['finished_at']}`",
        f"- Manifest: `{paths.manifest}`",
        "",
        "## Engineering Evidence",
        "",
        "| Step | Skill | Exit | Duration (s) | Log |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for step in manifest["steps"]:
        lines.append(
            f"| `{step['step_id']}` | `{step['skill']}` | {step['exit_code']} | "
            f"{step['duration_seconds']} | `{step['log']}` |"
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "| Artifact | Exists | Size (bytes) | SHA-256 |",
            "| --- | --- | ---: | --- |",
        ]
    )
    for path, record in manifest["artifacts"].items():
        digest = record.get("sha256") or record.get("sha256_note", "")
        lines.append(f"| `{path}` | {record['exists']} | {record.get('size_bytes', '')} | {digest} |")
    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "This status certifies only that the fixed engineering DAG completed and",
            "that its artifacts passed the recorded checks. It does not certify that",
            "the experimental result is positive, significant, or suitable for a paper.",
            "The user makes the scientific judgment from `report/report.md`.",
            "",
        ]
    )
    paths.execution_summary.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="smoke")
    parser.add_argument("--scenes", type=int)
    parser.add_argument("--conditions")
    channel_args = parser.add_mutually_exclusive_group()
    channel_args.add_argument("--k-dbs", help="Rician K values in dB, e.g. --k-dbs=-3,3.5,9; default: 0,6,12")
    channel_args.add_argument("--dataset-conditions", help="exact comma-separated generated channel conditions")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--model-mode", choices=("train_new", "use_formal_3000"))
    parser.add_argument("--modulation")
    parser.add_argument("--profile")
    parser.add_argument("--sig53-root", help="use local clean Sig53 IQ as the baseband source")
    parser.add_argument("--sig53-selection", help="approve the source hash printed by --dry-run")
    parser.add_argument("--sig53-length", type=int, help="IQ length for the Sig53 synthesis stage")
    parser.add_argument("--sig53-indices", type=lambda value: tuple(map(int, value.split(","))),
                        help="comma-separated original Sig53 row indices, one per scene")
    parser.add_argument("--pool-seed", type=int, default=20261128)
    parser.add_argument("--run-root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true")
    mode.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.sig53_length is not None and (not args.sig53_root or not args.dry_run):
        parser.error("--sig53-length is only available for Sig53 stage planning with --dry-run")

    try:
        config = build_config(args)
    except ValueError as error:
        parser.error(str(error))
    source = None
    blockers = []
    if config.sig53_root:
        check = preflight(config)
        blockers.extend(check["failures"])
        if config.run_root.resolve().is_relative_to(Path(config.sig53_root).resolve()):
            blockers.append("Sig53 outputs must be outside the read-only dataset directory")
        if not check["packages_present"]["lmdb"]:
            blockers.append("Sig53 preflight requires the lmdb package")
        else:
            try:
                from txfpdinov3.data.sig53_source import read_selection

                _, selection = read_selection(
                    Path(config.sig53_root), config.scenes, config.sig53_length, config.pool_seed, config.modulation,
                    indices=config.sig53_indices,
                )
                source = {key: value for key, value in selection.items() if key != "samples"}
                source["modulation"] = config.modulation
            except (ImportError, OSError, ValueError) as error:
                blockers.append(str(error))
        selected_hash = source["selection_sha256"] if source else None
        if not config.dry_run and (not selected_hash or args.sig53_selection != selected_hash):
            blockers.append("Sig53 execution requires the current preflight selection hash")
        config = replace(config, sig53_selection=selected_hash)
        if not config.dry_run and blockers:
            parser.exit(1, "\n".join(blockers) + "\n")
    elif config.sig53_selection or config.sig53_indices is not None:
        parser.error("--sig53-selection and --sig53-indices require --sig53-root")
    plan = build_plan(config)
    if config.dry_run:
        print(
            json.dumps(
                {
                    "config": {
                        **asdict(config),
                        "dataset_conditions": list(config.generated_conditions),
                        "run_root": str(config.run_root),
                        "profile": str(config.profile) if config.profile else None,
                    },
                    **({"source": source, "preflight": check, "blockers": blockers} if config.sig53_root else {}),
                    "dag": [
                        {
                            "order": index,
                            "step_id": step.step_id,
                            "skill": step.skill,
                            "command": step.command,
                        }
                        for index, step in enumerate(plan, start=1)
                    ],
                },
                indent=2,
                ensure_ascii=True,
            )
        )
        return 0

    config.run_root.mkdir(parents=True, exist_ok=True)
    manifest = run_pipeline(config, plan)
    write_execution_summary(config, manifest)
    if manifest["status"] != "completed":
        return 1
    print(f"\nPIPELINE COMPLETED: {paths_for(config).manifest}")
    print(f"EXECUTION SUMMARY: {paths_for(config).execution_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
