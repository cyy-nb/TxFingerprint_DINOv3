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
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


CONDITIONS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")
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
    if not config.fresh:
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
    if config.fresh:
        synthesis_args.append("--fresh")
    if config.profile is not None:
        synthesis_args.extend(["--profile", str(config.profile)])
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

    detection_description = (
        "Extract frozen DINOv3 tokens, reuse the formal 3000-scene checkpoints, and score the test split."
        if config.model_mode == "use_formal_3000"
        else "Extract frozen DINOv3 tokens, train the detector, and score the test split."
    )
    first_condition = config.conditions[0]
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
            skill_command(contracts, "dataset", str(paths.dataset)),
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
                first_condition,
            ),
        ),
        Step(
            "image_export",
            "rf-iq-imaging",
            "Export three IQ previews as independent imaging evidence.",
            skill_command(
                imaging,
                "export",
                "--data",
                str(paths.dataset),
                "--condition",
                first_condition,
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
            skill_command(
                report,
                str(paths.result),
                "--out-dir",
                str(paths.report),
                "--metrics",
                "auc,pd",
            ),
        ),
        Step(
            "validate_report",
            "rf-fingerprint-contracts",
            "Validate the combined report artifact.",
            skill_command(contracts, "result", str(paths.report / "combined.json")),
        ),
    ]


def parse_conditions(value: str) -> tuple[str, ...]:
    conditions = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = [item for item in conditions if item not in CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown conditions: {unknown}")
    if not conditions:
        raise SystemExit("at least one condition is required")
    return conditions


def build_config(args) -> PipelineConfig:
    preset = PRESETS[args.preset]
    scenes = args.scenes if args.scenes is not None else preset["scenes"]
    conditions = parse_conditions(args.conditions) if args.conditions else preset["conditions"]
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
        fresh=preset["fresh"],
        modulation=modulation,
        run_root=run_root,
        profile=profile,
        force=args.force,
        resume=args.resume,
        dry_run=args.dry_run,
    )


def package_presence() -> dict[str, bool]:
    import importlib.util

    return {name: importlib.util.find_spec(name) is not None for name in REQUIRED_PACKAGES}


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
    packages = package_presence()
    missing_packages = [name for name, present in packages.items() if not present]
    backbone = ROOT / "models" / "facebook" / "dinov3-vits16-pretrain-lvd1689m"
    backbone_files = (backbone / "config.json", backbone / "model.safetensors")
    missing_backbone = [str(path) for path in backbone_files if not path.is_file()]
    if config.profile is not None and not config.profile.is_file():
        missing_scripts.append(str(config.profile))

    free_bytes = shutil.disk_usage(config.run_root.parent).free
    failures = []
    if missing_scripts:
        failures.append(f"missing required files: {missing_scripts}")
    if missing_packages:
        failures.append(f"missing package specs: {missing_packages}")
    if missing_backbone:
        failures.append(f"missing backbone files: {missing_backbone}")
    if config.preset == "formal" and free_bytes < 120 * 1024**3:
        failures.append("formal preset needs at least 120 GiB free disk space")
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
        return [paths.pool, paths.dataset]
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
            "epochs": config.epochs,
            "model_mode": config.model_mode,
            "fresh": config.fresh,
            "modulation": config.modulation,
            "profile": str(config.profile) if config.profile else None,
            "force": config.force,
            "resume": config.resume,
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
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--model-mode", choices=("train_new", "use_formal_3000"))
    parser.add_argument("--modulation")
    parser.add_argument("--profile")
    parser.add_argument("--run-root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true")
    mode.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = build_config(args)
    plan = build_plan(config)
    if config.dry_run:
        print(
            json.dumps(
                {
                    "config": {
                        **asdict(config),
                        "run_root": str(config.run_root),
                        "profile": str(config.profile) if config.profile else None,
                    },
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
                ensure_ascii=False,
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
