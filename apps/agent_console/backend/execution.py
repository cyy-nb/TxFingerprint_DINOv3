from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .chat import result_message
from .evidence import artifact_record
from .settings import Settings
from .skills_catalog import IQ_EXPORT_PAIR, PAIRED_IQ_EXPORT
from .state import RunStore, utc_now


@dataclass(frozen=True)
class CommandResult:
    exit_code: int
    duration_seconds: float
    log_path: Path


class CommandExecutor:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root

    def run(
        self,
        command: list[str],
        log_path: Path,
        on_line: Callable[[str], None] | None = None,
    ) -> CommandResult:
        started = time.perf_counter()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment["RFFI_PROJECT_ROOT"] = str(self.project_root)
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["PYTHONUNBUFFERED"] = "1"

        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            log.write("$ " + " ".join(command) + "\n")
            log.flush()
            try:
                process = subprocess.Popen(
                    command,
                    cwd=self.project_root,
                    env=environment,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
            except OSError as error:
                message = f"failed to start command: {error}"
                log.write(message + "\n")
                if on_line:
                    on_line(message)
                return CommandResult(127, round(time.perf_counter() - started, 3), log_path)

            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                if on_line:
                    on_line(line.rstrip("\r\n"))
            process.stdout.close()
            exit_code = process.wait()

        return CommandResult(exit_code, round(time.perf_counter() - started, 3), log_path)


def _arg_value(command: list[str], flag: str) -> Path | None:
    try:
        return Path(command[command.index(flag) + 1])
    except (ValueError, IndexError):
        return None


def _multi_arg_values(command: list[str], flag: str) -> list[str]:
    try:
        index = command.index(flag)
    except ValueError:
        return []
    values: list[str] = []
    for token in command[index + 1 :]:
        if token.startswith("--"):
            break
        values.append(token)
    return values


def _expected_artifacts(step: dict[str, Any]) -> tuple[list[Path], list[str]]:
    step_id = step["step_id"]
    command = step["command"]
    artifacts: list[Path] = []
    missing: list[str] = []
    if step_id == "signal_synthesis":
        for flag in ("--pool", "--dataset"):
            path = _arg_value(command, flag)
            if path:
                artifacts.append(path)
        if "--sig53-root" in command:
            pool = _arg_value(command, "--pool")
            dataset = _arg_value(command, "--dataset")
            artifacts.extend([pool.with_suffix(".json"), dataset.with_suffix(".json"),
                              dataset.parent / "sig53_provenance.csv"])
    elif step_id == "image_export":
        out_dir = _arg_value(command, "--out-dir")
        if out_dir:
            expected = max(1, len(_multi_arg_values(command, "--rows")))
            prefixes = [""]
            if str(_arg_value(command, "--condition")) == "all":
                import h5py

                dataset = _arg_value(command, "--data")
                try:
                    with h5py.File(dataset, "r") as handle:
                        conditions = {
                            value.decode() if isinstance(value, bytes) else str(value)
                            for value in handle["condition"][:]
                        }
                    prefix = str(_arg_value(command, "--prefix") or "scene")
                    prefixes = [f"{prefix}_{condition}_" for condition in sorted(conditions)]
                    if not conditions:
                        missing.append("image export input has no conditions")
                except (OSError, KeyError, TypeError):
                    missing.append("cannot verify all-condition image outputs against the input dataset")
            paired = str(_arg_value(command, "--representation")) == PAIRED_IQ_EXPORT
            directories = [out_dir / key for key in IQ_EXPORT_PAIR] if paired else [out_dir]
            file_names = []
            for directory in directories:
                previews = sorted(path for path in directory.glob("*.png") if path.is_file())
                artifacts.extend(previews)
                file_names.append({path.name for path in previews})
                for prefix in prefixes:
                    if sum(path.name.startswith(prefix) for path in previews) < expected:
                        missing.append(f"{directory}/{prefix}*.png (need at least {expected})")
            if paired:
                from PIL import Image

                for name in sorted(file_names[0] ^ file_names[1]):
                    absent = directories[1] if name in file_names[0] else directories[0]
                    missing.append(str(absent / name))
                for path in artifacts:
                    try:
                        with Image.open(path, formats=["PNG"]) as image:
                            image.verify()
                    except (OSError, SyntaxError):
                        missing.append(f"unreadable PNG: {path}")
    elif step_id == "fingerprint_detect":
        result = _arg_value(command, "--out")
        if result:
            artifacts.append(result)
    elif step_id == "report":
        out_dir = _arg_value(command, "--out-dir")
        if out_dir:
            line_chart = out_dir / "line_chart.png"
            artifacts.extend([out_dir / "report.md", out_dir / "combined.json", line_chart])
            heatmaps = sorted(path for path in out_dir.glob("*.png") if path != line_chart)
            artifacts.extend(heatmaps)
            if not heatmaps:
                missing.append(f"{out_dir}/*.png (need at least 1 heatmap)")
    return artifacts, missing


def _materialize_runtime_files(plan: dict[str, Any], run_dir: Path) -> None:
    root = run_dir.resolve()
    for raw_path, content in (plan.get("runtime_files") or {}).items():
        target = Path(raw_path).resolve()
        if root != target and root not in target.parents:
            raise ValueError(f"runtime file escapes the run root: {target}")
        if target.exists():
            raise ValueError(f"runtime file already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _write_summary(path: Path, manifest: dict[str, Any]) -> None:
    lines = [
        "# Agent Console Execution",
        "",
        f"- Status: `{manifest['status']}`",
        f"- Run ID: `{manifest['run_id']}`",
        f"- Started: `{manifest['started_at']}`",
        f"- Finished: `{manifest['finished_at']}`",
        f"- Manifest: `{manifest['manifest_path']}`",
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
            "## Interpretation Boundary",
            "",
            "This status certifies engineering execution and artifact checks only.",
            "It does not certify a positive, significant, or publication-ready result.",
            "The user interprets the scientific meaning from the generated report.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def interrupt_running_runs(store: RunStore) -> int:
    interrupted = 0
    for record in store.list_runs(limit=200):
        if record.get("status") != "running":
            continue
        run_dir = Path(record["run_dir"])
        manifest_path = run_dir / "agent_manifest.json"
        summary_path = run_dir / "execution_summary.md"
        manifest: dict[str, Any] | None = None
        if manifest_path.is_file():
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
            if isinstance(payload, dict):
                manifest = payload
        if manifest is None:
            manifest = {
                "schema_version": 1,
                "run_id": record["id"],
                "status": "running",
                "scientific_status": "not_assessed",
                "started_at": record.get("created_at"),
                "finished_at": None,
                "manifest_path": str(manifest_path),
                "plan_hash": (record.get("plan") or {}).get("plan_hash"),
                "steps": [],
                "contract_checks": {},
                "artifacts": {},
                "failure": None,
            }
        steps = manifest.get("steps") or []
        last_step = steps[-1] if steps else {}
        plan_steps = (record.get("plan") or {}).get("steps") or []
        completed = len(steps)
        next_step = plan_steps[completed] if completed < len(plan_steps) else None
        if next_step:
            interrupted_step = next_step.get("step_id")
            interrupted_log: str | None = str(run_dir / "logs" / f"{completed + 1:02d}_{interrupted_step}.log")
        else:
            interrupted_step = last_step.get("step_id")
            interrupted_log = last_step.get("log")
        manifest["status"] = "failed"
        manifest["scientific_status"] = "not_assessed"
        manifest["finished_at"] = utc_now()
        manifest["manifest_path"] = str(manifest_path)
        manifest["summary_path"] = str(summary_path)
        manifest["failure"] = {
            "step_id": interrupted_step,
            "exit_code": None,
            "log": interrupted_log,
            "message": "interrupted: the agent console restarted while this run was running",
        }
        _write_json(manifest_path, manifest)
        _write_summary(summary_path, manifest)
        store.finish_run(record["id"], "failed", manifest)
        store.add_event(record["id"], "error", "RUN interrupted: agent console restarted")
        thread_id = (record.get("plan") or {}).get("chat_thread_id")
        if thread_id:
            updated = store.get_run(record["id"])
            if updated is not None:
                store.add_chat_message(
                    thread_id,
                    "assistant",
                    "error",
                    result_message(updated),
                    record["id"],
                )
                draft = store.get_thread_draft(thread_id)
                if draft and draft.get("run_id") == record["id"]:
                    store.clear_thread_draft(thread_id)
        interrupted += 1
    return interrupted


def execute_plan(
    run_id: str,
    plan: dict[str, Any],
    store: RunStore,
    settings: Settings,
) -> dict[str, Any]:
    record = store.get_run(run_id)
    if record is None:
        raise ValueError(f"run not found: {run_id}")
    run_dir = Path(record["run_dir"])
    manifest_path = run_dir / "agent_manifest.json"
    summary_path = run_dir / "execution_summary.md"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "running",
        "scientific_status": "not_assessed",
        "started_at": utc_now(),
        "finished_at": None,
        "manifest_path": str(manifest_path),
        "plan_hash": plan.get("plan_hash"),
        "steps": [],
        "contract_checks": {},
        "artifacts": {},
        "failure": None,
    }
    if (plan.get("config") or {}).get("pool_mode") == "sig53":
        manifest["baseband_source"] = plan["config"]["source"]
    _write_json(manifest_path, manifest)
    try:
        _materialize_runtime_files(plan, run_dir)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["failure"] = {
            "step_id": "runtime_files",
            "exit_code": None,
            "log": None,
            "message": str(error),
        }
        manifest["finished_at"] = utc_now()
        manifest["summary_path"] = str(summary_path)
        _write_json(manifest_path, manifest)
        _write_summary(summary_path, manifest)
        store.finish_run(run_id, "failed", manifest)
        store.add_event(run_id, "error", f"RUN failed: {error}")
        return manifest
    executor = CommandExecutor(settings.project_root)
    all_artifacts: dict[str, dict[str, Any]] = {}

    for index, step in enumerate(plan["steps"], start=1):
        step_id = step["step_id"]
        log_path = run_dir / "logs" / f"{index:02d}_{step_id}.log"
        store.add_event(run_id, "info", f"START {step_id}")
        result = executor.run(
            step["command"],
            log_path,
            on_line=lambda line: store.add_event(run_id, "log", line[:2000]) if line.strip() else None,
        )
        artifacts, missing = _expected_artifacts(step)
        artifact_records = [artifact_record(path) for path in dict.fromkeys(artifacts)]
        missing.extend(record["path"] for record in artifact_records if not record["exists"])
        step_record = {
            "order": index,
            "step_id": step_id,
            "skill": step["skill"],
            "reason": step.get("reason"),
            "command": step["command"],
            "exit_code": result.exit_code,
            "duration_seconds": result.duration_seconds,
            "log": str(log_path),
            "artifacts": artifact_records,
            "missing_expected_artifacts": missing,
        }
        manifest["steps"].append(step_record)
        for record in artifact_records:
            all_artifacts[record["path"]] = record
        if step["skill"] == "rf-fingerprint-contracts":
            manifest["contract_checks"][step_id] = result.exit_code == 0
        _write_json(manifest_path, manifest)
        store.add_event(
            run_id,
            "info" if result.exit_code == 0 else "error",
            f"END {step_id} exit={result.exit_code} log={log_path}",
        )
        if result.exit_code != 0:
            manifest["status"] = "failed"
            manifest["failure"] = {
                "step_id": step_id,
                "exit_code": result.exit_code,
                "log": str(log_path),
                "message": "stage command failed",
            }
            break
        if missing:
            manifest["status"] = "failed"
            manifest["failure"] = {
                "step_id": step_id,
                "exit_code": result.exit_code,
                "log": str(log_path),
                "message": f"expected artifacts missing: {missing}",
            }
            break

    if manifest["status"] == "running":
        manifest["status"] = "completed"
    manifest["artifacts"] = all_artifacts
    manifest["finished_at"] = utc_now()
    manifest["summary_path"] = str(summary_path)
    _write_json(manifest_path, manifest)
    _write_summary(summary_path, manifest)
    store.finish_run(run_id, manifest["status"], manifest)
    store.add_event(run_id, "info", f"RUN {manifest['status']} manifest={manifest_path}")
    return manifest
