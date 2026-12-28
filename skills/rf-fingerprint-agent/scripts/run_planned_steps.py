"""Execute a validated partial request plan and record its actual evidence."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from build_plan import existing_contents, validate_plan
from evidence import failure_tail, plan_hash, read_json, readable, schema_errors, utc_now, write_json


def update_manifest(path: Path, manifest: dict) -> None:
    """Replace only the manifest reserved by this invocation."""
    fd, name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def conda_executable() -> str:
    # A .bat wrapper would invoke cmd.exe and reinterpret the plan's arguments.
    exe = os.environ.get("CONDA_EXE") or shutil.which("conda.exe")
    if exe and Path(exe).suffix.lower() == ".exe" and Path(exe).is_file():
        return exe
    raise FileNotFoundError("The Conda executable is unavailable. Activate txfp_dinov3 and try a new run directory.")


def execute_step(step: dict, order: int, project_root: Path, run_root: Path, logs: Path) -> tuple[dict, str, bool]:
    command = step["command"]
    log_path = logs / f"{order:02d}.log"
    started_at = utc_now()
    started = perf_counter()
    exit_code, error, interrupted = None, "", False
    recorded_log = None
    environment = os.environ.copy()
    environment.update(RFFI_PROJECT_ROOT=str(project_root), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    try:
        with log_path.open("x", encoding="utf-8") as log:
            recorded_log = str(log_path)
            log.write(json.dumps(command, ensure_ascii=False) + "\n")
            log.flush()
            try:
                executable = conda_executable() if os.name == "nt" and command[0] == "conda" else None
                completed = subprocess.run(
                    command,
                    executable=executable,
                    cwd=project_root,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                exit_code = completed.returncode
            except KeyboardInterrupt:
                error, interrupted = "Command interrupted by the user.", True
            except OSError as exc:
                error = f"Could not launch the planned command: {exc}"
            if error:
                log.write(error + "\n")
    except OSError as exc:
        error = f"Could not create or write the step log: {exc}"

    artifacts = []
    for value in step["expected_artifacts"]:
        try:
            path = (project_root / value).resolve()
            within_run = path.is_relative_to(run_root)
            exists = within_run and path.exists()
            is_readable = exists and readable(path)
        except (OSError, ValueError, RuntimeError):
            exists, is_readable = False, False
        artifacts.append({"path": value, "exists": exists, "readable": is_readable})
    missing = [entry["path"] for entry in artifacts if not entry["readable"]]
    if not error and exit_code != 0:
        error = f"Command exited with code {exit_code}. See the step log."
        details = failure_tail(log_path)
        if details:
            error += "\n" + details
    if not error and missing:
        error = "Expected artifacts missing, unreadable, or outside the run directory: " + ", ".join(missing)
    result = {
        "order": order,
        "step_id": step["step_id"],
        "function": step["function"],
        "command": command,
        "cwd": str(project_root),
        "started_at": started_at,
        "finished_at": utc_now(),
        "duration_seconds": round(perf_counter() - started, 3),
        "exit_code": exit_code,
        "log": recorded_log,
        "artifacts": artifacts,
        "missing_expected_artifacts": missing,
    }
    return result, error, interrupted


def run_partial_plan(plan: dict) -> tuple[Path, int]:
    failures = validate_plan(plan)
    if failures:
        raise ValueError("Invalid request plan: " + "; ".join(failures))
    if "pipeline" in plan["selected_functions"]:
        raise ValueError("Use the existing RF fingerprint pipeline runner for a full experiment.")
    confirmation = plan["confirmation"]
    if confirmation["required"] and not confirmation.get("confirmed"):
        raise ValueError("User confirmation is required before any command can run.")

    project_root = Path(plan["project_root"]).resolve()
    run_root = (project_root / plan["execution"]["run_root"]).resolve()
    if existing_contents(run_root) and not plan["execution"].get("reuse_run_root"):
        raise ValueError("The run directory acquired other contents after planning. Use a new run directory.")
    manifest_path = run_root / "run_manifest.json"
    logs = run_root / "logs"
    if not logs.resolve().is_relative_to(run_root):
        raise ValueError(f"The log directory resolves outside the run directory: {logs}")

    manifest = {
        "schema_version": 1,
        "status": "running",
        "project_root": str(project_root),
        "run_root": str(run_root),
        "run_id": run_root.name,
        "plan_hash": plan_hash(plan),
        "preset": plan["execution"]["preset"],
        "config": plan["execution"],
        "started_at": utc_now(),
        "finished_at": None,
        "steps": [],
        "contract_checks": {},
        "artifacts": {},
        "failure": None,
    }
    failures = schema_errors(manifest, "manifest")
    if failures:
        raise ValueError("Invalid run manifest: " + "; ".join(failures))
    write_json(manifest_path, manifest)
    try:
        logs.mkdir(exist_ok=True)
        for order in range(1, len(plan["dependencies"]) + 1):
            log_path = logs / f"{order:02d}.log"
            if log_path.exists() or log_path.is_symlink():
                raise FileExistsError(f"The planned step log already exists: {log_path}")
    except OSError as exc:
        manifest.update(status="failed", finished_at=utc_now(), failure={"step_id": "preflight", "message": str(exc)})
        update_manifest(manifest_path, manifest)
        return manifest_path, 1

    interrupted = False
    for order, step in enumerate(plan["dependencies"], start=1):
        result, error, interrupted = execute_step(step, order, project_root, run_root, logs)
        manifest["steps"].append(result)
        if step["function"] == "contracts" and result["exit_code"] is not None:
            manifest["contract_checks"][step["step_id"]] = result["exit_code"] == 0
        manifest["artifacts"].update({artifact["path"]: artifact for artifact in result["artifacts"]})
        if error:
            manifest["failure"] = {
                "step_id": step["step_id"],
                "message": error,
                "log": result["log"],
                "exit_code": result["exit_code"],
            }
            break
        update_manifest(manifest_path, manifest)

    manifest.update(status="failed" if manifest["failure"] else "completed", finished_at=utc_now())
    update_manifest(manifest_path, manifest)
    code = 130 if interrupted else int(manifest["failure"] is not None)
    return manifest_path, code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    try:
        path, code = run_partial_plan(read_json(args.plan))
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(path)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
