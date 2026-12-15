from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


SMALL_ARTIFACT_LIMIT = 64 * 1024 * 1024


def artifact_record(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = {"path": str(path), "exists": path.exists()}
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


def check_contract(
    project_root: Path,
    artifact_kind: str,
    path: Path,
    timeout_seconds: int = 300,
) -> dict[str, Any]:
    validator = project_root / "skills" / "rf-fingerprint-contracts" / "scripts" / "validate.py"
    if not validator.is_file():
        return {
            "kind": artifact_kind,
            "path": str(path),
            "exit_code": None,
            "passed": False,
            "stdout": "",
            "stderr": f"contract validator not found: {validator}",
        }
    if not path.exists():
        return {
            "kind": artifact_kind,
            "path": str(path),
            "exit_code": None,
            "passed": False,
            "stdout": "",
            "stderr": f"artifact does not exist: {path}",
        }

    environment = os.environ.copy()
    environment["RFFI_PROJECT_ROOT"] = str(project_root)
    environment["PYTHONIOENCODING"] = "utf-8"
    try:
        completed = subprocess.run(
            [sys.executable, str(validator), artifact_kind, str(path)],
            cwd=project_root,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
        exit_code = completed.returncode
        stdout = completed.stdout
        stderr = completed.stderr
    except subprocess.TimeoutExpired as error:
        exit_code = 124
        stdout = error.stdout or ""
        stderr = f"contract check timed out after {timeout_seconds}s"

    return {
        "kind": artifact_kind,
        "path": str(path),
        "exit_code": exit_code,
        "passed": exit_code == 0,
        "stdout": stdout[-4000:],
        "stderr": stderr[-4000:],
    }
