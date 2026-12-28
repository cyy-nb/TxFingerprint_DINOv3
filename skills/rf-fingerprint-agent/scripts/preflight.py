"""Check repository prerequisites for the unified RF fingerprint agent."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REQUIRED_RELATIVE = (
    "pyproject.toml",
    "skills/rf-fingerprint-agent/SKILL.md",
    "skills/rf-fingerprint-agent/schemas/request-plan.schema.json",
    "skills/rf-fingerprint-agent/schemas/run-checklist.schema.json",
    "skills/rf-fingerprint-agent/schemas/run-manifest.schema.json",
    "skills/rf-fingerprint-pipeline/scripts/run.py",
    "skills/rf-fingerprint-contracts/scripts/validate.py",
    "skills/rf-signal-synthesis/scripts/run.py",
    "skills/rf-iq-imaging/scripts/render.py",
    "skills/rf-fingerprint-detect/scripts/run.py",
    "skills/rf-report/scripts/report.py",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_path(root: Path, relative: str) -> dict[str, Any]:
    path = root / relative
    return {
        "name": relative,
        "path": str(path),
        "exists": path.exists(),
        "readable": path.is_file() and os.access(path, os.R_OK),
    }


def build_report(project_root: Path, run_root: Path | None, allow_existing: bool) -> dict[str, Any]:
    checks = [check_path(project_root, item) for item in REQUIRED_RELATIVE]
    python_ok = sys.version_info >= (3, 11)
    checks.append({"name": "python", "version": platform.python_version(), "passed": python_ok})
    conda = shutil.which("conda") or shutil.which("conda.exe")
    checks.append({"name": "conda", "path": conda, "passed": bool(conda)})
    if run_root is not None:
        exists = run_root.exists()
        directory = run_root.is_dir()
        empty = not exists or (directory and not any(run_root.iterdir()))
        checks.append(
            {
                "name": "run_root",
                "path": str(run_root),
                "already_exists": exists,
                "empty": empty,
                "passed": empty or (allow_existing and directory),
            }
        )
    failures: list[str] = []
    for check in checks:
        if "passed" in check and not check["passed"]:
            failures.append(f"{check['name']}: check failed")
        if "exists" in check and not check["exists"]:
            failures.append(f"{check['name']}: missing")
        if "readable" in check and check["exists"] and not check["readable"]:
            failures.append(f"{check['name']}: unreadable")
    return {
        "schema_version": 1,
        "checked_at": utc_now(),
        "project_root": str(project_root),
        "run_root": str(run_root) if run_root else None,
        "checks": checks,
        "failures": failures,
        "passed": not failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(os.environ.get("RFFI_PROJECT_ROOT", ".")))
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--allow-existing", action="store_true")
    args = parser.parse_args()
    report = build_report(
        args.project_root.resolve(), args.run_root.resolve() if args.run_root else None, args.allow_existing
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
