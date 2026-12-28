"""Validate a request plan, execution manifest, or final run checklist."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_plan import validate_plan
from evidence import SCHEMA_FILES, read_json, readable, schema_errors


def validate_checklist(data: object, check_paths: bool = False) -> list[str]:
    errors = schema_errors(data, "checklist")
    if errors:
        return errors
    status, rows = data["status"], data["steps"]
    failure = data["failure"]
    if bool(failure) != (status in {"incomplete", "blocked"}):
        errors.append("failure details must match the task status")
    if status == "completed" and any(
        row["status"] != "passed" or row["contract"]["status"] not in {"passed", "not_applicable"} for row in rows
    ):
        errors.append("completed checklist contains a command or contract that did not pass")
    if status in {"completed", "incomplete"} and not data.get("manifest_path"):
        errors.append("executed task requires a manifest path")
    if status in {"blocked", "not_started"} and any(row["status"] not in {"not_started", "skipped"} for row in rows):
        errors.append("unexecuted task contains attempted steps")
    if len({row["step_id"] for row in rows}) != len(rows):
        errors.append("duplicate step IDs")
    for row in rows:
        label = row["step_id"]
        if row["status"] == "passed" and (
            row["exit_code"] != 0
            or not row["command"]
            or not row["log"]
            or any(not artifact["readable"] for artifact in row["artifacts"])
        ):
            errors.append(f"{label}: passed step lacks successful execution and readable evidence")
        if row["status"] == "passed" and row["function"] == "contracts" and row["contract"]["status"] != "passed":
            errors.append(f"{label}: successful contract step must record its passed check")
        if row["status"] == "failed" and (not row.get("reason") or not row["command"]):
            errors.append(f"{label}: a failed step requires its command and a reason")
        if row["status"] in {"not_started", "skipped"} and any(
            row[field] is not None for field in ("command", "log", "exit_code")
        ):
            errors.append(f"{label}: an unattempted step cannot have execution evidence")
        if (
            check_paths
            and row["status"] == "passed"
            and row["log"]
            and (not Path(row["log"]).is_file() or not readable(Path(row["log"])))
        ):
            errors.append(f"{label}: unreadable log {row['log']}")
    first_failed = next((row["step_id"] for row in rows if row["status"] == "failed"), None)
    if first_failed and (not failure or failure["step_id"] != first_failed):
        errors.append("failure must identify the first failed step")
    for item in data["artifacts"]:
        if not item["readable"] or (check_paths and not readable(Path(item["path"]))):
            errors.append(f"preserved artifact is unreadable: {item['path']}")
    if check_paths:
        for path in (data["plan_path"], data.get("manifest_path")):
            if path and (not Path(path).is_file() or not readable(Path(path))):
                errors.append(f"unreadable evidence file: {path}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--kind", choices=SCHEMA_FILES, default="checklist")
    parser.add_argument("--check-paths", action="store_true", help="recheck the checklist's evidence files")
    args = parser.parse_args()
    try:
        data = read_json(args.path)
        if args.kind == "checklist":
            errors = validate_checklist(data, args.check_paths)
        elif args.kind == "plan":
            errors = validate_plan(data)
        else:
            errors = schema_errors(data, args.kind)
    except (OSError, ValueError, RuntimeError) as error:
        errors = [str(error)]
    print(
        json.dumps(
            {"passed": not errors, "failures": errors, "path": str(args.path.resolve()), "kind": args.kind},
            ensure_ascii=False,
            indent=2,
        )
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
