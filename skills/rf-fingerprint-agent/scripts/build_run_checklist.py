"""Build a run checklist from the recorded execution and readable evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_plan import resolved, validate_plan
from evidence import failure_tail, plan_hash, read_json, readable, schema_errors, write_json


def failure_reason(record: dict) -> str:
    message = record.get("reason") or record.get("message")
    if isinstance(message, list):
        return "; ".join(map(str, message)) or "No failure details were recorded."
    return str(message or "The execution manifest did not record a reason.")


def artifact_evidence(record: dict, root: Path, run: Path) -> dict:
    path = resolved(record["path"], root)
    result = {
        "path": str(path),
        "readable": bool(
            record["exists"] and record.get("readable", True) and path.is_relative_to(run) and readable(path)
        ),
    }
    for key in ("size_bytes", "sha256"):
        if key in record:
            result[key] = record[key]
    return result


def convert_step(step: dict, actual: dict | None, manifest: dict, root: Path, run: Path) -> dict:
    row = {
        "step_id": step["step_id"],
        "function": step["function"],
        "status": "not_started",
        "command": None,
        "exit_code": None,
        "log": None,
        "artifacts": [],
        "contract": {
            "status": "not_run" if step["function"] == "contracts" or step["contract_steps"] else "not_applicable"
        },
    }
    if actual is None:
        return row
    row.update({key: actual.get(key) for key in ("command", "exit_code", "started_at", "finished_at")})
    log = resolved(actual["log"], root) if actual["log"] else None
    row["log"] = str(log) if log is not None else None
    row["artifacts"] = [artifact_evidence(record, root, run) for record in actual["artifacts"]]
    files = [Path(record["path"]) for record in row["artifacts"] if record["readable"]]
    missing = list(actual.get("missing_expected_artifacts", []))
    for value in step["expected_artifacts"]:
        expected = resolved(value, root)
        if not any(path == expected or path.is_relative_to(expected) for path in files):
            missing.append(str(expected))
    evidence_failure = manifest.get("failure") or {}
    reason = ""
    if evidence_failure.get("step_id") == row["step_id"]:
        reason = failure_reason(evidence_failure)
        if reason == "stage command failed" and log and log.is_relative_to(run):
            detail = failure_tail(log) if log.is_file() else ""
            if detail:
                reason += f" (exit {row['exit_code']})\n{detail}"
    if actual["command"] != step["command"]:
        reason = "Actual command differs from the sealed request plan."
    elif not reason and row["exit_code"] != 0:
        reason = (
            f"Command exited with code {row['exit_code']}."
            if row["exit_code"] is not None
            else ("No process exit code was recorded.")
        )
    elif not reason and (not log or not log.is_relative_to(run) or not log.is_file() or not readable(log)):
        reason = "The step log is missing, unreadable, or outside the run directory."
    elif not reason and (missing or any(not record["readable"] for record in row["artifacts"])):
        unreadable = [record["path"] for record in row["artifacts"] if not record["readable"]]
        reason = "Expected or recorded artifacts unavailable: " + ", ".join(dict.fromkeys(missing + unreadable))
    if step["function"] == "contracts":
        outcome = manifest["contract_checks"].get(row["step_id"])
        if not reason and outcome is not True:
            reason = "Execution evidence did not record a passed contract."
        contract_status = "not_run" if row["exit_code"] is None else "failed" if reason else "passed"
        row["contract"] = {
            "status": contract_status,
            "command": row["command"],
            "exit_code": row["exit_code"],
        }
    if reason:
        row.update(status="failed", reason=reason)
    else:
        row["status"] = "passed"
    return row


def build_checklist(plan_path: Path, manifest_path: Path | None, blocked_reason: str | None = None) -> dict:
    plan = read_json(plan_path)
    errors = validate_plan(plan, check_inputs=False)
    if errors:
        raise ValueError("\n".join(errors))
    root = Path(plan["project_root"]).resolve()
    run = Path(plan["execution"]["run_root"]).resolve()
    planned = plan["dependencies"]
    manifest = read_json(manifest_path) if manifest_path is not None else None
    if manifest is not None:
        errors = schema_errors(manifest, "manifest")
        if errors:
            raise ValueError("\n".join(errors))
        if manifest["status"] == "running":
            raise ValueError("the run is still marked running; settle the execution before issuing a final checklist")
        if (manifest.get("project_root") and resolved(manifest["project_root"], root) != root) or (
            manifest.get("run_root") and resolved(manifest["run_root"], root) != run
        ):
            raise ValueError("plan and manifest refer to different project or run directories")
        if not manifest_path.is_relative_to(run):
            raise ValueError("the manifest must be inside the planned run directory")
        if manifest.get("plan_hash") and plan_hash(plan) != manifest["plan_hash"]:
            raise ValueError("the manifest was recorded for a different request plan")
        recorded = manifest["steps"]
        if [row["step_id"] for row in recorded] != [step["step_id"] for step in planned[: len(recorded)]]:
            raise ValueError("manifest steps do not match the planned execution order")
    else:
        recorded = []
    rows = [
        convert_step(step, recorded[index] if index < len(recorded) else None, manifest or {}, root, run)
        for index, step in enumerate(planned)
    ]
    by_id = {row["step_id"]: row for row in rows}
    first_failure = next((row for row in rows if row["status"] == "failed"), None)
    if first_failure:
        failure = {key: first_failure[key] for key in ("step_id", "reason", "log", "exit_code")}
    elif manifest and manifest["status"] != "completed":
        record = manifest.get("failure") or {}
        failure = {
            "step_id": record.get("step_id", "execution"),
            "reason": failure_reason(record),
            "log": record.get("log"),
            "exit_code": record.get("exit_code"),
        }
    elif manifest and len(recorded) != len(planned):
        failure = {"step_id": planned[len(recorded)]["step_id"], "reason": "Missing planned execution record."}
    elif blocked_reason:
        failure = {"step_id": "preflight", "reason": blocked_reason}
    else:
        failure = None

    preserved = {}
    for step, row in zip(planned, rows, strict=True):
        checks = [by_id[key] for key in step["contract_steps"]]
        if checks:
            statuses = {check["contract"]["status"] for check in checks}
            status = "failed" if "failed" in statuses else "passed" if statuses == {"passed"} else "not_run"
            row["contract"] = {"status": status, "step_ids": step["contract_steps"]}
        if row["status"] == "passed" and row["contract"]["status"] in {"passed", "not_applicable"}:
            preserved.update({item["path"]: item for item in row["artifacts"]})

    if manifest:
        status = ("incomplete" if failure else "completed") if recorded else "blocked"
        if status == "blocked" and not failure:
            failure = {"step_id": "execution", "reason": "No attempted steps were recorded."}
    else:
        status = "blocked" if failure else "not_started"
    summary = {
        "completed": "All planned commands and applicable contracts passed.",
        "incomplete": "Engineering execution is incomplete.",
        "blocked": "Engineering execution was blocked.",
        "not_started": "No planned commands have run.",
    }[status]
    return {
        "schema_version": 1,
        "run_id": (manifest or {}).get("run_id", run.name),
        "status": status,
        "run_root": str(run),
        "plan_path": str(plan_path),
        "manifest_path": str(manifest_path) if manifest_path else None,
        "started_at": (manifest or {}).get("started_at"),
        "finished_at": (manifest or {}).get("finished_at"),
        "steps": rows,
        "artifacts": list(preserved.values()),
        "failure": failure,
        "summary": summary,
        "scientific_interpretation": "user_judgment",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--blocked-reason")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.manifest and args.blocked_reason:
        parser.error("provide a manifest or a blocked reason")
    try:
        checklist = build_checklist(
            args.plan.resolve(), args.manifest.resolve() if args.manifest else None, args.blocked_reason
        )
        errors = schema_errors(checklist, "checklist")
        if errors:
            raise ValueError("\n".join(errors))
        run = Path(checklist["run_root"])
        output = (args.output or run / "run_checklist.json").resolve()
        if not output.is_relative_to(run):
            raise ValueError("the checklist must be written inside the run directory")
        write_json(output, checklist)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"checklist_path": str(output), "status": checklist["status"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
