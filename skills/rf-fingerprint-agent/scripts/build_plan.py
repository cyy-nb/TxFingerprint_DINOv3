"""Seal a resolved request as request_plan.json, or record explicit approval."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from evidence import read_json, readable, schema_errors, utc_now, write_json

from txfpdinov3.channel_conditions import DEFAULT_K_DBS, condition_names, parse_conditions, parse_k_dbs


SCRIPTS = {
    "signal_synthesis": ("rf-signal-synthesis", ("run.py",)),
    "iq_imaging": ("rf-iq-imaging", ("render.py",)),
    "fingerprint_detect": ("rf-fingerprint-detect", ("run.py",)),
    "report": ("rf-report", ("report.py",)),
    "contracts": ("rf-fingerprint-contracts", ("validate.py",)),
}
CONDA_PYTHON = ["conda", "run", "-n", "txfp_dinov3", "python"]
OUTPUT_FLAGS = {
    "signal_synthesis": ("--pool", "--dataset"),
    "iq_imaging": ("--out-dir",),
    "fingerprint_detect": ("--cache-dir", "--checkpoint-dir", "--out"),
    "report": ("--out-dir",),
    "contracts": (),
}
ALLOWED_FLAGS = {
    "signal_synthesis": {
        "--pool",
        "--dataset",
        "--pool-scenes",
        "--scenes",
        "--modulation",
        "--length",
        "--snr-db",
        "--tau-rms-us",
        "--taps",
        "--k-dbs",
        "--pool-seed",
        "--dataset-seed",
        "--fresh",
        "--force",
        "--profile",
    },
    "iq_imaging": {
        "--data",
        "--condition",
        "--npy",
        "--length",
        "--image-size",
        "--representation",
        "--color-mode",
        "--rows",
        "--out-dir",
        "--prefix",
    },
    "fingerprint_detect": {
        "--data",
        "--cache-dir",
        "--checkpoint-dir",
        "--backbone",
        "--conditions",
        "--model-mode",
        "--formal-checkpoint-dir",
        "--image-size",
        "--batch-size",
        "--train-batch-size",
        "--epochs",
        "--token-stride",
        "--target-pfa",
        "--seed",
        "--out",
        "--overwrite",
        "--resume",
    },
    "report": {"--out-dir", "--metrics"},
    "contracts": {"--condition", "--data"},
}
PIPELINE_FUNCTIONS = {
    "signal_synthesis": "signal_synthesis",
    "validate_dataset": "contracts",
    "image_check": "iq_imaging",
    "image_export": "iq_imaging",
    "fingerprint_detect": "fingerprint_detect",
    "validate_result": "contracts",
    "report": "report",
    "validate_report": "contracts",
}


def resolved(path: str | Path, base: Path) -> Path:
    return (base / path).resolve()


def command_parts(step: dict, root: Path, pipeline: bool) -> tuple[Path, list[str]]:
    command = step["command"]
    if pipeline and Path(command[0]).resolve() == Path(sys.executable).resolve():
        index = 1
    elif command[:5] == CONDA_PYTHON:
        index = 5
    else:
        raise ValueError(f"{step['step_id']}: use the validated Python environment")
    folder, names = SCRIPTS[step["function"]]
    allowed = {root / "skills" / folder / "scripts" / name for name in names}
    if len(command) <= index or resolved(command[index], root) not in allowed:
        raise ValueError(f"{step['step_id']}: expected an existing {folder} script")
    script = resolved(command[index], root)
    if not script.is_file():
        raise ValueError(f"{step['step_id']}: missing stage script {script}")
    return script, command[index + 1 :]


def options(args: list[str], permitted: set[str]) -> dict[str, str | None]:
    flags = {}
    for index, arg in enumerate(args):
        if arg.startswith("--"):
            key, separator, value = arg.partition("=")
            if key not in permitted or key in flags:
                raise ValueError(f"unknown or repeated argument {key}")
            flags[key] = (
                value
                if separator
                else (args[index + 1] if index + 1 < len(args) and not args[index + 1].startswith("--") else None)
            )
        elif arg.startswith("-") and not re.fullmatch(r"-\d+(?:\.\d+)?", arg):
            raise ValueError(f"unsupported short argument {arg}")
    return flags


def existing_contents(run_root: Path) -> bool:
    return run_root.exists() and (
        not run_root.is_dir() or any(path.name != "request_plan.json" for path in run_root.iterdir())
    )


def inspect_plan(plan: dict, *, check_inputs: bool = True) -> list[str]:
    root = Path(plan["project_root"]).resolve()
    run_root = resolved(plan["execution"]["run_root"], root)
    if not (root / "pyproject.toml").is_file() or not run_root.is_relative_to(root) or run_root == root:
        raise ValueError("run root must be a subdirectory of a verified project checkout")
    if not Path(plan["execution"]["run_root"]).is_absolute() or (run_root.exists() and not run_root.is_dir()):
        raise ValueError("execution.run_root must be an absolute directory path")
    for role, item in plan["inputs"].items():
        if item["path"] is None:
            raise ValueError(f"{role}: missing input path")
        path = resolved(item["path"], root)
        if item["source"] == "generated":
            if not path.is_relative_to(run_root):
                raise ValueError(f"{role}: generated input escapes the run root")
            continue
        if item["source"] != "user" and not path.is_relative_to(root):
            raise ValueError(f"{role}: automatic input escapes the current project")
        if item["source"] != "user" and item["contract_status"] != "passed":
            raise ValueError(f"{role}: automatic input needs a passed contract")
        if not item["readable"] or (check_inputs and not readable(path)) or item["contract_status"] == "failed":
            raise ValueError(f"{role}: input is unreadable or failed validation")
    selected = set(plan["selected_functions"])
    pipeline = "pipeline" in selected
    steps = plan["dependencies"]
    by_id = {step["step_id"]: step for step in steps}
    used_functions = {step["function"] for step in steps}
    if len(by_id) != len(steps):
        raise ValueError("duplicate step IDs")
    if pipeline:
        if selected != {"pipeline"} or list(by_id) != list(PIPELINE_FUNCTIONS):
            raise ValueError("pipeline must use the canonical dry-run DAG")
        if any(step["function"] != PIPELINE_FUNCTIONS[step["step_id"]] for step in steps):
            raise ValueError("pipeline function does not match canonical step")
    elif used_functions - {"contracts"} != selected - {"contracts"} or (
        "contracts" in selected and "contracts" not in used_functions
    ):
        raise ValueError("planned steps must respect the selected function scope")
    settings = plan["execution"]
    reasons = set()
    if settings["preset"] == "formal":
        reasons.add("formal")
    if settings.get("high_cost") or (settings.get("scenes") or 0) >= 1000 or (settings.get("epochs") or 0) > 1:
        reasons.add("high_cost")
    if settings.get("profile"):
        reasons.add("custom_profile")
    if settings["model_mode"] == "use_formal_3000":
        reasons.add("formal_3000_model")
    if settings["overwrite"]:
        reasons.add("overwrite")
    if settings.get("reuse_run_root"):
        reasons.add("reuse_run_root")
    seen = set()
    available = {resolved(item["path"], root) for item in plan["inputs"].values() if item["source"] != "generated"}
    verified = {
        resolved(item["path"], root)
        for item in plan["inputs"].values()
        if item["source"] != "generated" and item["contract_status"] == "passed"
    }
    generated_channels = {}
    for step in steps:
        step_id, function = step["step_id"], step["function"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", step_id) or not set(step["depends_on"]) <= seen:
            raise ValueError(f"{step_id}: invalid ID or dependency order")
        seen.add(step_id)
        _, args = command_parts(step, root, pipeline)
        flags = options(args, ALLOWED_FLAGS[function])
        input_flags = ("--data", "--npy", "--backbone", "--formal-checkpoint-dir", "--checkpoint", "--profile")
        inputs = [flags[name] for name in input_flags if flags.get(name)]
        if function == "contracts":
            if len(args) < 2 or args[0] not in {"dataset", "result", "cache"} or args[1].startswith("-"):
                raise ValueError(f"{step_id}: use dataset, result, or cache and its artifact path")
            inputs.append(args[1])
        needs_contract = []
        if function == "report":
            first_flag = next((i for i, arg in enumerate(args) if arg.startswith("--")), len(args))
            inputs.extend(args[:first_flag])
            needs_contract.extend(args[:first_flag])
            if first_flag == 0:
                raise ValueError(f"{step_id}: give all report input paths before options")
        if function == "fingerprint_detect" and not flags.get("--data"):
            raise ValueError(f"{step_id}: set --data explicitly")
        if function == "iq_imaging" and not (flags.get("--data") or flags.get("--npy")):
            raise ValueError(f"{step_id}: set the imaging input explicitly")
        if function in {"iq_imaging", "fingerprint_detect"} and flags.get("--data"):
            needs_contract.append(flags["--data"])
            data_path = resolved(flags["--data"], root)
            selection = flags.get("--condition" if function == "iq_imaging" else "--conditions")
            if data_path in generated_channels and selection and selection != "all":
                missing = set(parse_conditions(selection)) - generated_channels[data_path]
                if missing:
                    raise ValueError(f"{step_id}: conditions absent from the planned dataset: {sorted(missing)}")
        for value in inputs:
            path = resolved(value, root)
            if path not in available:
                raise ValueError(f"{step_id}: input must be declared or produced by an earlier step: {value}")
        for value in needs_contract:
            if resolved(value, root) not in verified:
                raise ValueError(f"{step_id}: validate this input before use: {value}")
        if function == "contracts" and args[0] in {"dataset", "result"}:
            verified.add(resolved(args[1], root))
        outputs = {resolved(value, root) for value in step["expected_artifacts"]}
        contract_target = None
        if function == "signal_synthesis" and flags.get("--dataset"):
            contract_target = resolved(flags["--dataset"], root)
        elif function == "fingerprint_detect" and flags.get("--out"):
            contract_target = resolved(flags["--out"], root)
        elif function == "report" and flags.get("--out-dir"):
            contract_target = resolved(flags["--out-dir"], root) / "combined.json"
        for step_name in step["contract_steps"]:
            validator = by_id.get(step_name)
            if not validator or step_name in seen or validator["function"] != "contracts":
                raise ValueError(f"{step_id}: expected a later contract step, got {step_name}")
            if step_id not in validator["depends_on"]:
                raise ValueError(f"{step_name}: contract must depend on {step_id}")
            _, check_args = command_parts(validator, root, pipeline)
            expected_kind = "dataset" if function == "signal_synthesis" else "result"
            if (
                len(check_args) < 2
                or check_args[0] != expected_kind
                or contract_target not in outputs
                or resolved(check_args[1], root) != contract_target
            ):
                raise ValueError(
                    f"{step_name}: the validator must target an expected {expected_kind} artifact of {step_id}"
                )
        for artifact in outputs:
            if not artifact.is_relative_to(run_root) or artifact == run_root:
                raise ValueError(f"{step_id}: output escapes the run root: {artifact}")
        output_flags = OUTPUT_FLAGS[function]
        if function == "iq_imaging" and args[:1] == ["check"]:
            output_flags = ()
        for name in output_flags:
            value = flags.get(name)
            if not value or not resolved(value, root).is_relative_to(run_root):
                raise ValueError(f"{step_id}: set {name} to an explicit path inside the run root")
        if output_flags and not step["expected_artifacts"]:
            raise ValueError(f"{step_id}: expected artifacts are required")
        if function == "iq_imaging" and "--prefix" in flags:
            prefix = flags["--prefix"]
            if not prefix or not re.fullmatch(r"[\w.-]+", prefix):
                raise ValueError(f"{step_id}: the image prefix must be a file name prefix")
        if function in {"signal_synthesis", "fingerprint_detect", "report"} and not step["contract_steps"]:
            raise ValueError(f"{step_id}: declare the applicable output contract step")
        available.update(outputs)
        if function == "signal_synthesis":
            if args[:1] != ["all"] or "--fresh" not in flags:
                raise ValueError(f"{step_id}: use fresh independent synthesis with the all stage")
            if settings.get("reuse_run_root") or {"--force", "--resume"} & flags.keys():
                raise ValueError(f"{step_id}: signal generation requires a fresh run root")
            k_dbs = DEFAULT_K_DBS
            if "--k-dbs" in flags:
                if not flags["--k-dbs"]:
                    raise ValueError(f"{step_id}: --k-dbs requires a list of dB values")
                k_dbs = parse_k_dbs(flags["--k-dbs"])
            if "rician_k_dbs" in settings and tuple(settings["rician_k_dbs"]) != k_dbs:
                raise ValueError(f"{step_id}: the planned Rician K list must match --k-dbs")
            if k_dbs != DEFAULT_K_DBS:
                reasons.add("custom_rician_k")
            if contract_target is not None:
                generated_channels[contract_target] = set(condition_names(k_dbs))
            if max(int(flags.get("--scenes") or 3000), int(flags.get("--pool-scenes") or 0)) >= 1000:
                reasons.add("high_cost")
        if function == "fingerprint_detect":
            if args[:1] != ["all"]:
                raise ValueError(f"{step_id}: use the detection stage that writes contract-compatible results (all)")
            conditions = flags.get("--conditions")
            names = parse_conditions(conditions) if conditions and conditions != "all" else ()
            if not names or len(names) >= 5 or int(flags.get("--epochs") or 3) > 1:
                reasons.add("high_cost")
            model_mode = flags.get("--model-mode") or "train_new"
            if model_mode != settings["model_mode"]:
                raise ValueError(f"{step_id}: model mode must match the command")
        if "--profile" in flags:
            reasons.add("custom_profile")
        if {"--force", "--overwrite"} & flags.keys():
            reasons.add("overwrite")
        if "--resume" in flags:
            reasons.add("reuse_run_root")
    return sorted(reasons)


def validate_plan(plan: dict, *, check_inputs: bool = True) -> list[str]:
    errors = schema_errors(plan, "plan")
    if errors:
        return errors
    try:
        reasons = inspect_plan(plan, check_inputs=check_inputs)
    except (OSError, ValueError, RuntimeError) as error:
        return [str(error)]
    confirmation = plan["confirmation"]
    if confirmation["reasons"] != reasons or confirmation["required"] != bool(reasons):
        return ["confirmation does not match the resolved commands and execution settings"]
    if confirmation["confirmed"] != bool(confirmation["confirmed_at"]) or (
        confirmation["confirmed"] and not confirmation["required"]
    ):
        return ["confirmation has inconsistent approval fields"]
    return []


def import_pipeline(draft: dict, dry_run: dict, root: Path) -> None:
    config = dry_run["config"]
    if not config["dry_run"] or draft["selected_functions"] != ["pipeline"]:
        raise ValueError("pipeline import requires the native --dry-run output and a pipeline request")
    run = resolved(config["run_root"], root)
    draft["execution"] = {
        "preset": config["preset"],
        "run_root": str(run),
        "fresh_waveforms": config["fresh"],
        "overwrite": config["force"],
        "reuse_run_root": config["resume"],
        "model_mode": config["model_mode"],
        "scenes": config["scenes"],
        "epochs": config["epochs"],
        "conditions": config["conditions"],
        "rician_k_dbs": config.get("k_dbs", list(DEFAULT_K_DBS)),
        "profile": config["profile"],
        "modulation": config["modulation"],
    }
    artifacts = {
        "signal_synthesis": [run / "source_pool.h5", run / "dataset.h5"],
        "image_export": [run / "iq_images"],
        "fingerprint_detect": [run / "result" / "all_channels.json"],
        "report": [
            run / "report" / name
            for name in ("report.md", "combined.json", "line_chart.png", "auc_heatmap.png", "pd_heatmap.png")
        ],
    }
    checks = {
        "signal_synthesis": ["validate_dataset"],
        "fingerprint_detect": ["validate_result"],
        "report": ["validate_report"],
    }
    steps = []
    for entry in dry_run["dag"]:
        step_id = entry["step_id"]
        steps.append(
            {
                "step_id": step_id,
                "function": PIPELINE_FUNCTIONS[step_id],
                "reason": "Required by the canonical experiment pipeline",
                "depends_on": [steps[-1]["step_id"]] if steps else [],
                "command": entry["command"],
                "expected_artifacts": [str(path) for path in artifacts.get(step_id, [])],
                "contract_steps": checks.get(step_id, []),
            }
        )
    draft["dependencies"] = steps


def build_plan(draft: dict, root: Path, dry_run: dict | None = None) -> dict:
    plan = {
        **draft,
        "schema_version": 1,
        "project_root": str(root),
        "created_at": utc_now(),
        "search_scope": "current_project_only",
        "stop_on_failure": True,
    }
    plan.setdefault("inputs", {})
    if dry_run is not None:
        import_pipeline(plan, dry_run, root)
    execution = plan["execution"].copy()
    run_root = resolved(execution["run_root"], root)
    execution["run_root"] = str(run_root)
    if existing_contents(run_root):
        execution["reuse_run_root"] = True
    plan["execution"] = execution
    for step in plan["dependencies"]:
        step.setdefault("contract_steps", [])
    plan["confirmation"] = {"required": False, "reasons": [], "confirmed": False, "confirmed_at": None}
    errors = schema_errors(plan, "plan")
    if errors:
        raise ValueError("\n".join(errors))
    reasons = inspect_plan(plan)
    plan["confirmation"].update(required=bool(reasons), reasons=reasons)
    return plan


def approve(path: Path) -> dict:
    plan = read_json(path)
    errors = validate_plan(plan)
    if errors:
        raise ValueError("\n".join(errors))
    confirmation = plan["confirmation"]
    if not confirmation["required"] or confirmation["confirmed"]:
        raise ValueError("this plan does not have a pending confirmation")
    if path != Path(plan["execution"]["run_root"]) / "request_plan.json":
        raise ValueError("approve the original request_plan.json inside the run root")
    confirmation.update(confirmed=True, confirmed_at=utc_now())
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        json.dump(plan, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    try:
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=Path)
    parser.add_argument("--project-root", type=Path, default=Path(os.environ.get("RFFI_PROJECT_ROOT", ".")))
    parser.add_argument("--pipeline-dry-run", type=Path)
    parser.add_argument("--approve", action="store_true", help="record the user's explicit approval of this exact plan")
    args = parser.parse_args()
    try:
        if args.approve:
            path = args.draft.resolve()
            plan = approve(path)
        else:
            native_plan = read_json(args.pipeline_dry_run) if args.pipeline_dry_run else None
            plan = build_plan(read_json(args.draft), args.project_root.resolve(), native_plan)
            path = Path(plan["execution"]["run_root"]) / "request_plan.json"
            write_json(path, plan)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"plan_path": str(path), "confirmation": plan["confirmation"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
