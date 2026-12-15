from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

from .evidence import check_contract
from .intent import heuristic_intent, resolve_intent
from .settings import Settings


STAGE_STEPS = {
    "signal_synthesis": ("signal_synthesis", "validate_dataset"),
    "iq_imaging": ("image_check", "image_export"),
    "fingerprint_detect": ("fingerprint_detect", "validate_result"),
    "report": ("report", "validate_report"),
}

STAGE_PREREQUISITES = {
    "signal_synthesis": (),
    "iq_imaging": ("signal_synthesis", "validate_dataset"),
    "fingerprint_detect": ("signal_synthesis", "validate_dataset"),
    "report": ("signal_synthesis", "validate_dataset", "fingerprint_detect", "validate_result"),
}

DATASET_CONDITIONS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")


class PlanningError(RuntimeError):
    pass


def seal_plan(plan: dict[str, Any]) -> dict[str, Any]:
    payload = {key: value for key, value in plan.items() if key not in {"plan_hash", "approved"}}
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    plan["plan_hash"] = hashlib.sha256(encoded).hexdigest()
    return plan


def error_plan(message: str) -> dict[str, Any]:
    return seal_plan(
        {
            "planner": "bootstrap",
            "mode": "error",
            "stage": None,
            "preset": None,
            "run_root": None,
            "config": {},
            "steps": [],
            "skipped": [],
            "contract_checks": [],
            "blockers": [message],
            "requires_approval": True,
            "executable": False,
            "notes": ["Planning failed before any experiment command was executed."],
        }
    )


def _pipeline_dry_run(project_root: Path, run_root: Path, preset: str) -> dict[str, Any]:
    runner = project_root / "skills" / "rf-fingerprint-pipeline" / "scripts" / "run.py"
    if not runner.is_file():
        raise PlanningError(f"pipeline runner not found: {runner}")
    command = [
        sys.executable,
        str(runner),
        "--preset",
        preset,
        "--run-root",
        str(run_root),
        "--dry-run",
    ]
    completed = subprocess.run(
        command,
        cwd=project_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if completed.returncode != 0:
        raise PlanningError(
            f"pipeline dry-run failed with exit code {completed.returncode}: {completed.stderr[-2000:]}"
        )
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise PlanningError(f"pipeline dry-run returned invalid JSON: {error}") from error


def _arg_value(command: list[str], flag: str) -> Path | None:
    try:
        return Path(command[command.index(flag) + 1])
    except (ValueError, IndexError):
        return None


def _set_arg(command: list[str], flag: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        if value and flag not in command:
            command.append(flag)
        return
    text = str(value)
    if flag in command:
        index = command.index(flag)
        if index + 1 < len(command) and not command[index + 1].startswith("--"):
            command[index + 1] = text
        else:
            command.insert(index + 1, text)
    else:
        command.extend([flag, text])


def _set_multi_arg(command: list[str], flag: str, values: Any) -> None:
    if values is None:
        return
    items = [str(value) for value in values]
    if not items:
        return
    if flag not in command:
        command.extend([flag, *items])
        return
    index = command.index(flag)
    end = index + 1
    while end < len(command) and not command[end].startswith("--"):
        end += 1
    command[index + 1 : end] = items


def _replace_last_arg(command: list[str], value: Any) -> None:
    if value is None:
        return
    if command:
        command[-1] = str(value)
    else:
        command.append(str(value))


def _apply_signal_options(steps: dict[str, dict[str, Any]], options: dict[str, Any], config: dict[str, Any]) -> None:
    command = steps["signal_synthesis"]["command"]
    pool_mode = options.get("pool_mode")
    if pool_mode not in {None, "fresh"}:
        raise PlanningError("已停用原始池扩展，请使用独立生成。")
    _set_arg(command, "--fresh", True)
    config["pool_mode"] = "fresh"
    config["fresh"] = True
    for flag, key in (
        ("--modulation", "modulation"),
        ("--snr-db", "snr_db"),
        ("--length", "length"),
        ("--tau-rms-us", "tau_rms_us"),
        ("--taps", "taps"),
        ("--pool-seed", "pool_seed"),
        ("--dataset-seed", "dataset_seed"),
    ):
        _set_arg(command, flag, options.get(key))
        if options.get(key) is not None:
            config[key] = options[key]
    if options.get("profile_path"):
        _set_arg(command, "--profile", options["profile_path"])
        config["profile"] = options.get("profile_id") or Path(str(options["profile_path"])).stem
        config["profile_path"] = options["profile_path"]
        config["profile_sha256"] = options.get("profile_sha256")


def _apply_iq_options(steps: dict[str, dict[str, Any]], options: dict[str, Any], config: dict[str, Any]) -> None:
    for step_id in ("image_check", "image_export"):
        command = steps[step_id]["command"]
        for flag, key in (
            ("--data", "data_path"),
            ("--condition", "condition"),
            ("--representation", "representation"),
            ("--length", "length"),
            ("--image-size", "image_size"),
        ):
            _set_arg(command, flag, options.get(key))
    export = steps["image_export"]["command"]
    _set_arg(export, "--color-mode", options.get("color_mode", "color"))
    _set_multi_arg(export, "--rows", options.get("rows"))
    _set_arg(export, "--prefix", options.get("prefix"))
    _set_arg(export, "--out-dir", options.get("out_dir"))
    config["color_mode"] = options.get("color_mode", "color")
    for key in ("data_path", "condition", "representation", "rows", "prefix", "out_dir"):
        if options.get(key) is not None:
            config["dataset" if key == "data_path" else key] = options[key]


def _apply_detect_options(steps: dict[str, dict[str, Any]], options: dict[str, Any], config: dict[str, Any]) -> None:
    command = steps["fingerprint_detect"]["command"]
    conditions = options.get("conditions")
    for flag, key in (
        ("--data", "data_path"),
        ("--cache-dir", "cache_dir"),
        ("--checkpoint-dir", "checkpoint_dir"),
        ("--model-mode", "model_mode"),
        ("--epochs", "epochs"),
        ("--target-pfa", "target_pfa"),
        ("--batch-size", "batch_size"),
        ("--train-batch-size", "train_batch_size"),
        ("--seed", "seed"),
        ("--out", "out"),
    ):
        _set_arg(command, flag, options.get(key))
    if conditions:
        _set_arg(command, "--conditions", ",".join(str(item) for item in conditions))
        config["conditions"] = list(conditions)
    for key in ("data_path", "cache_dir", "checkpoint_dir", "model_mode", "epochs", "target_pfa"):
        if options.get(key) is not None:
            config["dataset" if key == "data_path" else key] = options[key]
    if options.get("out"):
        _replace_last_arg(steps["validate_result"]["command"], options["out"])
        config["result"] = options["out"]


def _apply_report_options(steps: dict[str, dict[str, Any]], options: dict[str, Any], config: dict[str, Any]) -> None:
    command = steps["report"]["command"]
    result = options.get("result_path")
    if result is not None and len(command) > 2:
        command[2] = str(result)
    _set_arg(command, "--out-dir", options.get("out_dir"))
    metrics = options.get("metrics")
    if metrics:
        _set_arg(command, "--metrics", ",".join(str(item) for item in metrics))
        config["metrics"] = list(metrics)
    if result is not None:
        config["result"] = str(result)
    if options.get("out_dir"):
        config["out_dir"] = str(options["out_dir"])
        _replace_last_arg(
            steps["validate_report"]["command"],
            Path(str(options["out_dir"])) / "combined.json",
        )


def _dataset_conditions(path: Path) -> set[str] | None:
    try:
        import h5py

        with h5py.File(path, "r") as handle:
            if "condition" not in handle:
                return None
            return {
                value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in handle["condition"][:]
            }
    except Exception:
        return None


def _condition_blockers(path: Path, conditions: list[str] | None) -> list[str]:
    requested = [item for item in (conditions or []) if item and item != "all"]
    if not requested:
        return []
    available = _dataset_conditions(path)
    if available is None:
        return []
    missing = [item for item in requested if item not in available]
    if not missing:
        return []
    return [f"dataset has no requested condition(s): {', '.join(missing)}; available: {', '.join(sorted(available))}"]


def _step_index(dag: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {step["step_id"]: step for step in dag}


def _ordered_steps(
    dag: list[dict[str, Any]],
    selected: set[str],
    reasons: dict[str, str],
) -> list[dict[str, Any]]:
    return [
        {**step, "reason": reasons.get(step["step_id"], "prerequisite")} for step in dag if step["step_id"] in selected
    ]


def _plan_risk(
    preset: str,
    config: dict[str, Any],
    steps: list[dict[str, Any]],
) -> dict[str, Any]:
    training_reused = config.get("model_mode") == "use_formal_3000"
    if preset != "formal":
        conditions = "、".join(config.get("conditions") or ["awgn"])
        risk = {
            "level": "normal",
            "high_cost": False,
            "training_reused": training_reused,
            "notes": [
                f"smoke preset: {config.get('scenes')} scenes, "
                f"modulation={config.get('modulation', 'qpsk')}, {conditions}, "
                f"{config.get('epochs')} epoch"
            ],
        }
        if training_reused:
            risk["notes"].append("the formal 3000-sample checkpoints are reused; no detector training")
        return risk

    by_id = {step["step_id"]: step for step in steps}
    detect = by_id.get("fingerprint_detect")
    checkpoint_dir = _arg_value(detect["command"], "--checkpoint-dir") if detect else None
    cache_dir = _arg_value(detect["command"], "--cache-dir") if detect else None
    token_cache_gib = 118 if detect else 0
    return {
        "level": "high",
        "high_cost": True,
        "training_reused": training_reused,
        "scenes": config.get("scenes"),
        "modulation": config.get("modulation", "qpsk"),
        "conditions": config.get("conditions", []),
        "epochs": config.get("epochs"),
        "token_cache_estimate_gib": token_cache_gib,
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else None,
        "token_cache_dir": str(cache_dir) if cache_dir else None,
        "notes": [
            "formal full run is high cost and may take hours",
            "requires a second explicit high-cost confirmation",
            "checkpoints and token cache stay inside this run root",
        ]
        + (["the formal 3000-sample checkpoints are reused; no detector training"] if training_reused else []),
    }


def pipeline_plan(
    project_root: Path,
    run_root: Path,
    preset: str = "smoke",
    *,
    stage_params: dict[str, dict[str, Any]] | None = None,
    profile_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dry_run = _pipeline_dry_run(project_root, run_root, preset)
    steps = [{**step, "reason": "target"} for step in dry_run["dag"]]
    config = dry_run["config"]
    if stage_params is not None:
        by_id = _step_index(steps)
        signal = stage_params["signal_synthesis"]
        _set_arg(by_id["signal_synthesis"]["command"], "--scenes", signal["scenes"])
        config["scenes"] = signal["scenes"]
        _apply_signal_options(by_id, {**signal, **(profile_options or {})}, config)
        _apply_iq_options(by_id, stage_params["iq_imaging"], config)
        _apply_detect_options(by_id, stage_params["fingerprint_detect"], config)
        _apply_report_options(by_id, stage_params["report"], config)
    risk = _plan_risk(preset, config, steps)
    if stage_params is not None:
        if config["scenes"] >= 1000 or len(config["conditions"]) >= 5 or config["epochs"] > 1:
            risk.update(level="high", high_cost=True)
        risk.update(scenes=config["scenes"], conditions=config["conditions"], epochs=config["epochs"])
    blockers = []
    if stage_params is not None:
        for stage in STAGE_STEPS:
            blockers.extend(_target_blockers(stage, _step_index(steps)))
    blockers.extend(signal_pool_blockers(steps))
    return seal_plan(
        {
            "planner": "rf-fingerprint-pipeline",
            "mode": "pipeline",
            "stage": None,
            "preset": preset,
            "run_root": str(run_root),
            "config": config,
            "steps": steps,
            "risk": risk,
            "skipped": [],
            "contract_checks": [],
            "blockers": blockers,
            "requires_approval": True,
            "executable": not blockers,
            "notes": ["The fixed pipeline DAG comes directly from the pipeline skill dry-run."],
        }
    )


def _dataset_path(steps: dict[str, dict[str, Any]]) -> Path | None:
    synthesis = steps.get("signal_synthesis")
    return _arg_value(synthesis["command"], "--dataset") if synthesis else None


def _result_path(steps: dict[str, dict[str, Any]]) -> Path | None:
    detect = steps.get("fingerprint_detect")
    return _arg_value(detect["command"], "--out") if detect else None


def _target_blockers(
    stage: str,
    steps: dict[str, dict[str, Any]],
) -> list[str]:
    blockers: list[str] = []
    if stage == "signal_synthesis":
        dataset = _dataset_path(steps)
        if dataset and dataset.exists():
            blockers.append(f"target dataset already exists: {dataset}")
    elif stage == "fingerprint_detect":
        result = _result_path(steps)
        if result and result.exists():
            blockers.append(f"target result already exists: {result}")
    elif stage == "report":
        report = steps.get("report")
        out_dir = _arg_value(report["command"], "--out-dir") if report else None
        if out_dir and (out_dir / "combined.json").exists():
            blockers.append(f"target report already exists: {out_dir}")
    elif stage == "iq_imaging":
        export = steps.get("image_export")
        out_dir = _arg_value(export["command"], "--out-dir") if export else None
        if out_dir and list(out_dir.glob("*.png")):
            blockers.append(f"target imaging directory already contains PNG files: {out_dir}")
    return blockers


def signal_pool_blockers(steps: list[dict[str, Any]]) -> list[str]:
    if any(step["step_id"] == "signal_synthesis" and "--fresh" not in step["command"] for step in steps):
        return ["这份旧计划仍使用原始波形池，已停止支持；请重新生成独立信号计划。"]
    return []


def stage_plan(
    project_root: Path,
    run_root: Path,
    stage: str,
    preset: str = "smoke",
    scenes: int | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if stage not in STAGE_STEPS:
        return error_plan(f"unsupported stage: {stage}")
    if scenes is not None and stage != "signal_synthesis":
        return error_plan("a custom scene count is only supported for signal_synthesis")
    if scenes is not None and not 1 <= scenes <= 10000:
        return error_plan(f"scene count must be between 1 and 10000: {scenes}")

    resolved_options = dict(options or {})
    dry_run = deepcopy(_pipeline_dry_run(project_root, run_root, preset))
    steps = _step_index(dry_run["dag"])
    config = dict(dry_run["config"])
    if scenes is not None:
        command = steps["signal_synthesis"]["command"]
        try:
            command[command.index("--scenes") + 1] = str(scenes)
        except (ValueError, IndexError):
            return error_plan("pipeline dry-run has no --scenes argument to override")
        config["scenes"] = scenes
        config["scenes_override"] = scenes

    if stage == "signal_synthesis":
        resolved_options.setdefault("pool_mode", "fresh")
        _apply_signal_options(steps, resolved_options, config)
        config["conditions"] = list(DATASET_CONDITIONS)
    elif stage == "iq_imaging":
        _apply_iq_options(steps, resolved_options, config)
    elif stage == "fingerprint_detect":
        _apply_detect_options(steps, resolved_options, config)
    elif stage == "report":
        _apply_report_options(steps, resolved_options, config)

    selected = set(STAGE_STEPS[stage])
    reasons = {step_id: "target" for step_id in STAGE_STEPS[stage]}
    skipped: list[dict[str, str]] = []
    contract_checks: list[dict[str, Any]] = []
    blockers = _target_blockers(stage, steps)

    need_dataset = stage in {"iq_imaging", "fingerprint_detect"}

    if stage == "report":
        explicit_result = resolved_options.get("result_path")
        result = Path(str(explicit_result)) if explicit_result else _result_path(steps)
        if result and result.exists():
            check = check_contract(project_root, "result", result)
            contract_checks.append(check)
            if check["passed"]:
                for step_id in ("fingerprint_detect", "validate_result"):
                    skipped.append(
                        {
                            "step_id": step_id,
                            "reason": "existing result passed the contract",
                        }
                    )
            else:
                blockers.append(f"existing result failed the contract: {result}")
        elif explicit_result:
            blockers.append(f"specified result does not exist: {result}")
        else:
            selected.update(("fingerprint_detect", "validate_result"))
            need_dataset = True

    if need_dataset:
        explicit_dataset = resolved_options.get("data_path")
        dataset = Path(str(explicit_dataset)) if explicit_dataset else _dataset_path(steps)
        if dataset and dataset.exists():
            check = check_contract(project_root, "dataset", dataset)
            contract_checks.append(check)
            if check["passed"]:
                for step_id in ("signal_synthesis", "validate_dataset"):
                    skipped.append(
                        {
                            "step_id": step_id,
                            "reason": "existing dataset passed the contract",
                        }
                    )
                if stage == "iq_imaging":
                    requested = [resolved_options["condition"]] if resolved_options.get("condition") else None
                    blockers.extend(_condition_blockers(dataset, requested))
                elif stage == "fingerprint_detect":
                    blockers.extend(_condition_blockers(dataset, resolved_options.get("conditions")))
            else:
                blockers.append(f"existing dataset failed the contract: {dataset}")
        elif explicit_dataset:
            blockers.append(f"specified dataset does not exist: {dataset}")
        else:
            selected.update(("signal_synthesis", "validate_dataset"))

    selected_plan = _ordered_steps(dry_run["dag"], selected, reasons)
    blockers.extend(signal_pool_blockers(selected_plan))
    notes = [
        "Stage commands come from the pipeline skill dry-run.",
        "Missing upstream artifacts are added automatically.",
        "Invalid or existing target artifacts are not overwritten automatically.",
    ]
    if scenes is not None:
        notes.append(f"Custom scene count override: {scenes}.")
    if resolved_options:
        notes.append("Confirmed skill parameters were injected into the dry-run commands.")
    if resolved_options.get("profile_path"):
        notes.append(
            "The custom transmitter profile is stored as a runtime file and written only after execution is confirmed."
        )
    return seal_plan(
        {
            "planner": "rf-fingerprint-pipeline+stage",
            "mode": "stage",
            "stage": stage,
            "preset": preset,
            "run_root": str(run_root),
            "config": config,
            "steps": selected_plan,
            "risk": _plan_risk(preset, config, selected_plan),
            "skipped": skipped,
            "contract_checks": contract_checks,
            "blockers": blockers,
            "requires_approval": True,
            "executable": bool(selected_plan) and not blockers,
            "notes": notes,
        }
    )


def build_plan(
    request: str,
    project_root: Path,
    run_root: Path,
    preset: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    intent = resolve_intent(request, settings) if settings is not None else heuristic_intent(request)
    selected_preset = preset or intent.preset
    try:
        if intent.mode == "pipeline":
            plan = pipeline_plan(project_root, run_root, selected_preset)
        elif intent.mode == "stage" and intent.stage is not None:
            plan = stage_plan(
                project_root,
                run_root,
                intent.stage,
                selected_preset,
                scenes=intent.scenes,
            )
        else:
            plan = error_plan("intent is unresolved; phrase the request as a pipeline or a named stage")
        plan["intent"] = intent.as_dict()
        return seal_plan(plan)
    except (PlanningError, subprocess.SubprocessError) as error:
        plan = error_plan(str(error))
        plan["intent"] = intent.as_dict()
        return seal_plan(plan)
