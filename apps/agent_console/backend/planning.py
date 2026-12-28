from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

from txfpdinov3.channel_conditions import DEFAULT_CONDITIONS, ordered_conditions

from .evidence import check_contract
from .intent import heuristic_intent, resolve_intent
from .settings import Settings
from .skills_catalog import IQ_EXPORT_PAIR, PAIRED_IQ_EXPORT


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


def requests_sig53(request: str) -> bool:
    return bool(re.search(r"(?<![a-z0-9])(?:torch[\s_-]?)?sig[\s_-]?53(?![a-z0-9])", request, re.IGNORECASE))


def requests_all_sig53_modulations(request: str) -> bool:
    scope = re.search(r"(?:全(?:部|量)|所有)\s*(?:(?:53|五十三)\s*种\s*)?调制|(?:53|五十三)\s*种\s*调制", request)
    if scope is None:
        return False
    if re.search(r"(?:不用|不要|无需|不必|不是|并非|不想|别)\s*(?:把|用|使用|跑|做|选|生成)?\s*$", request[:scope.start()]):
        return False
    if re.search(r"(?:生成|制定|建立|创建|给出|安排|列出).{0,10}计划|只做计划|只规划", request):
        return True
    return not re.search(r"多少|几种|有哪些|哪几种|是否|能否|能不能|支持吗|(?:可以|支持).{0,16}[吗？?]|列出|清单", request)


def sig53_inventory(project_root: Path) -> dict[str, Any]:
    try:
        from txfpdinov3.data.sig53_source import read_inventory

        return read_inventory(project_root / "datasets" / "sig53")
    except (ImportError, OSError, ValueError) as error:
        return {"error": str(error), "class_counts": {}}


def sig53_sampling_params(request: str) -> dict[str, Any]:
    text = request.lower()
    indices = re.search(r"(?:样本索引|索引|indices|index)\s*[=:：]?\s*(\d+(?:\s*[,，、]\s*\d+)*)", text)
    if indices:
        values = [int(index) for index in re.findall(r"\d+", indices[1])]
        return {"sig53_indices": values, "scenes": len(values)}
    count = re.search(r"每(?:种|类)(?:调制(?:方式)?)?\s*(?:各|选取|选|取|抽取|抽|用)?\s*(\d+)\s*(?:条|个)", text)
    if count is None:
        count = re.search(r"(?<![\d.])([0-9]+)\s*(?:条|个)\s*(?:[a-z0-9_-]+\s*)?(?:样本|场景|基带|信号|iq)", text)
    return {"scenes": int(count[1])} if count else {}


def sig53_request_params(request: str, inventory: dict[str, Any]) -> dict[str, Any]:
    text = request.lower()
    classes = inventory["class_counts"]
    explicit = re.search(r"(?:调制(?:方式)?|modulation)\s*[=:：]\s*([a-z0-9][a-z0-9_-]*)", text)
    mentioned = re.findall(r"[a-z0-9]+(?:[_-][a-z0-9]+)*", text)
    choices = list(dict.fromkeys(name for name in mentioned if name in classes))
    if len(choices) > 1 and explicit is None:
        raise ValueError("每次指纹实验使用一种调制，请指定本次要选的 Sig53 调制。")
    selected = explicit[1] if explicit else (choices[0] if choices else None)
    params = {"pool_mode": "sig53", "modulation": selected or (
        "qpsk" if "qpsk" in classes else next(iter(classes), "qpsk")
    ), **sig53_sampling_params(text)}
    if params.get("sig53_indices") and selected is None and inventory.get("root"):
        from txfpdinov3.data.sig53_source import read_sample

        try:
            sample, _ = read_sample(Path(inventory["root"]), params["sig53_indices"][0])
        except (OSError, IndexError) as error:
            raise ValueError(str(error)) from error
        params["modulation"] = sample["modulation"]
    return params


def _pipeline_dry_run(
    project_root: Path, run_root: Path, preset: str, *, options: list[str] | None = None,
) -> dict[str, Any]:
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
        *(options or []),
    ]
    timeout = 60
    if options and "--sig53-root" in options:
        scenes = int(options[options.index("--scenes") + 1]) if "--scenes" in options else 20
        timeout = max(120, min(3600, 60 + 2 * scenes))
    completed = subprocess.run(
        command,
        cwd=project_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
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
    representation = options.get("representation")
    for step_id in ("image_check", "image_export"):
        command = steps[step_id]["command"]
        for flag, key in (
            ("--data", "data_path"),
            ("--condition", "condition"),
            ("--length", "length"),
            ("--image-size", "image_size"),
        ):
            _set_arg(command, flag, options.get(key))
        if representation != PAIRED_IQ_EXPORT or step_id == "image_export":
            _set_arg(command, "--representation", representation)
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


def dataset_conditions(path: Path) -> set[str] | None:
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
    available = dataset_conditions(path)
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


def _sig53_dry_run(
    project_root: Path, run_root: Path, preset: str, signal: dict[str, Any], detect: dict[str, Any],
) -> dict[str, Any]:
    options = ["--sig53-root", str(project_root / "datasets" / "sig53")]
    if signal.get("sig53_indices") is not None:
        options.extend(["--sig53-indices", ",".join(map(str, signal["sig53_indices"]))])
    if (generated := signal.get("dataset_conditions")) and tuple(generated) != DEFAULT_CONDITIONS:
        options.extend(["--dataset-conditions", ",".join(generated)])
    for flag, value in (
        ("--scenes", signal.get("scenes")), ("--modulation", signal.get("modulation")),
        ("--pool-seed", signal.get("pool_seed")), ("--sig53-length", signal.get("length")),
        ("--epochs", detect.get("epochs")), ("--model-mode", detect.get("model_mode")),
        ("--conditions", ",".join(detect.get("conditions") or ())),
    ):
        if value is not None and value != "":
            options.extend([flag, str(value)])
    return _pipeline_dry_run(project_root, run_root, preset, options=options)


def _apply_sig53_source(config: dict[str, Any], dry_run: dict[str, Any]) -> None:
    config.update(
        pool_mode="sig53", sig53_root=dry_run["config"]["sig53_root"], source=dry_run.get("source"),
        sig53_selection=dry_run["config"]["sig53_selection"], free_disk_gib=dry_run["preflight"]["free_disk_gib"],
    )


def pipeline_plan(
    project_root: Path,
    run_root: Path,
    preset: str = "smoke",
    *,
    stage_params: dict[str, dict[str, Any]] | None = None,
    profile_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    signal = (stage_params or {}).get("signal_synthesis", {})
    detect = (stage_params or {}).get("fingerprint_detect", {})
    dry_run = _sig53_dry_run(project_root, run_root, preset, signal, detect)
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
    blockers = list(dry_run.get("blockers", []))
    _apply_sig53_source(config, dry_run)
    if not profile_options:
        from txfpdinov3.data.transmitter_profiles import default_profile

        profile = default_profile()
        config.update(profile=profile["profile_id"], profile_sha256=profile["profile_sha256"])
    if stage_params is not None:
        for stage in STAGE_STEPS:
            blockers.extend(_target_blockers(stage, _step_index(steps)))
    if not blockers:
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
        if out_dir:
            paired = str(_arg_value(export["command"], "--representation")) == PAIRED_IQ_EXPORT
            directories = [out_dir, *(out_dir / key for key in IQ_EXPORT_PAIR)] if paired else [out_dir]
            if any(any(directory.glob("*.png")) for directory in directories):
                blockers.append(f"target imaging directory already contains PNG files: {out_dir}")
    return blockers


def signal_pool_blockers(steps: list[dict[str, Any]]) -> list[str]:
    for step in steps:
        if step["step_id"] != "signal_synthesis":
            continue
        command = step["command"]
        if "--sig53-root" in command:
            if "--sig53-selection" not in command:
                return ["Sig53 只读预检尚未通过，请重新生成计划。"]
        else:
            return ["这份旧计划的基带来源不是本地 Sig53，请重新生成计划。"]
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
    if scenes is not None and scenes < 1:
        return error_plan(f"scene count must be positive: {scenes}")

    resolved_options = dict(options or {})
    if stage == "fingerprint_detect" and resolved_options.get("conditions") == ["all"]:
        data_path = resolved_options.get("data_path")
        available = dataset_conditions(project_root / data_path) if data_path else None
        if not available:
            return error_plan("无法读取输入数据集的信道，请提供信号生成产出的 dataset.h5。")
        try:
            resolved_options["conditions"] = ordered_conditions(available)
        except ValueError as error:
            return error_plan(f"数据集包含无效的信道标签：{error}")
    if stage == "signal_synthesis":
        modulation = resolved_options.get("modulation") or "qpsk"
        if scenes is not None:
            count = sig53_inventory(project_root)["class_counts"].get(modulation.lower())
            if count is not None and scenes > count:
                return error_plan(f"本地 Sig53 的 {modulation} 有 {count:,} 条样本，请求了 {scenes:,} 条。")
        dry_run = _sig53_dry_run(project_root, run_root, preset, {**resolved_options, "scenes": scenes}, {})
    else:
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
        _apply_signal_options(steps, resolved_options, config)
        _apply_sig53_source(config, dry_run)
        config["conditions"] = list(resolved_options.get("dataset_conditions") or DEFAULT_CONDITIONS)
        config["dataset_conditions"] = list(config["conditions"])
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
    blockers = [*_target_blockers(stage, steps), *dry_run.get("blockers", [])]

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
                    if config.get("model_mode") == "use_formal_3000":
                        checkpoint_root = project_root / "work" / "tx_fingerprint" / "token_checkpoints"
                        missing = [
                            condition for condition in config["conditions"]
                            if not (checkpoint_root / f"{condition}.pt").is_file()
                        ]
                        if missing:
                            blockers.append(
                                f"正式 3000 样本模型缺少这些信道的检查点：{'、'.join(missing)}。"
                                "可选择「新数据集重新训练」。"
                            )
            else:
                blockers.append(f"existing dataset failed the contract: {dataset}")
        elif explicit_dataset:
            blockers.append(f"specified dataset does not exist: {dataset}")
        else:
            selected.update(("signal_synthesis", "validate_dataset"))

    if "signal_synthesis" in selected and stage != "signal_synthesis":
        upstream = _sig53_dry_run(project_root, run_root, preset, {}, resolved_options if stage == "fingerprint_detect" else {})
        source_steps = _step_index(upstream["dag"])
        steps["signal_synthesis"]["command"] = source_steps["signal_synthesis"]["command"]
        steps["validate_dataset"]["command"] = source_steps["validate_dataset"]["command"]
        if stage == "report":
            metadata = _arg_value(source_steps["report"]["command"], "--sig53-dataset-metadata")
            _set_arg(steps["report"]["command"], "--sig53-dataset-metadata", metadata)
        _apply_sig53_source(config, upstream)
        config["fresh"] = False
        blockers.extend(upstream["blockers"])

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
    risk = _plan_risk(preset, config, selected_plan)
    if stage == "signal_synthesis" and (scenes or config["scenes"]) >= 1000:
        risk.update(level="high", high_cost=True)
    return seal_plan(
        {
            "planner": "rf-fingerprint-pipeline+stage",
            "mode": "stage",
            "stage": stage,
            "preset": preset,
            "run_root": str(run_root),
            "config": config,
            "steps": selected_plan,
            "risk": risk,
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
    if requests_all_sig53_modulations(request):
        return error_plan("Sig53 全调制请求需要多份计划，请从 Web Agent 聊天入口提交。")
    if requests_sig53(request):
        selected_preset = preset or ("formal" if re.search(r"\bformal\b|正式", request, re.IGNORECASE) else "smoke")
        try:
            signal = sig53_request_params(request, sig53_inventory(project_root))
            from .pipeline_draft import normalize_pipeline_params

            stages = normalize_pipeline_params({"signal_synthesis": signal}, selected_preset)
            return pipeline_plan(project_root, run_root, selected_preset, stage_params=stages)
        except (ValueError, PlanningError, subprocess.SubprocessError) as error:
            return error_plan(str(error))
    intent = resolve_intent(request, settings) if settings is not None else heuristic_intent(request)
    selected_preset = preset or intent.preset
    try:
        if intent.mode == "pipeline":
            plan = pipeline_plan(project_root, run_root, selected_preset)
        elif intent.mode == "stage" and intent.stage is not None:
            sampling = sig53_request_params(request, sig53_inventory(project_root)) if intent.stage == "signal_synthesis" else {}
            plan = stage_plan(
                project_root,
                run_root,
                intent.stage,
                selected_preset,
                scenes=sampling.get("scenes", intent.scenes),
                options=sampling,
            )
        else:
            plan = error_plan("intent is unresolved; phrase the request as a pipeline or a named stage")
        plan["intent"] = intent.as_dict()
        return seal_plan(plan)
    except (PlanningError, subprocess.SubprocessError) as error:
        plan = error_plan(str(error))
        plan["intent"] = intent.as_dict()
        return seal_plan(plan)
