from __future__ import annotations

import copy
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from txfpdinov3.channel_conditions import ordered_conditions, rician_condition

from .iq_selection import describe_iq_rows
from .planner import classify_request, detect_preset, detect_scene_count
from .planning import dataset_conditions, error_plan, seal_plan, sig53_inventory, stage_plan
from .skills_catalog import (
    DEFAULT_IMPAIRMENTS,
    IMPAIRMENT_SPECS,
    IQ_REPRESENTATION_LABELS,
    MODULATION_LABELS,
    PAIRED_IQ_EXPORT,
    PROFILE_MODE_LABELS,
    REPORT_METRICS,
    default_params,
    get_skill,
    validate_impairments,
    validate_params,
)


CANCEL_WORDS = {"取消", "算了", "重来", "重新开始", "cancel"}
CONFIRM_WORDS = {"是", "好", "可以", "行", "确认", "用这个", "开始", "继续"}
GENERATE_INTENT_WORDS = (
    "直接生成",
    "开始生成",
    "现在生成",
    "生成吧",
    "直接跑",
    "跑吧",
    "执行吧",
    "开始执行",
    "按刚才",
    "照刚才",
    "就按这个",
    "就这样",
)

SCENE_PATTERNS = (
    re.compile(r"(?:生成|做|造|产)\s*(\d+)\s*个?\s*(?:信号|波形|场景|scene)", re.IGNORECASE),
    re.compile(r"(\d+)\s*个\s*(?:信号|波形|场景|scene)", re.IGNORECASE),
    re.compile(r"(\d+)\s*(?:scenes?|signals?|waveforms?)", re.IGNORECASE),
    re.compile(r"scenes?\s*[=:：]\s*(\d+)", re.IGNORECASE),
)
SNR_PATTERNS = (
    re.compile(r"snr\s*[=:：]?\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"信噪比\s*[=:：]?\s*(-?\d+(?:\.\d+)?)"),
)
EPOCH_PATTERNS = (
    re.compile(r"epochs?\s*[=:：]?\s*(\d+)", re.IGNORECASE),
    re.compile(r"(\d+)\s*(?:轮|个\s*epoch)"),
)
PFA_PATTERNS = (
    re.compile(r"pfa\s*[=:：]?\s*(0?\.\d+|\d+(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"目标\s*pfa\s*[=:：]?\s*(0?\.\d+|\d+(?:\.\d+)?)", re.IGNORECASE),
)
ROWS_PATTERNS = (
    re.compile(r"rows?\s*[=:：]?\s*([\d,\s]+)", re.IGNORECASE),
    re.compile(r"第?\s*([\d,\s]+)\s*行"),
)
PATH_PATTERN = re.compile(
    r'(?:"([^"]+\.(?:h5|json))"|\'([^\']+\.(?:h5|json))\'|((?:[A-Za-z]:\\|/)[^\s]+\.(?:h5|json)))',
    re.IGNORECASE,
)


def detect_skill(message: str) -> str | None:
    mode, stage = classify_request(message)
    if mode == "stage" and stage in {"signal_synthesis", "iq_imaging", "fingerprint_detect", "report"}:
        return stage
    return None


def is_generate_intent(message: str) -> bool:
    lowered = message.strip().lower()
    return any(word in lowered for word in GENERATE_INTENT_WORDS)


def new_draft(skill_id: str, message: str, project_root: Path | None = None) -> dict[str, Any]:
    spec = get_skill(skill_id)
    params = default_params(skill_id)
    if skill_id == "signal_synthesis":
        params["scenes"] = None
        params["profile_mode"] = None
        params["dataset_conditions"] = None
    elif skill_id == "iq_imaging":
        params["representation"] = None
        params["condition"] = None
    elif skill_id == "fingerprint_detect":
        params["conditions"] = None
    elif skill_id == "report":
        params["result"] = None
    return {
        "skill": skill_id,
        "label": spec.label,
        "preset": detect_preset(message),
        "project_root": str(project_root or Path(".")),
        "params": params,
        "explicit": [],
        "impairments_explicit": False,
        "errors": [],
        "pending": None,
        "plan": None,
        "run_id": None,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def apply_message(draft: dict[str, Any], message: str) -> dict[str, Any]:
    updated = copy.deepcopy(draft)
    updated.pop("notice", None)
    text = message.strip()
    if text.lower() in CANCEL_WORDS:
        updated["cancelled"] = True
        return updated

    skill = updated["skill"]
    params = updated["params"]
    explicit = set(updated.get("explicit") or [])

    def assign(key: str, value: Any) -> None:
        params[key] = value
        explicit.add(key)

    if skill == "signal_synthesis":
        scenes = detect_scene_count(text)
        if scenes is None:
            scenes = _first_int(SCENE_PATTERNS, text)
        if scenes is None and updated.get("pending") == "scenes":
            scenes = parse_scene_count_reply(text)
        if scenes is not None:
            assign("scenes", scenes)

        inventory = sig53_inventory(Path(updated["project_root"]))
        modulation = _modulation(text, inventory["class_counts"])
        if modulation is not None:
            assign("modulation", modulation)

        snr = _first_float(SNR_PATTERNS, text)
        if snr is None and ("snr" in text.lower() or "信噪比" in text):
            snr = _number_after_word(text, ("snr", "信噪比"))
        if snr is not None:
            assign("snr_db", snr)

        profile_mode = _profile_mode(text)
        if profile_mode is not None:
            assign("profile_mode", profile_mode)
        impairments, explicit_impairments = _extract_impairments(text)
        if explicit_impairments:
            merged = dict(params.get("impairments") or DEFAULT_IMPAIRMENTS)
            merged.update(impairments or {})
            assign("impairments", merged)
            assign("profile_mode", "custom")
            updated["impairments_explicit"] = True

        length = _number_after_word(text, ("length", "长度"))
        if length is not None:
            assign("length", int(length))
        taps = _number_after_word(text, ("taps", "tap", "多径"))
        if taps is not None:
            assign("taps", int(taps))
        tau = _number_after_word(text, ("tau-rms-us", "tau_rms_us", "时延扩展", "tau"))
        if tau is not None:
            assign("tau_rms_us", float(tau))

        channels = parse_synthesis_channels(text, params.get("dataset_conditions") or [])
        if channels is not None:
            assign("dataset_conditions", channels)
        elif _signal_channel_request(text):
            updated["notice"] = "signal_channels_needed"

    elif skill == "iq_imaging":
        representation = parse_iq_representation(text)
        if representation is not None:
            assign("representation", representation)

        condition = parse_iq_channel_reply(text)
        channels = parse_detection_channels(text)
        if condition:
            assign("condition", condition)
        elif channels:
            assign("condition", channels[0] if len(channels) == 1 else "all")
        elif "莱斯" in text or "rician" in text.lower():
            ambiguous = _rician_ambiguous(text)
            updated["rician_ambiguous"] = ambiguous

        rows = _rows(text)
        if rows is not None:
            assign("rows", rows)
        path = _first_path(text)
        if path is not None:
            assign("data", str(path))

    elif skill == "fingerprint_detect":
        channels = parse_detection_channels(text)
        if channels:
            assign("conditions", channels)
        elif "莱斯" in text or "rician" in text.lower():
            updated["rician_ambiguous"] = True

        epochs = _first_int(EPOCH_PATTERNS, text)
        if epochs is None and updated.get("pending") == "epochs":
            epochs = _bare_int(text)
        if epochs is not None:
            assign("epochs", epochs)

        pfa = _first_float(PFA_PATTERNS, text)
        if pfa is not None:
            assign("target_pfa", pfa)

        path = _first_path(text)
        if path is not None:
            assign("data", str(path))

    elif skill == "report":
        metrics = _metrics(text)
        if metrics:
            assign("metrics", metrics)
        path = _first_path(text)
        if path is not None:
            assign("result", str(path))

    if skill in {"iq_imaging", "fingerprint_detect"} and "data" not in explicit:
        project_root = Path(updated.get("project_root", "."))
        requested = _requested_conditions(skill, params)
        current = Path(str(params["data"])) if params.get("data") else None
        if current is not None and requested and not _dataset_supports(current, requested):
            params["data"] = None
        if params.get("data") is None:
            latest = latest_dataset(project_root)
            if latest is not None and _dataset_supports(latest, requested):
                params["data"] = str(latest)

    updated["explicit"] = sorted(explicit)
    updated["errors"] = validate_params(skill, params)
    updated["pending"] = None
    return updated


def next_question(draft: dict[str, Any], project_root: Path) -> str | None:
    skill = draft["skill"]
    params = draft["params"]
    errors = draft.get("errors") or []
    if errors:
        return "这些值不合法：\n" + "\n".join(f"- {error}" for error in errors) + "\n请修正后再继续。"

    if skill == "signal_synthesis":
        if params.get("scenes") is None:
            draft["pending"] = "scenes"
            return "要生成多少个场景/源信号？例如 30、500、6000。"
        if params.get("profile_mode") is None:
            draft["pending"] = "profile_mode"
            return f"要{PROFILE_MODE_LABELS['nominal']}，还是自定义 8 项？回复 `沿用` 或 `自定义`。"
        if params.get("profile_mode") == "custom" and not draft.get("impairments_explicit"):
            draft["pending"] = "impairments"
            return _impairment_prompt()
        if not params.get("dataset_conditions"):
            draft["pending"] = "dataset_conditions"
            return (
                "要生成哪些信道？可以只选一种或自由组合 AWGN、Rayleigh 和 Rician K（dB），"
                "例如「只用 Rician K=15 dB」「AWGN + Rayleigh」或「AWGN、K=-3.5、K=15」。"
            )

    elif skill == "iq_imaging":
        if params.get("representation") is None:
            draft["pending"] = "representation"
            return "你要哪种图？可以分别导出星座图和原始 I/Q 图，也可以选单种图或融合图。"
        if params.get("condition") is None:
            draft["pending"] = "condition"
            label = IQ_REPRESENTATION_LABELS[params["representation"]]
            available = dataset_conditions(project_root / params["data"]) if params.get("data") else None
            if available:
                try:
                    choices = ordered_conditions(available)
                except ValueError:
                    return "当前数据集的信道标签无效。请提供另一个 dataset.h5 路径。"
                if draft.get("rician_ambiguous"):
                    choices = [channel for channel in choices if channel.startswith("rician_k")]
                if choices:
                    return (
                        f"图像类型已选为{label}。要绘制哪个信道？"
                        f"当前数据集可选 {' / '.join(choices)}，也可以说「全部信道」。"
                    )
            if draft.get("rician_ambiguous"):
                return "要绘制哪个莱斯 K 值？例如 K=15 dB。"
            return f"图像类型已选为{label}。要绘制哪个信道？可以指定信道名称或选「全部信道」。"

    elif skill == "fingerprint_detect":
        if params.get("conditions") is None:
            draft["pending"] = "conditions"
            available = dataset_conditions(project_root / params["data"]) if params.get("data") else None
            if available:
                try:
                    labels = " / ".join(ordered_conditions(available))
                except ValueError:
                    draft["pending"] = "data"
                    return "当前数据集的信道标签无效。请提供另一个 dataset.h5 路径。"
                return f"要检测哪些信道？当前数据集有 {labels}，也可以说「全部信道」。"
            if draft.get("rician_ambiguous"):
                return "要检测哪些莱斯 K 值？例如 K=15 dB。也可以说「全部信道」。"
            return "要检测哪些信道？可以指定 AWGN、Rayleigh 或 Rician K 值，也可以说「全部信道」。"
        if params.get("data") is None:
            draft["pending"] = "data"
            return "请提供输入信号数据集的 dataset.h5 路径。如果还没有数据集，请先使用信号生成技能。"

    elif skill == "report":
        if params.get("result") is None:
            latest = latest_result(project_root)
            if latest is None:
                return "没有找到可用的检测结果 JSON。请先用指纹检测技能生成结果。"
            params["result"] = str(latest)
            draft["pending"] = "report_confirm"
            return f"我找到最新结果：{latest}\n用它生成报告吗？回复“是”，或直接发另一个结果 JSON 路径。"

    return None


def draft_summary(draft: dict[str, Any]) -> str:
    skill = draft["skill"]
    params = draft["params"]
    lines: list[str] = []
    if skill == "signal_synthesis":
        lines.extend(
            [
                "参数确认：",
                f"- 场景/源信号数：{params.get('scenes')}",
                f"- 调制方式：{MODULATION_LABELS.get(params.get('modulation'), params.get('modulation'))}",
                f"- SNR：{params.get('snr_db'):g} dB",
                "- 基带来源：本地 Sig53 clean train",
                f"- IQ 长度：{params.get('length')}",
                f"- RMS 时延扩展：{params.get('tau_rms_us'):g} us",
                f"- 信道 taps：{params.get('taps')}",
                f"- 生成信道：{'、'.join(params.get('dataset_conditions') or [])}",
            ]
        )
        if params.get("profile_mode") == "custom":
            lines.append(f"- 指纹强度：{PROFILE_MODE_LABELS['custom']}")
            for impairment in IMPAIRMENT_SPECS:
                value = (params.get("impairments") or {}).get(impairment.key)
                default = DEFAULT_IMPAIRMENTS[impairment.key]
                marker = "" if value == default else "（已改）"
                lines.append(f"  - {impairment.key}={value:g} {impairment.unit}{marker}")
        else:
            lines.append(f"- 指纹强度：{PROFILE_MODE_LABELS['nominal']}")
    elif skill == "iq_imaging":
        lines.extend(
            [
                "参数确认：",
                f"- 数据集：{params.get('data') or '自动选择最新有效数据集'}",
                f"- 图像类型：{IQ_REPRESENTATION_LABELS.get(params.get('representation'), '待选择')}",
                f"- 要绘制的信道：{'全部信道' if params.get('condition') == 'all' else params.get('condition')}",
                f"- 生成定位：{describe_iq_rows(params.get('rows') or [])}",
            ]
        )
    elif skill == "fingerprint_detect":
        lines.extend(
            [
                "参数确认：",
                f"- 数据集：{params.get('data') or '自动选择最新有效数据集'}",
                f"- 信道：{'数据集的全部信道' if params.get('conditions') == ['all'] else ','.join(params.get('conditions') or [])}",
                f"- 模型来源：{'复用正式 3000 样本模型（仅评估）' if params.get('model_mode') == 'use_formal_3000' else '使用当前数据集重新训练'}",
                f"- epochs：{params.get('epochs')}",
                f"- target PFA：{params.get('target_pfa'):g}",
            ]
        )
    elif skill == "report":
        lines.extend(
            [
                "参数确认：",
                f"- 结果 JSON：{params.get('result')}",
                f"- 热图指标：{','.join(params.get('metrics') or [])}",
            ]
        )
    lines.append("- 输出写入新的 run root，不覆盖已有产物。")
    return "\n".join(lines)


def custom_profile(params: dict[str, Any], run_root: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if params.get("profile_mode") != "custom":
        return {}, None
    profile_payload = {
        "profile_id": (f"{params.get('modulation', 'qpsk')}_custom_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
        "description": "Agent-generated custom transmitter profile.",
        "impairments": {
            impairment.key: float((params.get("impairments") or DEFAULT_IMPAIRMENTS)[impairment.key])
            for impairment in IMPAIRMENT_SPECS
        },
    }
    profile_path = run_root / f"{profile_payload['profile_id']}.json"
    return {
        "profile_path": str(profile_path),
        "profile_id": profile_payload["profile_id"],
        "profile_sha256": _profile_digest(profile_payload),
    }, profile_payload


def attach_profile(plan: dict[str, Any], options: dict[str, Any], profile_payload: dict[str, Any] | None) -> None:
    if profile_payload is None:
        return
    plan["runtime_files"] = {
        str(options["profile_path"]): json.dumps(profile_payload, indent=2, ensure_ascii=False) + "\n"
    }
    plan["profile"] = {
        "profile_id": options["profile_id"],
        "profile_sha256": options["profile_sha256"],
        "path": options["profile_path"],
    }


def build_plan_from_draft(
    draft: dict[str, Any],
    project_root: Path,
    run_root: Path,
    thread_id: str,
) -> dict[str, Any]:
    skill = draft["skill"]
    params = draft["params"]
    preset = draft.get("preset") or "smoke"
    options: dict[str, Any] = {}
    profile_payload: dict[str, Any] | None = None
    missing = _missing_required(skill, params)
    if missing:
        return _with_draft(error_plan(f"missing required parameters: {', '.join(missing)}"), draft, thread_id)

    if skill == "signal_synthesis":
        if params.get("profile_mode") == "custom":
            errors = validate_impairments(params.get("impairments") or DEFAULT_IMPAIRMENTS)
            if errors:
                return _with_draft(error_plan("; ".join(errors)), draft, thread_id)
            options, profile_payload = custom_profile(params, run_root)
        options.update(
            {
                "snr_db": params.get("snr_db"),
                "modulation": params.get("modulation"),
                "length": params.get("length"),
                "tau_rms_us": params.get("tau_rms_us"),
                "taps": params.get("taps"),
                "pool_seed": params.get("pool_seed"),
                "dataset_seed": params.get("dataset_seed"),
                "sig53_indices": params.get("sig53_indices"),
                "dataset_conditions": params.get("dataset_conditions"),
            }
        )
        plan = stage_plan(
            project_root,
            run_root,
            "signal_synthesis",
            preset,
            scenes=len(params["sig53_indices"]) if params.get("sig53_indices") else params.get("scenes"),
            options=options,
        )
    elif skill == "iq_imaging":
        options.update(
            {
                "data_path": params.get("data"),
                "condition": params.get("condition"),
                "representation": params.get("representation"),
                "color_mode": params.get("color_mode", "color"),
                "rows": params.get("rows"),
                "prefix": params.get("prefix"),
                "out_dir": str(run_root / "iq_images"),
                "image_size": params.get("image_size"),
                "length": params.get("length"),
            }
        )
        plan = stage_plan(project_root, run_root, "iq_imaging", preset, options=options)
    elif skill == "fingerprint_detect":
        options.update(
            {
                "data_path": params.get("data"),
                "conditions": params.get("conditions"),
                "model_mode": params.get("model_mode", "train_new"),
                "epochs": params.get("epochs"),
                "target_pfa": params.get("target_pfa"),
                "batch_size": params.get("batch_size"),
                "train_batch_size": params.get("train_batch_size"),
                "seed": params.get("seed"),
                "cache_dir": str(run_root / "token_cache"),
                "checkpoint_dir": str(run_root / "checkpoints"),
                "out": str(run_root / "result" / "all_channels.json"),
            }
        )
        plan = stage_plan(project_root, run_root, "fingerprint_detect", preset, options=options)
    elif skill == "report":
        if params.get("result") is None:
            return _with_draft(error_plan("no result JSON found; run fingerprint_detect first"), draft, thread_id)
        options.update(
            {
                "result_path": params.get("result"),
                "metrics": params.get("metrics"),
                "out_dir": str(run_root / "report"),
            }
        )
        plan = stage_plan(project_root, run_root, "report", preset, options=options)
    else:
        return _with_draft(error_plan(f"unsupported skill: {skill}"), draft, thread_id)

    plan = _with_draft(plan, draft, thread_id)
    attach_profile(plan, options, profile_payload)
    scenes = params.get("scenes")
    if skill == "signal_synthesis" and isinstance(scenes, int) and scenes >= 1000:
        risk = plan.setdefault("risk", {})
        risk["level"] = "high"
        risk["high_cost"] = True
        notes = list(risk.get("notes") or [])
        notes.append(f"large signal synthesis run: {scenes} scenes")
        risk["notes"] = notes
    if skill == "fingerprint_detect":
        conditions = plan.get("config", {}).get("conditions") or []
        if len(conditions) >= 5 or (params.get("epochs") or 1) > 1:
            risk = plan.setdefault("risk", {})
            risk.update(level="high", high_cost=True, conditions=conditions, epochs=params.get("epochs"))
            notes = list(risk.get("notes") or [])
            notes.append("multi-condition or multi-epoch detection is high cost")
            risk["notes"] = notes
        if params.get("model_mode") == "use_formal_3000":
            risk = plan.setdefault("risk", {})
            risk["training_reused"] = True
            notes = list(risk.get("notes") or [])
            notes.append("the formal 3000-sample checkpoints are reused; no detector training")
            risk["notes"] = notes
    return seal_plan(plan)


def _missing_required(skill: str, params: dict[str, Any]) -> list[str]:
    spec = get_skill(skill)
    return [key for key in spec.required if params.get(key) is None]


def _requested_conditions(skill: str, params: dict[str, Any]) -> list[str]:
    if skill == "iq_imaging":
        return [params["condition"]] if params.get("condition") not in {None, "all"} else []
    if skill == "fingerprint_detect":
        return [condition for condition in (params.get("conditions") or []) if condition != "all"]
    return []


def _dataset_supports(path: Path, conditions: list[str]) -> bool:
    if not conditions or not path.is_file():
        return True
    available = dataset_conditions(path)
    return available is None or set(conditions) <= available


def _with_draft(plan: dict[str, Any], draft: dict[str, Any], thread_id: str) -> dict[str, Any]:
    plan["skill"] = draft["skill"]
    plan["skill_params"] = draft["params"]
    plan["chat_thread_id"] = thread_id
    plan["intent"] = {
        "planner": "skill-dialogue",
        "skill": draft["skill"],
        "reason": "single-skill requirements were confirmed in chat",
    }
    return plan


def _profile_digest(profile: dict[str, Any]) -> str:
    import hashlib

    payload = json.dumps(
        {"profile_id": profile["profile_id"], "impairments": profile["impairments"]},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def latest_dataset(project_root: Path) -> Path | None:
    candidates: list[Path] = []
    for base in (project_root / "output" / "agent_runs", project_root / "output" / "codex_pipeline"):
        if base.is_dir():
            candidates.extend(base.glob("*/dataset.h5"))
    data_root = project_root / "datasets" / "tx_fingerprint"
    if data_root.is_dir():
        candidates.extend(
            path
            for path in data_root.glob("*.h5")
            if "source" not in path.name.lower() and "pool" not in path.name.lower()
        )
    return max(candidates, key=lambda path: path.stat().st_mtime, default=None)


def latest_result(project_root: Path) -> Path | None:
    candidates: list[Path] = []
    for base in (project_root / "output" / "agent_runs", project_root / "output" / "codex_pipeline"):
        if base.is_dir():
            candidates.extend(base.glob("*/result/*.json"))
    results_root = project_root / "results"
    if results_root.is_dir():
        candidates.extend(results_root.rglob("all_channels.json"))
    return max(candidates, key=lambda path: path.stat().st_mtime, default=None)


def _impairment_prompt() -> str:
    lines = ["请提供要修改的指纹强度参数（JSON 或 key=value 列表）。其余参数使用 3000 场景主实验的数值。"]
    for impairment in IMPAIRMENT_SPECS:
        lines.append(f"- {impairment.key}: {impairment.default:g}")
    return "\n".join(lines)


def _first_int(patterns: tuple[re.Pattern[str], ...], text: str) -> int | None:
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            return int(match.group(1))
    return None


def _first_float(patterns: tuple[re.Pattern[str], ...], text: str) -> float | None:
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            return float(match.group(1))
    return None


def _bare_int(text: str) -> int | None:
    match = re.fullmatch(r"\s*(\d+)\s*", text)
    return int(match.group(1)) if match else None


def parse_scene_count_reply(text: str) -> int | None:
    return _bare_int(text.strip().removesuffix("个"))


def _number_after_word(text: str, words: tuple[str, ...]) -> float | None:
    for word in words:
        match = re.search(
            rf"{re.escape(word)}\s*(?:=|:|：|为|是)?\s*(-?\d+(?:\.\d+)?)",
            text,
            re.IGNORECASE,
        )
        if match:
            return float(match.group(1))
    return None


def _profile_mode(text: str) -> str | None:
    lowered = text.lower()
    if any(word in lowered for word in ("自定义", "custom", "改指纹", "调指纹", "调整指纹")):
        return "custom"
    if any(word in lowered for word in ("沿用", "nominal", "默认", "不改指纹", "保持默认")):
        return "nominal"
    return None


def _modulation(text: str, choices: dict[str, int]) -> str | None:
    lowered = text.lower()
    aliases = {
        "二进制相移键控": "bpsk",
        "正交相移键控": "qpsk",
        "相移键控": "psk",
        "正交幅度调制": "qam",
    }
    for alias, modulation in aliases.items():
        if alias in text and modulation in choices:
            return modulation
    for modulation in sorted(choices, key=len, reverse=True):
        name = r"[-_ ]?".join(map(re.escape, re.split(r"[-_]", modulation)))
        if re.search(rf"(?<![0-9a-z]){name}(?![0-9a-z])", lowered):
            return modulation
    return None


def _signal_channel_request(text: str) -> bool:
    lowered = text.lower()
    if any(
        phrase in text
        for phrase in (
            "不选择信道",
            "不选信道",
            "不用选信道",
            "信道不用选",
            "不做信道选择",
            "不用信道选择",
        )
    ):
        return False
    if "taps" in lowered or "多径" in text or "时延扩展" in text:
        return False
    if any(word in lowered for word in ("全部信道", "所有信道", "all channels")):
        return False
    return bool(re.search(r"信道|channel|莱斯|rician", lowered))


def parse_iq_representation(text: str) -> str | None:
    lowered = text.lower()
    if PAIRED_IQ_EXPORT in lowered:
        return PAIRED_IQ_EXPORT
    if "constellation_iq" in lowered or "融合图" in text or "融合成" in text:
        return "constellation_iq"
    constellation_pattern = r"(?:星座(?:密度)?图?|\bconstellation\b)"
    raw_iq_pattern = r"(?:(?:原始\s*|\braw[ _]+)i\s*/?\s*q|i\s*/?\s*q\s*图)"
    constellation = bool(re.search(constellation_pattern, lowered))
    raw_iq = bool(re.search(raw_iq_pattern, lowered))
    if constellation and raw_iq:
        for pattern, representation in ((constellation_pattern, "raw_iq"), (raw_iq_pattern, "constellation")):
            if re.search(r"(?:不要|不画|不生成|不导出|不需要|不用)\s*" + pattern, lowered):
                return representation
        return PAIRED_IQ_EXPORT
    if constellation:
        return "constellation"
    if raw_iq:
        return "raw_iq"
    if any(word in lowered for word in ("只要i", "i only", "i路", "i 路")):
        return "i_only"
    if any(word in lowered for word in ("只要q", "q only", "q路", "q 路")):
        return "q_only"
    return None


def parse_iq_channel_reply(text: str) -> str | None:
    match = re.fullmatch(
        r"(?:(?:请|帮我|我想|还是|就)\s*)*"
        r"(?:(?:把\s*)?(?:信道\s*)?(?:更改|更换|修改|切换|改|换)\s*(?:信道\s*)?(?:为|成|到|用|[:：])?|用|选)?\s*"
        r"(?:(?P<all>全部|所有|all)|(?P<awgn>awgn|高斯(?:白噪声)?)|(?P<rayleigh>rayleigh|瑞利|瑞丽)"
        r"|(?:rician|莱斯)?[\s_]*(?:k\s*[:=：＝]?\s*)?(?P<k>[+-]?\d+(?:[.p]\d+)?(?:e[+-]?\d+)?)\s*(?:db)?)"
        r"\s*(?:信道)?\s*(?:吧)?[。！!？?]?", text.strip(), re.IGNORECASE,
    )
    if match is None:
        return None
    if match.lastgroup == "k":
        # A bare scene count is not a channel answer.
        if not re.search(r"rician|莱斯|k|db|信道", text, re.IGNORECASE):
            return None
        try:
            return rician_condition(float(match["k"].lower().replace("p", ".")))
        except ValueError:
            return None
    return match.lastgroup


def parse_detection_channels(text: str) -> list[str]:
    lowered = text.lower()
    lowered = re.sub(r"(?<![a-z])成\s*([=:：])\s*(?=[+-]?\d)", r"k\1", lowered)
    if re.search(r"(?:全部|所有)[的 ]*信道|all channels", lowered) or re.fullmatch(r"(?:全部|所有|all)[。！!]?", lowered):
        return ["all"]
    found: list[str] = []
    if any(word in lowered for word in ("awgn", "高斯", "白噪声")):
        found.append("awgn")
    if any(word in lowered for word in ("rayleigh", "瑞丽", "瑞利")):
        found.append("rayleigh")
    for match in re.finditer(
        r"(?<![a-z0-9])(?:rician[_\s]*k?|莱斯(?:信道)?\s*k?|k)\s*[:=：＝]?\s*"
        r"([+-]?\d+(?:[.p]\d+)?(?:e[+-]?\d+)?)(?:\s*db)?(?![a-z0-9_.])",
        lowered,
    ):
        try:
            found.append(rician_condition(float(match[1].replace("p", "."))))
        except ValueError:
            continue
    return list(dict.fromkeys(found))


def parse_synthesis_channels(text: str, current: list[str]) -> list[str] | None:
    replacement = re.search(r"(?:把|将|从)\s*(.+?)(?:改成|改为|换成|替换为|替换成)\s*(.+)", text)
    if replacement:
        old, new = (parse_detection_channels(part) for part in replacement.groups())
        if old and new and old != ["all"] and new != ["all"]:
            return list(dict.fromkeys([*(condition for condition in current if condition not in old), *new]))
    addition = re.search(r"加入|添加|加上|再加|新增|增加|加(?:一个|个|上)?|\badd\b", text, re.IGNORECASE)
    if addition and re.search(r"(?:不|别|勿|不要|不用|无需|不必)\s*$", text[:addition.start()]):
        addition = None
    if addition:
        added = parse_detection_channels(text[addition.end():])
        if added and added != ["all"]:
            return list(dict.fromkeys([*current, *added]))
    channels = parse_detection_channels(text)
    if not channels or channels == ["all"]:
        return None
    if re.search(r"去掉|删除|移除|去除|排除|不要|不加|不用|\bremove\b", text, re.IGNORECASE):
        return [condition for condition in current if condition not in channels]
    if addition:
        return list(dict.fromkeys([*current, *channels]))
    return channels


def _rician_ambiguous(text: str) -> bool:
    lowered = text.lower()
    return ("莱斯" in text or "rician" in lowered) and not any(
        condition.startswith("rician_k") for condition in parse_detection_channels(text)
    )


def _rows(text: str) -> list[int] | None:
    for pattern in ROWS_PATTERNS:
        match = pattern.search(text)
        if match:
            values = [int(item) for item in re.findall(r"\d+", match.group(1))]
            return values or None
    if "一张" in text or "1张" in text:
        return [0]
    return None


def _metrics(text: str) -> list[str] | None:
    lowered = text.lower()
    found = [metric for metric in REPORT_METRICS if re.search(rf"\b{metric}\b", lowered)]
    if found:
        return found
    if any(word in lowered for word in ("指标", "metrics", "热图")):
        return ["auc", "pd"]
    return None


def _first_path(text: str) -> Path | None:
    match = PATH_PATTERN.search(text)
    if not match:
        return None
    raw = next(group for group in match.groups() if group)
    return Path(raw)


def _extract_impairments(text: str) -> tuple[dict[str, float], bool]:
    values: dict[str, float] = {}
    for block in re.findall(r"\{[^{}]+\}", text, re.DOTALL):
        try:
            payload = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            for key in DEFAULT_IMPAIRMENTS:
                if key in payload and isinstance(payload[key], (int, float)):
                    values[key] = float(payload[key])
    for impairment in IMPAIRMENT_SPECS:
        match = re.search(
            rf"{re.escape(impairment.key)}\s*[=:：]\s*(-?\d+(?:\.\d+)?)",
            text,
            re.IGNORECASE,
        )
        if match:
            values[impairment.key] = float(match.group(1))
    return values, bool(values)
