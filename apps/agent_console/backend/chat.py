from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from txfpdinov3.channel_conditions import ordered_conditions, parse_conditions, rician_k_db

from .iq_selection import describe_iq_rows
from .skills_catalog import (
    CHANNELS,
    IQ_EXPORT_PAIR,
    IQ_REPRESENTATION_LABELS,
    MODULATION_LABELS,
    PAIRED_IQ_EXPORT,
    PROFILE_MODE_LABELS,
    get_skill,
)


STAGE_LABELS = {
    "signal_synthesis": "信号合成",
    "iq_imaging": "IQ/星座图成像",
    "validate_dataset": "数据集 contract",
    "image_check": "IQ 成像检查",
    "image_export": "IQ 图像导出",
    "fingerprint_detect": "指纹检测/训练",
    "validate_result": "结果 contract",
    "report": "报告生成",
    "validate_report": "报告 contract",
}

DETECTION_CHANNEL_LABELS = {
    "awgn": "AWGN",
    "rayleigh": "Rayleigh",
    "rician_k0": "Rician K=0 dB",
    "rician_k6": "Rician K=6 dB",
    "rician_k12": "Rician K=12 dB",
}

DETECTION_TABLE_CHANNEL_LABELS = {
    "awgn": "AWGN",
    "rician_k12": "莱斯 K=12 dB",
    "rician_k6": "莱斯 K=6 dB",
    "rician_k0": "莱斯 K=0 dB",
    "rayleigh": "瑞利",
}

DETECTION_TABLE_CHANNELS = tuple(DETECTION_TABLE_CHANNEL_LABELS)

DETECTION_FEATURES = (
    ("iq_amplitude", "IQ 幅度"),
    ("iq_phase", "IQ 相位"),
    ("dc_offset", "DC 偏置"),
    ("cfo", "CFO"),
    ("phase_noise", "相位噪声"),
    ("nonlinear_amplifier", "功放非线性"),
)

DETECTION_HEADING = "检测指标（AUC / 检测率 / 虚警率）"


def _stage_label(step_id: str | None) -> str:
    return STAGE_LABELS.get(step_id or "", step_id or "-")


def _format_bytes(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "-"
    if value < 1024:
        return f"{value} B"
    if value < 1024**2:
        return f"{value / 1024:.1f} KiB"
    if value < 1024**3:
        return f"{value / 1024**2:.1f} MiB"
    return f"{value / 1024**3:.2f} GiB"


def _load_manifest(record: dict[str, Any]) -> dict[str, Any] | None:
    result = record.get("result")
    if isinstance(result, dict) and isinstance(result.get("steps"), list):
        return result
    path = Path(record["run_dir"]) / "agent_manifest.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


_LOG_LIMIT = 16_384
_TRACE_EXCEPTION = re.compile(r"^([\w.]{0,100}(?:Error|Exception|Interrupt))(?::|$)")
_TRACE_FRAME = re.compile(r'^\s*File "(?:[^"]*[/\\])?([\w.-]+\.py)", line (\d+)')
_ANSI_SEQUENCE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _failure_log(root: Path, recorded_path: Any) -> tuple[str | None, list[str]]:
    if not isinstance(recorded_path, str) or not recorded_path:
        return None, []
    try:
        logs = root.resolve(strict=True) / "logs"
        path = Path(recorded_path)
        if not path.is_absolute():
            path = logs.parent / path
        if logs.resolve(strict=True) != logs or path.is_symlink() or not path.is_file():
            return None, []
        path = path.resolve(strict=True)
        if path.parent != logs or path.suffix.lower() != ".log":
            return None, []
        with path.open("rb") as stream:
            end = stream.seek(0, 2)
            stream.seek(max(0, end - _LOG_LIMIT))
            data = stream.read(_LOG_LIMIT)
    except (OSError, ValueError):
        return None, []
    lines = _ANSI_SEQUENCE.sub("", data.decode("utf-8", errors="replace")).splitlines()
    if end > _LOG_LIMIT:
        lines = lines[1:]
    return str(path), [line.rstrip() for line in lines if line.strip()]


def _detection_split_counts(step: dict[str, Any], plan: dict[str, Any]) -> tuple[str | None, list[dict]]:
    command = step.get("command") or []
    config = plan.get("config") or {}
    selected = config.get("conditions") or []
    path_text = config.get("dataset")
    for flag, value in zip(command, command[1:]):
        if flag == "--data":
            path_text = value
        elif flag == "--conditions":
            selected = value.split(",")
    if not path_text:
        return None, []
    if not selected or len(selected) > 12 or selected == ["all"]:
        return str(path_text), []
    try:
        import h5py
        import numpy as np

        selected = parse_conditions(",".join(selected))
        with h5py.File(path_text, "r") as data:
            condition, split = data["condition"], data["split"]
            if condition.ndim != 1 or condition.shape != split.shape or len(split) > 250_000:
                return str(path_text), []
            labels, splits = condition.asstr()[:], split[:]
        counts = []
        for name in selected:
            subset = splits[labels == name]
            counts.append({
                "condition": name,
                **{label: int(np.count_nonzero(subset == index)) for index, label in enumerate(("train", "val", "test"))},
            })
        return str(path_text), counts
    except (ImportError, OSError, KeyError, TypeError, ValueError):
        return str(path_text), []


def failure_diagnostic(record: dict[str, Any], *, inspect_input: bool = False) -> dict[str, Any]:
    plan = record.get("plan") or {}
    result = record.get("result") or {}
    manifest = _load_manifest(record) or {}
    failure = manifest.get("failure") or result.get("failure") or {}
    step_id = failure.get("step_id") or plan.get("stage")
    step = next((item for item in manifest.get("steps") or [] if item.get("step_id") == step_id), {})
    path, lines = _failure_log(Path(record["run_dir"]), failure.get("log") or step.get("log"))
    exceptions = [(index, match[1]) for index, line in enumerate(lines) if (match := _TRACE_EXCEPTION.match(line))]
    primary = next((item for item in reversed(exceptions) if item[1].split(".")[-1] != "CalledProcessError"), None)
    if primary is None and exceptions:
        primary = exceptions[-1]
    location = None
    if primary:
        index, error_type = primary
        reason = lines[index]
        excerpt = lines[max(0, index - 8):index + 1]
        for line in reversed(excerpt[:-1]):
            if frame := _TRACE_FRAME.match(line):
                location = f"{frame[1]}:{frame[2]}"
                break
    else:
        error_type = None
        excerpt = lines[-10:]
        reason = next(
            (line for line in reversed(excerpt) if not line.startswith("+ ") and "%|" not in line),
            failure.get("message") or result.get("error") or "执行清单没有记录具体报错。",
        )
    dataset, splits = _detection_split_counts(step, plan) if inspect_input and step_id == "fingerprint_detect" else (None, [])
    return {
        "run_id": record["id"], "stage": _stage_label(step_id) if step_id else "任务执行", "step_id": step_id,
        "exit_code": failure.get("exit_code", step.get("exit_code")),
        "reason": str(reason)[:600], "error_type": error_type, "location": location,
        "excerpt": "\n".join(line[:420] for line in excerpt), "log_path": path,
        "dataset": dataset, "splits": splits,
    }


def failure_answer(evidence: dict[str, Any]) -> str:
    lines = [f"任务 {evidence['run_id']} 在「{evidence['stage']}」失败。"]
    if evidence["exit_code"] is not None:
        lines.append(f"退出码 {evidence['exit_code']}。")
    where = f"（{evidence['location']}）" if evidence["location"] else ""
    lines.append(f"关键报错{where}：{evidence['reason']}")
    if evidence["dataset"]:
        lines.append(f"实际输入：{evidence['dataset']}")
    for counts in evidence["splits"]:
        lines.append(
            f"{counts['condition']} 在该文件中的 IQ 条数：训练 {counts['train']}，验证 {counts['val']}，测试 {counts['test']}。"
        )
    if any(counts["val"] == 0 or counts["test"] == 0 for counts in evidence["splits"]):
        lines.append("验证集用于确定检测阈值，测试集用于计算指标。请换用所选信道在验证集和测试集中都有样本的数据集，再生成检测计划。")
    if not evidence["log_path"]:
        lines.append("这次没有可读取的运行日志。以上信息来自现存的任务记录。")
    return "\n".join(lines)


def failure_guidance(evidence: dict[str, Any]) -> dict[str, str]:
    if evidence["step_id"] != "fingerprint_detect":
        return {}
    empty_validation = [item for item in evidence["splits"] if item["val"] == 0]
    empty_test = [item for item in evidence["splits"] if item["test"] == 0]
    if not (empty_validation or empty_test):
        return {}

    names = "、".join(dict.fromkeys(item["condition"] for item in [*empty_validation, *empty_test]))
    guidance = {
        "repair": (
            "要改的是检测任务的「输入信号数据集」。在「参数面板 → 指纹检测」把输入方式改成「手动填写文件路径」，"
            f"选你原本要评估的 dataset.h5。先核对 {names} 的验证集和测试集都有样本，再生成新检测计划。"
            "如果目标数据还没生成，先在「信号生成」里按需要的场景数创建计划，"
            "再选择该任务生成的 dataset.h5。"
        ),
    }
    if (
        empty_validation and evidence["error_type"] == "IndexError"
        and 'groups["val"]["without"]' in evidence["excerpt"]
        and evidence["location"] and evidence["location"].startswith("predict.py:")
    ):
        guidance["cause"] = (
            "检测脚本在取验证集的负样本时就卡住了。所选数据的验证集是空的，脚本无法取出负样本来计算检测阈值，"
            "于是触发了 IndexError。即使复用已经训练好的检查点，本次评估仍要用当前数据的验证集定阈值。"
        )
    return guidance


def failure_explanation(evidence: dict[str, Any], guidance: dict[str, str], *, repair: bool) -> str:
    if repair and guidance.get("repair"):
        return guidance["repair"]
    if guidance.get("cause"):
        return guidance["cause"]
    location = f"在 {evidence['location']}" if evidence["location"] else ""
    error = f"出现 {evidence['error_type']}。" if evidence["error_type"] else "执行失败。"
    explanation = f"「{evidence['stage']}」{location}{error}"
    if guidance.get("repair"):
        return f"{explanation}\n\n{guidance['repair']}"
    return f"{explanation}\n\n可以展开失败消息的「查看关键日志」核对原文。现有证据还不足以确定该改哪个参数。"


def plan_message(record: dict[str, Any], *, execution_requested: bool = False) -> str:
    plan = record.get("plan") or {}
    if plan.get("mode") == "error":
        blockers = plan.get("blockers") or ["请求无法解析成固定 DAG"]
        return "\n".join(
            [
                "我没能把这个请求变成可执行计划。",
                "",
                "原因：",
                *(f"- {item}" for item in blockers),
                "",
                "你可以直接说：只跑检测阶段 / 跑一遍完整 smoke / 只生成报告。",
            ]
        )

    if plan.get("sig53_batch"):
        lead = "这是本批次的一份 Sig53 调制计划，等待单独确认。"
    elif plan.get("mode") == "pipeline":
        lead = "我理解你想跑完整实验。"
    else:
        lead = f"我理解你想只跑「{_stage_label(plan.get('stage'))}」阶段。"

    config = plan.get("config") or {}
    preset = plan.get("preset")
    conditions = "、".join(_summary_channel_label(channel) for channel in (config.get("conditions") or ["awgn"]))
    lines = [lead, ""]
    stage = plan.get("stage")
    if stage == "signal_synthesis":
        prefix = "这是 formal 高成本计划：" if preset == "formal" else "计划使用 smoke："
        lines.append(
            f"{prefix}{config.get('scenes')} scenes，"
            f"调制 {MODULATION_LABELS.get(config.get('modulation'), config.get('modulation'))}；"
            f"本次生成信道：{conditions}。"
        )
    elif stage == "iq_imaging":
        selection = describe_iq_rows(config.get("rows") or [])
        condition = (
            "全部信道" if config.get("condition") == "all" else _summary_channel_label(str(config.get("condition")))
        )
        representation = config.get("representation", "constellation_iq")
        image_label = IQ_REPRESENTATION_LABELS.get(representation, representation)
        lines.append(f"输入数据集：{config.get('dataset') or config.get('data_path') or '未解析'}。")
        lines.append(f"{preset}：图像类型 {image_label}，绘制 {condition}，定位 {selection}。")
        lines.append(
            f"图片颜色：{'灰度' if config.get('color_mode') == 'grayscale' else '彩色（伪彩色）'}，用于可视化预览。"
        )
        if config.get("condition") == "all":
            images_per_row = 2 if representation == PAIRED_IQ_EXPORT else 1
            lines.append(f"每个信道各输出 {len(config.get('rows') or [0]) * images_per_row} 张图，文件名包含信道名称。")
    elif stage == "fingerprint_detect":
        model_label = (
            "复用正式 3000 样本模型（仅评估）"
            if config.get("model_mode") == "use_formal_3000"
            else "使用当前数据集重新训练"
        )
        lines.append(f"模型来源：{model_label}。")
        training = (
            "epochs 不适用；只对当前数据提取 token 并推理。"
            if config.get("model_mode") == "use_formal_3000"
            else f"{config.get('epochs')} epochs。"
        )
        lines.append(f"{preset}：信道 {conditions}，{training} target PFA {config.get('target_pfa')}。")
        if config.get("model_mode") == "use_formal_3000":
            lines.append("检查点来自 work/tx_fingerprint/token_checkpoints；不会训练、复制或覆盖正式模型。")
    elif stage == "report":
        metrics = ",".join(config.get("metrics") or [])
        lines.append(f"{preset}：报告指标 {metrics}。")
    elif preset == "formal":
        detector = (
            "检测阶段复用正式 3000 样本模型，不重新训练"
            if config.get("model_mode") == "use_formal_3000"
            else f"{config.get('epochs')} epochs"
        )
        lines.append(
            f"这是 formal 高成本计划：{config.get('scenes')} scenes、{conditions}、{detector}，token cache 约 118 GiB。"
        )
    else:
        lines.append(f"计划使用 smoke：{config.get('scenes')} scenes、{conditions}、{config.get('epochs')} epoch。")
    if plan.get("mode") == "pipeline" and config.get("dataset_conditions"):
        generated = "、".join(_summary_channel_label(channel) for channel in config["dataset_conditions"])
        lines.append(f"生成信道：{generated}。检测信道：{conditions}。")

    if plan.get("stage") == "signal_synthesis" or plan.get("mode") == "pipeline":
        lines.append(f"调制方式：{MODULATION_LABELS.get(config.get('modulation'), config.get('modulation', 'qpsk'))}。")
        if config.get("pool_mode") == "sig53":
            source = config.get("source") or {}
            lines.append(f"基带来源：本地 Sig53（{config.get('sig53_root')}）。")
            if source:
                modulation = source.get("modulation", config.get("modulation", "qpsk"))
                selection = (
                    "按原始样本索引选取" if source.get("requested_indices")
                    else f"选样种子 {source['selection_seed']}"
                )
                lines.append(
                    f"数据版本 {source['sig53_release']}，LMDB {source['sig53_lmdb_relpath']}，"
                    f"选取 {source['source_count']} 条 {MODULATION_LABELS.get(modulation, modulation)} IQ，{selection}。"
                )
            lines.append("验收证据包含六项指纹评估报告和 sig53_provenance.csv。")
        else:
            lines.append(f"源信号生成方式：{'独立生成新波形池' if config.get('fresh') else '扩展原始波形池'}。")

    if plan.get("stage_params"):
        lines.extend(["", "逐阶段参数确认："])
        for skill_id, params in plan["stage_params"].items():
            spec = get_skill(skill_id)
            lines.append(f"【{spec.label}】")
            for key, value in params.items():
                if key == "impairments":
                    if params.get("profile_mode") == "custom":
                        lines.extend(f"- {name}：{number}" for name, number in value.items())
                    continue
                parameter = spec.parameter(key)
                label = parameter.label if parameter else key
                formatted = "、".join(str(item) for item in value) if isinstance(value, list) else str(value)
                if key == "model_mode":
                    formatted = "复用正式 3000 样本模型（仅评估）" if value == "use_formal_3000" else "新数据集重新训练"
                elif key == "profile_mode":
                    formatted = PROFILE_MODE_LABELS.get(formatted, formatted)
                elif key == "representation":
                    formatted = IQ_REPRESENTATION_LABELS.get(formatted, formatted)
                elif key == "epochs" and params.get("model_mode") == "use_formal_3000":
                    formatted = "不适用（不重新训练）"
                if key == "condition" and value == "all":
                    formatted = "全部信道（每个信道分别绘图，文件名包含信道名称）"
                lines.append(f"- {label}（{key}）：{formatted}")
        lines.append("后续步骤使用本次生成的数据和结果；检测的双分支表示固定，成像选项只影响预览图。")
        if plan.get("config", {}).get("model_mode") == "use_formal_3000":
            lines.append("token 缓存保存在本次运行目录；复用模式不复制或覆盖原有正式检查点。")
        else:
            lines.append("检查点和缓存保存在本次运行目录；不写入原有正式检查点目录。")

    steps = plan.get("steps") or []
    if steps:
        lines.append("执行顺序：" + " → ".join(_stage_label(step["step_id"]) for step in steps))
    if plan.get("skipped"):
        lines.append("已自动跳过：" + "、".join(_stage_label(item["step_id"]) for item in plan["skipped"]))
    if any(step.get("reason") == "prerequisite" for step in steps):
        lines.append("缺少的上游产物已自动补齐。")

    if plan.get("blockers"):
        lines.extend(["", "但这个计划现在不能执行："])
        lines.extend(f"- {item}" for item in plan["blockers"])
        lines.append("请先处理这些问题，或者换一个运行目录。")
    else:
        execution_note = "核对命令并确认后即可执行。"
        if execution_requested:
            execution_note = "参数已提交，将直接执行；进度和结果会在此更新。"
        elif record.get("status") in {"running", "completed", "failed"}:
            execution_note = "本任务的执行配置与命令已记录。"
        lines.extend(
            [
                f"运行目录：{plan.get('run_root')}",
                execution_note,
            ]
        )
    return "\n".join(lines)


def progress_message(record: dict[str, Any]) -> str:
    plan = record.get("plan") or {}
    steps = plan.get("steps") or []
    manifest = _load_manifest(record)
    if not manifest:
        return "正在启动执行…"
    completed = manifest.get("steps") or []
    total = len(steps) or len(completed)
    done = len(completed)
    if done >= total:
        return "正在收尾并写入证据清单…"
    current = steps[done] if done < len(steps) else None
    suffix = f"当前步骤：「{_stage_label(current['step_id'])}」。" if current else ""
    return f"正在执行：{done}/{total} 步已完成。{suffix}"


def _detection_metrics(root: Path) -> dict[str, Any] | None:
    try:
        path = (root / "result" / "all_channels.json").resolve(strict=True)
        if not path.is_relative_to(root.resolve()):
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    channels = payload.get("conditions") if isinstance(payload, dict) else None
    if not isinstance(channels, dict):
        return None

    result_channels = [channel for channel in DETECTION_TABLE_CHANNELS if channel in channels]
    try:
        result_channels.extend(
            channel for channel in ordered_conditions(channels) if channel not in DETECTION_TABLE_CHANNELS
        )
    except ValueError:
        result_channels.extend(channel for channel in channels if channel not in DETECTION_TABLE_CHANNELS)
    rows = []
    for channel in result_channels:
        entry = channels.get(channel)
        if not isinstance(entry, dict):
            continue
        features = entry.get("features")
        if not isinstance(features, dict):
            continue
        cells = []
        for feature, _ in DETECTION_FEATURES:
            metrics = features.get(feature)
            if not isinstance(metrics, dict):
                cells = []
                break
            auc, pd, pfa = (metrics.get(key) for key in ("auc", "pd", "pfa"))
            if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in (auc, pd, pfa)):
                cells = []
                break
            cells.append({"auc": auc, "pd": pd, "pfa": pfa})
        if cells:
            rows.append(
                {
                    "key": channel,
                    "label": _detection_channel_label(channel),
                    "cells": cells,
                }
            )
    if not rows:
        return None
    return {
        "columns": [{"key": key, "label": label} for key, label in DETECTION_FEATURES],
        "rows": rows,
    }


def _detection_channel_label(channel: str) -> str:
    if channel in DETECTION_TABLE_CHANNEL_LABELS:
        return DETECTION_TABLE_CHANNEL_LABELS[channel]
    if channel.startswith("rician_k"):
        try:
            return f"莱斯 K={rician_k_db(channel):g} dB"
        except ValueError:
            pass
    return channel


def _summary_channel_label(channel: str) -> str:
    if channel in DETECTION_CHANNEL_LABELS:
        return DETECTION_CHANNEL_LABELS[channel]
    if channel.startswith("rician_k"):
        try:
            return f"Rician K={rician_k_db(channel):g} dB"
        except ValueError:
            pass
    return channel


def _completed_work(plan: dict[str, Any], previews: int, heatmaps: int, line_charts: int = 0) -> str:
    config = plan.get("config") or {}
    stage = plan.get("stage")
    params = {**config, **(plan.get("stage_params") or {}).get(stage, {})}
    scenes = params.get("scenes")
    if plan.get("mode") == "pipeline":
        signal = {**config, **(plan.get("stage_params") or {}).get("signal_synthesis", {})}
        sig53 = signal.get("pool_mode") == "sig53"
        outputs = []
        if signal.get("scenes") is not None:
            outputs.append(f"{signal['scenes']} 个派生数据场景" if sig53 else f"{signal['scenes']} 个源信号")
        if previews:
            outputs.append(f"{previews} 张预览图")
        if heatmaps:
            outputs.append(f"{heatmaps} 张结果热图")
        if line_charts:
            outputs.append(f"{line_charts} 张指标折线图")
        detection = {**config, **(plan.get("stage_params") or {}).get("fingerprint_detect", {})}
        if detection.get("model_mode") == "use_formal_3000":
            description = (
                "已完成信号生成 → 图像导出 → 指纹模型推理评估 → 报告汇总；检测阶段复用正式 3000 样本模型，未重新训练"
            )
        else:
            baseband = "Sig53 基带读取与数据构造" if sig53 else "信号生成"
            description = f"已完成{baseband} → 图像导出 → 指纹模型训练与测试 → 报告汇总"
        return description + (f"；本次生成 {'、'.join(outputs)}。" if outputs else "。")
    if stage == "signal_synthesis":
        modulation = MODULATION_LABELS.get(params.get("modulation"), params.get("modulation", ""))
        source = f"{scenes} 个{(' ' + modulation) if modulation else ''} 源信号" if scenes is not None else "源信号"
        fresh = params.get("fresh") is True or params.get("pool_mode") == "fresh"
        generated = params.get("dataset_conditions") or params.get("conditions") or list(CHANNELS)
        try:
            generated = ordered_conditions(generated)
        except (TypeError, ValueError):
            generated = list(generated)
        channel_names = "、".join(_summary_channel_label(channel) for channel in generated)
        description = (
            f"已{'独立' if fresh else ''}生成 {source}，并构建包含 {len(generated)} 种信道"
            f"（{channel_names}）、7 种指纹变体的数据集"
        )
        if params.get("snr_db") is not None:
            description += f"（SNR {params['snr_db']:g} dB）"
        return description + "。"
    if stage == "iq_imaging":
        representation = IQ_REPRESENTATION_LABELS.get(params.get("representation"), "信号图像")
        condition = params.get("condition")
        channel = "全部信道" if condition == "all" else DETECTION_CHANNEL_LABELS.get(condition, condition)
        channel_context = "全部信道的" if condition == "all" else f" {channel} 信道的" if channel else ""
        description = f"已将{channel_context}选定信号记录导出为"
        appearance = {"grayscale": "灰度", "color": "彩色"}.get(params.get("color_mode"), "")
        return description + (
            f" {previews} 张{appearance}{representation}。" if previews else f"{appearance}{representation}。"
        )
    if stage == "fingerprint_detect":
        conditions = params.get("conditions") or []
        channel = ""
        if len(conditions) == 1:
            channel = DETECTION_CHANNEL_LABELS.get(conditions[0], conditions[0]) + " 信道下的"
        elif conditions:
            channel = f"{len(conditions)} 种信道下的"
        epochs = f"（训练 {params['epochs']} 轮）" if params.get("epochs") is not None else ""
        if params.get("model_mode") == "use_formal_3000":
            if not conditions:
                scope = "全部所选信道"
            elif len(conditions) == 1:
                scope = DETECTION_CHANNEL_LABELS.get(conditions[0], conditions[0]) + " 信道"
            else:
                scope = f"{len(conditions)} 种信道"
            return f"已使用正式 3000 样本模型完成推理评估（范围：{scope}），检测结果已保存；本次未重新训练。"
        return f"已完成 {channel}指纹模型训练与测试{epochs}，检测结果已保存。"
    if stage == "report":
        figures = []
        if heatmaps:
            figures.append(f"{heatmaps} 张结果热图")
        if line_charts:
            figures.append(f"{line_charts} 张指标折线图")
        images = "及 " + "、".join(figures) if figures else ""
        return f"已汇总检测结果，生成实验报告、指标汇总数据{images}。"
    return "已完成本次任务，生成的文件见下方。"


def result_view(record: dict[str, Any]) -> dict[str, Any]:
    manifest = _load_manifest(record)
    plan = record.get("plan") or {}
    if manifest is None:
        return {
            "summary": "执行已结束，但缺少结果清单，暂时无法确认产物。",
            "artifacts": [],
            "images": [],
            "image_total": 0,
            "run_dir": record["run_dir"],
            "status": "unknown",
        }

    steps = manifest.get("steps") or []
    expected = len(plan.get("steps") or steps)
    succeeded = sum(1 for step in steps if step.get("exit_code") == 0)
    duration = sum(float(step.get("duration_seconds") or 0) for step in steps)
    status = manifest.get("status")
    label = "完整流程" if plan.get("mode") == "pipeline" else _stage_label(plan.get("stage"))
    if label == "-":
        label = "本次任务"
    lines = [f"{label}{'已完成' if status == 'completed' else '未完成'}"]
    elapsed = f"{duration:.1f} 秒" if duration < 60 else f"{int(duration // 60)} 分 {int(duration % 60)} 秒"
    overview = f"{succeeded}/{expected} 步成功 · 耗时 {elapsed}"
    contracts = manifest.get("contract_checks") or {}
    if contracts:
        passed = sum(value is True for value in contracts.values())
        overview += f" · 校验 {passed}/{len(contracts)} 通过"
    lines.append(overview)
    root = Path(record["run_dir"])
    detection_metrics = None
    if status == "completed" and contracts.get("validate_result") is True:
        detection_metrics = _detection_metrics(root)
        if detection_metrics:
            lines.extend(["", DETECTION_HEADING])
    artifacts = []
    for item in (manifest.get("artifacts") or {}).values():
        path = Path(item["path"])
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            relative = str(path)
        exists = bool(item.get("exists"))
        if relative.startswith("iq_images/") and path.suffix.lower() == ".png":
            exists = exists and path.is_file()
        artifacts.append(
            {
                "name": path.name,
                "relative_path": relative,
                "path": str(path),
                "size": _format_bytes(item.get("size_bytes")),
                "exists": exists,
            }
        )
    failure = manifest.get("failure")
    if failure:
        message = str(failure.get("message") or "")
        lines.append("")
        if message.startswith("interrupted"):
            lines.append("执行被中断：服务重启或后台进程退出。")
        else:
            lines.append(f"失败步骤：{_stage_label(failure.get('step_id'))}（退出码 {failure.get('exit_code')}）。")
        lines.append("展开下方详情可查看错误和日志位置。")

    available = [item for item in artifacts if item["exists"]]
    key_files = []
    for filename, title in (
        ("dataset.h5", "信号数据"),
        ("source_pool.h5", "源信号"),
        ("sig53_provenance.csv", "Sig53 逐条溯源清单"),
        ("all_channels.json", "检测结果"),
        ("report.md", "汇总报告"),
        ("combined.json", "汇总数据"),
    ):
        item = next((artifact for artifact in available if artifact["name"] == filename), None)
        if item:
            key_files.append(f"- {title}：{item['relative_path']}")
    previews = [
        item for item in available if item["relative_path"].startswith("iq_images/") and item["name"].endswith(".png")
    ]
    report_images = [
        item for item in available if item["relative_path"].startswith("report/") and item["name"].endswith(".png")
    ]
    line_charts = [item for item in report_images if item["name"] == "line_chart.png"]
    heatmaps = [item for item in report_images if item["name"] != "line_chart.png"]
    if status == "completed":
        lines.insert(2, _completed_work(plan, len(previews), len(heatmaps), len(line_charts)))
    if previews:
        key_files.append(f"- 预览图：{len(previews)} 张（iq_images/）")
    if heatmaps:
        key_files.append(f"- 结果热图：{len(heatmaps)} 张（report/）")
    for item in line_charts:
        key_files.append(f"- 指标折线图：{item['relative_path']}")
    if not key_files and available:
        key_files = [f"- {item['relative_path']}" for item in available[:3]]
        if len(available) > 3:
            key_files.append(f"- 共 {len(available)} 个文件，展开详情查看全部。")
    if key_files:
        lines.extend(["", "主要产物", *key_files])
    preview_source = line_charts + previews + heatmaps
    image_total = len(preview_source)
    image_previews = []
    run_id = record.get("id")
    if run_id:
        first_of_each = [
            next((item for item in previews if Path(item["relative_path"]).parent.name == key), None)
            for key in IQ_EXPORT_PAIR
        ]
        displayed = first_of_each if all(first_of_each) else preview_source[:2]
        for item in displayed:
            relative_path = str(item["relative_path"]).replace("\\", "/")
            representation = Path(relative_path).parent.name
            image_previews.append(
                {
                    "relative_path": relative_path,
                    "url": (f"/api/runs/{quote(str(run_id), safe='')}/images/{quote(relative_path, safe='/')}"),
                    **({"label": IQ_REPRESENTATION_LABELS[representation]} if representation in IQ_EXPORT_PAIR else {}),
                }
            )
    missing = len(artifacts) - len(available)
    if missing:
        lines.append(f"注意：有 {missing} 个预期文件缺失，见详情。")
    lines.extend(["", "保存位置", str(root)])
    if status == "completed" and (
        plan.get("mode") == "pipeline" or plan.get("stage") in {"fingerprint_detect", "report"}
    ):
        has_report = any(item["name"] == "report.md" for item in available)
        lines.extend(["", "实验效果请查看报告。" if has_report else "流程执行完成，实验效果待评估。"])
    return {
        "summary": "\n".join(lines),
        "artifacts": artifacts,
        "images": image_previews,
        "image_total": image_total,
        "run_dir": str(root),
        "status": status,
        "scientific_status": manifest.get("scientific_status", "not_assessed"),
        "contracts": [
            {"label": _stage_label(step_id).replace(" contract", "校验"), "passed": passed}
            for step_id, passed in contracts.items()
        ],
        "failure": failure,
        "detection_metrics": detection_metrics,
        "manifest_path": manifest.get("manifest_path") or str(root / "agent_manifest.json"),
        "summary_path": manifest.get("summary_path") or str(root / "execution_summary.md"),
    }


def imaging_result_answer(record: dict[str, Any]) -> str:
    status = record.get("status")
    if status != "completed":
        return {
            "planned": "这次绘图还在等待执行确认，当前计划没有出图。",
            "running": "这次绘图正在进行，等文件校验完成后会显示结果。",
        }.get(status, "最近一次绘图未完成。可以在任务详情中查看失败步骤和已有文件。")

    result = result_view(record)
    images = [
        Path(item["relative_path"]) for item in result["artifacts"]
        if item["exists"] and item["relative_path"].startswith("iq_images/")
        and item["name"].endswith(".png") and Path(item["path"]).is_file()
    ]
    if not images:
        return "这次任务已结束，但目前在结果目录里找不到可预览的 PNG。"
    config = (record.get("plan") or {}).get("config") or {}
    representation = config.get("representation", "constellation_iq")
    if representation == PAIRED_IQ_EXPORT:
        groups = []
        for key in IQ_EXPORT_PAIR:
            count = sum(path.parent.name == key for path in images)
            groups.append(f"{count} 张{IQ_REPRESENTATION_LABELS[key]}（iq_images/{key}/）")
        return f"这次任务的结果目录中有{'，'.join(groups)}。可以在「输出结果」查看两类预览和全部文件。"
    label = IQ_REPRESENTATION_LABELS.get(representation, "信号图像")
    if representation == "constellation_iq":
        return f"这次导出了 {len(images)} 张{label}。星座密度和 I/Q 分量在同一张图里。需要分开看时，可以选择「星座图和原始 I/Q 图（分别导出）」。"
    return f"这次导出了 {len(images)} 张{label}，文件在「输出结果」的 iq_images/ 中。"


def result_message(record: dict[str, Any]) -> str:
    return result_view(record)["summary"]


def build_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    created_at = record.get("created_at")
    updated_at = record.get("updated_at") or created_at
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "kind": "request",
            "content": record.get("request", ""),
            "created_at": created_at,
        }
    ]
    plan = record.get("plan") or {}
    if plan:
        messages.append(
            {
                "role": "assistant",
                "kind": "error" if plan.get("mode") == "error" else "plan",
                "content": plan_message(record),
                "created_at": updated_at,
            }
        )

    status = record.get("status")
    if status == "running":
        messages.append(
            {
                "role": "assistant",
                "kind": "progress",
                "content": progress_message(record),
                "created_at": updated_at,
            }
        )
    elif status in {"completed", "failed"}:
        messages.append(
            {
                "role": "assistant",
                "kind": "complete" if status == "completed" else "error",
                "content": result_message(record),
                "created_at": updated_at,
            }
        )
    return messages
