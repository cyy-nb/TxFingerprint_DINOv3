from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .iq_selection import describe_iq_rows
from .skills_catalog import CHANNELS, MODULATION_LABELS, get_skill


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


def plan_message(record: dict[str, Any]) -> str:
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

    if plan.get("mode") == "pipeline":
        lead = "我理解你想跑完整实验。"
    else:
        lead = f"我理解你想只跑「{_stage_label(plan.get('stage'))}」阶段。"

    config = plan.get("config") or {}
    preset = plan.get("preset")
    conditions = "、".join(config.get("conditions") or ["awgn"])
    lines = [lead, ""]
    stage = plan.get("stage")
    if stage == "signal_synthesis":
        prefix = "这是 formal 高成本计划：" if preset == "formal" else "计划使用 smoke："
        lines.append(
            f"{prefix}{config.get('scenes')} scenes，"
            f"调制 {MODULATION_LABELS.get(config.get('modulation'), config.get('modulation'))}；"
            "信号数据集固定包含 5 个信道："
            "awgn、rayleigh、rician_k0、rician_k6、rician_k12。"
        )
    elif stage == "iq_imaging":
        selection = describe_iq_rows(config.get("rows") or [])
        condition = "全部信道" if config.get("condition") == "all" else config.get("condition")
        lines.append(f"输入数据集：{config.get('dataset') or config.get('data_path') or '未解析'}。")
        lines.append(f"{preset}：图像类型 {config.get('representation')}，绘制 {condition}，定位 {selection}。")
        lines.append(
            f"图片颜色：{'灰度' if config.get('color_mode') == 'grayscale' else '彩色（伪彩色）'}，用于可视化预览。"
        )
        if config.get("condition") == "all":
            lines.append(f"每个信道各输出 {len(config.get('rows') or [0])} 张图，文件名包含信道名称。")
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

    if plan.get("stage") == "signal_synthesis" or plan.get("mode") == "pipeline":
        lines.append(f"调制方式：{MODULATION_LABELS.get(config.get('modulation'), config.get('modulation', 'qpsk'))}。")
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
        lines.extend(
            [
                f"运行目录：{plan.get('run_root')}",
                "核对命令并确认后即可执行。",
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

    rows = []
    for channel in DETECTION_TABLE_CHANNELS:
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
                    "label": DETECTION_TABLE_CHANNEL_LABELS[channel],
                    "cells": cells,
                }
            )
    if not rows:
        return None
    return {
        "columns": [{"key": key, "label": label} for key, label in DETECTION_FEATURES],
        "rows": rows,
    }


def _completed_work(plan: dict[str, Any], previews: int, heatmaps: int, line_charts: int = 0) -> str:
    config = plan.get("config") or {}
    stage = plan.get("stage")
    params = {**config, **(plan.get("stage_params") or {}).get(stage, {})}
    scenes = params.get("scenes")
    if plan.get("mode") == "pipeline":
        signal = {**config, **(plan.get("stage_params") or {}).get("signal_synthesis", {})}
        outputs = []
        if signal.get("scenes") is not None:
            outputs.append(f"{signal['scenes']} 个源信号")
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
            description = "已完成信号生成 → 图像导出 → 指纹模型训练与测试 → 报告汇总"
        return description + (f"；本次生成 {'、'.join(outputs)}。" if outputs else "。")
    if stage == "signal_synthesis":
        modulation = MODULATION_LABELS.get(params.get("modulation"), params.get("modulation", ""))
        source = f"{scenes} 个{(' ' + modulation) if modulation else ''} 源信号" if scenes is not None else "源信号"
        fresh = params.get("fresh") is True or params.get("pool_mode") == "fresh"
        description = (
            f"已{'独立' if fresh else ''}生成 {source}，并构建包含 {len(CHANNELS)} 种信道、7 种指纹变体的数据集"
        )
        if params.get("snr_db") is not None:
            description += f"（SNR {params['snr_db']:g} dB）"
        return description + "。"
    if stage == "iq_imaging":
        representation = {
            "constellation": "星座图",
            "constellation_iq": "星座与 I/Q 融合图",
            "raw_iq": "原始 I/Q 图",
            "i_only": "I 路图",
            "q_only": "Q 路图",
        }.get(params.get("representation"), "信号图像")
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
        artifacts.append(
            {
                "name": path.name,
                "relative_path": relative,
                "path": str(path),
                "size": _format_bytes(item.get("size_bytes")),
                "exists": bool(item.get("exists")),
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
        for item in preview_source[:2]:
            relative_path = str(item["relative_path"]).replace("\\", "/")
            image_previews.append(
                {
                    "relative_path": relative_path,
                    "url": (f"/api/runs/{quote(str(run_id), safe='')}/images/{quote(relative_path, safe='/')}"),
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
