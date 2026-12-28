from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from .llm_dialogue import DialogueError, merge_params
from .planning import pipeline_plan, seal_plan
from .skill_draft import attach_profile, custom_profile
from .skills_catalog import SKILLS, get_skill, pipeline_defaults


def normalize_pipeline_params(raw: dict[str, Any], preset: str) -> dict[str, dict[str, Any]]:
    unknown = set(raw) - set(SKILLS)
    if unknown:
        raise DialogueError(f"完整流程不支持这些参数组：{', '.join(sorted(unknown))}")
    stages = pipeline_defaults(preset)
    for skill_id, defaults in stages.items():
        patch = raw.get(skill_id, {})
        if not isinstance(patch, dict):
            raise DialogueError(f"{skill_id} 参数必须是对象")
        allowed = {parameter.key for parameter in get_skill(skill_id).parameters if parameter.kind != "path"}
        sig53 = skill_id == "signal_synthesis"
        unsupported = set(patch) - allowed
        if unsupported:
            raise DialogueError(f"{skill_id} 不支持这些参数：{', '.join(sorted(unsupported))}")
        if sig53:
            if patch.get("pool_mode", "sig53") != "sig53":
                raise DialogueError("本项目的基带来源固定为本地 Sig53。")
            modulation = patch.get("modulation", defaults["modulation"])
            if not isinstance(modulation, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", modulation.lower()):
                raise DialogueError("请输入有效的 Sig53 调制名称。")
            indices = patch.get("sig53_indices")
            if indices is not None and (
                not isinstance(indices, list) or not indices
                or any(type(index) is not int or index < 0 for index in indices)
                or len(set(indices)) != len(indices)
            ):
                raise DialogueError("Sig53 样本索引须为互不重复的非负整数。")
            scenes = len(indices) if indices is not None else patch.get("scenes", defaults["scenes"])
            if type(scenes) is not int or scenes < 1:
                raise DialogueError("Sig53 场景数须为正整数。")
            patch = {key: value for key, value in patch.items()
                     if key not in {"pool_mode", "modulation", "scenes", "sig53_indices"}}
        draft = merge_params({"skill": skill_id, "params": defaults}, patch)
        if draft["errors"]:
            raise DialogueError(f"{get_skill(skill_id).label}：{'；'.join(draft['errors'])}")
        params = draft["params"]
        if sig53:
            params.update(pool_mode="sig53", modulation=modulation.lower(), scenes=scenes)
            if indices is not None:
                params["sig53_indices"] = indices
        for key, value in params.items():
            values = value.values() if isinstance(value, dict) else [value]
            if any(isinstance(item, float) and not math.isfinite(item) for item in values):
                raise DialogueError(f"{skill_id}.{key} 必须是有限数值")
            if key.endswith("seed") and value < 0:
                raise DialogueError(f"{skill_id}.{key} 不能小于 0")
        if skill_id in {"signal_synthesis", "iq_imaging"} and params.get("length") != 2048:
            raise DialogueError("完整流程的 64×32 检测采样协议要求 IQ 长度为 2048")
        stages[skill_id] = params

    available = stages["signal_synthesis"]["dataset_conditions"]
    if not available:
        raise DialogueError("完整流程必须先至少选择一种生成信道。")
    imaging = stages["iq_imaging"]
    detection = stages["fingerprint_detect"]
    if "condition" not in raw.get("iq_imaging", {}):
        imaging["condition"] = "all"
    if "conditions" not in raw.get("fingerprint_detect", {}):
        detection["conditions"] = list(available)
    if detection["conditions"] == ["all"]:
        detection["conditions"] = list(available)
    if any(condition not in available for condition in detection["conditions"]):
        raise DialogueError("完整流程的检测信道必须来自本次生成的数据集。")
    if imaging["condition"] != "all" and imaging["condition"] not in available:
        raise DialogueError("完整流程的成像信道必须来自本次生成的数据集。")
    rows = imaging["rows"]
    if any(isinstance(row, bool) or not isinstance(row, int) or row < 0 for row in rows):
        raise DialogueError("成像行号必须是非负整数")
    if rows != sorted(set(rows)):
        raise DialogueError("成像行号必须升序排列，且不能重复")
    if max(rows) >= stages["signal_synthesis"]["scenes"] * 7:
        raise DialogueError("成像行号超出本次数据集范围（每个场景在每个信道含 7 个变体）")
    prefix = imaging["prefix"]
    if (
        not prefix
        or prefix in {".", ".."}
        or any(character in prefix for character in '\\/<>:"|?*')
        or any(ord(character) < 32 for character in prefix)
    ):
        raise DialogueError("文件名前缀不能包含路径分隔符或文件名非法字符")
    return stages


def build_pipeline_from_params(
    project_root: Path,
    run_root: Path,
    preset: str,
    stages: dict[str, dict[str, Any]],
    thread_id: str,
) -> dict[str, Any]:
    profile_options, profile_payload = custom_profile(stages["signal_synthesis"], run_root)
    plan = pipeline_plan(
        project_root,
        run_root,
        preset,
        stage_params=stages,
        profile_options=profile_options,
    )
    attach_profile(plan, profile_options, profile_payload)
    plan["requires_approval"] = preset != "smoke" or stages != pipeline_defaults("smoke")
    plan["chat_thread_id"] = thread_id
    plan["stage_params"] = stages
    return seal_plan(plan)
