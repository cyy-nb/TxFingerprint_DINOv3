from __future__ import annotations

import math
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
        unsupported = set(patch) - allowed
        if unsupported:
            raise DialogueError(f"{skill_id} 不支持这些参数：{', '.join(sorted(unsupported))}")
        draft = merge_params({"skill": skill_id, "params": defaults}, patch)
        if draft["errors"]:
            raise DialogueError(f"{get_skill(skill_id).label}：{'；'.join(draft['errors'])}")
        params = draft["params"]
        for key, value in params.items():
            values = value.values() if isinstance(value, dict) else [value]
            if any(isinstance(item, float) and not math.isfinite(item) for item in values):
                raise DialogueError(f"{skill_id}.{key} 必须是有限数值")
            if key.endswith("seed") and value < 0:
                raise DialogueError(f"{skill_id}.{key} 不能小于 0")
        if skill_id in {"signal_synthesis", "iq_imaging"} and params.get("length") != 2048:
            raise DialogueError("完整流程的 64×32 检测采样协议要求 IQ 长度为 2048")
        stages[skill_id] = params

    imaging = stages["iq_imaging"]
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
    plan["chat_thread_id"] = thread_id
    plan["stage_params"] = stages
    return seal_plan(plan)
