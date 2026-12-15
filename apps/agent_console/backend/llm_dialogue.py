from __future__ import annotations

import copy
import json
from typing import Any

from .model_client import complete_json
from .settings import Settings
from .skill_draft import new_draft
from .skills_catalog import (
    DEFAULT_IMPAIRMENTS,
    IMPAIRMENT_SPECS,
    SKILLS,
    get_skill,
    validate_params,
)


ACTIONS = {"continue", "explain", "execute", "cancel"}
SKILL_IDS = set(SKILLS)


class DialogueError(ValueError):
    pass


SYSTEM_PROMPT = """You are the dialogue layer of a local RF fingerprint engineering agent.
Return exactly one JSON object with keys:
{"action":"continue|explain|execute|cancel","skill":"keep|none|signal_synthesis|iq_imaging|fingerprint_detect|report","set_params":{},"reply":"short Chinese text"}

Rules:
1. Understand the user's latest message in context, including negation, corrections, and references such as "还是刚才那个".
2. Use "continue" when the user is choosing a skill or changing parameters.
3. Use "execute" only when a plan already exists and the user clearly asks to run that existing plan. For execute, skill must be "keep" and set_params must be empty.
4. Use "explain" for questions, small talk, unsupported changes, or when the user does not want to run anything. The reply must be self-contained.
5. Use "cancel" only when the user abandons the current configuration.
6. If the user changes skill, set skill to the new skill and include only parameters the user explicitly stated.
7. If no skill is selected yet and the request is unclear, use skill="none" and action="explain".
8. set_params may contain only parameter keys listed below. Never invent keys.
9. reply is a concise Chinese acknowledgement or explanation. Do not ask for missing parameters; the deterministic layer will ask.
10. Never claim that anything has executed or produced results.
11. Signal generation always produces all five channels awgn, rayleigh, rician_k0, rician_k6, rician_k12. It cannot select one channel. If the user wants one channel, explain that iq_imaging or fingerprint_detect supports a channel selection.
12. If the user says they do not want to choose a channel and want to proceed, do not set a channel; use continue or execute according to whether a plan exists.
13. Never output shell commands, paths, URLs, or arbitrary code.

Skill catalog:
__CATALOG__
"""


def _parameter_text(parameter: Any) -> str:
    details = [parameter.kind, "required" if parameter.required else "optional"]
    if parameter.choices:
        details.append("choices=" + "/".join(parameter.choices))
    if parameter.minimum is not None:
        details.append(f"min={parameter.minimum:g}")
    if parameter.maximum is not None:
        details.append(f"max={parameter.maximum:g}")
    if parameter.default is not None:
        details.append(f"default={parameter.default}")
    return ", ".join(details)


def _catalog_text() -> str:
    lines: list[str] = []
    for skill in SKILLS.values():
        lines.append(f"## {skill.skill_id} ({skill.label})")
        lines.append(skill.summary)
        lines.append("Parameters:")
        for parameter in skill.parameters:
            lines.append(f"- {parameter.key}: {_parameter_text(parameter)}")
        if skill.skill_id == "signal_synthesis":
            lines.append("Impairment keys:")
            for impairment in IMPAIRMENT_SPECS:
                lines.append(f"- {impairment.key}: default={impairment.default:g}, unit={impairment.unit}")
        lines.append("Fixed rules:")
        lines.extend(f"- {rule}" for rule in skill.fixed_rules)
        lines.append("")
    return "\n".join(lines)


def _history_text(messages: list[dict[str, Any]], user_message: str) -> str:
    selected = [item for item in messages if item.get("role") in {"user", "assistant"}][-10:]
    if selected and selected[-1].get("role") == "user" and selected[-1].get("content") == user_message:
        selected = selected[:-1]
    lines: list[str] = []
    for message in selected:
        content = str(message.get("content") or "").strip().replace("\r", "")
        if len(content) > 1200:
            content = content[:1200] + "…"
        role = "USER" if message.get("role") == "user" else "ASSISTANT"
        lines.append(f"{role}: {content}")
    return "\n".join(lines) or "(no previous messages)"


def _user_prompt(
    draft: dict[str, Any] | None,
    messages: list[dict[str, Any]],
    user_message: str,
    run_status: str | None,
) -> str:
    current = None
    if draft is not None:
        current = {
            "skill": draft.get("skill"),
            "params": draft.get("params"),
            "has_plan": bool(draft.get("plan")),
            "run_id": draft.get("run_id"),
            "run_status": run_status,
        }
    return "\n".join(
        [
            "Conversation:",
            _history_text(messages, user_message),
            "",
            "Current draft:",
            json.dumps(current, ensure_ascii=False, indent=2),
            "",
            "Latest user message:",
            user_message,
            "",
            "Return the JSON object now.",
        ]
    )


def interpret_dialogue(
    settings: Settings,
    draft: dict[str, Any] | None,
    messages: list[dict[str, Any]],
    user_message: str,
    run_status: str | None = None,
) -> dict[str, Any]:
    payload = complete_json(
        settings,
        SYSTEM_PROMPT.replace("__CATALOG__", _catalog_text()),
        _user_prompt(draft, messages, user_message, run_status),
        timeout_seconds=60.0,
    )
    return parse_dialogue_payload(payload, current_skill=(draft or {}).get("skill"))


def parse_dialogue_payload(payload: dict[str, Any], current_skill: str | None = None) -> dict[str, Any]:
    required = {"action"}
    allowed = required | {"skill", "set_params", "reply"}
    if not required <= set(payload) or not set(payload) <= allowed:
        raise DialogueError(f"dialogue keys must be {sorted(required)} with optional skill/set_params/reply")

    action = payload["action"]
    if action not in ACTIONS:
        raise DialogueError(f"unsupported action: {action!r}")
    skill = payload.get("skill", "keep")
    if skill not in SKILL_IDS | {"keep", "none"}:
        raise DialogueError(f"unsupported skill: {skill!r}")
    patch = payload.get("set_params", {})
    if not isinstance(patch, dict):
        raise DialogueError("set_params must be a JSON object")
    if len(patch) > 32:
        raise DialogueError("set_params has too many keys")
    reply = payload.get("reply", "")
    if not isinstance(reply, str) or len(reply) > 2000:
        raise DialogueError("reply must be a string of at most 2000 characters")

    if action in {"execute", "cancel"} and patch:
        raise DialogueError(f"{action} cannot change parameters")
    if action == "execute" and skill not in {"keep", "none"}:
        raise DialogueError("execute must keep the current skill")
    if action == "continue" and skill in {"keep", "none"} and current_skill is None:
        raise DialogueError("continue requires a concrete skill when no draft exists")
    if skill in {"keep", "none"} and action == "continue" and current_skill is None:
        raise DialogueError("no skill selected")

    return {
        "action": action,
        "skill": skill,
        "set_params": patch,
        "reply": reply.strip(),
    }


def merge_params(draft: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    skill = draft["skill"]
    spec = get_skill(skill)
    updated = copy.deepcopy(draft)
    params = dict(updated.get("params") or {})
    explicit = set(updated.get("explicit") or [])

    for key, raw_value in patch.items():
        parameter = spec.parameter(key)
        if parameter is None:
            raise DialogueError(f"{skill} does not support parameter {key!r}")
        if key == "impairments":
            if not isinstance(raw_value, dict):
                raise DialogueError("impairments must be a JSON object")
            unknown = sorted(set(raw_value) - set(DEFAULT_IMPAIRMENTS))
            if unknown:
                raise DialogueError(f"unknown impairment keys: {', '.join(unknown)}")
            base = dict(params.get("impairments") or DEFAULT_IMPAIRMENTS)
            base.update(raw_value)
            params["impairments"] = base
            if "profile_mode" not in patch:
                params["profile_mode"] = "custom"
            updated["impairments_explicit"] = True
        else:
            params[key] = _coerce_value(parameter.kind, parameter.choices, raw_value, key)
        explicit.add(key)

    updated["params"] = params
    updated["explicit"] = sorted(explicit)
    updated["errors"] = validate_params(skill, params)
    updated.pop("notice", None)
    return updated


def draft_for_skill(skill: str, message: str, project_root: Any) -> dict[str, Any]:
    return new_draft(skill, message, project_root)


def _coerce_value(kind: str, choices: tuple[str, ...], value: Any, key: str) -> Any:
    if kind == "int":
        if isinstance(value, bool):
            raise DialogueError(f"{key} must be an integer")
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(value.strip())
        raise DialogueError(f"{key} must be an integer")
    if kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise DialogueError(f"{key} must be a number")
        try:
            return float(value)
        except ValueError as error:
            raise DialogueError(f"{key} must be a number") from error
    if kind == "enum":
        if not isinstance(value, str) or value not in choices:
            raise DialogueError(f"{key} must be one of {', '.join(choices)}")
        return value
    if kind == "list":
        if isinstance(value, str):
            value = [item.strip() for item in value.split(",") if item.strip()]
        if not isinstance(value, list):
            raise DialogueError(f"{key} must be a list")
        return value
    if kind == "json":
        return value
    if kind == "path":
        if not isinstance(value, str) or not value.strip():
            raise DialogueError(f"{key} must be a path string")
        return value.strip()
    if kind == "str":
        return str(value)
    return value
