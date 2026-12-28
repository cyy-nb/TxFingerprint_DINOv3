from __future__ import annotations

import copy
import json
from datetime import datetime
from typing import Any

from .model_client import complete_conversation, complete_json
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


SYSTEM_PROMPT = """You are a conversational assistant in an RF fingerprint research workspace. You can discuss any topic, explain concepts, help interpret results, and think through ideas with the user. Perform workflow routing only for a clear request to prepare, change, cancel, or execute a task.
Return exactly one JSON object with keys:
{"action":"continue|explain|execute|cancel","skill":"keep|none|signal_synthesis|iq_imaging|fingerprint_detect|report","set_params":{},"reply":"natural answer to the user"}

Rules:
1. Understand the user's latest message in context, including negation, corrections, and references such as "还是刚才那个".
2. Use "continue" when the user is choosing a skill or changing parameters.
3. Use "execute" only when a plan already exists and the user clearly asks to run that existing plan. For execute, skill must be "keep" and set_params must be empty.
4. Use "explain" for ordinary conversation, questions, discussing what an experiment could do, or interpreting a result. Use skill="keep" or "none" and an empty set_params. Answer the question naturally in reply. An existing draft or a mention of a stage, dataset, or workflow does not make the question a run request.
5. Use "cancel" only when the user abandons the current configuration.
6. If the user changes skill, set skill to the new skill and include only parameters the user explicitly stated.
7. If no skill is selected yet and the request is unclear, use skill="none" and action="explain".
8. set_params may contain only parameter keys listed below. Never invent keys.
9. Use the user's language and answer the user's actual point. In reply, explain your interpretation or answer in one or two natural sentences. Do not repeat the skill catalog, fixed rules, or a full parameter list; the application renders exact configuration details separately. Offer a skill only when it helps with their explicit task. For a workflow action leave any required parameter questions to the application.
10. State what ran or what results exist only when the conversation includes actual task evidence. Clearly distinguish interpretation from observation.
11. Signal generation parameter dataset_conditions holds the exact channels to generate. There is no fixed default list. Ask the user when channels are missing. Users may freely combine AWGN, Rayleigh, and any Rician K, or choose a single condition. Example for K=15 alone: ["rician_k15"]. Preserve append/remove wording: adding K=15 to an existing list appends rician_k15; it must not replace the existing list.
12. If the user says they do not want to choose a channel and want to proceed, do not invent a channel and do not execute; leave dataset_conditions unset so the application asks for one.
13. On a workflow action, the application supplies commands and paths. When answering a question, examples and code snippets are allowed as text.
14. Every new dataset uses local Sig53 clean training IQ. Use modulation identifiers from the user's request. The planner validates the actual local Sig53 inventory.
15. In IQ imaging, a request for both a constellation plot and a raw I/Q image means representation="constellation_and_iq" (two separate outputs). Use "constellation_iq" only for an explicitly requested fused image. A reply selecting a channel must not change the image type. Use the confirmed plan and result summary as the source of truth for what was produced.
16. Deleting previously generated files is separate from cancelling a draft. Never use "cancel" for a deletion request or claim that files have been removed. Explicit image deletions are handled by the application after confirmation.

Skill catalog:
__CATALOG__
"""

CONVERSATION_PROMPT = """You are a thoughtful conversational assistant in an RF fingerprint research workspace. Respond in the user's language.
Answer the user's actual question directly, then give the reasoning, context, or a concrete example that helps them understand. Use the conversation history to resolve references, follow corrections, and respond to follow-ups with new detail instead of repeating an earlier template.
The application may include a "Verified local facts" block. Treat those facts as authoritative for current state and current data counts. When verified facts conflict with an older chat message, rely on the verified facts and correct the stale point naturally. Tailor the response to the specific question; enumerate channels or modulation classes only when the request calls for a list, and keep the answer proportionate.
Be explicit about what is documented, what is inferred, and what is a suggestion. Never claim to have executed an action or changed files on this conversational path. Mention automatic mode or the relevant control only when the user asks to perform an action."""

FAILURE_CONVERSATION_PROMPT = """
Answer the latest troubleshooting question using the verified local facts below. If asked why, start with the direct cause and explain how it caused the failure. If asked how to change it, start with the specific control or input to change, then give concrete Web Agent steps and state what to verify. Respond to follow-ups in a different way if the user asks for a clearer explanation. Do not repeat the evidence card, run ID, full paths, or traceback unless specifically requested. Distinguish the failing step from other conditions that must be satisfied. Do not invent a replacement dataset or claim to have changed files, parameters, or run anything. If the evidence is insufficient, say which detail is still unknown.
"""

WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


def _runtime_clock_text() -> str:
    now = datetime.now().astimezone()
    offset = now.strftime("%z")
    timezone_label = f"UTC{offset[:3]}:{offset[3:]}" if offset else "local time"
    if now.tzname():
        timezone_label += f", {now.tzname()}"
    return (
        "Runtime clock supplied by the application: "
        f"{now.strftime('%Y-%m-%d %H:%M:%S')} {WEEKDAYS[now.weekday()]} ({timezone_label}). "
        "Use this clock when the user asks about the current date, time, or weekday."
    )


def _clip_excerpt(content: Any, limit: int) -> str:
    text = str(content or "").strip().replace("\r", "")
    if len(text) <= limit:
        return text
    tail_length = max(240, limit // 3)
    head_length = max(200, limit - tail_length - 3)
    return f"{text[:head_length]} … {text[-tail_length:]}"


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
        if skill.skill_id == "fingerprint_detect":
            lines.append(
                "Use the selected dataset's channel labels. Encode explicit Rician K values as "
                'rician_k15 for K=15 dB or rician_k-3p5 for K=-3.5 dB. Use ["all"] for all channels in the dataset.'
            )
        if skill.skill_id == "signal_synthesis":
            lines.append("Impairment keys:")
            for impairment in IMPAIRMENT_SPECS:
                lines.append(f"- {impairment.key}: default={impairment.default:g}, unit={impairment.unit}")
        lines.append("Fixed rules:")
        lines.extend(f"- {rule}" for rule in skill.fixed_rules)
        lines.append("")
    return "\n".join(lines)


def _history_text(messages: list[dict[str, Any]], user_message: str) -> str:
    selected = [
        item for item in messages if item.get("role") in {"user", "assistant"} and item.get("kind") != "diagnostic"
    ][-10:]
    if selected and selected[-1].get("role") == "user" and selected[-1].get("content") == user_message:
        selected = selected[:-1]
    lines: list[str] = []
    for message in selected:
        content = _clip_excerpt(message.get("content"), 1600)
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
        SYSTEM_PROMPT.replace("__CATALOG__", _catalog_text()) + "\n" + _runtime_clock_text(),
        _user_prompt(draft, messages, user_message, run_status),
        timeout_seconds=60.0,
    )
    return parse_dialogue_payload(payload, current_skill=(draft or {}).get("skill"))


def answer_conversation(settings: Settings, messages: list[dict[str, Any]], user_message: str) -> str:
    evidence = next((item["content"] for item in reversed(messages) if item.get("kind") == "failure_context"), None)
    verified = [
        _clip_excerpt(item.get("content"), 6000)
        for item in messages
        if item.get("kind") == "verified_context" and item.get("content")
    ]
    prompt = CONVERSATION_PROMPT + "\n" + _runtime_clock_text()
    if evidence:
        prompt += "\n" + FAILURE_CONVERSATION_PROMPT + "\nVerified local facts: " + evidence
    if verified:
        prompt += (
            "\nVerified local facts supplied by the application (authoritative for this reply; "
            "use them over stale details in older messages):\n"
            + "\n".join(verified[-3:])
        )
    excluded = {"brief", "progress", "diagnostic", "failure_context", "verified_context"}
    if evidence:
        excluded.update({"plan", "error"})
    history = [
        {"role": item["role"], "content": _clip_excerpt(item.get("content"), 1800)}
        for item in messages
        if item.get("role") in {"user", "assistant"}
        and item.get("kind") not in excluded
    ][-10:]
    if history and history[-1]["role"] == "user" and history[-1]["content"] == _clip_excerpt(user_message, 1800):
        history.pop()
    return complete_conversation(settings, [
        {"role": "system", "content": prompt},
        *history,
        {"role": "user", "content": user_message},
    ])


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
        if not isinstance(value, str) or (key != "condition" and value not in choices):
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
