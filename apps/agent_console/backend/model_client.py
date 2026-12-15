from __future__ import annotations

import json
from typing import Any

import httpx

from .settings import Settings


class ModelError(RuntimeError):
    pass


def _chat_completions_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _extract_content(payload: dict[str, Any]) -> str:
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ModelError(f"invalid chat completion response: {error}") from error
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    raise ModelError("chat completion content is not text")


def _parse_json_content(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3]
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ModelError("model response does not contain a JSON object")
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise ModelError(f"model response is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ModelError("model response JSON is not an object")
    return payload


def complete_json(
    settings: Settings,
    system_prompt: str,
    user_prompt: str,
    timeout_seconds: float = 45.0,
) -> dict[str, Any]:
    if not settings.model_configured:
        raise ModelError("model is not configured")

    body: dict[str, Any] = {
        "model": settings.model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    headers: dict[str, str] = {}
    if settings.model_api_key:
        headers["Authorization"] = f"Bearer {settings.model_api_key}"
    url = _chat_completions_url(settings.model_base_url)

    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            response = client.post(url, json=body, headers=headers)
            if response.status_code in {400, 404, 422}:
                body.pop("response_format", None)
                response = client.post(url, json=body, headers=headers)
            response.raise_for_status()
    except httpx.HTTPError as error:
        raise ModelError(f"model request failed: {error}") from error

    try:
        payload = response.json()
    except ValueError as error:
        raise ModelError("model response is not JSON") from error
    return _parse_json_content(_extract_content(payload))


def test_model(settings: Settings, timeout_seconds: float = 30.0) -> str:
    payload = complete_json(
        settings,
        'Return only JSON: {"ok": true, "message": "short text"}.',
        "Reply with the JSON object now.",
        timeout_seconds=timeout_seconds,
    )
    if payload.get("ok") is not True:
        raise ModelError("model replied but did not return ok=true")
    message = payload.get("message")
    return str(message) if isinstance(message, str) and message.strip() else "ok"
