from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import closing
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx

from .settings import Settings


class ModelError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


LOCAL_MODEL_LOCK = threading.RLock()
LOCAL_MODEL_KEEP_ALIVE = "10m"
LOCAL_MODEL_CONTEXT = 8192


def _ollama_url(settings: Settings, endpoint: str = "/api/chat") -> str:
    parsed = urlsplit(settings.model_base_url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ModelError("local model must use a loopback address")
    return urlunsplit((parsed.scheme, parsed.netloc, endpoint, "", ""))


def _local_sessions(settings: Settings) -> list[dict[str, str]]:
    path = settings.output_root / "local_model_sessions.json"
    if not path.exists():
        return []
    try:
        sessions = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(sessions, list) or any(
            not isinstance(session, dict) or set(session) != {"base_url", "model"}
            or not all(isinstance(value, str) and value for value in session.values())
            for session in sessions
        ):
            raise ValueError("invalid session records")
        return sessions
    except (OSError, ValueError) as error:
        raise ModelError(f"无法读取本地模型显存记录，未启动实验：{error}") from error


def _remember_local_model(settings: Settings) -> None:
    _ollama_url(settings)
    sessions = _local_sessions(settings)
    target = {"base_url": settings.model_base_url, "model": settings.model_name}
    if target not in sessions:
        sessions.append(target)
        path = settings.output_root / "local_model_sessions.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(sessions, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)


def _experiment_running(settings: Settings) -> bool:
    database = settings.output_root / "agent_console.sqlite3"
    if not database.is_file():
        return False
    with closing(sqlite3.connect(database)) as connection:
        return connection.execute("SELECT 1 FROM runs WHERE status='running' LIMIT 1").fetchone() is not None


def warm_local_model(settings: Settings) -> Literal["ready", "experiment_running", "disabled"]:
    if settings.model_provider != "local" or not settings.model_configured:
        return "disabled"
    with LOCAL_MODEL_LOCK:
        if _experiment_running(settings):
            return "experiment_running"
        try:
            with httpx.Client(timeout=httpx.Timeout(180, connect=3), trust_env=False) as client:
                client.get(_ollama_url(settings, "/api/ps"), timeout=3).raise_for_status()
                _remember_local_model(settings)
                response = client.post(
                    _ollama_url(settings),
                    json={
                        "model": settings.model_name,
                        "messages": [],
                        "stream": False,
                        "keep_alive": LOCAL_MODEL_KEEP_ALIVE,
                        "options": {"num_ctx": LOCAL_MODEL_CONTEXT},
                    },
                )
                response.raise_for_status()
        except (httpx.HTTPError, OSError) as error:
            raise ModelError(f"本地模型预加载失败：{error}") from error
    return "ready"


def unload_local_models(settings: Settings) -> None:
    with LOCAL_MODEL_LOCK:
        sessions = _local_sessions(settings)
        if not sessions:
            return
        try:
            with httpx.Client(timeout=30, trust_env=False) as client:
                for session in sessions:
                    local = Settings(
                        project_root=settings.project_root, output_root=settings.output_root,
                        static_dir=settings.static_dir, model_base_url=session["base_url"],
                        model_name=session["model"], model_provider="local",
                    )
                    response = client.post(
                        _ollama_url(local, "/api/generate"),
                        json={"model": local.model_name, "keep_alive": 0, "stream": False},
                    )
                    if response.status_code != 404:
                        response.raise_for_status()
                    model = local.model_name
                    aliases = {model, model + ":latest"} if ":" not in model.rsplit("/", 1)[-1] else {model}
                    deadline = time.monotonic() + 30
                    while True:
                        loaded = client.get(_ollama_url(local, "/api/ps"))
                        loaded.raise_for_status()
                        models = loaded.json()["models"]
                        if not isinstance(models, list) or any(not isinstance(item, dict) for item in models):
                            raise ValueError("invalid loaded-model list")
                        if not any(item.get("name") in aliases or item.get("model") in aliases for item in models):
                            break
                        if time.monotonic() >= deadline:
                            raise ModelError("本地模型显存释放超时，未启动实验。")
                        time.sleep(0.25)
            (settings.output_root / "local_model_sessions.json").unlink(missing_ok=True)
        except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as error:
            raise ModelError(f"无法确认本地模型已释放显存，未启动实验：{error}") from error


def _complete_local(
    settings: Settings, messages: list[dict[str, str]], timeout: float, *, structured: bool,
) -> str:
    with LOCAL_MODEL_LOCK:
        if _experiment_running(settings):
            raise ModelError("实验正在运行，本地模型已暂停以保留显存；请使用云模型或等待实验完成。")
        body = {
            "model": settings.model_name,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": LOCAL_MODEL_KEEP_ALIVE,
            "options": {
                "temperature": 0 if structured else 0.5,
                "num_ctx": LOCAL_MODEL_CONTEXT,
                "num_predict": 1024 if structured else 1536,
            },
        }
        if structured:
            body["format"] = "json"
        _remember_local_model(settings)
        try:
            with httpx.Client(timeout=max(timeout, 180), trust_env=False) as client:
                response = client.post(_ollama_url(settings), json=body)
                response.raise_for_status()
                content = response.json()["message"]["content"]
                if not isinstance(content, str):
                    raise ModelError("local model response is not text")
                return content
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            raise ModelError(f"local model request failed: {error}") from error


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


def _complete(
    settings: Settings, messages: list[dict[str, str]], timeout_seconds: float, *, structured: bool,
) -> str:
    if not settings.model_configured:
        raise ModelError("model is not configured")
    if settings.model_provider == "local":
        return _complete_local(settings, messages, timeout_seconds, structured=structured)

    body: dict[str, Any] = {
        "model": settings.model_name,
        "messages": messages,
        "temperature": 0 if structured else 0.5,
    }
    if structured:
        body["response_format"] = {"type": "json_object"}
    headers: dict[str, str] = {}
    if settings.model_api_key:
        headers["Authorization"] = f"Bearer {settings.model_api_key}"
    url = _chat_completions_url(settings.model_base_url)

    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            response = client.post(url, json=body, headers=headers)
            if structured and response.status_code in {400, 404, 422}:
                body.pop("response_format", None)
                response = client.post(url, json=body, headers=headers)
            response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise ModelError(f"model request failed: {error}", status_code=error.response.status_code) from error
    except httpx.HTTPError as error:
        raise ModelError(f"model request failed: {error}") from error

    try:
        payload = response.json()
    except ValueError as error:
        raise ModelError("model response is not JSON") from error
    return _extract_content(payload)


def complete_json(
    settings: Settings,
    system_prompt: str,
    user_prompt: str,
    timeout_seconds: float = 45.0,
) -> dict[str, Any]:
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    return _parse_json_content(_complete(settings, messages, timeout_seconds, structured=True))


def complete_conversation(settings: Settings, messages: list[dict[str, str]], timeout_seconds: float = 60.0) -> str:
    reply = _complete(settings, messages, timeout_seconds, structured=False).strip()
    if not reply:
        raise ModelError("model returned an empty conversation reply")
    return reply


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
