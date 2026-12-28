from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .settings import Settings


class ModelConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ModelConfig:
    base_url: str = ""
    model_name: str = ""
    api_key: str = ""


class ModelConfigStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.profiles_path = path.with_name("agent_console_model_profiles.json")

    def profiles(self) -> dict[str, Any]:
        if self.profiles_path.is_file():
            try:
                payload = json.loads(self.profiles_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {"active_provider": "cloud"}
            if isinstance(payload, dict):
                return payload
        return {"active_provider": "cloud"}

    def active_provider(self) -> str:
        provider = self.profiles().get("active_provider", "cloud")
        return provider if isinstance(provider, str) and provider in {"cloud", "local"} else "cloud"

    def load(self, provider: str | None = None) -> ModelConfig:
        provider = provider or self.active_provider()
        if provider == "local":
            payload = self.profiles().get("local", {})
            if not isinstance(payload, dict):
                payload = {}
            return ModelConfig(
                base_url=str(payload.get("base_url", "http://127.0.0.1:11434/v1")),
                model_name=str(payload.get("model_name", "qwen3.5:4b")),
            )
        if not self.path.is_file():
            return ModelConfig()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return ModelConfig()
        if not isinstance(payload, dict):
            return ModelConfig()
        return ModelConfig(
            base_url=str(payload.get("base_url") or "").strip(),
            model_name=str(payload.get("model_name") or "").strip(),
            api_key=str(payload.get("api_key") or "").strip(),
        )

    def save(
        self,
        *,
        base_url: str,
        model_name: str,
        api_key: str = "",
        keep_key: bool = True,
        provider: str = "cloud",
    ) -> ModelConfig:
        normalized_url = base_url.strip().rstrip("/")
        normalized_model = model_name.strip()
        if not normalized_url:
            raise ModelConfigError("base_url is required")
        parsed = urlsplit(normalized_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ModelConfigError("base_url must start with http:// or https://")
        if not normalized_model:
            raise ModelConfigError("model_name is required")
        if provider not in {"cloud", "local"}:
            raise ModelConfigError("unknown model provider")
        if provider == "local" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ModelConfigError("local model URL must use a loopback address")

        current = self.load(provider)
        normalized_key = api_key.strip()
        if keep_key and not normalized_key:
            normalized_key = current.api_key
        config = ModelConfig(
            base_url=normalized_url,
            model_name=normalized_model,
            api_key="" if provider == "local" else normalized_key,
        )
        if provider == "local":
            profiles = self.profiles()
            profiles["local"] = dataclasses.asdict(config)
            self._write_profiles(profiles)
            self.select(provider)
            return config
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(dataclasses.asdict(config), indent=2), encoding="utf-8")
        temporary.replace(self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass
        if self.profiles_path.exists():
            self.select(provider)
        return config

    def _write_profiles(self, payload: dict[str, Any]) -> None:
        self.profiles_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.profiles_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(self.profiles_path)

    def select(self, provider: str) -> None:
        if provider not in {"cloud", "local"}:
            raise ModelConfigError("unknown model provider")
        profiles = self.profiles()
        profiles["active_provider"] = provider
        self._write_profiles(profiles)

    def clear(self, provider: str = "cloud") -> None:
        if provider == "local":
            profiles = self.profiles()
            profiles.pop("local", None)
            profiles["active_provider"] = "cloud"
            self._write_profiles(profiles)
            return
        try:
            self.path.unlink()
        except FileNotFoundError:
            return

    def effective(self, settings: Settings, provider: str | None = None) -> Settings:
        provider = provider or self.active_provider()
        config = self.load(provider)
        return dataclasses.replace(
            settings,
            model_base_url=config.base_url or (settings.model_base_url if provider == "cloud" else ""),
            model_api_key=(config.api_key or settings.model_api_key) if provider == "cloud" else "",
            model_name=config.model_name or (settings.model_name if provider == "cloud" else ""),
            model_provider=provider,
        )

    def public(self, settings: Settings, provider: str | None = None) -> dict[str, Any]:
        provider = provider or self.active_provider()
        config = self.load(provider)
        effective = self.effective(settings, provider)
        return {
            "provider": provider,
            "active_provider": self.active_provider(),
            "base_url": effective.model_base_url,
            "model_name": effective.model_name,
            "api_key_configured": bool(effective.model_api_key),
            "configured": effective.model_configured,
            "source": "file" if any((config.base_url, config.model_name, config.api_key)) else "env",
            "config_path": str(self.profiles_path if provider == "local" else self.path),
        }
