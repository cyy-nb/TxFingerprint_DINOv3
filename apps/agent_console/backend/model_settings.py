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

    def load(self) -> ModelConfig:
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

        current = self.load()
        normalized_key = api_key.strip()
        if keep_key and not normalized_key:
            normalized_key = current.api_key
        config = ModelConfig(
            base_url=normalized_url,
            model_name=normalized_model,
            api_key=normalized_key,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(dataclasses.asdict(config), indent=2), encoding="utf-8")
        temporary.replace(self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass
        return config

    def clear(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            return

    def effective(self, settings: Settings) -> Settings:
        config = self.load()
        return dataclasses.replace(
            settings,
            model_base_url=config.base_url or settings.model_base_url,
            model_api_key=config.api_key or settings.model_api_key,
            model_name=config.model_name or settings.model_name,
        )

    def public(self, settings: Settings) -> dict[str, Any]:
        config = self.load()
        effective = self.effective(settings)
        return {
            "base_url": effective.model_base_url,
            "model_name": effective.model_name,
            "api_key_configured": bool(effective.model_api_key),
            "configured": effective.model_configured,
            "source": "file" if any((config.base_url, config.model_name, config.api_key)) else "env",
            "config_path": str(self.path),
        }
