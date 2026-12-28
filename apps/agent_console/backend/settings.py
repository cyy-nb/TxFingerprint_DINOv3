from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    project_root: Path
    output_root: Path
    static_dir: Path
    model_base_url: str = ""
    model_api_key: str = ""
    model_name: str = ""
    model_provider: str = "cloud"
    host: str = "127.0.0.1"
    port: int = 8765

    @classmethod
    def from_env(cls) -> "Settings":
        project_root = Path(os.environ.get("RFFI_PROJECT_ROOT", _default_project_root())).resolve()
        output_root = Path(
            os.environ.get("AGENT_CONSOLE_OUTPUT_ROOT", project_root / "output" / "agent_runs")
        ).resolve()
        static_dir = Path(__file__).resolve().parent / "static"
        return cls(
            project_root=project_root,
            output_root=output_root,
            static_dir=static_dir,
            model_base_url=os.environ.get("AGENT_MODEL_BASE_URL", ""),
            model_api_key=os.environ.get("AGENT_MODEL_API_KEY", ""),
            model_name=os.environ.get("AGENT_MODEL_NAME", ""),
            host=os.environ.get("AGENT_CONSOLE_HOST", "127.0.0.1"),
            port=int(os.environ.get("AGENT_CONSOLE_PORT", "8765")),
        )

    @property
    def model_configured(self) -> bool:
        return bool(self.model_base_url and self.model_name)
