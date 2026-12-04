"""Configuration loading and path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from txfpdinov3.constants import SIG53_CLASSES

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Config(dict):
    """Dictionary with attribute access for nested YAML sections."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Config({key: _wrap(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


def load_config(path: str | Path | None = None) -> Config:
    config_path = Path(path) if path else PROJECT_ROOT / "configs" / "project.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    config = _wrap(raw)
    config["_config_path"] = str(config_path)
    return config


def resolve_path(value: str | Path, root: Path = PROJECT_ROOT) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def project_path(config: Config, key: str, section: str = "paths") -> Path:
    return resolve_path(config[section][key])


def split_dirs(config: Config) -> dict[str, str]:
    """Return configured split directories, accepting the legacy LMDB key."""
    data = config.get("data", {})
    directories = data.get("split_dirs") or data.get("lmdb_subdirs") or {}
    return {split: subdir for split, subdir in directories.items() if subdir}


def configured_class_names(config: Config) -> tuple[str, ...]:
    """Return the class order fixed for this dataset."""
    names = config.get("data", {}).get("class_names")
    if names:
        return tuple(str(name) for name in names)
    return SIG53_CLASSES
