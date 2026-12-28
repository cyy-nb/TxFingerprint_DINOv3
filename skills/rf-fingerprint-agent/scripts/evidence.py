"""Shared file and schema operations for the agent's evidence tools."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"
SCHEMA_FILES = {
    "plan": "request-plan.schema.json",
    "manifest": "run-manifest.schema.json",
    "checklist": "run-checklist.schema.json",
}
TYPES = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, data: dict) -> None:
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def readable(path: Path) -> bool:
    try:
        if path.is_file():
            with path.open("rb") as stream:
                stream.read(1)
            return True
        if path.is_dir():
            next(path.iterdir(), None)
            return True
    except OSError:
        return False
    return False


def plan_hash(plan: dict) -> str:
    payload = json.dumps(plan, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def failure_tail(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            start = max(0, stream.tell() - 4096)
            stream.seek(start)
            stream.readline()
            lines = stream.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    messages = [line.strip() for line in lines if line.strip()]
    return "\n".join(line[:300] for line in messages[-4:])


def schema_errors(data: Any, kind: str) -> list[str]:
    """Check the subset of Draft 2020-12 used by the bundled schemas."""
    document = read_json(SCHEMAS / SCHEMA_FILES[kind])

    def check(item: Any, schema: dict, where: str) -> list[str]:
        errors = []
        if "$ref" in schema:
            target = document
            for key in schema["$ref"].removeprefix("#/").split("/"):
                target = target[key]
            errors.extend(check(item, target, where))
        if "anyOf" in schema and all(check(item, branch, where) for branch in schema["anyOf"]):
            errors.append(f"{where}: no allowed schema matched")
        if "type" in schema:
            kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
            if not any(type(item) in TYPES[name] for name in kinds):
                return errors + [f"{where}: expected {' or '.join(kinds)}"]
            if type(item) is float and not math.isfinite(item):
                return errors + [f"{where}: expected a finite number"]
        if "const" in schema and item != schema["const"]:
            errors.append(f"{where}: expected {schema['const']!r}")
        if "enum" in schema and item not in schema["enum"]:
            errors.append(f"{where}: expected one of {schema['enum']}")
        if isinstance(item, dict):
            properties = schema.get("properties", {})
            extra = schema.get("additionalProperties", True)
            for key in schema.get("required", []):
                if key not in item:
                    errors.append(f"{where}.{key}: missing")
            for key, value in item.items():
                child = properties.get(key, extra)
                if child is False:
                    errors.append(f"{where}.{key}: unexpected property")
                elif isinstance(child, dict):
                    errors.extend(check(value, child, f"{where}.{key}"))
        if isinstance(item, list):
            if len(item) < schema.get("minItems", 0):
                errors.append(f"{where}: too few entries")
            if schema.get("uniqueItems") and len({json.dumps(value, sort_keys=True) for value in item}) != len(item):
                errors.append(f"{where}: duplicate entries")
            if "items" in schema:
                for index, value in enumerate(item):
                    errors.extend(check(value, schema["items"], f"{where}[{index}]"))
        if isinstance(item, str) and len(item) < schema.get("minLength", 0):
            errors.append(f"{where}: too short")
        if type(item) is int and "minimum" in schema and item < schema["minimum"]:
            errors.append(f"{where}: below minimum {schema['minimum']}")
        return errors

    return check(data, document, "$")
