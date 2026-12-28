"""Validate the structure and required sections of a unified Skill directory."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


REQUIRED_SECTIONS = (
    "## Goal and boundary",
    "## Request interpretation",
    "## Current-project information contract",
    "## Fixed DAG and stopping rule",
    "## Execution profiles and confirmation",
    "## Evidence contract",
    "## Final response format",
)
REQUIRED_FILES = (
    "SKILL.md",
    "agents/openai.yaml",
    "schemas/request-plan.schema.json",
    "schemas/run-checklist.schema.json",
    "schemas/run-manifest.schema.json",
    "scripts/preflight.py",
    "scripts/build_plan.py",
    "scripts/build_run_checklist.py",
    "scripts/run_planned_steps.py",
    "scripts/validate_run_checklist.py",
    "scripts/evidence.py",
)


def validate(skill_dir: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    skill = skill_dir / "SKILL.md"
    text = skill.read_text(encoding="utf-8") if skill.is_file() else ""
    frontmatter = bool(re.match(r"^---\s*\nname:\s*[^\n]+\ndescription:\s*[^\n]+", text))
    checks.append({"name": "frontmatter", "passed": frontmatter})
    for section in REQUIRED_SECTIONS:
        checks.append({"name": f"section:{section[3:]}", "passed": section in text})
    for relative in REQUIRED_FILES:
        path = skill_dir / relative
        checks.append({"name": f"file:{relative}", "passed": path.is_file() and path.stat().st_size > 0})
    for relative in ("references", "examples", "scripts"):
        path = skill_dir / relative
        checks.append({"name": f"directory:{relative}", "passed": path.is_dir()})
    for link in re.findall(r"\]\(((?:references|examples)/[^)]+)\)", text):
        checks.append({"name": f"link:{link}", "passed": (skill_dir / link).is_file()})
    for schema in (skill_dir / "schemas").glob("*.schema.json") if (skill_dir / "schemas").is_dir() else []:
        try:
            json.loads(schema.read_text(encoding="utf-8"))
            passed = True
        except (OSError, json.JSONDecodeError):
            passed = False
        checks.append({"name": f"json:{schema.name}", "passed": passed})
    failures = [item["name"] for item in checks if not item["passed"]]
    return {"skill_dir": str(skill_dir), "checks": checks, "failures": failures, "passed": not failures}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill_dir", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    report = validate(args.skill_dir.resolve())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
