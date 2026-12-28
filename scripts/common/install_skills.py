"""Install RF fingerprint skills into a Codex skills directory."""

from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT_ROOT / "skills"
UNIFIED_SKILLS = (
    "rf-fingerprint-agent",
    "research-agent-brief",
)
LEGACY_SKILLS = (
    "rf-fingerprint-contracts",
    "rf-signal-synthesis",
    "rf-iq-imaging",
    "rf-fingerprint-detect",
    "rf-report",
    "rf-fingerprint-pipeline",
    "rf-fingerprint-agent-console",
)
SKILLS = UNIFIED_SKILLS + LEGACY_SKILLS
DEMONSTRATION_SKILLS = ("rf-fingerprint-agent",) + LEGACY_SKILLS


def default_destination() -> Path:
    codex_home = os.environ.get("CODEX_HOME")
    root = Path(codex_home) if codex_home else Path.home() / ".codex"
    return root / "skills"


def directories_match(left: Path, right: Path) -> bool:
    comparison = filecmp.dircmp(left, right)
    if comparison.left_only or comparison.right_only or comparison.diff_files:
        return False
    if any(
        not filecmp.cmp(left / name, right / name, shallow=False)
        for name in comparison.common_files
    ):
        return False
    return all(
        directories_match(left / name, right / name)
        for name in comparison.common_dirs
        if "__pycache__" not in name
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=default_destination(),
        help="Codex skills directory; defaults to CODEX_HOME/skills or ~/.codex/skills",
    )
    parser.add_argument("--force", action="store_true", help="replace differing installed copies")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=DEMONSTRATION_SKILLS,
        help=(
            "install selected skills plus the shared contract dependency; "
            "defaults to all five directories"
        ),
    )
    args = parser.parse_args()

    selected = list(args.only) if args.only else list(UNIFIED_SKILLS)
    if any(name in LEGACY_SKILLS for name in selected) and "rf-fingerprint-contracts" not in selected:
        selected.insert(0, "rf-fingerprint-contracts")

    missing = [name for name in selected if not (SOURCE / name / "SKILL.md").is_file()]
    if missing:
        print(f"source skill directories are incomplete: {', '.join(missing)}", file=sys.stderr)
        return 2

    dest = args.dest.expanduser().resolve()
    print(f"source:      {SOURCE}")
    print(f"destination: {dest}")
    print(f"skills:      {', '.join(selected)}")
    if args.dry_run:
        print("dry run only")

    blocked = False
    for name in selected:
        source = SOURCE / name
        target = dest / name
        if target.exists() and directories_match(source, target):
            print(f"unchanged  {name}")
            continue
        if target.exists() and not args.force:
            print(f"differs    {name} (use --force to replace)", file=sys.stderr)
            blocked = True
            continue
        if args.dry_run:
            print(f"would copy {name}")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(
            source,
            target,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        print(f"installed  {name}")

    if blocked:
        return 1
    if args.dry_run:
        return 0
    print("skills ready.")
    print("The installed copies cannot see this checkout by walking upward.")
    print(f"Set RFFI_PROJECT_ROOT={PROJECT_ROOT} in the environment Codex runs in:")
    if os.name == "nt":
        print(f'  $env:RFFI_PROJECT_ROOT = "{PROJECT_ROOT}"')
    else:
        print(f"  export RFFI_PROJECT_ROOT={PROJECT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
