from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .backend.settings import Settings
from .backend.state import RUN_ID_PATTERN
from .backend.filesystem import checked_tree


def cleanup(runs_root: Path, test_root: Path, *, apply: bool = False) -> dict[str, Any]:
    runs_root = runs_root.resolve()
    if test_root.name != "agent_console_test_tmp":
        raise ValueError("only the dedicated agent_console_test_tmp directory may be cleaned")
    checked_tree(test_root, test_root.parent)
    db_path = runs_root / "agent_console.sqlite3"
    if not db_path.is_file():
        raise ValueError(f"run database does not exist: {db_path}")
    with closing(sqlite3.connect(db_path)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute("SELECT 1 FROM runs WHERE status='running'").fetchone():
            raise ValueError("cleanup refused because an experiment is running")
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(runs)")}
        automatic_runs = "AND output_parent IS NULL" if "output_parent" in columns else ""
        empty_runs: list[sqlite3.Row] = []
        for row in connection.execute(
            f"SELECT id,run_dir FROM runs WHERE status IN ('planned','draft') {automatic_runs}"
        ):
            if not RUN_ID_PATTERN.fullmatch(row["id"]):
                raise ValueError(f"invalid run ID: {row['id']}")
            path = Path(row["run_dir"])
            if path.name != row["id"]:
                raise ValueError(f"run directory does not match ID: {path}")
            entries = checked_tree(path, runs_root)
            if not any(entry.is_file() for entry in entries):
                empty_runs.append(row)
        obsolete_chat = """
            (NOT (kind IN ('complete','error') AND run_id IN (
                SELECT id FROM runs WHERE status IN ('completed','failed')
            )) OR run_id IS NULL)
        """
        if "output_parent" in columns:
            obsolete_chat += """
                AND (run_id IS NULL OR run_id NOT IN (
                    SELECT id FROM runs WHERE status='planned' AND output_parent IS NOT NULL
                ))
            """
        chat_count = connection.execute(f"SELECT count(*) FROM chat_messages WHERE {obsolete_chat}").fetchone()[0]
        test_entries = checked_tree(test_root, test_root.parent)
        test_files = [entry for entry in test_entries if entry.is_file()]
        report = {
            "applied": apply,
            "empty_plan_ids": [row["id"] for row in empty_runs],
            "obsolete_chat_messages": chat_count,
            "test_files": len(test_files),
            "test_bytes": sum(path.stat().st_size for path in test_files),
            "retained_runs": [
                {"id": row["id"], "status": row["status"], "run_dir": row["run_dir"]}
                for row in connection.execute("SELECT id,status,run_dir FROM runs")
                if row["id"] not in {item["id"] for item in empty_runs}
            ],
        }
        if not apply:
            connection.rollback()
            return report
        for row in empty_runs:
            path = Path(row["run_dir"])
            entries = checked_tree(path, runs_root)
            if any(entry.is_file() for entry in entries):
                raise ValueError(f"run directory changed since preview: {path}")
            if path.exists():
                shutil.rmtree(path)
            connection.execute("DELETE FROM events WHERE run_id=?", (row["id"],))
            connection.execute("DELETE FROM chat_messages WHERE run_id=?", (row["id"],))
            connection.execute("DELETE FROM runs WHERE id=?", (row["id"],))
        connection.execute(f"DELETE FROM chat_messages WHERE {obsolete_chat}")
        connection.execute("UPDATE chat_threads SET draft_json=NULL")
        test_cleanup_error = None
        if test_root.exists():
            checked_tree(test_root, test_root.parent)
            try:
                shutil.rmtree(test_root)
            except OSError as error:
                test_cleanup_error = str(error)
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.execute("VACUUM")
        report["test_cleanup_error"] = test_cleanup_error
    report_path = runs_root.parent / "agent_console_cleanup_latest.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**report, "report_path": str(report_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove obsolete Web Agent plans, dialogue, and dedicated test files.")
    parser.add_argument("--apply", action="store_true", help="perform cleanup; otherwise only preview")
    args = parser.parse_args()
    settings = Settings.from_env()
    report = cleanup(
        settings.output_root,
        settings.project_root / "output" / "agent_console_test_tmp",
        apply=args.apply,
    )
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
