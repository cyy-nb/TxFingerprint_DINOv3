from __future__ import annotations

import json
import re
import secrets
import shutil
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .filesystem import checked_tree


RUN_ID_PATTERN = re.compile(r"^run_\d{8}_\d{6}_[0-9a-f]{6}$")
THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    request TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    run_dir TEXT NOT NULL,
    plan_json TEXT NOT NULL,
    result_json TEXT,
    output_parent TEXT
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    level TEXT NOT NULL,
    message TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE INDEX IF NOT EXISTS idx_events_run_id ON events(run_id, id);

CREATE TABLE IF NOT EXISTS chat_threads (
    id TEXT PRIMARY KEY,
    draft_json TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    role TEXT NOT NULL,
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    run_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_thread ON chat_messages(thread_id, id);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class RunStore:
    db_path: Path
    runs_root: Path

    def __post_init__(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.runs_root.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.executescript(SCHEMA)
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                columns = {row["name"] for row in connection.execute("PRAGMA table_info(runs)")}
                if "output_parent" not in columns:
                    connection.execute("ALTER TABLE runs ADD COLUMN output_parent TEXT")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def create_run(self, request: str, plan: dict[str, Any], *, output_parent: Path | None = None) -> dict[str, Any]:
        created_at = utc_now()
        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"
        run_dir = (output_parent or self.runs_root) / run_id
        run_dir.mkdir()
        (run_dir / "logs").mkdir()
        (run_dir / "artifacts").mkdir()
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO runs (id, request, mode, status, created_at, updated_at, run_dir, plan_json, output_parent)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        request,
                        str(plan.get("mode", "unresolved")),
                        "draft",
                        created_at,
                        created_at,
                        str(run_dir),
                        json.dumps(plan, ensure_ascii=False),
                        str(output_parent) if output_parent is not None else None,
                    ),
                )
        self.add_event(run_id, "info", "Run draft created; planning started.")
        return self.get_run(run_id)

    def update_plan(self, run_id: str, plan: dict[str, Any]) -> dict[str, Any] | None:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            return None
        updated_at = utc_now()
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    UPDATE runs
                    SET mode = ?, status = ?, updated_at = ?, plan_json = ?
                    WHERE id = ?
                    """,
                    (
                        str(plan.get("mode", "unresolved")),
                        "planned",
                        updated_at,
                        json.dumps(plan, ensure_ascii=False),
                        run_id,
                    ),
                )
        step_count = len(plan.get("steps", []))
        self.add_event(
            run_id,
            "info",
            f"Plan ready: mode={plan.get('mode')} steps={step_count} executable={plan.get('executable')}",
        )
        return self.get_run(run_id)

    def mark_running(self, run_id: str) -> bool:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            return False
        with closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    "UPDATE runs SET status = ?, updated_at = ? WHERE id = ? AND status = ?",
                    ("running", utc_now(), run_id, "planned"),
                )
        return cursor.rowcount == 1

    def finish_run(self, run_id: str, status: str, result: dict[str, Any]) -> dict[str, Any] | None:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            return None
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    UPDATE runs
                    SET status = ?, updated_at = ?, result_json = ?
                    WHERE id = ?
                    """,
                    (status, utc_now(), json.dumps(result, ensure_ascii=False), run_id),
                )
        return self.get_run(run_id)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            return None
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return self._run_from_row(row) if row else None

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 200))
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM runs ORDER BY created_at DESC, id DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [self._run_from_row(row) for row in rows]

    def latest_completed_artifact(self, relative_path: Path) -> Path | None:
        with closing(self._connect()) as connection:
            runs = connection.execute(
                "SELECT run_dir, result_json FROM runs WHERE status='completed' ORDER BY updated_at DESC, id DESC"
            )
            for run in runs:
                path = Path(run["run_dir"]) / relative_path
                artifacts = json.loads(run["result_json"] or "{}").get("artifacts", {})
                artifact = artifacts.get(str(path), {})
                if artifact.get("exists") and path.is_file():
                    return path
        return None

    def delete_run(self, run_id: str) -> dict[str, Any] | None:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            return None
        with closing(self._connect()) as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
                if row is None:
                    return None
                if row["status"] in {"running", "draft"}:
                    raise ValueError("任务正在规划或执行，不能删除；请等待任务结束。")
                if connection.execute("SELECT 1 FROM runs WHERE status IN ('running','draft')").fetchone():
                    raise ValueError("有其他任务正在规划或执行，可能仍在读取这些数据；请等待结束后再删除。")
                root = Path(row["output_parent"]) if row["output_parent"] else self.runs_root.resolve()
                path = Path(row["run_dir"])
                if not root.is_absolute() or root.resolve() != root or not path.is_absolute() or path.name != run_id:
                    raise ValueError("任务目录与任务 ID 不一致，已拒绝删除。")
                entries = checked_tree(path, root)
                record = self._run_from_row(row)
                for step in record["plan"].get("steps", []):
                    command = step.get("command") or []
                    for index, argument in enumerate(command[:-1]):
                        if argument in {
                            "--out-dir",
                            "--output",
                            "--pool",
                            "--dataset",
                            "--out",
                            "--cache-dir",
                            "--source-pool",
                            "--checkpoint-dir",
                            "--token-cache-dir",
                        }:
                            target = Path(command[index + 1])
                            if not target.is_absolute():
                                raise ValueError("任务包含相对输出路径，无法安全确认删除范围。")
                            if target.exists() and not target.resolve().is_relative_to(path.resolve()):
                                raise ValueError(f"任务引用目录外的输出位置，不能安全删除全部数据：{target}")
                manifest = record.get("result") or {}
                manifest_path = path / "agent_manifest.json"
                if not manifest and manifest_path.is_file():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for artifact in (manifest.get("artifacts") or {}).values():
                    target = Path(artifact["path"])
                    if target.exists() and not target.resolve().is_relative_to(path.resolve()):
                        raise ValueError(f"任务含目录外产物，不能安全删除全部数据：{target}")
                files = [entry for entry in entries if entry.is_file()]
                receipt = {
                    "deleted": True,
                    "run_id": run_id,
                    "run_dir": str(path.resolve()),
                    "deleted_files": len(files),
                    "deleted_bytes": sum(entry.stat().st_size for entry in files),
                }
                drafts = []
                for thread in connection.execute(
                    "SELECT id,draft_json FROM chat_threads WHERE draft_json IS NOT NULL"
                ).fetchall():
                    draft = json.loads(thread["draft_json"])
                    if isinstance(draft, dict) and draft.get("run_id") == run_id:
                        drafts.append(thread["id"])
                checked_tree(path, root)
                if path.exists():
                    shutil.rmtree(path)
                connection.execute("DELETE FROM events WHERE run_id=?", (run_id,))
                connection.execute("DELETE FROM chat_messages WHERE run_id=?", (run_id,))
                for thread_id in drafts:
                    connection.execute("UPDATE chat_threads SET draft_json=NULL WHERE id=?", (thread_id,))
                connection.execute("DELETE FROM runs WHERE id=?", (run_id,))
        return receipt

    def add_event(self, run_id: str, level: str, message: str) -> dict[str, Any] | None:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            return None
        created_at = utc_now()
        with closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    "INSERT INTO events (run_id, created_at, level, message) VALUES (?, ?, ?, ?)",
                    (run_id, created_at, level, message),
                )
                event_id = int(cursor.lastrowid)
                connection.execute(
                    "UPDATE runs SET updated_at = ? WHERE id = ?",
                    (created_at, run_id),
                )
        return {
            "id": event_id,
            "run_id": run_id,
            "created_at": created_at,
            "level": level,
            "message": message,
        }

    def events_after(self, run_id: str, event_id: int, limit: int = 100) -> list[dict[str, Any]]:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            return []
        safe_limit = max(1, min(limit, 500))
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, run_id, created_at, level, message
                FROM events
                WHERE run_id = ? AND id > ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (run_id, max(0, event_id), safe_limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_thread_draft(self, thread_id: str) -> dict[str, Any] | None:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            return None
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT draft_json FROM chat_threads WHERE id = ?",
                (thread_id,),
            ).fetchone()
        if row is None or not row["draft_json"]:
            return None
        try:
            payload = json.loads(row["draft_json"])
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    def save_thread_draft(self, thread_id: str, draft: dict[str, Any]) -> None:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            return
        updated_at = utc_now()
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO chat_threads (id, draft_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        draft_json = excluded.draft_json,
                        updated_at = excluded.updated_at
                    """,
                    (thread_id, json.dumps(draft, ensure_ascii=False), updated_at),
                )

    def clear_thread_draft(self, thread_id: str) -> None:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            return
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    "UPDATE chat_threads SET draft_json = NULL, updated_at = ? WHERE id = ?",
                    (utc_now(), thread_id),
                )

    def add_chat_message(
        self,
        thread_id: str,
        role: str,
        kind: str,
        content: str,
        run_id: str | None = None,
    ) -> dict[str, Any] | None:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            return None
        created_at = utc_now()
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO chat_threads (id, draft_json, updated_at)
                    VALUES (?, NULL, ?)
                    """,
                    (thread_id, created_at),
                )
                cursor = connection.execute(
                    """
                    INSERT INTO chat_messages
                        (thread_id, role, kind, content, created_at, run_id)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (thread_id, role, kind, content, created_at, run_id),
                )
                message_id = int(cursor.lastrowid)
        return {
            "id": message_id,
            "thread_id": thread_id,
            "role": role,
            "kind": kind,
            "content": content,
            "created_at": created_at,
            "run_id": run_id,
        }

    def list_chat_messages(self, thread_id: str, limit: int = 200) -> list[dict[str, Any]]:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            return []
        safe_limit = max(1, min(limit, 500))
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, thread_id, role, kind, content, created_at, run_id
                FROM chat_messages
                WHERE thread_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (thread_id, safe_limit),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    @staticmethod
    def _run_from_row(row: sqlite3.Row) -> dict[str, Any]:
        result_json = row["result_json"]
        return {
            "id": row["id"],
            "request": row["request"],
            "mode": row["mode"],
            "status": row["status"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "run_dir": row["run_dir"],
            "output_parent": row["output_parent"],
            "plan": json.loads(row["plan_json"]),
            "result": json.loads(result_json) if result_json else None,
        }
