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

from .evidence import artifact_record
from .filesystem import checked_tree


RUN_ID_PATTERN = re.compile(r"^run_\d{8}_\d{6}_[0-9a-f]{6}$")
THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
PROJECT_ID_PATTERN = re.compile(r"^project_[0-9a-f]{16}$")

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

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_threads (
    id TEXT PRIMARY KEY,
    draft_json TEXT,
    updated_at TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '历史会话',
    project_id TEXT REFERENCES projects(id),
    created_at TEXT NOT NULL DEFAULT '',
    title_manually_set INTEGER NOT NULL DEFAULT 1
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


def iq_image_artifacts(record: dict[str, Any]) -> dict[Path, dict[str, Any]]:
    """Only PNGs recorded by this run's image-export step under its image directory."""
    root = Path(record["run_dir"]) / "iq_images"
    files = {}
    for step in (record.get("result") or {}).get("steps", []):
        if step.get("step_id") != "image_export":
            continue
        for item in step.get("artifacts", []):
            path = Path(item["path"])
            if path.is_relative_to(root) and ".." not in path.parts and path.suffix.lower() == ".png":
                if item.get("exists") and item.get("sha256"):
                    files[path] = item
    return files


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
                project_columns = {row["name"] for row in connection.execute("PRAGMA table_info(projects)")}
                if "deleted_at" not in project_columns:
                    connection.execute("ALTER TABLE projects ADD COLUMN deleted_at TEXT")
                columns = {row["name"] for row in connection.execute("PRAGMA table_info(runs)")}
                if "output_parent" not in columns:
                    connection.execute("ALTER TABLE runs ADD COLUMN output_parent TEXT")
                thread_columns = {row["name"] for row in connection.execute("PRAGMA table_info(chat_threads)")}
                additions = {
                    "deleted_at": "TEXT",
                    "title": "TEXT NOT NULL DEFAULT '历史会话'",
                    "project_id": "TEXT REFERENCES projects(id)",
                    "created_at": "TEXT NOT NULL DEFAULT ''",
                    "title_manually_set": "INTEGER NOT NULL DEFAULT 1",
                }
                for name, definition in additions.items():
                    if name not in thread_columns:
                        connection.execute(f"ALTER TABLE chat_threads ADD COLUMN {name} {definition}")
                connection.execute(
                    """
                    UPDATE chat_threads
                    SET created_at = COALESCE(
                        (SELECT MIN(created_at) FROM chat_messages WHERE thread_id = chat_threads.id), updated_at
                    )
                    WHERE created_at = ''
                    """
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO chat_threads
                        (id, draft_json, updated_at, title, created_at, title_manually_set)
                    SELECT thread_id, NULL, MAX(created_at), '历史会话', MIN(created_at), 1
                    FROM chat_messages GROUP BY thread_id
                    """
                )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @staticmethod
    def _label(value: str) -> str:
        if not isinstance(value, str) or not 1 <= len(value.strip()) <= 80:
            raise ValueError("名称须为 1–80 个非空字符。")
        return value.strip()

    @staticmethod
    def _touch_thread(connection: sqlite3.Connection, thread_id: str, updated_at: str) -> None:
        connection.execute(
            """
            INSERT INTO chat_threads (id, draft_json, updated_at, title, created_at, title_manually_set)
            VALUES (?, NULL, ?, '历史会话', ?, 1)
            ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at
            """,
            (thread_id, updated_at, updated_at),
        )
        connection.execute(
            "UPDATE projects SET updated_at = ? WHERE id = (SELECT project_id FROM chat_threads WHERE id = ?)",
            (updated_at, thread_id),
        )

    def list_projects(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT projects.*, COUNT(chat_threads.id) AS thread_count
                FROM projects LEFT JOIN chat_threads ON chat_threads.project_id = projects.id AND chat_threads.deleted_at IS NULL
                WHERE projects.deleted_at IS NULL
                GROUP BY projects.id ORDER BY projects.updated_at DESC, projects.id DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        if not PROJECT_ID_PATTERN.fullmatch(project_id):
            return None
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT projects.*, COUNT(chat_threads.id) AS thread_count
                FROM projects LEFT JOIN chat_threads ON chat_threads.project_id = projects.id AND chat_threads.deleted_at IS NULL
                WHERE projects.id = ? AND projects.deleted_at IS NULL GROUP BY projects.id
                """,
                (project_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def create_project(self, name: str) -> dict[str, Any]:
        name = self._label(name)
        project_id = f"project_{secrets.token_hex(8)}"
        created_at = utc_now()
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    "INSERT INTO projects (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (project_id, name, created_at, created_at),
                )
        return self.get_project(project_id)

    def rename_project(self, project_id: str, name: str) -> dict[str, Any] | None:
        name = self._label(name)
        if not PROJECT_ID_PATTERN.fullmatch(project_id):
            return None
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    "UPDATE projects SET name = ?, updated_at = ? WHERE id = ? AND deleted_at IS NULL",
                    (name, utc_now(), project_id),
                )
        return self.get_project(project_id)

    def delete_project(self, project_id: str) -> dict[str, Any] | None:
        if not PROJECT_ID_PATTERN.fullmatch(project_id):
            return None
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute(
                "SELECT 1 FROM projects WHERE id = ? AND deleted_at IS NULL", (project_id,)
            ).fetchone() is None:
                return None
            if connection.execute("SELECT 1 FROM runs WHERE status = 'running'").fetchone():
                raise ValueError("有实验正在运行，请等待完成后再删除项目。")
            threads = connection.execute(
                "SELECT id, deleted_at FROM chat_threads WHERE project_id = ?", (project_id,)
            ).fetchall()
            deleted_at = utc_now()
            connection.execute(
                "UPDATE chat_threads SET deleted_at = COALESCE(deleted_at, ?), draft_json = NULL WHERE project_id = ?",
                (deleted_at, project_id),
            )
            connection.execute("UPDATE projects SET deleted_at = ? WHERE id = ?", (deleted_at, project_id))
        return {
            "project_id": project_id,
            "deleted": True,
            "deleted_threads": sum(thread["deleted_at"] is None for thread in threads),
            "deleted_thread_ids": [thread["id"] for thread in threads],
            "experiment_data_preserved": True,
        }

    @staticmethod
    def _thread_rows(connection: sqlite3.Connection, thread_id: str | None = None) -> list[sqlite3.Row]:
        where = "WHERE threads.deleted_at IS NULL" + (" AND threads.id = ?" if thread_id is not None else "")
        return connection.execute(
            f"""
            WITH linked_runs AS (
                SELECT messages.thread_id, messages.run_id, MIN(messages.id) AS first_message_id
                FROM chat_messages AS messages JOIN runs ON runs.id = messages.run_id
                GROUP BY messages.thread_id, messages.run_id
            ), latest_runs AS (
                SELECT linked_runs.thread_id, linked_runs.run_id
                FROM linked_runs
                WHERE first_message_id = (
                    SELECT MAX(other.first_message_id) FROM linked_runs AS other
                    WHERE other.thread_id = linked_runs.thread_id
                )
            )
            SELECT threads.id, threads.title, threads.project_id, threads.created_at, threads.updated_at,
                COUNT(linked_runs.run_id) AS run_count,
                latest_runs.run_id AS last_run_id, runs.status AS last_status
            FROM chat_threads AS threads
            LEFT JOIN linked_runs ON linked_runs.thread_id = threads.id
            LEFT JOIN latest_runs ON latest_runs.thread_id = threads.id
            LEFT JOIN runs ON runs.id = latest_runs.run_id
            {where}
            GROUP BY threads.id ORDER BY threads.updated_at DESC, threads.id DESC
            """,
            (thread_id,) if thread_id is not None else (),
        ).fetchall()

    def list_threads(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            return [dict(row) for row in self._thread_rows(connection)]

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            return None
        with closing(self._connect()) as connection:
            rows = self._thread_rows(connection, thread_id)
        return dict(rows[0]) if rows else None

    def create_thread(
        self, title: str = "新聊天", project_id: str | None = None, *, manually_named: bool = False
    ) -> dict[str, Any]:
        title = self._label(title)
        thread_id = f"thread_{secrets.token_hex(8)}"
        created_at = utc_now()
        with closing(self._connect()) as connection:
            with connection:
                if project_id is not None and connection.execute(
                    "SELECT 1 FROM projects WHERE id = ? AND deleted_at IS NULL", (project_id,)
                ).fetchone() is None:
                    raise ValueError("项目不存在。")
                connection.execute(
                    """
                    INSERT INTO chat_threads
                        (id, draft_json, updated_at, title, project_id, created_at, title_manually_set)
                    VALUES (?, NULL, ?, ?, ?, ?, ?)
                    """,
                    (thread_id, created_at, title, project_id, created_at, int(manually_named)),
                )
                self._touch_thread(connection, thread_id, created_at)
        return self.get_thread(thread_id)

    def update_thread(self, thread_id: str, changes: dict[str, Any]) -> dict[str, Any] | None:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            return None
        if "title" in changes:
            changes = {**changes, "title": self._label(changes["title"])}
        updated_at = utc_now()
        with closing(self._connect()) as connection:
            with connection:
                row = connection.execute("SELECT project_id FROM chat_threads WHERE id = ?", (thread_id,)).fetchone()
                if row is None:
                    return None
                if "project_id" in changes and changes["project_id"] is not None and connection.execute(
                    "SELECT 1 FROM projects WHERE id = ? AND deleted_at IS NULL", (changes["project_id"],)
                ).fetchone() is None:
                    raise ValueError("项目不存在。")
                if "title" in changes:
                    connection.execute(
                        "UPDATE chat_threads SET title = ?, title_manually_set = 1 WHERE id = ?",
                        (changes["title"], thread_id),
                    )
                if "project_id" in changes:
                    connection.execute(
                        "UPDATE chat_threads SET project_id = ? WHERE id = ?", (changes["project_id"], thread_id)
                    )
                    connection.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (updated_at, row["project_id"]))
                self._touch_thread(connection, thread_id, updated_at)
        return self.get_thread(thread_id)

    def is_thread_deleted(self, thread_id: str) -> bool:
        with closing(self._connect()) as connection:
            return connection.execute(
                "SELECT 1 FROM chat_threads WHERE id = ? AND deleted_at IS NOT NULL", (thread_id,)
            ).fetchone() is not None

    def delete_thread(self, thread_id: str) -> dict[str, Any] | None:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            return None
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT project_id FROM chat_threads WHERE id = ? AND deleted_at IS NULL", (thread_id,)
            ).fetchone()
            if row is None:
                return None
            if connection.execute("SELECT 1 FROM runs WHERE status = 'running'").fetchone():
                raise ValueError("有实验正在运行，请等待完成后再删除聊天。")
            updated_at = utc_now()
            connection.execute(
                "UPDATE chat_threads SET deleted_at = ?, draft_json = NULL WHERE id = ?", (updated_at, thread_id)
            )
            connection.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (updated_at, row["project_id"]))
        return {"thread_id": thread_id, "deleted": True, "experiment_data_preserved": True}

    def name_thread_for_skill(self, thread_id: str, title: str) -> None:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            return
        title = self._label(title)
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    UPDATE chat_threads SET title = ?
                    WHERE id = ? AND title = '新聊天' AND title_manually_set = 0
                        AND NOT EXISTS (SELECT 1 FROM chat_messages WHERE thread_id = ? AND run_id IS NOT NULL)
                    """,
                    (title, thread_id, thread_id),
                )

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

    def update_plan(
        self, run_id: str, plan: dict[str, Any], *, previous_plan_hash: str | None = None, request: str | None = None,
    ) -> dict[str, Any] | None:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            return None
        updated_at = utc_now()
        with closing(self._connect()) as connection:
            with connection:
                updated = connection.execute(
                    """
                    UPDATE runs
                    SET mode = ?, status = ?, updated_at = ?, plan_json = ?, request = COALESCE(?, request)
                    WHERE id = ? AND (? IS NULL OR (status = 'planned' AND json_extract(plan_json, '$.plan_hash') = ?))
                    """,
                    (
                        str(plan.get("mode", "unresolved")),
                        "planned",
                        updated_at,
                        json.dumps(plan, ensure_ascii=False),
                        request,
                        run_id,
                        previous_plan_hash,
                        previous_plan_hash,
                    ),
                )
                if updated.rowcount != 1:
                    return None
                thread_id = plan.get("chat_thread_id")
                if isinstance(thread_id, str) and THREAD_ID_PATTERN.fullmatch(thread_id):
                    self._touch_thread(connection, thread_id, updated_at)
                for thread in connection.execute(
                    "SELECT DISTINCT thread_id FROM chat_messages WHERE run_id = ?", (run_id,)
                ).fetchall():
                    self._touch_thread(connection, thread["thread_id"], updated_at)
        step_count = len(plan.get("steps", []))
        self.add_event(
            run_id,
            "info",
            f"Plan ready: mode={plan.get('mode')} steps={step_count} executable={plan.get('executable')}",
        )
        return self.get_run(run_id)

    def mark_running(self, run_id: str, *, plan_hash: str | None = None) -> bool:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            return False
        with closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    """UPDATE runs SET status = ?, updated_at = ? WHERE id = ? AND status = ?
                       AND (? IS NULL OR json_extract(plan_json, '$.plan_hash') = ?)""",
                    ("running", utc_now(), run_id, "planned", plan_hash, plan_hash),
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

    def latest_completed_artifact(self, relative_path: Path, project_id: str | None = None) -> Path | None:
        with closing(self._connect()) as connection:
            runs = connection.execute(
                """
                SELECT run_dir, result_json FROM runs
                WHERE status = 'completed' AND (? IS NULL OR EXISTS (
                    SELECT 1 FROM chat_messages AS messages
                    JOIN chat_threads AS threads ON threads.id = messages.thread_id
                    WHERE messages.run_id = runs.id AND threads.project_id = ?
                ))
                ORDER BY updated_at DESC, id DESC
                """,
                (project_id, project_id),
            )
            for run in runs:
                path = Path(run["run_dir"]) / relative_path
                artifacts = json.loads(run["result_json"] or "{}").get("artifacts", {})
                artifact = artifacts.get(str(path), {})
                if artifact.get("exists") and path.is_file():
                    return path
        return None

    def delete_iq_images(self, run_id: str, expected_count: int) -> dict[str, Any]:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError("找不到要删除图片的任务。")
        deleted = 0
        blocked_file = None
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None or row["status"] != "completed":
                raise ValueError("找不到已完成的绘图任务，请重新指定范围。")
            if connection.execute("SELECT 1 FROM runs WHERE status IN ('running','draft')").fetchone():
                raise ValueError("有任务正在规划或执行。结束后可以重新请求删除图片。")
            root = Path(row["output_parent"]) if row["output_parent"] else self.runs_root.resolve()
            run_dir = Path(row["run_dir"])
            if not root.is_absolute() or root.resolve() != root or run_dir != root / run_id or run_dir.resolve() != run_dir:
                raise ValueError("任务目录与记录不一致，请先检查保存目录。")
            image_dir = run_dir / "iq_images"
            entries = set(checked_tree(image_dir, run_dir))
            tracked = iq_image_artifacts(self._run_from_row(row))
            targets = sorted(path for path in tracked if path in entries)
            if len(targets) != expected_count:
                raise ValueError("文件数量已经变更，请重新发起删除图片请求。")
            for path in targets:
                actual = artifact_record(path)
                if not actual.get("sha256") or actual["sha256"] != tracked[path]["sha256"]:
                    raise ValueError(f"图片与任务记录不符：{path.name}。请先检查文件。")
            for path in targets:
                try:
                    if path.resolve() != path:
                        raise OSError("image path changed during deletion")
                    path.unlink()
                except OSError:
                    blocked_file = path.name
                    break
                deleted += 1
            if deleted:
                connection.execute(
                    "INSERT INTO events (run_id, created_at, level, message) VALUES (?, ?, ?, ?)",
                    (run_id, utc_now(), "info", f"Deleted {deleted} generated IQ preview PNGs on confirmation"),
                )
        return {"deleted": deleted, "remaining": len(targets) - deleted, "blocked_file": blocked_file}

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
                self._touch_thread(connection, thread_id, updated_at)
                connection.execute(
                    """
                    UPDATE chat_threads SET draft_json = ? WHERE id = ?
                    """,
                    (json.dumps(draft, ensure_ascii=False), thread_id),
                )

    def clear_thread_draft(self, thread_id: str) -> None:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            return
        with closing(self._connect()) as connection:
            with connection:
                updated_at = utc_now()
                connection.execute(
                    "UPDATE chat_threads SET draft_json = NULL, updated_at = ? WHERE id = ?",
                    (updated_at, thread_id),
                )
                connection.execute(
                    "UPDATE projects SET updated_at = ? WHERE id = (SELECT project_id FROM chat_threads WHERE id = ?)",
                    (updated_at, thread_id),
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
                self._touch_thread(connection, thread_id, created_at)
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

    def find_failed_chat_run(self, thread_id: str, run_id: str | None = None) -> dict[str, Any] | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT runs.* FROM runs
                WHERE runs.status = 'failed' AND (? IS NULL OR runs.id = ?)
                    AND EXISTS (
                        SELECT 1 FROM chat_messages
                        WHERE chat_messages.run_id = runs.id AND chat_messages.thread_id = ?
                    )
                ORDER BY runs.updated_at DESC, runs.created_at DESC, runs.id DESC
                LIMIT 1
                """,
                (run_id, run_id, thread_id),
            ).fetchone()
        return self._run_from_row(row) if row else None

    def latest_pending_sig53_plan(self, thread_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT runs.* FROM runs
                WHERE runs.status = 'planned'
                    AND json_extract(runs.plan_json, '$.stage') = 'signal_synthesis'
                    AND json_extract(runs.plan_json, '$.config.pool_mode') = 'sig53'
                    AND EXISTS (
                        SELECT 1 FROM chat_messages
                        WHERE chat_messages.run_id = runs.id AND chat_messages.thread_id = ?
                    )
                ORDER BY runs.updated_at DESC, runs.created_at DESC, runs.id DESC
                LIMIT 1
                """,
                (thread_id,),
            ).fetchone()
        return self._run_from_row(row) if row else None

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
