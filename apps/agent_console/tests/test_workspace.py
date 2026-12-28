from __future__ import annotations

import json
import shutil
import sqlite3
import unittest
import uuid
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from apps.agent_console.backend.app import create_app
from apps.agent_console.backend.settings import Settings
from apps.agent_console.backend.state import RunStore


ROOT = Path(__file__).resolve().parents[3]
TEMPORARY_ROOT = ROOT / "output" / "agent_console_test_tmp"


class WorkspaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.test_root = TEMPORARY_ROOT / f"workspace_{uuid.uuid4().hex}"
        self.test_root.mkdir(parents=True)
        self.settings = Settings(
            project_root=ROOT,
            output_root=self.test_root / "agent_runs",
            static_dir=ROOT / "apps" / "agent_console" / "backend" / "static",
        )
        self.app = create_app(settings=self.settings)
        self.client = TestClient(self.app)
        self.store = self.app.state.store

    def tearDown(self) -> None:
        self.client.close()
        self.assertTrue(self.test_root.resolve().is_relative_to(TEMPORARY_ROOT.resolve()))
        shutil.rmtree(self.test_root)

    def _project(self, name: str = "实验项目") -> dict:
        response = self.client.post("/api/projects", json={"name": name})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["project"]

    def _thread(self, **values) -> dict:
        response = self.client.post("/api/threads", json=values)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["thread"]

    @staticmethod
    def _plan(draft: dict, project_root: Path, run_root: Path, thread_id: str) -> dict:
        return {
            "mode": "stage",
            "stage": draft["skill"],
            "chat_thread_id": thread_id,
            "config": {"fresh": True, "scenes": draft["params"].get("scenes")},
            "steps": [],
            "executable": False,
            "blockers": ["测试计划不执行"],
        }

    def _completed_result(self, thread_id: str) -> Path:
        run = self.store.create_run("测试结果", {"mode": "stage", "steps": []})
        result = Path(run["run_dir"]) / "result" / "all_channels.json"
        result.parent.mkdir()
        result.write_text("{}", encoding="utf-8")
        self.store.finish_run(
            run["id"], "completed", {"artifacts": {str(result): {"path": str(result), "exists": True}}}
        )
        self.store.add_chat_message(thread_id, "user", "chat", "测试任务", run["id"])
        return result

    def test_create_project_and_thread_without_runs_or_messages(self) -> None:
        self.assertEqual(self.client.get("/api/workspace").json(), {"projects": [], "threads": []})
        self.assertEqual(self.client.get("/api/chat/main").json()["messages"], [])
        self.assertEqual(self.client.get("/api/workspace").json()["threads"], [])
        project = self._project("  同一个实验  ")
        thread = self._thread(project_id=project["id"])
        self.assertEqual(project["name"], "同一个实验")
        self.assertEqual(thread["title"], "新聊天")
        self.assertEqual(thread["run_count"], 0)
        self.assertIsNone(thread["last_run_id"])
        self.assertIsNone(thread["last_status"])
        state = self.client.get(f"/api/chat/{thread['id']}").json()
        self.assertEqual(state["thread"], thread)
        self.assertEqual(state["messages"], [])
        self.assertEqual(state["runs"], {})
        self.assertIsNone(state["draft"])
        self.assertEqual(self.store.list_runs(), [])
        self.assertEqual([path.name for path in self.settings.output_root.iterdir() if path.is_dir()], [])
        self.assertEqual(self.client.get("/api/workspace").json()["projects"][0]["thread_count"], 1)

    def test_threads_isolate_messages_drafts_and_task_history(self) -> None:
        first = self._thread()
        second = self._thread()
        run = self.store.create_run("第一条任务", {})
        self.store.update_plan(run["id"], {"mode": "stage", "chat_thread_id": first["id"], "steps": []})
        self.store.add_chat_message(first["id"], "user", "chat", "第一条消息", run["id"])
        self.store.add_chat_message(first["id"], "assistant", "plan", "第一条计划", run["id"])
        self.store.save_thread_draft(first["id"], {"skill": "report", "run_id": run["id"]})
        state = self.client.get(f"/api/chat/{second['id']}").json()
        self.assertEqual(state["messages"], [])
        self.assertEqual(state["runs"], {})
        self.assertIsNone(state["draft"])
        threads = {thread["id"]: thread for thread in self.client.get("/api/workspace").json()["threads"]}
        self.assertEqual(threads[first["id"]]["run_count"], 1)
        self.assertEqual(threads[first["id"]]["last_run_id"], run["id"])
        self.assertEqual(threads[first["id"]]["last_status"], "planned")
        self.assertEqual(threads[second["id"]]["run_count"], 0)
        self.assertEqual(set(self.client.get(f"/api/chat/{first['id']}").json()["runs"]), {run["id"]})

    def test_rename_and_move_preserve_other_fields_and_history(self) -> None:
        original = self._project("原项目")
        destination = self._project("目标项目")
        thread = self._thread(project_id=original["id"])
        self.store.add_chat_message(thread["id"], "user", "chat", "保留的消息")
        renamed = self.client.patch(f"/api/threads/{thread['id']}", json={"title": "  我的会话  "}).json()["thread"]
        self.assertEqual(renamed["title"], "我的会话")
        self.assertEqual(renamed["project_id"], original["id"])
        moved = self.client.patch(
            f"/api/threads/{thread['id']}", json={"project_id": destination["id"]}
        ).json()["thread"]
        self.assertEqual(moved["title"], "我的会话")
        self.assertEqual(moved["project_id"], destination["id"])
        ungrouped = self.client.patch(f"/api/threads/{thread['id']}", json={"project_id": None}).json()["thread"]
        self.assertIsNone(ungrouped["project_id"])
        self.assertEqual(ungrouped["title"], "我的会话")
        self.assertEqual(ungrouped["created_at"], thread["created_at"])
        project = self.client.patch(f"/api/projects/{original['id']}", json={"name": "  已改名  "}).json()["project"]
        self.assertEqual(project["name"], "已改名")
        self.assertEqual(project["thread_count"], 0)
        self.assertEqual(self.client.get(f"/api/chat/{thread['id']}").json()["messages"][0]["content"], "保留的消息")

    def test_invalid_values_and_unknown_ids_do_not_create_records(self) -> None:
        thread = self._thread()
        for invalid in ("", "   ", "名" * 81, None, 123):
            with self.subTest(value=invalid):
                self.assertEqual(self.client.post("/api/projects", json={"name": invalid}).status_code, 422)
                self.assertEqual(self.client.post("/api/threads", json={"title": invalid}).status_code, 422)
                self.assertEqual(
                    self.client.patch(f"/api/threads/{thread['id']}", json={"title": invalid}).status_code, 422
                )
        missing_project = "project_" + "0" * 16
        self.assertEqual(self.client.post("/api/threads", json={"project_id": missing_project}).status_code, 404)
        self.assertEqual(self.client.patch(f"/api/projects/{missing_project}", json={"name": "不存在"}).status_code, 404)
        self.assertEqual(
            self.client.patch(f"/api/threads/{thread['id']}", json={"project_id": missing_project}).status_code, 404
        )
        self.assertEqual(self.client.patch("/api/threads/unknown", json={"title": "不存在"}).status_code, 404)
        self.assertEqual(self.client.patch("/api/threads/invalid%20id", json={"title": "非法"}).status_code, 422)
        self.assertEqual(self.client.patch("/api/projects/invalid", json={"name": "非法"}).status_code, 422)
        self.assertEqual(self.client.patch(f"/api/threads/{thread['id']}", json={}).status_code, 400)
        self.assertEqual(self.client.post("/api/chat", json={"thread_id": "bad id", "message": "test"}).status_code, 422)
        self.assertEqual(
            self.client.post("/api/skills/signal_synthesis/plan", json={"thread_id": "bad id"}).status_code, 422
        )
        self.assertEqual(self.client.get("/api/workspace").json()["projects"], [])
        self.assertEqual(len(self.client.get("/api/workspace").json()["threads"]), 1)
        self.assertEqual(self.store.list_runs(), [])

    def test_default_title_is_named_once_and_manual_titles_are_not_overwritten(self) -> None:
        automatic = self._thread()
        manual = self._thread(title="新聊天")
        renamed = self._thread()
        self.client.patch(f"/api/threads/{renamed['id']}", json={"title": "新聊天"})
        with patch("apps.agent_console.backend.app.build_plan_from_draft", side_effect=self._plan):
            for thread in (automatic, manual, renamed):
                response = self.client.post(
                    "/api/skills/signal_synthesis/plan",
                    json={
                        "thread_id": thread["id"],
                        "params": {"scenes": 30, "profile_mode": "nominal", "dataset_conditions": ["awgn"]},
                    },
                )
                self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.store.get_thread(automatic["id"])["title"], "信号生成")
        self.assertEqual(self.store.get_thread(manual["id"])["title"], "新聊天")
        self.assertEqual(self.store.get_thread(renamed["id"])["title"], "新聊天")
        self.store.name_thread_for_skill(automatic["id"], "结果报告")
        self.assertEqual(self.store.get_thread(automatic["id"])["title"], "信号生成")

    def test_message_and_planning_refresh_thread_activity(self) -> None:
        project = self._project()
        thread = self._thread(project_id=project["id"])
        with patch("apps.agent_console.backend.state.utc_now", return_value="2027-01-01T00:00:01+00:00"):
            self.store.add_chat_message(thread["id"], "user", "chat", "新消息")
        self.assertEqual(self.store.get_thread(thread["id"])["updated_at"], "2027-01-01T00:00:01+00:00")
        self.assertEqual(self.store.get_project(project["id"])["updated_at"], "2027-01-01T00:00:01+00:00")
        run = self.store.create_run("测试规划", {})
        with patch("apps.agent_console.backend.state.utc_now", return_value="2027-01-01T00:00:02+00:00"):
            self.store.update_plan(run["id"], {"chat_thread_id": thread["id"], "mode": "stage", "steps": []})
        self.assertEqual(self.store.get_thread(thread["id"])["updated_at"], "2027-01-01T00:00:02+00:00")

    def test_project_auto_input_is_shared_inside_project_and_not_across_projects(self) -> None:
        first_project = self._project("项目 A")
        second_project = self._project("项目 B")
        source = self._thread(project_id=second_project["id"])
        other_project = self._thread(project_id=first_project["id"])
        same_project = self._thread(project_id=second_project["id"])
        ungrouped = self._thread()
        result = self._completed_result(source["id"])
        with patch("apps.agent_console.backend.app.build_plan_from_draft", side_effect=self._plan) as builder:
            blocked = self.client.post(
                "/api/skills/report/plan", json={"thread_id": other_project["id"], "input_mode": "auto"}
            )
            self.assertEqual(blocked.status_code, 400, blocked.text)
            self.assertIn("当前项目中找不到", blocked.json()["detail"])
            builder.assert_not_called()
            for thread in (same_project, ungrouped):
                response = self.client.post(
                    "/api/skills/report/plan", json={"thread_id": thread["id"], "input_mode": "auto"}
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(builder.call_args.args[0]["params"]["result"], str(result))
            explicit = self.client.post(
                "/api/skills/report/plan",
                json={"thread_id": other_project["id"], "input_mode": "manual", "params": {"result": str(result)}},
            )
            self.assertEqual(explicit.status_code, 200, explicit.text)
            self.assertEqual(builder.call_args.args[0]["params"]["result"], str(result))

    def test_delete_conversation_requires_confirmation_and_preserves_experiment(self) -> None:
        project = self._project()
        thread = self._thread(project_id=project["id"])
        other = self._thread(project_id=project["id"])
        artifact = self._completed_result(thread["id"])
        run = self.store.list_runs()[0]
        messages = self.store.list_chat_messages(thread["id"])
        self.store.save_thread_draft(thread["id"], {"skill": "report"})
        url = f"/api/threads/{thread['id']}"
        for payload in ({"thread_id": thread["id"]}, {"thread_id": other["id"], "confirmation": True}):
            self.assertEqual(self.client.request("DELETE", url, json=payload).status_code, 400)
            self.assertIsNotNone(self.store.get_thread(thread["id"]))
        response = self.client.request("DELETE", url, json={"thread_id": thread["id"], "confirmation": True})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["experiment_data_preserved"])
        self.assertIsNone(self.store.get_thread(thread["id"]))
        self.assertIsNone(self.store.get_thread_draft(thread["id"]))
        self.assertEqual(self.store.get_project(project["id"])["thread_count"], 1)
        self.assertEqual(self.store.get_run(run["id"]), run)
        self.assertEqual(artifact.read_text(), "{}")
        self.assertEqual(self.store.list_chat_messages(thread["id"]), messages)
        self.assertEqual(self.store.latest_completed_artifact(Path("result/all_channels.json"), project["id"]), artifact)
        self.assertEqual(self.client.get(f"/api/chat/{thread['id']}").status_code, 404)
        self.assertEqual(self.client.post("/api/chat", json={"thread_id": thread["id"], "message": "test"}).status_code, 404)
        self.assertEqual(self.client.post("/api/skills/signal_synthesis/plan", json={"thread_id": thread["id"]}).status_code, 404)
        self.assertEqual(self.client.patch(url, json={"title": "复活"}).status_code, 404)
        self.assertEqual(self.client.request("DELETE", url, json={"thread_id": thread["id"], "confirmation": True}).status_code, 404)
        with TestClient(create_app(settings=self.settings)) as client:
            self.assertNotIn(thread["id"], [item["id"] for item in client.get("/api/workspace").json()["threads"]])
            self.assertEqual(client.get(f"/api/chat/{other['id']}").status_code, 200)
        self.assertEqual(self.store.get_run(run["id"]), run)

    def test_delete_chat_is_blocked_during_running_experiment(self) -> None:
        thread = self._thread()
        run = self.store.create_run("运行锁测试", {})
        self.store.update_plan(run["id"], {"mode": "stage", "steps": []})
        self.store.mark_running(run["id"])
        response = self.client.request(
            "DELETE", f"/api/threads/{thread['id']}", json={"thread_id": thread["id"], "confirmation": True}
        )
        self.assertEqual(response.status_code, 409, response.text)
        self.assertIsNotNone(self.store.get_thread(thread["id"]))

    def test_delete_project_removes_its_chats_and_preserves_experiment_evidence_and_files(self) -> None:
        project = self._project()
        other_project = self._project("其他项目")
        thread = self._thread(project_id=project["id"])
        another_thread = self._thread(project_id=project["id"])
        deleted_thread = self._thread(project_id=project["id"])
        other_thread = self._thread(project_id=other_project["id"])
        ungrouped = self._thread()
        artifact = self._completed_result(thread["id"])
        draft = {"skill": "report", "params": {"result": str(artifact)}}
        self.store.save_thread_draft(thread["id"], draft)
        self.store.save_thread_draft(another_thread["id"], draft)
        self.store.save_thread_draft(other_thread["id"], draft)
        self.store.save_thread_draft(ungrouped["id"], draft)
        self.store.delete_thread(deleted_thread["id"])
        before = self.client.get(f"/api/chat/{thread['id']}").json()
        runs = self.store.list_runs()
        response = self.client.delete(f"/api/projects/{project['id']}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["deleted_threads"], 2)
        removed_ids = {thread["id"], another_thread["id"], deleted_thread["id"]}
        self.assertEqual(set(response.json()["deleted_thread_ids"]), removed_ids)
        self.assertTrue(response.json()["experiment_data_preserved"])
        self.assertIsNone(self.store.get_project(project["id"]))
        for thread_id in removed_ids:
            self.assertEqual(self.client.get(f"/api/chat/{thread_id}").status_code, 404)
            self.assertIsNone(self.store.get_thread(thread_id))
            self.assertIsNone(self.store.get_thread_draft(thread_id))
            self.assertEqual(self.client.post("/api/chat", json={"thread_id": thread_id, "message": "test"}).status_code, 404)
            self.assertEqual(self.client.post("/api/skills/signal_synthesis/plan", json={"thread_id": thread_id}).status_code, 404)
        self.assertEqual(self.store.list_chat_messages(thread["id"]), before["messages"])
        self.assertEqual(self.store.list_runs(), runs)
        self.assertEqual(artifact.read_text(), "{}")
        self.assertEqual(self.store.get_thread(other_thread["id"])["project_id"], other_project["id"])
        self.assertEqual(self.store.get_project(other_project["id"])["thread_count"], 1)
        self.assertEqual(self.store.get_thread_draft(other_thread["id"]), draft)
        self.assertIsNone(self.store.get_thread(ungrouped["id"])["project_id"])
        self.assertEqual(self.store.get_thread_draft(ungrouped["id"]), draft)
        with closing(self.store._connect()) as connection:
            links = connection.execute("SELECT id, project_id FROM chat_threads WHERE project_id = ?", (project["id"],)).fetchall()
        self.assertEqual({row["id"] for row in links}, removed_ids)
        with TestClient(create_app(settings=self.settings)) as client:
            workspace = client.get("/api/workspace").json()
            self.assertNotIn(project["id"], [item["id"] for item in workspace["projects"]])
            self.assertTrue(removed_ids.isdisjoint(item["id"] for item in workspace["threads"]))
            self.assertEqual(client.get(f"/api/chat/{thread['id']}").status_code, 404)
        self.assertEqual(self.client.delete(f"/api/projects/{project['id']}").status_code, 404)
        self.assertEqual(self.client.patch(f"/api/projects/{project['id']}", json={"name": "旧项目"}).status_code, 404)
        self.assertEqual(self.client.post("/api/threads", json={"project_id": project["id"]}).status_code, 404)
        self.assertEqual(self.client.patch(f"/api/threads/{ungrouped['id']}", json={"project_id": project["id"]}).status_code, 404)
        with self.assertRaises(ValueError):
            self.store.create_thread(project_id=project["id"])
        with self.assertRaises(ValueError):
            self.store.update_thread(ungrouped["id"], {"project_id": project["id"]})

    def test_delete_empty_project_and_reject_invalid_ids(self) -> None:
        project = self._project()
        response = self.client.delete(f"/api/projects/{project['id']}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["deleted_threads"], 0)
        self.assertEqual(response.json()["deleted_thread_ids"], [])
        self.assertEqual(self.client.get("/api/workspace").json(), {"projects": [], "threads": []})
        self.assertEqual(self.client.delete("/api/projects/not-a-project").status_code, 422)
        self.assertEqual(self.client.delete(f"/api/projects/project_{'0' * 16}").status_code, 404)

    def test_delete_project_is_blocked_while_an_experiment_is_running(self) -> None:
        project = self._project()
        thread = self._thread(project_id=project["id"])
        run = self.store.create_run("运行锁测试", {})
        self.store.update_plan(run["id"], {"mode": "stage", "steps": []})
        self.store.mark_running(run["id"])
        response = self.client.delete(f"/api/projects/{project['id']}")
        self.assertEqual(response.status_code, 409, response.text)
        self.assertIsNotNone(self.store.get_project(project["id"]))
        self.assertEqual(self.store.get_thread(thread["id"])["project_id"], project["id"])

    def test_workspace_metadata_survives_app_recreation(self) -> None:
        project = self._project()
        thread = self._thread(project_id=project["id"], title="持久会话")
        self.store.add_chat_message(thread["id"], "user", "chat", "持久消息")
        before = self.client.get("/api/workspace").json()
        with TestClient(create_app(settings=self.settings)) as client:
            self.assertEqual(client.get("/api/workspace").json(), before)
            self.assertEqual(client.get(f"/api/chat/{thread['id']}").json()["messages"][0]["content"], "持久消息")

    def test_legacy_migration_preserves_drafts_messages_runs_and_files(self) -> None:
        legacy_root = self.test_root / "legacy"
        legacy_root.mkdir()
        run_id = "run_20261215_100217_f84dc1"
        run_root = legacy_root / run_id
        run_root.mkdir()
        artifact = run_root / "dataset.h5"
        artifact.write_bytes(b"preserved-experiment-data")
        db_path = legacy_root / "agent_console.sqlite3"
        draft = {"skill": "report", "run_id": run_id}
        with closing(sqlite3.connect(db_path)) as connection, connection:
            connection.executescript(
                """
                CREATE TABLE runs (
                    id TEXT PRIMARY KEY, request TEXT NOT NULL, mode TEXT NOT NULL, status TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, run_dir TEXT NOT NULL,
                    plan_json TEXT NOT NULL, result_json TEXT
                );
                CREATE TABLE chat_threads (id TEXT PRIMARY KEY, draft_json TEXT, updated_at TEXT NOT NULL);
                CREATE TABLE chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id TEXT NOT NULL, role TEXT NOT NULL,
                    kind TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL, run_id TEXT
                );
                """
            )
            connection.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, "旧任务", "stage", "completed", "old-created", "old-updated", str(run_root), "{}", "{}"),
            )
            connection.execute("INSERT INTO chat_threads VALUES (?, ?, ?)", ("main", json.dumps(draft), "old-updated"))
            for thread_id in ("main", "orphan"):
                connection.execute(
                    "INSERT INTO chat_messages (thread_id, role, kind, content, created_at, run_id) VALUES (?, ?, ?, ?, ?, ?)",
                    (thread_id, "user", "chat", "旧消息", "old-created", run_id),
                )
        migrated = RunStore(db_path, legacy_root)
        self.assertEqual(migrated.get_thread("main")["title"], "历史会话")
        self.assertEqual(migrated.get_thread("orphan")["title"], "历史会话")
        self.assertEqual(migrated.get_thread("main")["created_at"], "old-created")
        self.assertEqual(migrated.get_thread_draft("main"), draft)
        self.assertEqual(migrated.list_chat_messages("orphan")[0]["content"], "旧消息")
        self.assertEqual(migrated.get_thread("main")["run_count"], 1)
        self.assertEqual(migrated.get_run(run_id)["run_dir"], str(run_root))
        self.assertEqual(artifact.read_bytes(), b"preserved-experiment-data")
        self.assertEqual(migrated.list_projects(), [])
        again = RunStore(db_path, legacy_root)
        self.assertEqual(again.list_threads(), migrated.list_threads())
        self.assertEqual(again.get_thread_draft("main"), draft)


if __name__ == "__main__":
    unittest.main()
