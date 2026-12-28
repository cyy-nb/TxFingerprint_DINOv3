from __future__ import annotations

import shutil
import sqlite3
import unittest
import uuid
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from apps.agent_console.backend.state import RunStore
from apps.agent_console.maintenance import cleanup


ROOT = Path(__file__).resolve().parents[3]


class MaintenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = ROOT / "output" / "agent_console_test_tmp" / f"maintenance_{uuid.uuid4().hex}"
        self.runs_root = self.root / "agent_runs"
        self.test_root = self.root / "output" / "agent_console_test_tmp"
        self.test_root.mkdir(parents=True)
        (self.test_root / "test.log").write_text("temporary", encoding="utf-8")
        self.store = RunStore(self.runs_root / "agent_console.sqlite3", self.runs_root)

    def tearDown(self) -> None:
        shutil.rmtree(self.root)

    def test_cleanup_removes_empty_plans_and_dialogue_but_preserves_data(self) -> None:
        plan = self.store.create_run("obsolete", {})
        self.store.update_plan(plan["id"], {})
        completed = self.store.create_run("completed", {})
        self.store.finish_run(completed["id"], "completed", {})
        completed_file = Path(completed["run_dir"]) / "dataset.h5"
        completed_file.write_bytes(b"preserve")
        failed = self.store.create_run("failed", {})
        self.store.finish_run(failed["id"], "failed", {"error": "diagnostic"})
        pending_with_data = self.store.create_run("pending with data", {})
        self.store.update_plan(pending_with_data["id"], {})
        pending_file = Path(pending_with_data["run_dir"]) / "existing.json"
        pending_file.write_text("{}", encoding="utf-8")
        executable = self.store.create_run("ready", {"executable": True})
        blocked = self.store.create_run("blocked", {"blockers": ["missing input"]})
        self.store.add_chat_message("main", "user", "chat", "experiment discussion")
        self.store.add_chat_message("main", "assistant", "plan", "old plan", plan["id"])
        self.store.add_chat_message("main", "assistant", "complete", "result", completed["id"])
        self.store.add_chat_message("main", "assistant", "error", "diagnostic", failed["id"])
        self.store.save_thread_draft("main", {"run_id": plan["id"]})
        self.store.save_thread_draft("in_progress", {"skill": "iq_imaging"})

        preview = cleanup(self.runs_root, self.test_root)
        self.assertEqual(preview["empty_plan_ids"], [plan["id"]])
        self.assertFalse(preview["applied"])
        self.assertTrue(Path(plan["run_dir"]).exists())
        self.assertTrue(self.test_root.exists())

        result = cleanup(self.runs_root, self.test_root, apply=True)
        self.assertTrue(result["applied"])
        self.assertIsNone(self.store.get_run(plan["id"]))
        self.assertFalse(Path(plan["run_dir"]).exists())
        self.assertFalse(self.test_root.exists())
        self.assertEqual(completed_file.read_bytes(), b"preserve")
        self.assertTrue(pending_file.exists())
        self.assertIsNotNone(self.store.get_run(executable["id"]))
        self.assertIsNotNone(self.store.get_run(blocked["id"]))
        self.assertEqual(self.store.get_run(failed["id"])["status"], "failed")
        self.assertEqual([message["kind"] for message in self.store.list_chat_messages("main")], ["chat", "complete", "error"])
        self.assertIsNone(self.store.get_thread_draft("main"))
        self.assertEqual(self.store.get_thread_draft("in_progress"), {"skill": "iq_imaging"})
        self.assertTrue(Path(result["report_path"]).is_file())

    def test_cleanup_refuses_active_run(self) -> None:
        run = self.store.create_run("running", {})
        self.store.update_plan(run["id"], {})
        self.store.mark_running(run["id"])
        with self.assertRaisesRegex(ValueError, "running"):
            cleanup(self.runs_root, self.test_root, apply=True)
        self.assertTrue(self.test_root.exists())
        self.assertEqual(self.store.get_run(run["id"])["status"], "running")

    def test_cleanup_still_removes_obsolete_dialogue_when_test_tree_is_locked(self) -> None:
        plan = self.store.create_run("obsolete", {})
        self.store.update_plan(plan["id"], {})
        self.store.add_chat_message("main", "assistant", "plan", "old plan", plan["id"])
        real_rmtree = shutil.rmtree

        def guarded_rmtree(path, *args, **kwargs):
            if Path(path) == self.test_root:
                raise PermissionError("locked by the platform")
            return real_rmtree(path, *args, **kwargs)

        with patch("apps.agent_console.maintenance.shutil.rmtree", side_effect=guarded_rmtree):
            result = cleanup(self.runs_root, self.test_root, apply=True)
        self.assertTrue(result["applied"])
        self.assertIn("locked by the platform", result["test_cleanup_error"])
        self.assertEqual(self.store.list_chat_messages("main"), [])
        self.assertTrue(self.test_root.exists())

    def test_cleanup_refuses_run_path_outside_runs_root(self) -> None:
        run = self.store.create_run("outside", {})
        outside = self.root / "outside" / run["id"]
        outside.mkdir(parents=True)
        with closing(sqlite3.connect(self.store.db_path)) as connection:
            with connection:
                connection.execute("UPDATE runs SET run_dir=? WHERE id=?", (str(outside), run["id"]))
        with self.assertRaisesRegex(ValueError, "direct child"):
            cleanup(self.runs_root, self.test_root, apply=True)
        self.assertTrue(outside.exists())
        self.assertTrue(self.test_root.exists())


if __name__ == "__main__":
    unittest.main()
