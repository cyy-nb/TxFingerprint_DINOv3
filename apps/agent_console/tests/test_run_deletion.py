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


ROOT = Path(__file__).resolve().parents[3]


class RunDeletionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = ROOT / "output" / "agent_console_test_tmp" / f"deletion_{uuid.uuid4().hex}"
        self.settings = Settings(
            project_root=ROOT,
            output_root=self.root / "agent_runs",
            static_dir=ROOT / "apps" / "agent_console" / "backend" / "static",
        )
        self.app = create_app(settings=self.settings)
        self.client = TestClient(self.app)
        self.store = self.app.state.store
        self.run = self.store.create_run("delete test", {"steps": []})
        self.store.update_plan(self.run["id"], {"steps": [], "executable": True})
        self.path = Path(self.run["run_dir"])
        (self.path / "dataset.h5").write_bytes(b"signal")
        (self.path / "logs" / "run.log").write_text("diagnostic", encoding="utf-8")
        self.store.add_chat_message("main", "assistant", "plan", "plan", self.run["id"])
        self.store.save_thread_draft("main", {"run_id": self.run["id"]})

    def tearDown(self) -> None:
        self.client.close()
        shutil.rmtree(self.root)

    def delete(self, **payload):
        return self.client.request(
            "DELETE",
            f"/api/runs/{self.run['id']}",
            json={"confirmation": True, "run_id": self.run["id"], **payload},
        )

    def test_deletion_requires_explicit_confirmation_and_matching_id(self) -> None:
        for payload in ({"confirmation": False}, {"run_id": "different"}):
            self.assertEqual(self.delete(**payload).status_code, 400)
            self.assertTrue(self.path.exists())
            self.assertIsNotNone(self.store.get_run(self.run["id"]))

    def test_deletion_removes_all_task_files_records_and_draft_only(self) -> None:
        other = self.store.create_run("other", {})
        self.store.finish_run(other["id"], "completed", {})
        other_file = Path(other["run_dir"]) / "dataset.h5"
        other_file.write_bytes(b"keep other data")
        self.store.save_thread_draft("other", {"run_id": other["id"]})
        self.store.add_chat_message("main", "assistant", "complete", "keep", other["id"])
        model_config = self.root / "agent_console_model.json"
        model_config.write_text("{}", encoding="utf-8")
        external_input = self.root / "input.h5"
        external_input.write_bytes(b"keep input")
        self.store.update_plan(self.run["id"], {"steps": [{"command": ["render", "--data", str(external_input)]}]})
        self.store.finish_run(self.run["id"], "completed", {"artifacts": {}})
        response = self.delete()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["deleted"])
        self.assertEqual(response.json()["deleted_files"], 2)
        self.assertEqual(response.json()["deleted_bytes"], 16)
        self.assertFalse(self.path.exists())
        self.assertIsNone(self.store.get_run(self.run["id"]))
        self.assertEqual(self.store.events_after(self.run["id"], 0), [])
        self.assertIsNone(self.store.get_thread_draft("main"))
        self.assertEqual(self.store.get_thread_draft("other")["run_id"], other["id"])
        self.assertEqual([message["run_id"] for message in self.store.list_chat_messages("main")], [other["id"]])
        self.assertTrue(other_file.is_file())
        self.assertTrue(external_input.is_file())
        self.assertTrue(model_config.is_file())
        self.assertEqual(self.delete().status_code, 404)
        self.assertEqual(self.client.get(f"/api/runs/{self.run['id']}").status_code, 404)

    def test_failed_run_can_be_deleted_after_explicit_confirmation(self) -> None:
        self.store.finish_run(self.run["id"], "failed", {"failure": {"message": "test"}})
        self.assertEqual(self.delete().status_code, 200)
        self.assertFalse(self.path.exists())

    def test_active_or_planning_tasks_block_deletion(self) -> None:
        self.store.mark_running(self.run["id"])
        self.assertEqual(self.delete().status_code, 409)
        self.assertTrue(self.path.is_dir())
        self.store.finish_run(self.run["id"], "completed", {})
        other = self.store.create_run("planning", {})
        self.assertEqual(self.delete().status_code, 409)
        self.store.update_plan(other["id"], {})
        self.store.mark_running(other["id"])
        self.assertEqual(self.delete().status_code, 409)

    def test_directory_outside_runs_root_is_not_deleted(self) -> None:
        outside = self.root / "outside" / self.run["id"]
        outside.mkdir(parents=True)
        with closing(sqlite3.connect(self.store.db_path)) as connection:
            with connection:
                connection.execute("UPDATE runs SET run_dir=? WHERE id=?", (str(outside), self.run["id"]))
        self.assertEqual(self.delete().status_code, 409)
        self.assertTrue(outside.exists())
        self.assertTrue(self.path.exists())

    def test_directory_name_must_match_run_id(self) -> None:
        with closing(sqlite3.connect(self.store.db_path)) as connection:
            with connection:
                connection.execute("UPDATE runs SET run_dir=? WHERE id=?", (str(self.path.parent), self.run["id"]))
        self.assertEqual(self.delete().status_code, 409)
        self.assertTrue(self.path.exists())

    def test_links_are_refused_without_deleting_any_data(self) -> None:
        with patch("apps.agent_console.backend.filesystem.Path.is_symlink", return_value=True):
            response = self.delete()
        self.assertEqual(response.status_code, 409)
        self.assertTrue((self.path / "dataset.h5").is_file())

    def test_external_outputs_are_refused(self) -> None:
        outside = self.root / "external_images"
        outside.mkdir()
        (outside / "example.png").write_bytes(b"preserve")
        self.store.update_plan(self.run["id"], {"steps": [{"command": ["render", "--out-dir", str(outside)]}]})
        self.assertEqual(self.delete().status_code, 409)
        self.assertTrue((outside / "example.png").is_file())
        self.assertTrue((self.path / "dataset.h5").is_file())

    def test_external_manifest_artifacts_are_refused(self) -> None:
        outside = self.root / "external.h5"
        outside.write_bytes(b"preserve")
        self.store.finish_run(self.run["id"], "completed", {"artifacts": {str(outside): {"path": str(outside)}}})
        self.assertEqual(self.delete().status_code, 409)
        self.assertTrue(outside.is_file())
        self.assertTrue(self.path.is_dir())

    def test_external_cache_and_detection_outputs_are_refused(self) -> None:
        outside = self.root / "external_cache"
        outside.mkdir()
        for option in ("--cache-dir", "--out", "--checkpoint-dir"):
            self.store.update_plan(self.run["id"], {"steps": [{"command": ["detect", option, str(outside)]}]})
            self.assertEqual(self.delete().status_code, 409)
            self.assertTrue(outside.is_dir())
            self.assertTrue(self.path.is_dir())

    def test_disk_manifest_is_checked_when_result_is_missing(self) -> None:
        outside = self.root / "external.h5"
        outside.write_bytes(b"preserve")
        (self.path / "agent_manifest.json").write_text(
            json.dumps({"artifacts": {str(outside): {"path": str(outside)}}}), encoding="utf-8"
        )
        self.assertEqual(self.delete().status_code, 409)
        self.assertTrue(outside.is_file())
        self.assertTrue(self.path.is_dir())

    def test_filesystem_error_keeps_history_and_reports_failure(self) -> None:
        with patch("apps.agent_console.backend.state.shutil.rmtree", side_effect=PermissionError("locked")):
            self.assertEqual(self.delete().status_code, 409)
        self.assertIsNotNone(self.store.get_run(self.run["id"]))
        self.assertTrue(self.path.exists())
        self.assertIsNotNone(self.store.get_thread_draft("main"))

    def test_missing_directory_allows_removal_of_stale_history(self) -> None:
        shutil.rmtree(self.path)
        response = self.delete()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["deleted_files"], 0)

    def test_deletion_ui_has_separate_button_and_confirmation_dialog(self) -> None:
        home = self.client.get("/")
        self.assertIn('id="delete-dialog"', home.text)
        self.assertNotIn('id="delete-confirm-text"', home.text)
        self.assertIn('id="delete-cancel" class="ghost" type="button" autofocus>取消</button>', home.text)
        self.assertIn('id="delete-submit" class="delete-confirm-button" type="submit">确认删除</button>', home.text)


if __name__ == "__main__":
    unittest.main()
