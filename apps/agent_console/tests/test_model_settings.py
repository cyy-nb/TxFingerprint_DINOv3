from __future__ import annotations

import json
import shutil
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from apps.agent_console.backend.app import create_app
from apps.agent_console.backend.llm_dialogue import (
    DialogueError,
    SYSTEM_PROMPT,
    interpret_dialogue,
    merge_params,
    parse_dialogue_payload,
)
from apps.agent_console.backend.model_client import ModelError
from apps.agent_console.backend.settings import Settings


ROOT = Path(__file__).resolve().parents[3]
TEMPORARY_ROOT = ROOT / "output" / "agent_console_test_tmp"


class ModelSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        TEMPORARY_ROOT.mkdir(parents=True, exist_ok=True)
        self.test_root = TEMPORARY_ROOT / f"model_{uuid.uuid4().hex}"
        self.test_root.mkdir(parents=True, exist_ok=False)
        self.settings = Settings(
            project_root=ROOT,
            output_root=self.test_root / "agent_runs",
            static_dir=ROOT / "apps" / "agent_console" / "backend" / "static",
        )
        self.app = create_app(settings=self.settings)
        self.client = TestClient(self.app)
        self.config_path = self.test_root / "agent_console_model.json"

    def tearDown(self) -> None:
        shutil.rmtree(self.test_root, ignore_errors=True)

    def test_model_settings_save_keep_and_clear(self) -> None:
        initial = self.client.get("/api/model")
        self.assertEqual(initial.status_code, 200)
        self.assertFalse(initial.json()["configured"])
        self.assertNotIn("api_key", initial.json())

        saved = self.client.post(
            "/api/model",
            json={
                "base_url": "https://api.example.com/v1/",
                "model_name": "example-chat",
                "api_key": "secret-key",
                "keep_key": True,
            },
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        payload = saved.json()
        self.assertTrue(payload["configured"])
        self.assertTrue(payload["api_key_configured"])
        self.assertEqual(payload["base_url"], "https://api.example.com/v1")
        self.assertNotIn("api_key", payload)
        stored = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertEqual(stored["api_key"], "secret-key")

        kept = self.client.post(
            "/api/model",
            json={
                "base_url": "http://127.0.0.1:11434/v1",
                "model_name": "qwen2.5:7b",
                "api_key": "",
                "keep_key": True,
            },
        )
        self.assertEqual(kept.status_code, 200, kept.text)
        stored = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertEqual(stored["api_key"], "secret-key")
        self.assertEqual(stored["model_name"], "qwen2.5:7b")

        cleared = self.client.post("/api/model/clear")
        self.assertEqual(cleared.status_code, 200, cleared.text)
        self.assertFalse(cleared.json()["configured"])
        self.assertFalse(self.config_path.exists())

    def test_model_test_uses_submitted_key_without_persisting_it(self) -> None:
        with patch(
            "apps.agent_console.backend.app.test_model",
            return_value="连接正常",
        ) as mocked:
            response = self.client.post(
                "/api/model/test",
                json={
                    "base_url": "https://api.example.com/v1",
                    "model_name": "example-chat",
                    "api_key": "temporary-key",
                    "keep_key": False,
                },
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["message"], "连接正常")
        candidate = mocked.call_args.args[0]
        self.assertEqual(candidate.model_api_key, "temporary-key")
        self.assertFalse(self.config_path.exists())

    def test_model_test_reports_connection_failure(self) -> None:
        with patch(
            "apps.agent_console.backend.app.test_model",
            side_effect=ModelError("401 unauthorized"),
        ):
            response = self.client.post(
                "/api/model/test",
                json={
                    "base_url": "https://api.example.com/v1",
                    "model_name": "example-chat",
                    "api_key": "bad-key",
                    "keep_key": False,
                },
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("401 unauthorized", response.json()["detail"])

    def test_invalid_model_url_is_rejected(self) -> None:
        response = self.client.post(
            "/api/model",
            json={
                "base_url": "api.example.com",
                "model_name": "example-chat",
                "api_key": "secret",
                "keep_key": True,
            },
        )
        self.assertEqual(response.status_code, 400)


class DialogueLayerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(
            project_root=ROOT,
            output_root=ROOT / "output" / "agent_console_test_tmp" / "dialogue_runs",
            static_dir=ROOT / "apps" / "agent_console" / "backend" / "static",
            model_base_url="https://api.example.com/v1",
            model_api_key="secret",
            model_name="example-chat",
        )

    def test_system_prompt_renders_catalog_without_format_placeholders(self) -> None:
        self.assertIn("__CATALOG__", SYSTEM_PROMPT)
        with patch(
            "apps.agent_console.backend.llm_dialogue.complete_json",
            return_value={
                "action": "explain",
                "skill": "none",
                "set_params": {},
                "reply": "你好",
            },
        ) as mocked:
            result = interpret_dialogue(self.settings, None, [], "你好")
        system_prompt = mocked.call_args.args[1]
        self.assertNotIn("__CATALOG__", system_prompt)
        self.assertIn("signal_synthesis", system_prompt)
        self.assertIn("fingerprint_detect", system_prompt)
        self.assertEqual(result["action"], "explain")

    def test_dialogue_payload_rejects_parameter_changes_on_execute(self) -> None:
        with self.assertRaises(DialogueError):
            parse_dialogue_payload(
                {
                    "action": "execute",
                    "skill": "keep",
                    "set_params": {"scenes": 500},
                    "reply": "",
                }
            )

    def test_merge_params_rejects_unknown_keys(self) -> None:
        draft = {
            "skill": "signal_synthesis",
            "params": {"scenes": 30, "profile_mode": "nominal"},
            "explicit": [],
        }
        with self.assertRaises(DialogueError):
            merge_params(draft, {"not_a_parameter": 1})


if __name__ == "__main__":
    unittest.main()
