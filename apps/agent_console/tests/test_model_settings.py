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
    answer_conversation,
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

    def test_local_profile_keeps_cloud_file_and_never_inherits_its_key(self) -> None:
        self.client.post("/api/model", json={"base_url": "https://cloud.example/v1", "model_name": "cloud", "api_key": "cloud-secret"})
        original = self.config_path.read_bytes()
        local = self.client.post("/api/model", json={"provider": "local", "base_url": "http://127.0.0.1:11434/v1", "model_name": "qwen3.5:4b", "keep_key": True})
        self.assertEqual(local.status_code, 200, local.text)
        self.assertEqual(local.json()["active_provider"], "local")
        self.assertFalse(local.json()["api_key_configured"])
        self.assertEqual(self.config_path.read_bytes(), original)
        profiles = json.loads(self.config_path.with_name("agent_console_model_profiles.json").read_text())
        self.assertEqual(profiles["local"]["api_key"], "")
        self.assertNotIn("cloud-secret", json.dumps(profiles))
        with patch("apps.agent_console.backend.app.test_model", return_value="ok") as mocked:
            response = self.client.post("/api/model/test", json={"provider": "local", "api_key": "must-not-be-sent"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(mocked.call_args.args[0].model_api_key, "")
        self.assertEqual(mocked.call_args.args[0].model_provider, "local")
        preview = self.client.get("/api/model?provider=cloud").json()
        self.assertEqual(preview["active_provider"], "local")
        switched = self.client.post("/api/model/select", json={"provider": "cloud"})
        self.assertEqual(switched.json()["model_name"], "cloud")
        self.assertTrue(switched.json()["api_key_configured"])
        self.assertEqual(self.config_path.read_bytes(), original)

    def test_local_url_must_be_loopback_and_clear_does_not_delete_cloud(self) -> None:
        rejected = self.client.post("/api/model", json={"provider": "local", "base_url": "https://outside.example/v1", "model_name": "model"})
        self.assertEqual(rejected.status_code, 400)
        self.client.post("/api/model", json={"base_url": "https://cloud.example/v1", "model_name": "cloud", "api_key": "secret"})
        original = self.config_path.read_bytes()
        self.client.post("/api/model", json={"provider": "local", "base_url": "http://localhost:11434/v1", "model_name": "local"})
        cleared = self.client.post("/api/model/clear", json={"provider": "local"})
        self.assertEqual(cleared.json()["provider"], "cloud")
        self.assertEqual(self.config_path.read_bytes(), original)

    def test_invalid_profile_metadata_falls_back_without_changing_cloud(self) -> None:
        self.client.post("/api/model", json={"base_url": "https://cloud.example/v1", "model_name": "cloud", "api_key": "secret"})
        original = self.config_path.read_bytes()
        profiles_path = self.config_path.with_name("agent_console_model_profiles.json")
        for content in ("{invalid", '{"active_provider": {}}', "[]"):
            with self.subTest(content=content):
                profiles_path.write_text(content, encoding="utf-8")
                response = self.client.get("/api/model")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["provider"], "cloud")
                self.assertTrue(response.json()["api_key_configured"])
                self.assertEqual(self.config_path.read_bytes(), original)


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

    def test_conversation_prompt_includes_runtime_clock_and_verified_facts(self) -> None:
        messages = [
            {
                "role": "assistant",
                "kind": "verified_context",
                "content": '{"local_sig53_inventory":{"modulation_class_count":53,"iq_sample_count":159}}',
            },
            {"role": "user", "kind": "chat", "content": "一共有多少种调制？"},
        ]
        with patch(
            "apps.agent_console.backend.llm_dialogue.complete_conversation",
            return_value="本地数据实际有 53 种调制。",
        ) as mocked:
            result = answer_conversation(self.settings, messages, "一共有多少种调制？")
        self.assertEqual(result, "本地数据实际有 53 种调制。")
        sent_messages = mocked.call_args.args[1]
        system_prompt = sent_messages[0]["content"]
        self.assertIn("Runtime clock supplied by the application", system_prompt)
        self.assertIn("Verified local facts supplied by the application", system_prompt)
        self.assertIn('"modulation_class_count":53', system_prompt)
        self.assertEqual([item["role"] for item in sent_messages], ["system", "user"])
        self.assertEqual(sent_messages[-1]["content"], "一共有多少种调制？")

    def test_dialogue_history_keeps_both_beginning_and_end_of_long_messages(self) -> None:
        long_reply = "BEGINNING " + "x" * 1800 + " IMPORTANT_TAIL"
        messages = [
            {"role": "assistant", "kind": "info", "content": long_reply},
            {"role": "user", "kind": "chat", "content": "接着说明为什么？"},
        ]
        with patch(
            "apps.agent_console.backend.llm_dialogue.complete_json",
            return_value={"action": "explain", "skill": "none", "set_params": {}, "reply": "好的"},
        ) as mocked:
            interpret_dialogue(self.settings, None, messages, "接着说明为什么？")
        user_prompt = mocked.call_args.args[2]
        self.assertIn("BEGINNING", user_prompt)
        self.assertIn("IMPORTANT_TAIL", user_prompt)
        self.assertIn("…", user_prompt)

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
