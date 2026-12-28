from __future__ import annotations

import dataclasses
import json
import shutil
import sqlite3
import unittest
import uuid
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx

from apps.agent_console.backend.model_client import ModelError, complete_conversation, complete_json, unload_local_models, warm_local_model
from apps.agent_console.backend.settings import Settings


ROOT = Path(__file__).resolve().parents[3]


class LocalModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = ROOT / "output" / "agent_console_test_tmp" / f"local_model_{uuid.uuid4().hex}"
        self.root.mkdir(parents=True)
        self.settings = Settings(
            project_root=ROOT, output_root=self.root, static_dir=ROOT / "apps/agent_console/backend/static",
            model_base_url="http://127.0.0.1:11434/v1", model_name="qwen3.5:4b",
            model_api_key="never-forward-this-key", model_provider="local",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.root)

    def test_native_json_no_key_thinking_off_and_warm_cache(self) -> None:
        response = MagicMock()
        response.json.return_value = {"message": {"content": json.dumps({"ok": True})}}
        with patch("apps.agent_console.backend.model_client.httpx.Client") as client:
            client.return_value.__enter__.return_value.post.return_value = response
            self.assertEqual(complete_json(self.settings, "system", "user"), {"ok": True})
            self.assertEqual(complete_json(self.settings, "system", "another user"), {"ok": True})
        request = client.return_value.__enter__.return_value.post.call_args
        self.assertEqual(request.args[0], "http://127.0.0.1:11434/api/chat")
        body = request.kwargs["json"]
        self.assertEqual(body["format"], "json")
        self.assertFalse(body["think"])
        self.assertEqual(body["keep_alive"], "10m")
        self.assertEqual(body["options"]["num_ctx"], 8192)
        self.assertNotIn("headers", request.kwargs)
        self.assertNotIn("never-forward-this-key", json.dumps(request.kwargs))
        self.assertFalse(client.call_args.kwargs["trust_env"])
        sessions = json.loads((self.root / "local_model_sessions.json").read_text())
        self.assertEqual(sessions, [{"base_url": self.settings.model_base_url, "model": "qwen3.5:4b"}])
        self.assertNotIn("never-forward-this-key", json.dumps(sessions))

    def test_conversation_sends_native_history_without_json_mode(self) -> None:
        messages = [
            {"role": "system", "content": "Answer normally."},
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好，很高兴见到你。"},
            {"role": "user", "content": "讲讲星座图。"},
        ]
        with patch("apps.agent_console.backend.model_client.httpx.Client") as client:
            connection = client.return_value.__enter__.return_value
            connection.post.return_value.json.return_value = {"message": {"content": "星座图把 I 和 Q 分量画到同一坐标系。"}}
            self.assertIn("同一坐标系", complete_conversation(self.settings, messages))
        body = connection.post.call_args.kwargs["json"]
        self.assertEqual(body["messages"], messages)
        self.assertNotIn("format", body)
        self.assertFalse(body["think"])

    def _remember_model(self, model: str = "qwen3.5:4b") -> Path:
        path = self.root / "local_model_sessions.json"
        path.write_text(json.dumps([{"base_url": self.settings.model_base_url, "model": model}]), encoding="utf-8")
        return path

    def test_warmup_uses_chat_context_and_registers_the_model_for_release(self) -> None:
        with patch("apps.agent_console.backend.model_client.httpx.Client") as client:
            connection = client.return_value.__enter__.return_value
            self.assertEqual(warm_local_model(self.settings), "ready")
        connection.get.assert_called_once_with("http://127.0.0.1:11434/api/ps", timeout=3)
        connection.post.assert_called_once_with(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": "qwen3.5:4b", "messages": [], "stream": False, "keep_alive": "10m",
                "options": {"num_ctx": 8192},
            },
        )
        sessions = json.loads((self.root / "local_model_sessions.json").read_text())
        self.assertEqual(sessions, [{"base_url": self.settings.model_base_url, "model": "qwen3.5:4b"}])

    def test_offline_ollama_warmup_does_not_register_a_session(self) -> None:
        with patch("apps.agent_console.backend.model_client.httpx.Client") as client:
            connection = client.return_value.__enter__.return_value
            connection.get.side_effect = httpx.ConnectError("offline")
            with self.assertRaisesRegex(ModelError, "预加载失败"):
                warm_local_model(self.settings)
        connection.post.assert_not_called()
        self.assertFalse((self.root / "local_model_sessions.json").exists())

    def test_warmup_skips_cloud(self) -> None:
        with patch("apps.agent_console.backend.model_client.httpx.Client") as client:
            self.assertEqual(warm_local_model(dataclasses.replace(self.settings, model_provider="cloud")), "disabled")
        client.assert_not_called()

    def test_no_cached_session_never_contacts_ollama(self) -> None:
        with patch("apps.agent_console.backend.model_client.httpx.Client") as client:
            unload_local_models(dataclasses.replace(
                self.settings, model_provider="cloud", model_base_url="https://cloud.example/v1",
                model_name="cloud", model_api_key="cloud-secret",
            ))
        client.assert_not_called()

    def test_persisted_session_unloads_without_affecting_other_models(self) -> None:
        path = self._remember_model()
        with patch("apps.agent_console.backend.model_client.httpx.Client") as client:
            connection = client.return_value.__enter__.return_value
            connection.get.return_value.json.return_value = {"models": [{"name": "unrelated:latest"}]}
            unload_local_models(dataclasses.replace(
                self.settings, model_provider="cloud", model_base_url="https://cloud.example/v1",
                model_name="cloud", model_api_key="cloud-secret",
            ))
        request = connection.post.call_args
        self.assertEqual(request.args[0], "http://127.0.0.1:11434/api/generate")
        self.assertEqual(request.kwargs["json"], {"model": "qwen3.5:4b", "keep_alive": 0, "stream": False})
        self.assertNotIn("headers", request.kwargs)
        self.assertNotIn("cloud-secret", json.dumps(request.kwargs))
        self.assertFalse(path.exists())
        self.assertFalse(client.call_args.kwargs["trust_env"])

    def test_unloading_waits_until_the_model_is_absent(self) -> None:
        path = self._remember_model("qwen")
        with patch("apps.agent_console.backend.model_client.httpx.Client") as client, patch(
            "apps.agent_console.backend.model_client.time.sleep"
        ) as sleep:
            connection = client.return_value.__enter__.return_value
            connection.get.return_value.json.side_effect = [
                {"models": [{"name": "qwen:latest"}]}, {"models": []},
            ]
            unload_local_models(self.settings)
        self.assertEqual(connection.get.call_count, 2)
        sleep.assert_called_once_with(0.25)
        self.assertFalse(path.exists())

    def test_unload_failure_keeps_session_and_blocks_execution(self) -> None:
        path = self._remember_model()
        with patch("apps.agent_console.backend.model_client.httpx.Client") as client:
            client.return_value.__enter__.return_value.post.side_effect = httpx.ConnectError("offline")
            with self.assertRaisesRegex(ModelError, "未启动实验"):
                unload_local_models(self.settings)
        self.assertTrue(path.exists())

    def test_unload_timeout_keeps_session(self) -> None:
        path = self._remember_model()
        with patch("apps.agent_console.backend.model_client.httpx.Client") as client, patch(
            "apps.agent_console.backend.model_client.time.monotonic", side_effect=[0, 31]
        ):
            client.return_value.__enter__.return_value.get.return_value.json.return_value = {
                "models": [{"name": "qwen3.5:4b"}],
            }
            with self.assertRaisesRegex(ModelError, "释放超时"):
                unload_local_models(self.settings)
        self.assertTrue(path.exists())

    def test_invalid_session_records_fail_closed(self) -> None:
        path = self._remember_model()
        for content in ("broken", '{}', '[{"base_url":"https://outside.example","model":"qwen"}]'):
            with self.subTest(content=content):
                path.write_text(content, encoding="utf-8")
                with patch("apps.agent_console.backend.model_client.httpx.Client") as client:
                    with self.assertRaises(ModelError):
                        unload_local_models(self.settings)
                client.return_value.__enter__.return_value.post.assert_not_called()
                self.assertTrue(path.exists())

    def test_running_experiment_blocks_local_inference(self) -> None:
        with closing(sqlite3.connect(self.root / "agent_console.sqlite3")) as connection:
            connection.execute("CREATE TABLE runs(status TEXT)")
            connection.execute("INSERT INTO runs VALUES ('running')")
            connection.commit()
        with patch("apps.agent_console.backend.model_client.httpx.Client") as client:
            self.assertEqual(warm_local_model(self.settings), "experiment_running")
            with self.assertRaisesRegex(ModelError, "实验正在运行"):
                complete_json(self.settings, "system", "user")
            client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
