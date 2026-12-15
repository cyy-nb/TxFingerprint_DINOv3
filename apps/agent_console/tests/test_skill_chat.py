from __future__ import annotations

import json
import shutil
import sys
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from apps.agent_console.backend.app import create_app
from apps.agent_console.backend.execution import _expected_artifacts
from apps.agent_console.backend.planning import seal_plan
from apps.agent_console.backend.settings import Settings
from apps.agent_console.backend.skill_draft import detect_skill


ROOT = Path(__file__).resolve().parents[3]
TEMPORARY_ROOT = ROOT / "output" / "agent_console_test_tmp"


class SkillChatTests(unittest.TestCase):
    def setUp(self) -> None:
        TEMPORARY_ROOT.mkdir(parents=True, exist_ok=True)
        self.test_root = TEMPORARY_ROOT / f"chat_{uuid.uuid4().hex}"
        self.test_root.mkdir(parents=True, exist_ok=False)
        self.settings = Settings(
            project_root=ROOT,
            output_root=self.test_root / "agent_runs",
            static_dir=ROOT / "apps" / "agent_console" / "backend" / "static",
        )
        self.app = create_app(settings=self.settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        shutil.rmtree(self.test_root, ignore_errors=True)

    def _chat(self, message: str, thread: str = "main") -> dict:
        response = self.client.post("/api/chat", json={"thread_id": thread, "message": message})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _last_plan(self, thread: str = "main") -> tuple[dict, dict]:
        state = self.client.get(f"/api/chat/{thread}").json()
        plan_messages = [message for message in state["messages"] if message["kind"] == "plan"]
        self.assertTrue(plan_messages, state["messages"])
        message = plan_messages[-1]
        return state["runs"][message["run_id"]], message

    def test_signal_scene_count_then_profile_choice(self) -> None:
        state = self._chat("生成500个信号")
        self.assertEqual(state["messages"][-1]["kind"], "question")
        self.assertIn("指纹强度", state["messages"][-1]["content"])

        state = self._chat("沿用")
        run, plan_message = self._last_plan()
        plan = run["plan"]
        self.assertTrue(plan["executable"])
        self.assertEqual(plan["config"]["scenes"], 500)
        command = plan["steps"][0]["command"]
        self.assertEqual(command[command.index("--scenes") + 1], "500")
        self.assertNotIn("--profile", command)
        self.assertIn("固定包含 5 个信道", plan_message["content"])

    def test_signal_channel_request_is_explained_without_new_plan(self) -> None:
        self._chat("生成32个信号")
        self._chat("沿用")
        state = self.client.get("/api/chat/main").json()
        plan_count = sum(1 for message in state["messages"] if message["kind"] == "plan")
        previous_run_id = state["draft"]["run_id"]

        state = self._chat("还是用莱斯信道吧")
        self.assertEqual(state["messages"][-1]["kind"], "question")
        self.assertIn("固定同时生成 5 个信道", state["messages"][-1]["content"])
        self.assertIn("rician_k0", state["messages"][-1]["content"])
        self.assertEqual(
            sum(1 for message in state["messages"] if message["kind"] == "plan"),
            plan_count,
        )
        self.assertEqual(state["draft"]["run_id"], previous_run_id)

        state = self._chat("信道能选择吗")
        self.assertEqual(state["messages"][-1]["kind"], "question")
        self.assertIn("固定同时生成 5 个信道", state["messages"][-1]["content"])
        self.assertEqual(
            sum(1 for message in state["messages"] if message["kind"] == "plan"),
            plan_count,
        )

    def test_repeated_unchanged_message_does_not_create_duplicate_plan(self) -> None:
        self._chat("生成30个信号")
        self._chat("沿用")
        state = self.client.get("/api/chat/main").json()
        plan_count = sum(1 for message in state["messages"] if message["kind"] == "plan")

        state = self._chat("沿用")
        self.assertEqual(state["messages"][-1]["kind"], "info")
        self.assertIn("没有改变任何参数", state["messages"][-1]["content"])
        self.assertEqual(
            sum(1 for message in state["messages"] if message["kind"] == "plan"),
            plan_count,
        )

    def test_signal_custom_snr_and_impairment(self) -> None:
        self._chat("生成30个信号，SNR 20，自定义指纹强度，phase_noise_deg=10")
        run, _ = self._last_plan()
        plan = run["plan"]
        command = plan["steps"][0]["command"]
        self.assertEqual(command[command.index("--snr-db") + 1], "20.0")
        self.assertIn("--profile", command)
        profile_path = command[command.index("--profile") + 1]
        self.assertIn(str(profile_path), plan["runtime_files"])
        profile = json.loads(plan["runtime_files"][str(profile_path)])
        self.assertEqual(profile["impairments"]["phase_noise_deg"], 10.0)
        self.assertFalse(Path(profile_path).exists())

    def test_signal_chat_accepts_requested_modulation(self) -> None:
        state = self._chat("生成30个信号，使用16QAM")
        self.assertEqual(state["messages"][-1]["kind"], "question")
        self.assertIn("指纹强度", state["messages"][-1]["content"])

        self._chat("沿用")
        run, plan_message = self._last_plan()
        plan = run["plan"]
        command = plan["steps"][0]["command"]
        self.assertEqual(command[command.index("--modulation") + 1], "16qam")
        self.assertIn("调制方式：16QAM", plan_message["content"])

    def test_constellation_chart_uses_requested_channel(self) -> None:
        state = self._chat("生成星座图")
        self.assertEqual(state["messages"][-1]["kind"], "question")
        self.assertIn("信道", state["messages"][-1]["content"])

        self._chat("rayleigh")
        run, _ = self._last_plan()
        plan = run["plan"]
        self.assertTrue(plan["executable"], plan["blockers"])
        export = next(step for step in plan["steps"] if step["step_id"] == "image_export")
        command = export["command"]
        self.assertEqual(command[command.index("--representation") + 1], "constellation")
        self.assertEqual(command[command.index("--condition") + 1], "rayleigh")

    def test_dataset_word_does_not_override_imaging_keyword(self) -> None:
        skill = detect_skill(r"生成星座图，只要一张，数据集 D:\runs\dataset.h5")
        self.assertEqual(skill, "iq_imaging")

    def test_rician_detection_asks_for_k_and_uses_channel(self) -> None:
        state = self._chat("用莱斯信道做检测")
        self.assertEqual(state["messages"][-1]["kind"], "question")
        self.assertIn("rician_k0", state["messages"][-1]["content"])

        self._chat("k6")
        run, _ = self._last_plan()
        plan = run["plan"]
        self.assertTrue(plan["executable"], plan["blockers"])
        detect = next(step for step in plan["steps"] if step["step_id"] == "fingerprint_detect")
        command = detect["command"]
        self.assertEqual(command[command.index("--conditions") + 1], "rician_k6")

    def test_report_uses_latest_result_after_confirmation(self) -> None:
        state = self._chat("生成报告")
        self.assertEqual(state["messages"][-1]["kind"], "question")
        self.assertIn("最新结果", state["messages"][-1]["content"])

        self._chat("是")
        run, _ = self._last_plan()
        plan = run["plan"]
        self.assertTrue(plan["executable"], plan["blockers"])
        report = next(step for step in plan["steps"] if step["step_id"] == "report")
        command = report["command"]
        self.assertEqual(command[command.index("--metrics") + 1], "auc,pd")
        self.assertTrue(Path(command[2]).is_file())
        self.assertEqual([step["step_id"] for step in plan["steps"]], ["report", "validate_report"])

    def test_single_row_export_expects_one_png(self) -> None:
        out_dir = self.test_root / "images"
        out_dir.mkdir()
        (out_dir / "scene_0000.png").write_bytes(b"png")
        step = {
            "step_id": "image_export",
            "command": [
                sys.executable,
                "render.py",
                "export",
                "--rows",
                "0",
                "--out-dir",
                str(out_dir),
            ],
        }
        artifacts, missing = _expected_artifacts(step)
        self.assertEqual(len(artifacts), 1)
        self.assertEqual(missing, [])

    def test_confirmed_chat_run_returns_result_message(self) -> None:
        thread = "exec"
        self._chat("生成30个信号", thread)
        self._chat("沿用", thread)
        run, _ = self._last_plan(thread)
        self._install_fake_plan(thread, run)

        state = self._chat("是", thread)
        self.assertTrue(any(message["kind"] == "progress" for message in state["messages"]))
        finished = self._wait_for_status(run["id"], "completed")
        self.assertEqual(finished["status"], "completed")

        last = self._wait_for_chat_kind(thread, "complete")
        self.assertEqual(last["kind"], "complete")
        self.assertIn("已完成", last["content"])
        self.assertEqual(last["run_id"], run["id"])

    def test_direct_generate_after_refusing_channel_selection_executes(self) -> None:
        thread = "direct"
        self._chat("生成30个信号", thread)
        self._chat("沿用", thread)
        run, _ = self._last_plan(thread)
        self._install_fake_plan(thread, run)

        state = self._chat("我不选择信道了，直接生成信号", thread)
        self.assertTrue(any(message["kind"] == "progress" for message in state["messages"]))
        finished = self._wait_for_status(run["id"], "completed")
        self.assertEqual(finished["status"], "completed")
        last = self._wait_for_chat_kind(thread, "complete")
        self.assertIn("已完成", last["content"])

    def test_model_continue_still_executes_when_user_says_direct_generate(self) -> None:
        thread = "model_direct"
        self._chat("生成30个信号", thread)
        self._chat("沿用", thread)
        run, _ = self._last_plan(thread)
        self._install_fake_plan(thread, run)
        saved = self.client.post(
            "/api/model",
            json={
                "base_url": "https://api.example.com/v1",
                "model_name": "example-chat",
                "api_key": "secret",
                "keep_key": True,
            },
        )
        self.assertEqual(saved.status_code, 200, saved.text)

        with patch(
            "apps.agent_console.backend.app.interpret_dialogue",
            return_value={
                "action": "continue",
                "skill": "keep",
                "set_params": {},
                "reply": "",
            },
        ):
            state = self._chat("我不选择信道了，直接生成信号", thread)
        self.assertTrue(any(message["kind"] == "progress" for message in state["messages"]))
        self._wait_for_status(run["id"], "completed")
        last = self._wait_for_chat_kind(thread, "complete")
        self.assertIn("已完成", last["content"])

    def _install_fake_plan(self, thread: str, run: dict) -> dict:
        run_dir = Path(run["run_dir"])
        pool = run_dir / "artifacts" / "source_pool.h5"
        dataset = run_dir / "artifacts" / "dataset.h5"
        producer = (
            "import pathlib,sys;"
            "pathlib.Path(sys.argv[1]).write_text('pool', encoding='utf-8');"
            "pathlib.Path(sys.argv[2]).write_text('dataset', encoding='utf-8')"
        )
        plan = seal_plan(
            {
                "planner": "test",
                "mode": "stage",
                "stage": "signal_synthesis",
                "preset": "smoke",
                "run_root": str(run_dir),
                "chat_thread_id": thread,
                "config": {"preset": "smoke", "scenes": 30, "conditions": ["awgn"]},
                "steps": [
                    {
                        "step_id": "signal_synthesis",
                        "skill": "rf-signal-synthesis",
                        "reason": "target",
                        "command": [sys.executable, "-c", producer, str(pool), str(dataset), "--fresh"],
                    },
                    {
                        "step_id": "validate_dataset",
                        "skill": "rf-fingerprint-contracts",
                        "reason": "prerequisite",
                        "command": [sys.executable, "-c", "print('contract ok')"],
                    },
                ],
                "risk": {"level": "normal", "high_cost": False},
                "skipped": [],
                "contract_checks": [],
                "blockers": [],
                "requires_approval": True,
                "executable": True,
                "notes": [],
            }
        )
        self.app.state.store.update_plan(run["id"], plan)
        return plan

    def _wait_for_status(self, run_id: str, expected: str, timeout: float = 20.0) -> dict:
        deadline = time.monotonic() + timeout
        latest: dict = {}
        while time.monotonic() < deadline:
            latest = self.client.get(f"/api/runs/{run_id}").json()
            if latest["status"] == expected:
                return latest
            if latest["status"] == "failed" and expected != "failed":
                self.fail(f"run failed unexpectedly: {latest.get('result')}")
            time.sleep(0.1)
        self.fail(f"run {run_id} did not reach {expected}; last status={latest.get('status')}")

    def _wait_for_chat_kind(self, thread: str, kind: str, timeout: float = 10.0) -> dict:
        deadline = time.monotonic() + timeout
        last: dict = {}
        while time.monotonic() < deadline:
            state = self.client.get(f"/api/chat/{thread}").json()
            last = state["messages"][-1] if state["messages"] else {}
            if last.get("kind") == kind:
                return last
            time.sleep(0.1)
        self.fail(f"chat message kind {kind!r} did not appear; last={last}")


if __name__ == "__main__":
    unittest.main()
