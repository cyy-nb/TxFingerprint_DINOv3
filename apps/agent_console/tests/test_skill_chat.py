from __future__ import annotations

import json
import shutil
import sys
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import h5py
from fastapi.testclient import TestClient

from apps.agent_console.backend.app import create_app
from apps.agent_console.backend.chat import failure_diagnostic
from apps.agent_console.backend.evidence import artifact_record
from apps.agent_console.backend.execution import _expected_artifacts
from apps.agent_console.backend.model_client import ModelError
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

    def test_one_slow_chat_does_not_block_another_conversation(self) -> None:
        saved = self.client.post(
            "/api/model",
            json={
                "provider": "cloud",
                "base_url": "https://api.example.com/v1",
                "model_name": "example-chat",
                "api_key": "secret",
                "keep_key": True,
            },
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        started = threading.Event()
        release = threading.Event()

        def answer(settings, history, text):
            if text == "slow request":
                started.set()
                self.assertTrue(release.wait(10))
            return f"reply to {text}"

        with patch("apps.agent_console.backend.app.answer_conversation", side_effect=answer):
            with ThreadPoolExecutor(max_workers=2) as pool:
                first_client = TestClient(self.app)
                second_client = TestClient(self.app)
                first = pool.submit(
                    first_client.post,
                    "/api/chat",
                    json={"thread_id": "slow_thread", "message": "slow request", "mode": "conversation"},
                )
                self.assertTrue(started.wait(5))
                try:
                    second = pool.submit(
                        second_client.post,
                        "/api/chat",
                        json={"thread_id": "other_thread", "message": "quick request", "mode": "conversation"},
                    )
                    response = second.result(timeout=5)
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertIn("reply to quick request", response.json()["messages"][-1]["content"])
                finally:
                    release.set()
                self.assertEqual(first.result(timeout=5).status_code, 200)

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

    def _condition_dataset(self, conditions: tuple[str, ...]) -> Path:
        path = self.test_root / f"conditions_{uuid.uuid4().hex}.h5"
        with h5py.File(path, "w") as handle:
            handle["condition"] = [condition.encode("utf-8") for condition in conditions]
        return path

    def test_failure_chat_reads_existing_log_and_dataset_without_a_model(self) -> None:
        store = self.app.state.store
        dataset = self.test_root / "single_scene.h5"
        with h5py.File(dataset, "w") as handle:
            handle["condition"] = [b"awgn"] * 7
            handle["split"] = [0] * 7
        plan = {"stage": "fingerprint_detect", "config": {"dataset": "unselected.h5", "conditions": ["awgn"]}}
        run = store.create_run("diagnostic fixture", plan)
        log = Path(run["run_dir"]) / "logs" / "01_fingerprint_detect.log"
        log.write_text(
            "Traceback (most recent call last):\n"
            '  File "predict.py", line 111, in main\n'
            '    val_neg = groups["val"]["without"][:, index]\n'
            "IndexError: too many indices for array\n"
            "Traceback (most recent call last):\n"
            "subprocess.CalledProcessError: stage exited with status 1\n",
            encoding="utf-8",
        )
        failure = {"step_id": "fingerprint_detect", "exit_code": 1, "log": str(log), "message": "stage command failed"}
        store.finish_run(run["id"], "failed", {
            "status": "failed", "failure": failure,
            "steps": [{"step_id": "fingerprint_detect", "exit_code": 1, "command": ["predict", "--data", str(dataset)]}],
        })
        store.add_chat_message("main", "assistant", "error", "任务失败", run["id"])
        with patch("apps.agent_console.backend.app.answer_conversation") as answer:
            explain = self._chat("为什么失败了")
            followup = self.client.post("/api/chat", json={
                "thread_id": "main", "message": "怎么改？", "mode": "conversation",
            }).json()
            state = self._chat("查看失败日志")
            other = self._chat(f"查看 {run['id']} 的失败日志", thread="another_thread")
            answer.assert_not_called()
        for response in (explain, followup):
            self.assertEqual(response["messages"][-1]["kind"], "failure_explanation_evidence")
            self.assertEqual(response["messages"][-1]["run_id"], run["id"])
        self.assertIn("取验证集的负样本", explain["messages"][-1]["content"])
        self.assertIn("手动填写文件路径", followup["messages"][-1]["content"])
        message = state["messages"][-1]
        self.assertEqual(message["kind"], "diagnostic")
        self.assertEqual(message["run_id"], run["id"])
        self.assertIn("predict.py:111", message["content"])
        self.assertIn("验证 0，测试 0", message["content"])
        self.assertIn(str(dataset), message["content"])
        evidence = state["runs"][run["id"]]["result_view"]["failure_diagnostic"]
        self.assertIn("IndexError", evidence["excerpt"])
        self.assertNotIn("CalledProcessError", evidence["excerpt"])
        self.assertEqual(evidence["log_path"], str(log))
        self.assertFalse(other["runs"])
        self.assertIn("没有找到", other["messages"][-1]["content"])
        self.assertEqual(len(store.list_runs()), 1)

        record = store.get_run(run["id"])
        record["result"]["failure"]["log"] = str(dataset)
        rejected = failure_diagnostic(record)
        self.assertIsNone(rejected["log_path"])
        self.assertEqual(rejected["excerpt"], "")

        pending = store.create_run("generate 300", {
            "stage": "signal_synthesis", "config": {"pool_mode": "sig53", "scenes": 300, "modulation": "qpsk"},
            "executable": True,
        })
        store.update_plan(pending["id"], pending["plan"])
        store.add_chat_message("main", "assistant", "plan", f"300 场景计划，数据集地址 {dataset}", pending["id"])
        self._chat("为什么失败了？")
        repair = self._chat("怎么改？")
        self.assertIn("300 个场景", repair["messages"][-1]["content"])
        self.assertIn("还没有产出 dataset.h5", repair["messages"][-1]["content"])

        saved = self.client.post("/api/model", json={
            "provider": "cloud", "base_url": "https://example.invalid/v1", "model_name": "test", "api_key": "test",
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        with patch("apps.agent_console.backend.llm_dialogue.complete_conversation", side_effect=[
            "读取验证集时一条负样本也没有，阈值算不出来。",
            "验证集给检测器提供设定阈值的样本，测试集用于测量最终表现。",
            "改指纹检测的输入数据集，手动选择目标文件。",
            ModelError("model unavailable"),
        ]) as model:
            clearer = self._chat("你还是没有说清楚为什么失败啊")
            details = self._chat("验证集和阈值有什么关系？")
            changed = self._chat("怎么改？")
            unavailable = self._chat("具体怎么改？")
        for response, text in (
            (clearer, "阈值算不出来"),
            (details, "验证集给检测器提供设定阈值的样本"),
            (changed, "改指纹检测的输入数据集"),
        ):
            self.assertEqual(response["messages"][-1]["kind"], "failure_explanation_cloud")
            self.assertIn(text, response["messages"][-1]["content"])
        self.assertEqual(unavailable["messages"][-1]["kind"], "failure_explanation_evidence")
        self.assertIn("手动填写文件路径", unavailable["messages"][-1]["content"])
        self.assertEqual(model.call_count, 4)
        for call in model.call_args_list:
            settings, prompt = call.args
            self.assertEqual(settings.model_provider, "cloud")
            self.assertIn('"val": 0', prompt[0]["content"])
            self.assertIn("predict.py:111", prompt[0]["content"])
            self.assertNotIn(str(dataset), str(prompt))
            self.assertNotIn(str(log), str(prompt))
        local = self.client.post("/api/model", json={
            "provider": "local", "base_url": "http://127.0.0.1:11434/v1", "model_name": "local-test", "api_key": "test",
        })
        self.assertEqual(local.status_code, 200, local.text)
        selected = self.client.post("/api/model/select", json={"provider": "cloud"})
        self.assertEqual(selected.status_code, 200, selected.text)
        with patch("apps.agent_console.backend.llm_dialogue.complete_conversation", side_effect=[
            ModelError("401 unauthorized", status_code=401),
            "检测用的这个数据没有可用于定阈值的验证样本。",
        ]) as fallback:
            response = self._chat("再解释一下")
        message = response["messages"][-1]
        self.assertEqual(message["kind"], "failure_explanation_local")
        self.assertIn("云端鉴权失败", message["content"])
        self.assertEqual([call.args[0].model_provider for call in fallback.call_args_list], ["cloud", "local"])
        self.assertEqual(len(store.list_runs()), 2)

    def test_automatic_explanation_keeps_the_pending_experiment(self) -> None:
        store = self.app.state.store
        draft = {"skill": "signal_synthesis", "params": {"scenes": 5}, "pending": "profile_mode"}
        store.save_thread_draft("main", draft)
        saved = self.client.post("/api/model", json={
            "provider": "cloud", "base_url": "https://example.invalid/v1", "model_name": "test", "api_key": "test",
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        with patch("apps.agent_console.backend.app.interpret_dialogue") as routing, patch(
            "apps.agent_console.backend.app.answer_conversation",
            return_value="可以先讨论你想验证的现象。",
        ) as conversation:
            state = self._chat("我想先理清研究问题")
        self.assertEqual(state["draft"], draft)
        self.assertEqual(state["messages"][-1]["content"], "可以先讨论你想验证的现象。")
        self.assertFalse(state["runs"])
        self.assertFalse(any(item["kind"] == "brief" for item in state["messages"]))
        routing.assert_not_called()
        conversation.assert_called_once()
        history = conversation.call_args.args[1]
        verified = next(item for item in history if item.get("kind") == "verified_context")
        self.assertIn('"skill": "signal_synthesis"', verified["content"])
        self.assertIn('"pending": "profile_mode"', verified["content"])

    def test_automatic_date_question_uses_natural_conversation_path(self) -> None:
        saved = self.client.post("/api/model", json={
            "provider": "cloud", "base_url": "https://example.invalid/v1", "model_name": "test", "api_key": "test",
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        with patch("apps.agent_console.backend.app.interpret_dialogue") as routing, patch(
            "apps.agent_console.backend.app.answer_conversation",
            return_value="今天是星期日。",
        ) as conversation:
            state = self._chat("今天星期几")
        self.assertEqual(state["messages"][-1]["content"], "今天是星期日。")
        self.assertFalse(state["runs"])
        routing.assert_not_called()
        conversation.assert_called_once()

    def test_free_chat_bypasses_actions_and_uses_saved_local_model_on_auth_failure(self) -> None:
        for provider, base_url in (("local", "http://127.0.0.1:11434/v1"), ("cloud", "https://example.invalid/v1")):
            saved = self.client.post("/api/model", json={
                "provider": provider, "base_url": base_url, "model_name": f"{provider}-test", "api_key": "test",
            })
            self.assertEqual(saved.status_code, 200, saved.text)

        store = self.app.state.store
        draft = {"skill": "iq_imaging", "params": {}, "pending": "condition"}
        store.save_thread_draft("main", draft)
        with patch("apps.agent_console.backend.app.interpret_dialogue") as routing, patch(
            "apps.agent_console.backend.app.answer_conversation",
            side_effect=[ModelError("401 unauthorized", status_code=401), "可以先聊这个。", "Sig53 是数据集，TorchSig 是工具。"],
        ) as conversation:
            response = self.client.post("/api/chat", json={
                "thread_id": "main", "message": "用全部 53 种调制，生成计划", "mode": "conversation",
            })
            self.assertEqual(response.status_code, 200, response.text)
            state = response.json()
            self.assertIn("可以先聊这个", state["messages"][-1]["content"])
            self.assertIn("本地模型 local-test", state["messages"][-1]["content"])
            self.assertFalse(state["runs"])
            self.assertEqual(state["draft"], draft)
            self.assertEqual([call.args[0].model_provider for call in conversation.call_args_list], ["cloud", "local"])

            state = self._chat("Sig53 和 TorchSig 是什么关系？")
            self.assertEqual(state["messages"][-1]["content"], "Sig53 是数据集，TorchSig 是工具。")
            self.assertFalse(state["runs"])
            self.assertEqual(state["draft"], draft)
            routing.assert_not_called()
        self.assertEqual(self.client.get("/api/model").json()["active_provider"], "cloud")

    def test_talking_after_a_plan_does_not_accept_a_model_only_execution_request(self) -> None:
        store = self.app.state.store
        plan = {"mode": "stage", "stage": "iq_imaging", "executable": True, "steps": []}
        run = store.create_run("计划", plan)
        store.update_plan(run["id"], plan)
        store.add_chat_message("main", "assistant", "info", "这个实验可以先讨论设计。")
        store.save_thread_draft("main", {
            "skill": "iq_imaging", "params": {}, "run_id": run["id"], "plan": plan,
        })
        saved = self.client.post("/api/model", json={
            "provider": "cloud", "base_url": "https://example.invalid/v1", "model_name": "test", "api_key": "test",
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        with patch("apps.agent_console.backend.app.interpret_dialogue", return_value={
            "action": "execute", "skill": "keep", "set_params": {}, "reply": "开始执行。",
        }), patch("apps.agent_console.backend.app.execute_plan") as launch:
            state = self._chat("好")
        launch.assert_not_called()
        self.assertEqual(store.get_run(run["id"])["status"], "planned")
        self.assertIn("计划还在", state["messages"][-1]["content"])

    def test_sig53_modulation_count_followups_ignore_old_chat_answer(self) -> None:
        store = self.app.state.store
        store.add_chat_message("main", "user", "chat", "有几种调制方式呢")
        store.add_chat_message("main", "assistant", "info", "目前支持17种调制方式。")
        inventory = {
            "variant": "clean", "split": "train", "release": "fixture", "samples": 159,
            "class_counts": {f"class-{index}": 3 for index in range(53)},
            "iq_length": 4096, "sample_rate_hz": None, "normalized_iq": True,
        }
        with patch("apps.agent_console.backend.app.sig53_inventory", return_value=inventory), patch(
            "apps.agent_console.backend.app.interpret_dialogue"
        ) as model:
            for question in ("一共有多少种", "现在呢，有多少种", "TorchSig53 有哪些调制？"):
                with self.subTest(question=question):
                    response = self._chat(question)
                    answer = response["messages"][-1]["content"]
                    self.assertIn("53 种调制", answer)
                    self.assertIn("159 条 IQ", answer)
                    self.assertNotIn("17种", answer)
                    self.assertFalse(response["runs"])
            model.assert_not_called()

    def test_sig53_inventory_question_lets_cloud_model_answer_from_verified_facts(self) -> None:
        store = self.app.state.store
        store.add_chat_message("main", "assistant", "info", "目前支持17种调制方式。")
        saved = self.client.post("/api/model", json={
            "provider": "cloud", "base_url": "https://example.invalid/v1", "model_name": "test", "api_key": "test",
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        inventory = {
            "variant": "clean", "split": "train", "release": "fixture", "samples": 159,
            "class_counts": {f"class-{index}": 3 for index in range(53)},
            "iq_length": 4096, "sample_rate_hz": None, "normalized_iq": True,
        }
        with patch("apps.agent_console.backend.app.sig53_inventory", return_value=inventory), patch(
            "apps.agent_console.backend.app.interpret_dialogue"
        ) as routing, patch(
            "apps.agent_console.backend.app.answer_conversation",
            side_effect=["本地数据实际是 53 种调制、159 条 IQ。", "可选的调制包括 class-0 到 class-52。"],
        ) as conversation:
            count_state = self._chat("sig53数据集总共有多少个样本")
            list_state = self._chat("TorchSig53 有哪些调制？")
        self.assertEqual(count_state["messages"][-1]["content"], "本地数据实际是 53 种调制、159 条 IQ。")
        self.assertEqual(list_state["messages"][-1]["content"], "可选的调制包括 class-0 到 class-52。")
        self.assertFalse(count_state["runs"])
        self.assertFalse(list_state["runs"])
        routing.assert_not_called()
        self.assertEqual(conversation.call_count, 2)
        count_history = conversation.call_args_list[0].args[1]
        count_facts = json.loads(next(
            item["content"] for item in count_history if item.get("kind") == "verified_context"
        ))["local_sig53_inventory"]
        self.assertEqual(count_facts["modulation_class_count"], 53)
        self.assertEqual(count_facts["iq_sample_count"], 159)
        self.assertNotIn("class_counts", count_facts)
        list_history = conversation.call_args_list[1].args[1]
        list_facts = json.loads(next(
            item["content"] for item in list_history if item.get("kind") == "verified_context"
        ))["local_sig53_inventory"]
        self.assertEqual(len(list_facts["class_counts"]), 53)

    def test_sig53_inventory_falls_back_to_local_inventory_when_model_fails(self) -> None:
        saved = self.client.post("/api/model", json={
            "provider": "cloud", "base_url": "https://example.invalid/v1", "model_name": "test", "api_key": "test",
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        inventory = {
            "variant": "clean", "split": "train", "release": "fixture", "samples": 159,
            "class_counts": {f"class-{index}": 3 for index in range(53)},
            "iq_length": 4096, "sample_rate_hz": None, "normalized_iq": True,
        }
        with patch("apps.agent_console.backend.app.sig53_inventory", return_value=inventory), patch(
            "apps.agent_console.backend.app.answer_conversation",
            side_effect=ModelError("model unavailable"),
        ):
            state = self._chat("sig53总共有多少样本")
        answer = state["messages"][-1]["content"]
        self.assertIn("53 种调制", answer)
        self.assertIn("159 条 IQ", answer)
        self.assertFalse(state["runs"])

    def test_signal_scene_count_then_profile_choice(self) -> None:
        state = self._chat("生成5个信号")
        self.assertEqual(state["messages"][-1]["kind"], "question")
        label = "沿用 3000 场景主实验的指纹强度"
        self.assertIn(label, state["messages"][-1]["content"])

        state = self._chat(label)
        self.assertEqual(state["messages"][-1]["kind"], "question")
        self.assertIn("要生成哪些信道", state["messages"][-1]["content"])
        self._chat("只用 Rician K=15 dB")
        run, plan_message = self._last_plan()
        plan = run["plan"]
        self.assertTrue(plan["executable"])
        self.assertEqual(plan["config"]["scenes"], 5)
        self.assertEqual(plan["config"]["dataset_conditions"], ["rician_k15"])
        command = plan["steps"][0]["command"]
        self.assertEqual(command[command.index("--scenes") + 1], "5")
        self.assertNotIn("--profile", command)
        self.assertIn(label, plan_message["content"])
        self.assertIn("本次生成信道：Rician K=15 dB", plan_message["content"])

    def test_scene_count_prompt_accepts_number_with_classifier(self) -> None:
        state = self._chat("生成信号")
        self.assertEqual(state["draft"]["pending"], "scenes")

        saved = self.client.post("/api/model", json={
            "provider": "local", "base_url": "http://127.0.0.1:11434/v1", "model_name": "test-model",
        })
        self.assertEqual(saved.status_code, 200)
        with patch("apps.agent_console.backend.app.interpret_dialogue") as model:
            state = self._chat("30 个")
        model.assert_not_called()
        self.assertEqual(state["draft"]["params"]["scenes"], 30)
        self.assertEqual(state["draft"]["pending"], "profile_mode")
        self.assertIn("指纹强度", state["messages"][-1]["content"])

    def test_full_pipeline_asks_for_channels_then_follows_rician_k15_only(self) -> None:
        state = self._chat("跑完整流程，生成20个信号，使用QPSK，沿用")
        self.assertEqual(state["messages"][-1]["kind"], "question")
        self.assertIn("要生成哪些信道", state["messages"][-1]["content"])
        self.assertFalse(state["runs"])

        state = self._chat("只用 Rician K=15 dB")
        plan_messages = [message for message in state["messages"] if message["kind"] == "plan"]
        self.assertEqual(len(plan_messages), 1, state["messages"])
        run = state["runs"][plan_messages[-1]["run_id"]]
        plan = run["plan"]
        self.assertTrue(plan["executable"], plan["blockers"])
        self.assertEqual(plan["config"]["dataset_conditions"], ["rician_k15"])
        commands = {step["step_id"]: step["command"] for step in plan["steps"]}
        synthesis = commands["signal_synthesis"]
        self.assertEqual(synthesis[synthesis.index("--dataset-conditions") + 1], "rician_k15")
        self.assertEqual(commands["image_export"][commands["image_export"].index("--condition") + 1], "all")
        detection = commands["fingerprint_detect"]
        self.assertEqual(detection[detection.index("--conditions") + 1], "rician_k15")
        self.assertNotIn("5 种信道", plan_messages[-1]["content"])
        self.assertEqual(
            [message["content"] for message in state["messages"] if message["role"] == "user"],
            ["跑完整流程，生成20个信号，使用QPSK，沿用", "只用 Rician K=15 dB"],
        )

    def test_ambiguous_signal_channel_request_asks_for_a_choice(self) -> None:
        self._chat("生成32个信号")
        self._chat("沿用")
        state = self.client.get("/api/chat/main").json()
        plan_count = sum(1 for message in state["messages"] if message["kind"] == "plan")
        previous_run_id = state["draft"]["run_id"]

        state = self._chat("还是用莱斯信道吧")
        self.assertEqual(state["messages"][-1]["kind"], "question")
        self.assertIn("只用 Rician K=15 dB", state["messages"][-1]["content"])
        self.assertEqual(
            sum(1 for message in state["messages"] if message["kind"] == "plan"),
            plan_count,
        )
        self.assertEqual(state["draft"]["run_id"], previous_run_id)

        state = self._chat("信道能选择吗")
        self.assertEqual(state["messages"][-1]["kind"], "question")
        self.assertIn("要用哪些信道", state["messages"][-1]["content"])
        self.assertEqual(
            sum(1 for message in state["messages"] if message["kind"] == "plan"),
            plan_count,
        )

    def test_repeated_unchanged_message_does_not_create_duplicate_plan(self) -> None:
        self._chat("生成30个信号")
        self._chat("沿用")
        self._chat("只用 AWGN")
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
        self._chat("只用 AWGN")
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

        state = self._chat("沿用")
        self.assertIn("要生成哪些信道", state["messages"][-1]["content"])
        self._chat("只用 Rician K=15 dB")
        run, plan_message = self._last_plan()
        plan = run["plan"]
        command = plan["steps"][0]["command"]
        self.assertEqual(command[command.index("--modulation") + 1], "16qam")
        self.assertIn("调制方式：16QAM", plan_message["content"])

    def test_constellation_chart_uses_requested_channel(self) -> None:
        dataset = self._condition_dataset(("awgn", "rayleigh"))
        with patch("apps.agent_console.backend.skill_draft.latest_dataset", return_value=dataset), patch(
            "apps.agent_console.backend.planning.check_contract", return_value={"passed": True}
        ):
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

    def test_chat_exports_constellation_and_raw_iq_and_answers_from_files(self) -> None:
        import h5py
        import numpy as np

        dataset = self.test_root / "dataset.h5"
        rng = np.random.default_rng(13)
        contract = json.loads((ROOT / "skills" / "rf-fingerprint-contracts" / "contracts.json").read_text(encoding="utf-8"))
        features = contract["features"]
        variants = ["all_on", *(f"without_{feature}" for feature in features)]
        count = len(variants)
        active = np.concatenate([np.ones((1, len(features)), dtype=np.int8), 1 - np.eye(len(features), dtype=np.int8)])
        with h5py.File(dataset, "w") as handle:
            shape = (2 * count, 2048)
            iq = (rng.normal(0, 0.4, shape) + 1j * rng.normal(0, 0.4, shape)).astype(np.complex64)
            handle["iq"] = iq
            for key in ("condition", "channel"):
                handle[key] = [b"awgn"] * count + [b"rayleigh"] * count
            for key in ("scene_id", "split", "base_id", "common_gain_db"):
                handle[key] = np.zeros(2 * count, dtype=np.int32)
            handle["k_db"] = np.full(2 * count, np.nan)
            handle["variant"] = np.asarray(variants * 2, dtype="S")
            handle["feature_names"] = np.asarray(features, dtype="S")
            handle["fp_active"] = np.tile(active, (2, 1))
            handle["fp_mask"] = ["".join(map(str, row)).encode() for row in active] * 2
            handle.attrs.update(
                sample_rate_hz=1_000_000, iq_length=2048, snr_db=10, tau_rms_us=5, num_taps=20,
                rng_seed=13, constellation_bins=128, constellation_range=[-1.5, 1.5], receiver_model="none",
            )

        saved = self.client.post("/api/model", json={
            "provider": "cloud", "base_url": "https://example.invalid/v1", "model_name": "test-model", "api_key": "test",
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        with patch("apps.agent_console.backend.skill_draft.latest_dataset", return_value=dataset), patch(
            "apps.agent_console.backend.app.interpret_dialogue",
            side_effect=AssertionError("explicit imaging request and result question must use the saved plan"),
        ) as model:
            state = self._chat("用刚生成的数据画星座图和原始IQ图")
            self.assertEqual(state["draft"]["pending"], "condition")
            self.assertIn("分别导出", state["messages"][-1]["content"])
            self._chat("AWGN")
            run, message = self._last_plan()
            plan = run["plan"]
            self.assertTrue(all(item["passed"] for item in plan["contract_checks"]))
            self.assertEqual(plan["config"]["representation"], "constellation_and_iq")
            self.assertEqual(plan["config"]["condition"], "awgn")
            self.assertIn("分别导出", message["content"])

            edit = self._chat("更改信道")
            question = edit["messages"][-1]
            self.assertEqual(question["kind"], "question")
            self.assertIn("AWGN、Rayleigh、全部信道", question["content"])
            self.assertNotIn("Rician", question["content"])
            unavailable = self._chat("莱斯 K=6 dB")
            self.assertIn("没有 Rician K=6 dB", unavailable["messages"][-1]["content"])
            self.assertEqual(unavailable["runs"][run["id"]]["plan"]["plan_hash"], plan["plan_hash"])
            changed = self._chat("换成瑞利信道")
            revised = changed["runs"][run["id"]]
            old_hash = plan["plan_hash"]
            self.assertIn("已改为 Rayleigh", changed["messages"][-2]["content"])
            self.assertEqual(revised["status"], "planned")
            plan = revised["plan"]
            self.assertNotEqual(plan["plan_hash"], old_hash)
            self.assertEqual(plan["config"]["condition"], "rayleigh")
            self.assertEqual(plan["config"]["dataset"], str(dataset))
            self.assertEqual(plan["config"]["representation"], "constellation_and_iq")
            stale = self.client.post(f"/api/runs/{run['id']}/execute", json={"confirmation": True, "plan_hash": old_hash})
            self.assertEqual(stale.status_code, 409)
            self._chat("确认")
            result = self._wait_for_status(run["id"], "completed", timeout=60)
            previews = result["result_view"]
            self.assertEqual(previews["image_total"], 6)
            self.assertEqual([item["label"] for item in previews["images"]], ["星座图", "原始 I/Q 图"])
            downloaded = [self.client.get(item["url"]) for item in previews["images"]]
            self.assertTrue(all(image.status_code == 200 and image.content.startswith(b"\x89PNG") for image in downloaded))
            self.assertNotEqual(downloaded[0].content, downloaded[1].content)

            answer = self._chat("输出结果预览怎么只有IQ图，没有星座图")["messages"][-1]
            self.assertEqual(answer["run_id"], run["id"])
            self.assertIn("3 张星座图", answer["content"])
            self.assertIn("3 张原始 I/Q 图", answer["content"])
            model.assert_not_called()

            export = next(step for step in plan["steps"] if step["step_id"] == "image_export")
            output_root = Path(plan["config"]["out_dir"])
            next((output_root / "raw_iq").glob("*.png")).unlink()
            _, missing = _expected_artifacts(export)
            self.assertTrue(missing)

    def test_dataset_word_does_not_override_imaging_keyword(self) -> None:
        skill = detect_skill(r"生成星座图，只要一张，数据集 D:\runs\dataset.h5")
        self.assertEqual(skill, "iq_imaging")

    def test_delete_generated_images_requires_its_own_chat_confirmation(self) -> None:
        from PIL import Image

        store = self.app.state.store
        run = store.create_run("已完成的成像", {"mode": "stage", "stage": "iq_imaging", "steps": [{"step_id": "image_export"}]})
        run_id = run["id"]
        root = Path(run["run_dir"])
        image_dir = root / "iq_images"
        image_dir.mkdir()
        generated = [image_dir / "constellation" / "scene0000.png", image_dir / "raw_iq" / "scene0000.png"]
        unrelated = image_dir / "manual.png"
        for path in [*generated, unrelated]:
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (2, 2), "red").save(path)
        input_data = self.test_root / "input.h5"
        input_data.write_bytes(b"existing IQ data")
        log = root / "logs" / "export.log"
        log.write_text("image export completed", encoding="utf-8")
        records = [artifact_record(path) for path in generated]
        manifest = {
            "status": "completed", "steps": [{"step_id": "image_export", "exit_code": 0, "artifacts": records}],
            "artifacts": {item["path"]: item for item in records},
        }
        evidence = root / "agent_manifest.json"
        evidence.write_text(json.dumps(manifest), encoding="utf-8")
        store.finish_run(run_id, "completed", manifest)
        store.add_chat_message("main", "assistant", "complete", "成像已完成", run_id)
        draft = {"skill": "iq_imaging", "params": {"data": str(input_data)}, "pending": "condition"}
        store.save_thread_draft("main", draft)

        saved = self.client.post("/api/model", json={
            "provider": "cloud", "base_url": "https://example.invalid/v1", "model_name": "test-model", "api_key": "test",
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        phrase = "删除刚刚生成的图像数据"
        with patch("apps.agent_console.backend.app.interpret_dialogue", side_effect=AssertionError("model must not handle deletion")):
            preview = self._chat(phrase)["messages"][-1]
            self.assertEqual(preview["kind"], "image_delete_preview")
            self.assertEqual(preview["run_id"], run_id)
            self.assertIn("2 张图片", preview["content"])
            self.assertNotIn("manual.png", preview["content"])
            self.assertEqual(self._chat("确认")["messages"][-1]["kind"], "image_delete_preview")
            self._chat("确认删除图片", "other_thread")
            self._chat("取消")
            self._chat("确认删除图片")
            self.assertTrue(all(path.is_file() for path in generated))

            original = generated[0].read_bytes()
            self._chat(phrase)
            generated[0].write_bytes(b"different file")
            refused = self._chat("确认删除图片")["messages"][-1]
            self.assertIn("与任务记录不符", refused["content"])
            self.assertTrue(all(path.is_file() for path in generated))
            generated[0].write_bytes(original)

            self._chat("我说的是删除刚刚生成的图像数据")
            state = self._chat("确认删除图片")
            self.assertIn("已删除 2 张图片", state["messages"][-1]["content"])
            self.assertEqual(state["draft"], draft)
            self.assertEqual(state["runs"][run_id]["result_view"]["image_total"], 0)
            self.assertEqual(state["runs"][run_id]["status"], "completed")
            self.assertTrue(all(not path.exists() for path in generated))
            self.assertTrue(all(path.is_file() for path in (log, evidence, input_data, unrelated)))
            self.assertEqual(json.loads(evidence.read_text(encoding="utf-8")), manifest)

    def test_rician_detection_asks_for_k_and_uses_channel(self) -> None:
        dataset = self._condition_dataset(("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12"))
        with patch("apps.agent_console.backend.skill_draft.latest_dataset", return_value=dataset), patch(
            "apps.agent_console.backend.planning.check_contract", return_value={"passed": True}
        ):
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
        self._chat("只用 AWGN", thread)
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

    def test_direct_generate_before_channel_selection_does_not_execute(self) -> None:
        thread = "direct"
        self._chat("生成30个信号", thread)
        self._chat("沿用", thread)

        state = self._chat("我不选择信道了，直接生成信号", thread)
        self.assertEqual(state["messages"][-1]["kind"], "question")
        self.assertIn("要生成哪些信道", state["messages"][-1]["content"])
        self.assertFalse(any(message["kind"] == "progress" for message in state["messages"]))
        self.assertFalse(any(message["kind"] == "plan" for message in state["messages"]))

    def test_model_continue_still_executes_when_user_says_direct_generate(self) -> None:
        thread = "model_direct"
        self._chat("生成30个信号", thread)
        self._chat("沿用", thread)
        self._chat("只用 AWGN", thread)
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
            "pathlib.Path(sys.argv[2]).write_text('dataset', encoding='utf-8');"
            "[p.write_text('{}', encoding='utf-8') for p in (pathlib.Path(sys.argv[1]).with_suffix('.json'), "
            "pathlib.Path(sys.argv[2]).with_suffix('.json'), pathlib.Path(sys.argv[2]).with_name('sig53_provenance.csv'))]"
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
                        "command": [sys.executable, "-c", producer, str(pool), str(dataset),
                                    "--pool", str(pool), "--dataset", str(dataset),
                                    "--sig53-root", str(ROOT / "datasets" / "sig53"), "--sig53-selection", "fixture"],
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
