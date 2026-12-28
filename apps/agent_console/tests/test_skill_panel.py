from __future__ import annotations

import json
import shutil
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import h5py
from fastapi.testclient import TestClient

from apps.agent_console.backend.app import create_app
from apps.agent_console.backend.iq_selection import describe_iq_rows
from apps.agent_console.backend.llm_dialogue import DialogueError
from apps.agent_console.backend.settings import Settings
from apps.agent_console.backend.planning import seal_plan, signal_pool_blockers
from apps.agent_console.backend.pipeline_draft import normalize_pipeline_params
from apps.agent_console.backend.skill_draft import parse_detection_channels, parse_synthesis_channels
from apps.agent_console.backend.skills_catalog import CHANNELS, DEFAULT_IMPAIRMENTS


ROOT = Path(__file__).resolve().parents[3]
TEMPORARY_ROOT = ROOT / "output" / "agent_console_test_tmp"


class SkillPanelTests(unittest.TestCase):
    def setUp(self) -> None:
        TEMPORARY_ROOT.mkdir(parents=True, exist_ok=True)
        self.test_root = TEMPORARY_ROOT / f"panel_{uuid.uuid4().hex}"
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

    def test_skill_catalog_exposes_form_options(self) -> None:
        response = self.client.get("/api/skills")
        self.assertEqual(response.status_code, 200, response.text)
        skills = {skill["skill_id"]: skill for skill in response.json()["skills"]}
        self.assertEqual(set(skills), {"signal_synthesis", "iq_imaging", "fingerprint_detect", "report", "pipeline"})
        signal = skills["signal_synthesis"]
        self.assertEqual(len(signal["impairments"]), 8)
        profile = next(parameter for parameter in signal["parameters"] if parameter["key"] == "profile_mode")
        self.assertEqual(profile["form_default"], "nominal")
        self.assertEqual(profile["choice_labels"]["nominal"], "沿用 3000 场景主实验的指纹强度")
        detection_spec = skills["fingerprint_detect"]
        model_mode = next(parameter for parameter in detection_spec["parameters"] if parameter["key"] == "model_mode")
        self.assertEqual(model_mode["form_default"], "train_new")
        self.assertEqual(model_mode["choices"], ["train_new", "use_formal_3000"])
        imaging_condition = next(
            parameter for parameter in skills["iq_imaging"]["parameters"] if parameter["key"] == "condition"
        )
        self.assertIn("all", imaging_condition["choices"])
        self.assertEqual(imaging_condition["label"], "要绘制的信道")
        imaging_representation = next(
            parameter for parameter in skills["iq_imaging"]["parameters"] if parameter["key"] == "representation"
        )
        self.assertIn("均支持灰度和彩色", imaging_representation["help"])
        imaging_data = next(parameter for parameter in skills["iq_imaging"]["parameters"] if parameter["key"] == "data")
        self.assertIn("不会生成新信号", imaging_data["help"])
        self.assertTrue(imaging_data["required"])
        self.assertEqual(skills["iq_imaging"]["parameters"][0]["key"], "data")
        imaging_rows = next(parameter for parameter in skills["iq_imaging"]["parameters"] if parameter["key"] == "rows")
        self.assertEqual(imaging_rows["label"], "要生成的图")
        self.assertIn("指纹变体", imaging_rows["help"])
        scenes = next(parameter for parameter in signal["parameters"] if parameter["key"] == "scenes")
        self.assertEqual(scenes["form_default"], 30)
        self.assertEqual(scenes["minimum"], 1)
        modulation = next(parameter for parameter in signal["parameters"] if parameter["key"] == "modulation")
        self.assertEqual(modulation["form_default"], "qpsk")
        self.assertIn("16qam", modulation["choices"])
        self.assertIn("1024qam", modulation["choices"])
        self.assertEqual(skills["iq_imaging"]["impairments"], [])
        pipeline = skills["pipeline"]
        self.assertEqual(len(pipeline["stages"]), 4)
        pipeline_signal = next(stage for stage in pipeline["stages"] if stage["skill_id"] == "signal_synthesis")
        self.assertIn(profile, pipeline_signal["parameters"])
        for stage in pipeline["stages"]:
            self.assertTrue(stage["parameters"])
            self.assertFalse(any(parameter["kind"] == "path" for parameter in stage["parameters"]))
        self.assertEqual(pipeline["preset_defaults"]["formal"]["signal_synthesis"]["scenes"], 3000)
        self.assertIsNone(pipeline["preset_defaults"]["smoke"]["signal_synthesis"]["dataset_conditions"])
        pipeline_signal_condition = next(
            parameter for parameter in pipeline_signal["parameters"] if parameter["key"] == "dataset_conditions"
        )
        self.assertIsNone(pipeline_signal_condition["form_default"])
        pipeline_detection = next(
            stage for stage in pipeline["stages"] if stage["skill_id"] == "fingerprint_detect"
        )
        pipeline_detection_conditions = next(
            parameter for parameter in pipeline_detection["parameters"] if parameter["key"] == "conditions"
        )
        self.assertEqual(pipeline_detection_conditions["choices"], [])

    def test_pipeline_defaults_follow_generated_channels_without_fixed_five(self) -> None:
        k15 = normalize_pipeline_params(
            {"signal_synthesis": {"dataset_conditions": ["rician_k15"]}},
            "smoke",
        )
        self.assertEqual(k15["signal_synthesis"]["dataset_conditions"], ["rician_k15"])
        self.assertEqual(k15["iq_imaging"]["condition"], "all")
        self.assertEqual(k15["fingerprint_detect"]["conditions"], ["rician_k15"])

        mixed = normalize_pipeline_params(
            {"signal_synthesis": {"dataset_conditions": ["awgn", "rayleigh", "rician_k-3p5", "rician_k15"]}},
            "smoke",
        )
        self.assertEqual(mixed["iq_imaging"]["condition"], "all")
        self.assertEqual(
            mixed["fingerprint_detect"]["conditions"],
            ["awgn", "rayleigh", "rician_k-3p5", "rician_k15"],
        )

        explicit_subset = normalize_pipeline_params(
            {
                "signal_synthesis": {"dataset_conditions": ["awgn", "rician_k15"]},
                "iq_imaging": {"condition": "rician_k15"},
                "fingerprint_detect": {"conditions": ["awgn"]},
            },
            "smoke",
        )
        self.assertEqual(explicit_subset["iq_imaging"]["condition"], "rician_k15")
        self.assertEqual(explicit_subset["fingerprint_detect"]["conditions"], ["awgn"])

        with self.assertRaises(DialogueError) as missing:
            normalize_pipeline_params({}, "smoke")
        self.assertIn("至少选择一种生成信道", str(missing.exception))
        with self.assertRaises(DialogueError) as unavailable:
            normalize_pipeline_params(
                {
                    "signal_synthesis": {"dataset_conditions": ["rician_k15"]},
                    "fingerprint_detect": {"conditions": ["awgn"]},
                },
                "smoke",
            )
        self.assertIn("必须来自本次生成的数据集", str(unavailable.exception))

    def test_iq_row_description_names_scenes_and_variants(self) -> None:
        self.assertEqual(describe_iq_rows([0]), "场景 0 / 全部指纹损伤开启")
        self.assertEqual(describe_iq_rows(range(7)), "场景 0 / 全部 7 个变体")
        self.assertEqual(
            describe_iq_rows([14, 18]),
            "场景 2 / 全部指纹损伤开启、关闭载波频偏",
        )

    def test_iq_imaging_plan_can_render_every_condition(self) -> None:
        response = self.client.post(
            "/api/skills/iq_imaging/plan",
            json={
                "thread_id": "all_conditions",
                "params": {
                    "representation": "constellation_iq",
                    "color_mode": "grayscale",
                    "condition": "all",
                    "rows": [0, 2],
                },
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()
        plan = state["runs"][state["draft"]["run_id"]]["plan"]
        commands = {step["step_id"]: step["command"] for step in plan["steps"]}
        for step_id in ("image_check", "image_export"):
            self.assertEqual(
                commands[step_id][commands[step_id].index("--condition") + 1],
                "all",
            )
        self.assertEqual(plan["config"]["condition"], "all")
        self.assertEqual(plan["config"]["rows"], [0, 2])
        export = commands["image_export"]
        self.assertEqual(export[export.index("--color-mode") + 1], "grayscale")
        self.assertNotIn("--color-mode", commands["image_check"])

    def test_detection_panel_prefills_but_requires_the_dataset_path(self) -> None:
        dataset = self.test_root / "dataset.h5"
        with patch("apps.agent_console.backend.app.latest_dataset", return_value=dataset):
            skills = self.client.get("/api/skills").json()["skills"]
            detection = next(skill for skill in skills if skill["skill_id"] == "fingerprint_detect")
            self.assertIn("data", detection["required"])
            self.assertEqual(detection["parameters"][0]["key"], "data")
            self.assertEqual(detection["parameters"][0]["form_default"], str(dataset))
            pipeline = next(skill for skill in skills if skill["skill_id"] == "pipeline")
            pipeline_detection = next(
                stage for stage in pipeline["stages"] if stage["skill_id"] == "fingerprint_detect"
            )
            self.assertNotIn("data", pipeline_detection["required"])
            response = self.client.post(
                "/api/skills/fingerprint_detect/plan",
                json={"params": {"data": " ", "conditions": ["awgn"]}},
            )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("dataset.h5", response.json()["detail"])
        self.assertEqual(self.client.get("/api/runs").json()["runs"], [])

    def test_skill_paths_route_all_outputs_and_match_completed_inputs(self) -> None:
        destination = self.test_root / "chosen location"
        destination.mkdir()
        store = self.app.state.store
        upstream = store.create_run("upstream", {}, output_parent=destination)
        upstream_dir = Path(upstream["run_dir"])
        dataset = upstream_dir / "dataset.h5"
        with h5py.File(dataset, "w") as handle:
            handle.create_dataset("condition", data=[channel.encode() for channel in CHANNELS])
        result = upstream_dir / "result" / "all_channels.json"
        result.parent.mkdir()
        result.write_text("{}", encoding="utf-8")
        store.finish_run(
            upstream["id"],
            "completed",
            {"artifacts": {str(path): {"path": str(path), "exists": True} for path in (dataset, result)}},
        )

        cases = (
            (
                "signal_synthesis",
                {"scenes": 4, "profile_mode": "nominal", "dataset_conditions": ["rayleigh"]},
                "signal_synthesis",
                "--dataset",
                "dataset.h5",
            ),
            (
                "iq_imaging",
                {"representation": "constellation", "condition": "awgn"},
                "image_export",
                "--out-dir",
                "iq_images",
            ),
            ("fingerprint_detect", {"conditions": ["awgn"]}, "fingerprint_detect", "--cache-dir", "token_cache"),
            ("report", {}, "report", "--out-dir", "report"),
            ("pipeline", {
                "signal_synthesis": {"scenes": 4, "dataset_conditions": ["rayleigh"]},
            }, "report", "--out-dir", "report"),
        )
        with patch("apps.agent_console.backend.planning.check_contract", return_value={"passed": True}):
            for skill, params, step, flag, relative in cases:
                with self.subTest(skill=skill):
                    request = {"params": params, "output_parent": str(destination), "thread_id": skill}
                    if skill in {"iq_imaging", "fingerprint_detect", "report"}:
                        request["input_mode"] = "auto"
                    response = self.client.post(f"/api/skills/{skill}/plan", json=request)
                    self.assertEqual(response.status_code, 200, response.text)
                    state = response.json()
                    run = next(iter(state["runs"].values()))
                    root = destination / run["id"]
                    self.assertEqual(Path(run["run_dir"]), root)
                    plan = run["plan"]
                    self.assertTrue(plan["executable"], plan["blockers"])
                    command = next(item["command"] for item in plan["steps"] if item["step_id"] == step)
                    self.assertEqual(Path(command[command.index(flag) + 1]), root / relative)
                    if skill in {"iq_imaging", "fingerprint_detect"}:
                        self.assertEqual(Path(command[command.index("--data") + 1]), dataset)
                    elif skill == "report":
                        self.assertEqual(Path(command[2]), result)

        request = {"params": {"conditions": ["awgn"], "data": str(dataset)}, "input_mode": "manual"}
        with patch("apps.agent_console.backend.planning.check_contract", return_value={"passed": True}):
            response = self.client.post("/api/skills/fingerprint_detect/plan", json=request)
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()
        run = state["runs"][state["draft"]["run_id"]]
        self.assertEqual(Path(run["run_dir"]).parent, self.settings.output_root)
        self.assertEqual(run["plan"]["config"]["dataset"], str(dataset))
        deleted = self.client.request(
            "DELETE", f"/api/runs/{upstream['id']}", json={"confirmation": True, "run_id": upstream["id"]}
        )
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertTrue(destination.is_dir())
        self.assertFalse(dataset.exists())

    def test_skill_paths_require_an_available_input_and_valid_destination(self) -> None:
        for mode in ("auto", "manual"):
            response = self.client.post(
                "/api/skills/fingerprint_detect/plan", json={"params": {"conditions": ["awgn"]}, "input_mode": mode}
            )
            self.assertEqual(response.status_code, 400, response.text)
        response = self.client.post(
            "/api/skills/signal_synthesis/plan", json={"output_parent": str(self.test_root / "missing")}
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertFalse((self.test_root / "missing").exists())
        self.assertEqual(self.client.get("/api/runs").json()["runs"], [])

    def test_detection_panel_plans_all_five_channels_against_the_selected_dataset(self) -> None:
        for available in (CHANNELS, ("awgn",)):
            with self.subTest(available=available):
                dataset = self.test_root / f"dataset_{len(available)}.h5"
                with h5py.File(dataset, "w") as handle:
                    handle.create_dataset("condition", data=[channel.encode("utf-8") for channel in available])
                with patch("apps.agent_console.backend.planning.check_contract", return_value={"passed": True}):
                    response = self.client.post(
                        "/api/skills/fingerprint_detect/plan",
                        json={"params": {"data": str(dataset), "conditions": list(CHANNELS)}},
                    )
                self.assertEqual(response.status_code, 200, response.text)
                state = response.json()
                run = state["runs"][state["draft"]["run_id"]]
                plan = run["plan"]
                self.assertEqual(run["status"], "planned")
                self.assertEqual([step["step_id"] for step in plan["steps"]], ["fingerprint_detect", "validate_result"])
                command = plan["steps"][0]["command"]
                self.assertEqual(command[command.index("--data") + 1], str(dataset))
                self.assertEqual(command[command.index("--conditions") + 1], ",".join(CHANNELS))
                self.assertTrue(plan["risk"]["high_cost"])
                self.assertEqual(plan["risk"]["conditions"], list(CHANNELS))
                self.assertEqual(plan["executable"], available == CHANNELS)
                if available != CHANNELS:
                    self.assertIn("rician_k12", " ".join(plan["blockers"]))

    def test_detection_panel_can_reuse_the_formal_3000_sample_model(self) -> None:
        dataset = self.test_root / "dataset_reuse_model.h5"
        with h5py.File(dataset, "w") as handle:
            handle.create_dataset("condition", data=[b"awgn", b"rayleigh"])
        with patch("apps.agent_console.backend.planning.check_contract", return_value={"passed": True}):
            response = self.client.post(
                "/api/skills/fingerprint_detect/plan",
                json={
                    "thread_id": "reuse_formal_model",
                    "params": {
                        "data": str(dataset),
                        "conditions": ["awgn", "rayleigh"],
                        "model_mode": "use_formal_3000",
                        "epochs": 3,
                        "target_pfa": 0.01,
                    },
                    "input_mode": "manual",
                },
            )
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()
        run = state["runs"][state["draft"]["run_id"]]
        plan = run["plan"]
        command = plan["steps"][0]["command"]
        self.assertEqual(command[command.index("--data") + 1], str(dataset))
        self.assertEqual(command[command.index("--conditions") + 1], "awgn,rayleigh")
        self.assertEqual(command[command.index("--model-mode") + 1], "use_formal_3000")
        self.assertEqual(plan["config"]["model_mode"], "use_formal_3000")
        self.assertTrue(plan["risk"]["training_reused"])
        content = state["messages"][-1]["content"]
        self.assertIn("复用正式 3000 样本模型（仅评估）", content)
        self.assertIn("epochs 不适用", content)
        self.assertIn("不会训练、复制或覆盖正式模型", content)

    def test_detection_panel_uses_custom_channels_in_the_resolved_dataset(self) -> None:
        store = self.app.state.store
        upstream = store.create_run("upstream", {})
        dataset = Path(upstream["run_dir"]) / "dataset.h5"
        with h5py.File(dataset, "w") as handle:
            handle.create_dataset("condition", data=[b"rician_k15", b"awgn", b"rician_k-3p5", b"rician_k15"])
        store.finish_run(
            upstream["id"], "completed", {"artifacts": {str(dataset): {"path": str(dataset), "exists": True}}},
        )
        endpoint = "/api/skills/fingerprint_detect"
        expected = {"data": str(dataset), "conditions": ["awgn", "rician_k-3p5", "rician_k15"]}
        for query in ({}, {"input_mode": "manual", "data": str(dataset)}):
            response = self.client.get(f"{endpoint}/conditions", params=query)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json(), expected)
        self.assertEqual(len(self.client.get("/api/runs").json()["runs"]), 1)
        self.assertEqual(parse_detection_channels("检测莱斯信道 K=15 dB 和 K=-3.5 dB"), ["rician_k15", "rician_k-3p5"])
        self.assertEqual(parse_detection_channels("用所有信道检测指纹"), ["all"])

        cases = (
            (["rician_k15"], "train_new", ["rician_k15"], None),
            (["all"], "train_new", expected["conditions"], None),
            (["rician_k12"], "train_new", ["rician_k12"], "dataset has no requested condition"),
            (["rician_k-3p5"], "use_formal_3000", ["rician_k-3p5"], "缺少这些信道的检查点"),
        )
        with patch("apps.agent_console.backend.planning.check_contract", return_value={"passed": True}):
            for requested, model_mode, planned, blocker in cases:
                with self.subTest(requested=requested, model_mode=model_mode):
                    response = self.client.post(
                        f"{endpoint}/plan",
                        json={"input_mode": "auto", "params": {
                            "data": str(dataset), "conditions": requested, "model_mode": model_mode,
                        }},
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    state = response.json()
                    run = state["runs"][state["draft"]["run_id"]]
                    plan = run["plan"]
                    self.assertEqual(run["status"], "planned")
                    self.assertEqual(plan["config"]["dataset"], str(dataset))
                    command = plan["steps"][0]["command"]
                    self.assertEqual(command[command.index("--conditions") + 1], ",".join(planned))
                    self.assertEqual(plan["executable"], blocker is None, plan["blockers"])
                    if blocker:
                        self.assertIn(blocker, " ".join(plan["blockers"]))

        response = self.client.post(f"{endpoint}/plan", json={
            "input_mode": "auto", "params": {"data": str(self.test_root / "other.h5"), "conditions": ["rician_k15"]},
        })
        self.assertEqual(response.status_code, 409, response.text)

    def test_custom_generated_channels_reach_synthesis_imaging_and_detection(self) -> None:
        self.assertEqual(parse_synthesis_channels("只生成 Rician K=15 dB", list(CHANNELS)), ["rician_k15"])
        self.assertEqual(parse_synthesis_channels("在全部信道基础上加上 K=15", list(CHANNELS)), [*CHANNELS, "rician_k15"])
        self.assertEqual(parse_synthesis_channels("把 K=12 改为 K=15", list(CHANNELS)), [*CHANNELS[:-1], "rician_k15"])
        self.assertEqual(
            parse_synthesis_channels("加一个信道，成=15的信道", list(CHANNELS)),
            [*CHANNELS, "rician_k15"],
        )
        for skill_id, channels in (
            ("signal_synthesis", ["rician_k15"]),
            ("pipeline", ["rayleigh", "rician_k-3p5", "rician_k15"]),
        ):
            with self.subTest(skill_id=skill_id):
                signal = {"scenes": 4, "profile_mode": "nominal", "dataset_conditions": channels}
                params = {"signal_synthesis": signal} if skill_id == "pipeline" else signal
                response = self.client.post(
                    f"/api/skills/{skill_id}/plan", json={"thread_id": skill_id, "params": params}
                )
                self.assertEqual(response.status_code, 200, response.text)
                state = response.json()
                run = list(state["runs"].values())[-1]
                plan = run["plan"]
                self.assertTrue(plan["executable"], plan["blockers"])
                self.assertTrue(run["requires_confirmation"])
                self.assertEqual(plan["config"]["dataset_conditions"], channels)
                commands = {step["step_id"]: step["command"] for step in plan["steps"]}
                synth = commands["signal_synthesis"]
                self.assertIn("--sig53-selection", synth)
                self.assertEqual(synth[synth.index("--dataset-conditions") + 1], ",".join(channels))
                if skill_id == "pipeline":
                    detect = commands["fingerprint_detect"]
                    self.assertEqual(detect[detect.index("--conditions") + 1], ",".join(channels))
                    image = commands["image_export"]
                    self.assertEqual(image[image.index("--condition") + 1], "all")

        response = self.client.post("/api/skills/pipeline/plan", json={"params": {
            "signal_synthesis": {"dataset_conditions": ["rician_k15"]},
            "fingerprint_detect": {"conditions": ["awgn"]},
        }})
        self.assertEqual(response.status_code, 400, response.text)

    def test_pipeline_panel_builds_full_plan_and_preserves_confirmation(self) -> None:
        expected_steps = [
            "signal_synthesis",
            "validate_dataset",
            "image_check",
            "image_export",
            "fingerprint_detect",
            "validate_result",
            "report",
            "validate_report",
        ]
        for preset, scenes, epochs in (("smoke", 2, 1), ("formal", 2, 3)):
            with self.subTest(preset=preset):
                response = self.client.post(
                    "/api/skills/pipeline/plan",
                    json={
                        "thread_id": f"pipeline_{preset}",
                        "preset": preset,
                        "params": {"signal_synthesis": {"scenes": scenes, "dataset_conditions": ["rician_k15"]}},
                    },
                )
                self.assertEqual(response.status_code, 200, response.text)
                state = response.json()
                message = state["messages"][-1]
                run = state["runs"][message["run_id"]]
                plan = run["plan"]
                self.assertEqual(message["kind"], "plan")
                self.assertEqual(run["status"], "planned")
                self.assertEqual(plan["mode"], "pipeline")
                self.assertEqual(plan["planner"], "rf-fingerprint-pipeline")
                self.assertEqual(plan["config"]["scenes"], scenes)
                self.assertEqual(plan["config"]["modulation"], "qpsk")
                self.assertEqual(plan["config"]["epochs"], epochs)
                self.assertEqual(plan["config"]["dataset_conditions"], ["rician_k15"])
                self.assertEqual([step["step_id"] for step in plan["steps"]], expected_steps)
                self.assertEqual(plan["risk"]["high_cost"], preset == "formal")
                self.assertEqual(plan["chat_thread_id"], f"pipeline_{preset}")
                self.assertTrue(plan["executable"])
                commands = {step["step_id"]: step["command"] for step in plan["steps"]}
                self.assertEqual(
                    commands["signal_synthesis"][commands["signal_synthesis"].index("--dataset-conditions") + 1],
                    "rician_k15",
                )
                self.assertEqual(commands["image_export"][commands["image_export"].index("--condition") + 1], "all")
                self.assertEqual(
                    commands["fingerprint_detect"][commands["fingerprint_detect"].index("--conditions") + 1],
                    "rician_k15",
                )
                self.assertFalse((Path(run["run_dir"]) / "dataset.h5").exists())
                refused = self.client.post(
                    f"/api/runs/{run['id']}/execute",
                    json={"confirmation": False, "plan_hash": plan["plan_hash"]},
                )
                self.assertEqual(refused.status_code, 400)
                if preset == "formal":
                    refused = self.client.post(
                        f"/api/runs/{run['id']}/execute",
                        json={"confirmation": True, "plan_hash": plan["plan_hash"]},
                    )
                    self.assertEqual(refused.status_code, 428)

    def test_pipeline_panel_rejects_unsupported_configuration(self) -> None:
        for payload in ({"preset": "other"}, {"params": {"scenes": 42}}):
            with self.subTest(payload=payload):
                response = self.client.post("/api/skills/pipeline/plan", json=payload)
                self.assertEqual(response.status_code, 400)
        self.assertEqual(self.app.state.store.list_runs(), [])

    def test_pipeline_passes_each_stage_settings_to_its_commands(self) -> None:
        response = self.client.post(
            "/api/skills/pipeline/plan",
            json={
                "thread_id": "custom_pipeline",
                "params": {
                    "signal_synthesis": {
                        "scenes": 4,
                        "modulation": "16qam",
                        "snr_db": 23,
                        "profile_mode": "custom",
                        "impairments": {"phase_noise_deg": 9.5},
                        "taps": 16,
                        "tau_rms_us": 3.5,
                        "pool_seed": 101,
                        "dataset_seed": 102,
                        "dataset_conditions": ["awgn", "rayleigh", "rician_k6", "rician_k12"],
                    },
                    "iq_imaging": {
                        "representation": "raw_iq",
                        "color_mode": "grayscale",
                        "condition": "rician_k12",
                        "rows": [0, 2, 7],
                        "prefix": "preview",
                        "image_size": 256,
                    },
                    "fingerprint_detect": {
                        "conditions": ["rayleigh", "rician_k6"],
                        "model_mode": "use_formal_3000",
                        "epochs": 4,
                        "target_pfa": 0.01,
                        "batch_size": 4,
                        "train_batch_size": 3,
                        "seed": 103,
                    },
                    "report": {"metrics": ["auc", "pd", "pfa"]},
                },
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()
        run = state["runs"][state["messages"][-1]["run_id"]]
        plan = run["plan"]
        commands = {step["step_id"]: step["command"] for step in plan["steps"]}

        def argument(step: str, flag: str) -> str:
            command = commands[step]
            return command[command.index(flag) + 1]

        self.assertEqual(argument("signal_synthesis", "--scenes"), "4")
        self.assertEqual(argument("signal_synthesis", "--modulation"), "16qam")
        self.assertEqual(argument("signal_synthesis", "--snr-db"), "23.0")
        self.assertEqual(argument("signal_synthesis", "--taps"), "16")
        self.assertEqual(argument("signal_synthesis", "--tau-rms-us"), "3.5")
        self.assertEqual(argument("signal_synthesis", "--pool-seed"), "101")
        self.assertEqual(argument("signal_synthesis", "--dataset-seed"), "102")
        self.assertEqual(
            argument("signal_synthesis", "--dataset-conditions"),
            "awgn,rayleigh,rician_k6,rician_k12",
        )
        profile_path = argument("signal_synthesis", "--profile")
        self.assertFalse(Path(profile_path).exists())
        profile = json.loads(plan["runtime_files"][profile_path])
        self.assertEqual(profile["impairments"]["phase_noise_deg"], 9.5)
        self.assertEqual(len(profile["impairments"]), 8)
        for step in ("image_check", "image_export"):
            self.assertEqual(argument(step, "--condition"), "rician_k12")
            self.assertEqual(argument(step, "--representation"), "raw_iq")
            self.assertEqual(argument(step, "--image-size"), "256")
        self.assertEqual(argument("image_export", "--prefix"), "preview")
        self.assertEqual(argument("image_export", "--color-mode"), "grayscale")
        self.assertNotIn("--color-mode", commands["fingerprint_detect"])
        export = commands["image_export"]
        row_index = export.index("--rows")
        self.assertEqual(export[row_index + 1 : row_index + 4], ["0", "2", "7"])
        self.assertEqual(argument("fingerprint_detect", "--conditions"), "rayleigh,rician_k6")
        self.assertEqual(argument("fingerprint_detect", "--model-mode"), "use_formal_3000")
        self.assertEqual(plan["config"]["model_mode"], "use_formal_3000")
        self.assertEqual(argument("fingerprint_detect", "--epochs"), "4")
        self.assertEqual(argument("fingerprint_detect", "--target-pfa"), "0.01")
        self.assertEqual(argument("fingerprint_detect", "--batch-size"), "4")
        self.assertEqual(argument("fingerprint_detect", "--train-batch-size"), "3")
        self.assertEqual(argument("fingerprint_detect", "--seed"), "103")
        self.assertNotIn("--representation", commands["fingerprint_detect"])
        self.assertEqual(argument("report", "--metrics"), "auc,pd,pfa")
        dataset = argument("signal_synthesis", "--dataset")
        for step in ("image_check", "image_export", "fingerprint_detect"):
            self.assertEqual(argument(step, "--data"), dataset)
        self.assertIn(dataset, commands["validate_dataset"])
        result = argument("fingerprint_detect", "--out")
        self.assertEqual(commands["validate_result"][-1], result)
        self.assertEqual(commands["report"][2], result)
        self.assertEqual(commands["validate_report"][-1], str(Path(run["run_dir"]) / "report" / "combined.json"))
        self.assertTrue(plan["risk"]["high_cost"])
        self.assertEqual(plan["risk"]["scenes"], 4)
        self.assertEqual(plan["risk"]["epochs"], 4)
        self.assertEqual(len(plan["steps"]), 8)
        content = state["messages"][-1]["content"]
        for expected in (
            "逐阶段参数确认", "23.0", "phase_noise_deg", "9.5", "Rician K=12 dB", "原始 I/Q 图", "0.01",
        ):
            self.assertIn(expected, content)
        self.assertEqual(run["status"], "planned")

    def test_pipeline_rejects_invalid_stage_settings_before_creating_run(self) -> None:
        invalid_params = [
            {"signal_synthesis": {"scenes": 0}},
            {"signal_synthesis": {"modulation": "ofdm-64"}},
            {"signal_synthesis": {"snr_db": "NaN"}},
            {"signal_synthesis": {"impairments": {"phase_noise_deg": -1}}},
            {"signal_synthesis": {"length": 4096}},
            {"signal_synthesis": {"dataset_seed": -2}},
            {"iq_imaging": {"data": "other.h5"}},
            {"iq_imaging": {"rows": [-1]}},
            {"iq_imaging": {"rows": [0, 140]}},
            {"iq_imaging": {"rows": [2, 0]}},
            {"iq_imaging": {"rows": [0, 0]}},
            {"iq_imaging": {"prefix": "../outside"}},
            {"fingerprint_detect": {"conditions": ["unknown"]}},
            {"fingerprint_detect": {"epochs": 0}},
            {"fingerprint_detect": {"target_pfa": 2}},
            {"report": {"metrics": []}},
            {"report": {"result": "other.json"}},
            {"report": []},
        ]
        for params in invalid_params:
            with self.subTest(params=params):
                response = self.client.post("/api/skills/pipeline/plan", json={"params": params})
                self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.app.state.store.list_runs(), [])

    def test_panel_submission_builds_signal_plan_without_free_text(self) -> None:
        response = self.client.post(
            "/api/skills/signal_synthesis/plan",
            json={
                "thread_id": "panel",
                "params": {
                    "scenes": 4,
                    "modulation": "64qam",
                    "snr_db": 18.5,
                    "length": 2048,
                    "taps": 20,
                    "profile_mode": "nominal",
                    "dataset_conditions": ["rician_k15"],
                },
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()
        plan_message = next(message for message in reversed(state["messages"]) if message["kind"] == "plan")
        run = state["runs"][plan_message["run_id"]]
        plan = run["plan"]
        self.assertTrue(plan["executable"], plan["blockers"])
        self.assertEqual(plan["preset"], "smoke")
        self.assertEqual(plan["config"]["scenes"], 4)
        command = plan["steps"][0]["command"]
        self.assertEqual(command[command.index("--scenes") + 1], "4")
        self.assertEqual(command[command.index("--snr-db") + 1], "18.5")
        self.assertEqual(command[command.index("--modulation") + 1], "64qam")
        self.assertEqual(command[command.index("--dataset-conditions") + 1], "rician_k15")
        self.assertIn("场景/源信号数：4", plan_message["content"])
        self.assertIn("调制方式：64QAM", plan_message["content"])
        self.assertEqual(state["messages"][-2]["role"], "user")
        self.assertEqual(state["messages"][-2]["content"], "使用「信号生成」技能")

    def test_auto_execute_starts_each_normal_skill_once_and_never_on_refresh(self) -> None:
        dataset = str(self.test_root / "dataset.h5")
        result = str(self.test_root / "all_channels.json")
        requests = {
            "signal_synthesis": {
                "params": {"scenes": 30, "profile_mode": "nominal", "dataset_conditions": ["rayleigh"]},
            },
            "iq_imaging": {
                "input_mode": "manual",
                "params": {
                    "data": dataset,
                    "rows": [0],
                    "representation": "constellation_iq",
                    "condition": "all",
                },
            },
            "fingerprint_detect": {"input_mode": "manual", "params": {"data": dataset, "conditions": ["awgn"], "epochs": 1}},
            "report": {"input_mode": "manual", "params": {"result": result}},
            "pipeline": {"params": {"signal_synthesis": {"dataset_conditions": ["rayleigh"]}}},
        }
        for skill_id, payload in requests.items():
            with self.subTest(skill=skill_id):
                thread_id = f"auto_{skill_id}"

                def stage_plan(draft, project_root, run_root, thread_id):
                    return seal_plan({
                        "mode": "stage", "stage": skill_id, "preset": "smoke", "chat_thread_id": thread_id,
                        "run_root": str(run_root), "config": {"fresh": True}, "steps": [],
                        "executable": True, "risk": {"high_cost": False},
                    })

                def pipeline_plan(project_root, run_root, preset, stages, thread_id):
                    return stage_plan({}, project_root, run_root, thread_id)

                with patch("apps.agent_console.backend.app.build_plan_from_draft", side_effect=stage_plan), patch(
                    "apps.agent_console.backend.app.build_pipeline_from_params", side_effect=pipeline_plan
                ), patch("apps.agent_console.backend.app.threading") as threading_module:
                    background = threading_module.Thread
                    response = self.client.post(
                        f"/api/skills/{skill_id}/plan", json={**payload, "thread_id": thread_id, "auto_execute": True}
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    run = next(iter(response.json()["runs"].values()))
                    self.assertEqual(run["status"], "running")
                    self.assertFalse(run["requires_confirmation"])
                    background.return_value.start.assert_called_once()
                    self.assertTrue(any("将直接执行" in message["content"] for message in response.json()["messages"]))
                    self.client.get(f"/api/chat/{thread_id}")
                    self.client.get("/api/workspace")
                    self.client.get(f"/api/runs/{run['id']}")
                    background.return_value.start.assert_called_once()
                    replay = self.client.post(
                        f"/api/runs/{run['id']}/execute",
                        json={"confirmation": True, "plan_hash": run["plan"]["plan_hash"]},
                    )
                    self.assertEqual(replay.status_code, 409)
                    background.return_value.start.assert_called_once()

    def test_auto_execute_never_bypasses_formal_high_cost_or_profile_confirmation(self) -> None:
        cases = (
            {"preset": "formal", "params": {"scenes": 1, "profile_mode": "nominal",
                                             "dataset_conditions": ["awgn"]}},
            {"params": {"scenes": 1, "profile_mode": "custom", "impairments": dict(DEFAULT_IMPAIRMENTS),
                        "dataset_conditions": ["awgn"]}},
        )
        for index, payload in enumerate(cases):
            with self.subTest(case=index), patch("apps.agent_console.backend.app.threading") as threading_module:
                background = threading_module.Thread
                response = self.client.post(
                    "/api/skills/signal_synthesis/plan", json={**payload, "thread_id": f"gated_{index}", "auto_execute": True}
                )
                self.assertEqual(response.status_code, 200, response.text)
                run = next(iter(response.json()["runs"].values()))
                self.assertTrue(run["requires_confirmation"])
                self.assertEqual(run["status"], "planned")
                self.assertTrue(run["plan"]["executable"], run["plan"].get("blockers"))
                background.assert_not_called()
                self.assertIn("核对命令并确认", response.json()["messages"][-1]["content"])
                for path in run["plan"].get("runtime_files", {}):
                    self.assertFalse(Path(path).exists())
                chat = self.client.post("/api/chat", json={"thread_id": f"gated_{index}", "message": "是"})
                self.assertEqual(chat.status_code, 200, chat.text)
                self.assertEqual(chat.json()["runs"][run["id"]]["status"], "planned")
                self.assertIn("计划卡片", chat.json()["messages"][-1]["content"])
                background.assert_not_called()
                if run["plan"].get("risk", {}).get("high_cost"):
                    refused = self.client.post(
                        f"/api/runs/{run['id']}/execute", json={"confirmation": True, "plan_hash": run["plan"]["plan_hash"]}
                    )
                    self.assertEqual(refused.status_code, 428)

    def test_auto_execute_keeps_blocked_plan_without_starting_a_thread(self) -> None:
        plan = seal_plan({"mode": "stage", "stage": "signal_synthesis", "preset": "smoke", "steps": [],
                          "executable": False, "blockers": ["测试输入不可用"], "risk": {"high_cost": False}})
        with patch("apps.agent_console.backend.app.build_plan_from_draft", return_value=plan), patch(
            "apps.agent_console.backend.app.threading"
        ) as threading_module:
            background = threading_module.Thread
            response = self.client.post("/api/skills/signal_synthesis/plan", json={
                "thread_id": "blocked_auto", "auto_execute": True, "params": {
                    "scenes": 30, "profile_mode": "nominal", "dataset_conditions": ["awgn"],
                },
            })
            self.assertEqual(response.status_code, 200, response.text)
            run = next(iter(response.json()["runs"].values()))
            self.assertEqual(run["status"], "planned")
            self.assertFalse(run["plan"]["executable"])
            background.assert_not_called()

    def test_panel_reuses_current_planned_run_for_same_skill(self) -> None:
        params = {
            "scenes": 2,
            "snr_db": 10,
            "profile_mode": "nominal",
            "dataset_conditions": ["rician_k15"],
        }
        first = self.client.post(
            "/api/skills/signal_synthesis/plan",
            json={"thread_id": "reuse", "params": params},
        )
        self.assertEqual(first.status_code, 200, first.text)
        first_state = first.json()
        first_run_id = first_state["draft"]["run_id"]

        params["scenes"] = 3
        second = self.client.post(
            "/api/skills/signal_synthesis/plan",
            json={"thread_id": "reuse", "params": params},
        )
        self.assertEqual(second.status_code, 200, second.text)
        second_state = second.json()
        self.assertEqual(second_state["draft"]["run_id"], first_run_id)
        self.assertEqual(len(second_state["runs"]), 1)
        self.assertEqual(second_state["runs"][first_run_id]["plan"]["config"]["scenes"], 3)

    def test_panel_can_request_formal_preset(self) -> None:
        response = self.client.post(
            "/api/skills/signal_synthesis/plan",
            json={
                "thread_id": "formal",
                "preset": "formal",
                "params": {
                    "scenes": 2,
                    "profile_mode": "nominal",
                    "dataset_conditions": ["rician_k15"],
                },
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()
        plan = state["runs"][state["draft"]["run_id"]]["plan"]
        self.assertEqual(plan["preset"], "formal")
        self.assertTrue(plan["risk"]["high_cost"])
        self.assertFalse(plan["config"]["fresh"])
        self.assertIn("--sig53-root", plan["steps"][0]["command"])
        self.assertIn("本地 Sig53", state["messages"][-1]["content"])

    def test_legacy_extension_plans_are_blocked_without_reading_a_base_pool(self) -> None:
        command = ["python", "run.py", "all", "--scenes", "20"]
        steps = [{"step_id": "signal_synthesis", "command": command}]
        blockers = signal_pool_blockers(steps)
        self.assertEqual(len(blockers), 1)
        self.assertIn("本地 Sig53", blockers[0])
        command.append("--fresh")
        self.assertEqual(len(signal_pool_blockers(steps)), 1)

    def test_pipeline_rejects_non_sig53_baseband_sources(self) -> None:
        fresh = self.client.post(
            "/api/skills/pipeline/plan",
            json={
                "thread_id": "fresh_formal",
                "preset": "formal",
                "params": {"signal_synthesis": {"scenes": 20, "pool_mode": "fresh"}},
            },
        )
        self.assertEqual(fresh.status_code, 400, fresh.text)

        extended = self.client.post(
            "/api/skills/pipeline/plan",
            json={
                "thread_id": "extend_smoke",
                "preset": "smoke",
                "params": {"signal_synthesis": {"scenes": 700, "pool_mode": "extend"}},
            },
        )
        self.assertEqual(extended.status_code, 400, extended.text)

    def test_custom_impairments_are_written_to_plan_runtime_file(self) -> None:
        impairments = dict(DEFAULT_IMPAIRMENTS)
        impairments["phase_noise_deg"] = 9.5
        response = self.client.post(
            "/api/skills/signal_synthesis/plan",
            json={
                "thread_id": "custom",
                "params": {
                    "scenes": 2,
                    "profile_mode": "custom",
                    "impairments": impairments,
                    "dataset_conditions": ["rician_k15"],
                },
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()
        plan = state["runs"][state["draft"]["run_id"]]["plan"]
        command = plan["steps"][0]["command"]
        self.assertIn("--profile", command)
        profile_path = command[command.index("--profile") + 1]
        profile = json.loads(plan["runtime_files"][profile_path])
        self.assertEqual(profile["impairments"]["phase_noise_deg"], 9.5)

    def test_panel_rejects_unknown_and_missing_parameters(self) -> None:
        unknown = self.client.post(
            "/api/skills/signal_synthesis/plan",
            json={
                "thread_id": "bad",
                "params": {"scenes": 30, "profile_mode": "nominal", "not_a_parameter": 1},
            },
        )
        self.assertEqual(unknown.status_code, 400)
        self.assertIn("not_a_parameter", unknown.json()["detail"])

        missing = self.client.post(
            "/api/skills/signal_synthesis/plan",
            json={"thread_id": "bad", "params": {"scenes": 30, "dataset_conditions": ["awgn"]}},
        )
        self.assertEqual(missing.status_code, 400)
        self.assertIn("profile_mode", missing.json()["detail"])


if __name__ == "__main__":
    unittest.main()
