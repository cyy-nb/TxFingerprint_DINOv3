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
from apps.agent_console.backend.chat import result_message, result_view
from apps.agent_console.backend.execution import CommandExecutor
from apps.agent_console.backend.model_client import ModelError
from apps.agent_console.backend.planning import seal_plan
from apps.agent_console.backend.settings import Settings


ROOT = Path(__file__).resolve().parents[3]
TEMPORARY_ROOT = ROOT / "output" / "agent_console_test_tmp"


class AgentConsoleSkeletonTests(unittest.TestCase):
    def setUp(self) -> None:
        TEMPORARY_ROOT.mkdir(parents=True, exist_ok=True)
        self.test_root = TEMPORARY_ROOT / f"test_{uuid.uuid4().hex}"
        self.test_root.mkdir(parents=True, exist_ok=False)
        self.output_root = self.test_root / "agent_runs"
        self.settings = Settings(
            project_root=ROOT,
            output_root=self.output_root,
            static_dir=ROOT / "apps" / "agent_console" / "backend" / "static",
        )
        self.app = create_app(settings=self.settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        shutil.rmtree(self.test_root, ignore_errors=True)

    def test_health_reports_execution_and_heuristic_planner(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["execution_enabled"])
        self.assertEqual(payload["intent_planner"], "heuristic")
        self.assertGreaterEqual(payload["tool_count"], 6)

    def test_home_page_is_served(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("TxFingerprint Agent Console", response.text)

    def test_run_image_route_serves_only_png_files_inside_image_roots(self) -> None:
        run = self.client.post(
            "/api/runs",
            json={"request": "生成30个信号"},
        ).json()
        image = Path(run["run_dir"]) / "iq_images" / "scene_0000.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"\x89PNG\r\n\x1a\npreview")

        served = self.client.get(f"/api/runs/{run['id']}/images/iq_images/scene_0000.png")
        self.assertEqual(served.status_code, 200, served.text)
        self.assertEqual(served.headers["content-type"], "image/png")
        self.assertEqual(served.content, image.read_bytes())

        non_image = self.client.get(f"/api/runs/{run['id']}/images/artifacts/dataset.h5")
        self.assertEqual(non_image.status_code, 404)
        traversal = self.client.get(f"/api/runs/{run['id']}/images/iq_images/%2e%2e/agent_manifest.json")
        self.assertEqual(traversal.status_code, 404)

    def test_create_run_writes_state_and_run_directory(self) -> None:
        response = self.client.post(
            "/api/runs",
            json={"request": "跑一遍完整 smoke 实验"},
        )
        self.assertEqual(response.status_code, 201)
        run = response.json()
        self.assertEqual(run["mode"], "pipeline")
        self.assertEqual(run["status"], "planned")
        self.assertTrue(run["plan"]["executable"])
        self.assertEqual(len(run["plan"]["steps"]), 8)
        self.assertEqual(len(run["plan"]["plan_hash"]), 64)
        self.assertEqual([message["role"] for message in run["messages"]], ["user", "assistant"])
        self.assertEqual(run["messages"][1]["kind"], "plan")
        self.assertIn("我理解你想跑完整实验", run["messages"][1]["content"])
        self.assertTrue(Path(run["run_dir"]).is_dir())
        self.assertTrue((Path(run["run_dir"]) / "logs").is_dir())
        self.assertTrue((Path(run["run_dir"]) / "artifacts").is_dir())

        fetched = self.client.get(f"/api/runs/{run['id']}")
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json()["request"], "跑一遍完整 smoke 实验")

        listed = self.client.get("/api/runs")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()["runs"][0]["id"], run["id"])

    def test_stage_request_plans_missing_upstream_automatically(self) -> None:
        response = self.client.post(
            "/api/runs",
            json={"request": "只运行检测阶段"},
        )
        self.assertEqual(response.status_code, 201)
        plan = response.json()["plan"]
        self.assertEqual(plan["mode"], "stage")
        self.assertEqual(plan["stage"], "fingerprint_detect")
        self.assertTrue(plan["executable"])
        self.assertEqual(
            [step["step_id"] for step in plan["steps"]],
            [
                "signal_synthesis",
                "validate_dataset",
                "fingerprint_detect",
                "validate_result",
            ],
        )
        self.assertEqual(plan["skipped"], [])
        self.assertEqual(plan["blockers"], [])

    def test_signal_generation_with_custom_scene_count(self) -> None:
        run = self.client.post(
            "/api/runs",
            json={"request": "生成30个信号"},
        ).json()
        plan = run["plan"]
        self.assertEqual(plan["mode"], "stage")
        self.assertEqual(plan["stage"], "signal_synthesis")
        self.assertEqual(plan["config"]["scenes"], 30)
        self.assertTrue(plan["executable"])
        command = plan["steps"][0]["command"]
        self.assertEqual(command[command.index("--scenes") + 1], "30")
        self.assertIn("30 scenes", run["messages"][1]["content"])

    def test_signal_generation_scene_count_out_of_range_blocks(self) -> None:
        run = self.client.post(
            "/api/runs",
            json={"request": "生成30000个信号"},
        ).json()
        self.assertEqual(run["plan"]["mode"], "error")
        self.assertFalse(run["plan"]["executable"])
        self.assertIn(
            "本地 Sig53",
            run["plan"]["blockers"][0],
        )

    def test_execute_requires_matching_confirmation_and_hash(self) -> None:
        run = self.client.post(
            "/api/runs",
            json={"request": "只运行检测阶段"},
        ).json()
        refused = self.client.post(
            f"/api/runs/{run['id']}/execute",
            json={"confirmation": False, "plan_hash": run["plan"]["plan_hash"]},
        )
        self.assertEqual(refused.status_code, 400)
        wrong_hash = self.client.post(
            f"/api/runs/{run['id']}/execute",
            json={"confirmation": True, "plan_hash": "0" * 64},
        )
        self.assertEqual(wrong_hash.status_code, 409)

    def test_experiment_releases_local_model_before_any_command(self) -> None:
        run = self.client.post("/api/runs", json={"request": "生成30个信号"}).json()
        order = []

        def release(settings):
            self.assertEqual(self.app.state.store.get_run(run["id"])["status"], "running")
            order.append("unload")

        def execute(run_id, plan, store, settings):
            order.append("execute")
            store.finish_run(run_id, "completed", {"scientific_status": "not_assessed"})

        with patch("apps.agent_console.backend.app.unload_local_models", side_effect=release), patch(
            "apps.agent_console.backend.app.execute_plan", side_effect=execute
        ):
            response = self.client.post(
                f"/api/runs/{run['id']}/execute",
                json={"confirmation": True, "plan_hash": run["plan"]["plan_hash"]},
            )
            self.assertEqual(response.status_code, 200, response.text)
            self._wait_for_status(run["id"], "completed", timeout=5)
        self.assertEqual(order, ["unload", "execute"])

    def test_experiment_does_not_execute_when_gpu_release_fails(self) -> None:
        run = self.client.post("/api/runs", json={"request": "生成30个信号"}).json()
        with patch(
            "apps.agent_console.backend.app.unload_local_models", side_effect=ModelError("显存释放失败")
        ), patch("apps.agent_console.backend.app.execute_plan") as execute:
            response = self.client.post(
                f"/api/runs/{run['id']}/execute",
                json={"confirmation": True, "plan_hash": run["plan"]["plan_hash"]},
            )
            self.assertEqual(response.status_code, 200, response.text)
            finished = self._wait_for_status(run["id"], "failed", timeout=5)
        execute.assert_not_called()
        self.assertIn("显存释放失败", finished["result"]["error"])

    def test_formal_plan_requires_second_high_cost_confirmation(self) -> None:
        run = self.client.post(
            "/api/runs",
            json={"request": "跑一遍完整 formal 实验"},
        ).json()
        self.assertEqual(run["plan"]["preset"], "formal")
        self.assertTrue(run["plan"]["risk"]["high_cost"])
        self.assertEqual(run["plan"]["risk"]["token_cache_estimate_gib"], 118)
        refused = self.client.post(
            f"/api/runs/{run['id']}/execute",
            json={
                "confirmation": True,
                "high_cost_confirmation": False,
                "plan_hash": run["plan"]["plan_hash"],
            },
        )
        self.assertEqual(refused.status_code, 428)
        self.assertTrue(refused.json()["detail"]["requires_high_cost_confirmation"])

    def test_blocked_plan_cannot_execute(self) -> None:
        run = self.client.post(
            "/api/runs",
            json={"request": "只运行检测阶段"},
        ).json()
        plan = self._fake_plan(Path(run["run_dir"]))
        plan["blockers"] = ["target result already exists"]
        plan["executable"] = False
        plan = seal_plan(plan)
        self.app.state.store.update_plan(run["id"], plan)

        response = self.client.post(
            f"/api/runs/{run['id']}/execute",
            json={"confirmation": True, "plan_hash": plan["plan_hash"]},
        )
        self.assertEqual(response.status_code, 409)
        self.assertTrue(response.json()["detail"]["blocked"])

    def test_execute_plan_writes_manifest_and_evidence(self) -> None:
        run = self.client.post(
            "/api/runs",
            json={"request": "只做信号合成"},
        ).json()
        plan = self._fake_plan(Path(run["run_dir"]))
        self.app.state.store.update_plan(run["id"], plan)

        started = self.client.post(
            f"/api/runs/{run['id']}/execute",
            json={"confirmation": True, "plan_hash": plan["plan_hash"]},
        )
        self.assertEqual(started.status_code, 200)
        self.assertEqual(started.json()["status"], "running")

        finished = self._wait_for_status(run["id"], "completed")
        self.assertEqual(finished["result"]["status"], "completed")
        self.assertEqual(finished["result"]["scientific_status"], "not_assessed")
        self.assertEqual(len(finished["result"]["steps"]), 2)
        self.assertTrue(all(step["exit_code"] == 0 for step in finished["result"]["steps"]))
        self.assertTrue((Path(run["run_dir"]) / "agent_manifest.json").is_file())
        self.assertTrue((Path(run["run_dir"]) / "execution_summary.md").is_file())
        self.assertEqual(
            [message["kind"] for message in finished["messages"]],
            ["request", "plan", "complete"],
        )
        self.assertIn("已完成", finished["messages"][-1]["content"])
        self.assertEqual(finished["result_view"]["scientific_status"], "not_assessed")

        evidence = self.client.get(f"/api/runs/{run['id']}/evidence")
        self.assertEqual(evidence.status_code, 200)
        payload = evidence.json()
        self.assertEqual(payload["manifest"]["status"], "completed")
        self.assertIn("Agent Console Execution", payload["summary"])

    def test_failed_command_marks_manifest_failed(self) -> None:
        run = self.client.post(
            "/api/runs",
            json={"request": "只做信号合成"},
        ).json()
        plan = self._fake_plan(Path(run["run_dir"]), exit_code=3)
        self.app.state.store.update_plan(run["id"], plan)

        self.client.post(
            f"/api/runs/{run['id']}/execute",
            json={"confirmation": True, "plan_hash": plan["plan_hash"]},
        )
        finished = self._wait_for_status(run["id"], "failed")
        self.assertEqual(finished["result"]["status"], "failed")
        self.assertEqual(finished["result"]["failure"]["step_id"], "signal_synthesis")
        self.assertEqual(finished["result"]["failure"]["exit_code"], 3)

    def _fake_plan(self, run_dir: Path, exit_code: int = 0) -> dict:
        pool = run_dir / "artifacts" / "source_pool.h5"
        dataset = run_dir / "artifacts" / "dataset.h5"
        if exit_code == 0:
            producer = (
                "import pathlib,sys;"
                "pathlib.Path(sys.argv[1]).write_text('pool', encoding='utf-8');"
                "pathlib.Path(sys.argv[2]).write_text('dataset', encoding='utf-8');"
                "[p.write_text('{}', encoding='utf-8') for p in (pathlib.Path(sys.argv[1]).with_suffix('.json'), "
                "pathlib.Path(sys.argv[2]).with_suffix('.json'), pathlib.Path(sys.argv[2]).with_name('sig53_provenance.csv'))]"
            )
        else:
            producer = f"import sys; print('synthetic failure', file=sys.stderr); sys.exit({exit_code})"
        return seal_plan(
            {
                "planner": "test",
                "mode": "stage",
                "stage": "signal_synthesis",
                "preset": "smoke",
                "run_root": str(run_dir),
                "config": {"preset": "smoke"},
                "steps": [
                    {
                        "step_id": "signal_synthesis",
                        "skill": "rf-signal-synthesis",
                        "reason": "target",
                        "command": [
                            sys.executable,
                            "-c",
                            producer,
                            str(pool),
                            str(dataset),
                            "--pool", str(pool), "--dataset", str(dataset),
                            "--sig53-root", str(ROOT / "datasets" / "sig53"), "--sig53-selection", "fixture",
                        ],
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

    def test_command_executor_writes_log(self) -> None:
        executor = CommandExecutor(ROOT)
        log_path = self.test_root / "command.log"
        result = executor.run(
            [sys.executable, "-c", "print('executor-ok')"],
            log_path,
        )
        self.assertEqual(result.exit_code, 0)
        self.assertIn("executor-ok", log_path.read_text(encoding="utf-8"))

    def test_old_plan_cannot_execute_using_a_legacy_pool(self) -> None:
        run = self.client.post("/api/runs", json={"request": "只做信号合成"}).json()
        plan = self._fake_plan(Path(run["run_dir"]))
        plan["steps"][0]["command"] = plan["steps"][0]["command"][:-4] + ["--fresh"]
        seal_plan(plan)
        self.app.state.store.update_plan(run["id"], plan)
        response = self.client.post(
            f"/api/runs/{run['id']}/execute",
            json={"confirmation": True, "plan_hash": plan["plan_hash"]},
        )
        self.assertEqual(response.status_code, 409)
        self.assertTrue(response.json()["detail"]["blocked"])
        self.assertEqual(self.app.state.store.get_run(run["id"])["status"], "planned")

    def test_invalid_run_id_returns_not_found(self) -> None:
        response = self.client.get("/api/runs/not-a-run")
        self.assertEqual(response.status_code, 404)

    def test_state_survives_app_recreation(self) -> None:
        created = self.client.post("/api/runs", json={"request": "整条 pipeline"}).json()
        second_client = TestClient(create_app(settings=self.settings))
        fetched = second_client.get(f"/api/runs/{created['id']}")
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json()["id"], created["id"])

    def test_restart_marks_orphaned_running_run_failed(self) -> None:
        run = self.client.post(
            "/api/runs",
            json={"request": "只做信号合成"},
        ).json()
        self.app.state.store.mark_running(run["id"])
        manifest_path = Path(run["run_dir"]) / "agent_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "run_id": run["id"],
                    "status": "running",
                    "scientific_status": "not_assessed",
                    "started_at": run["created_at"],
                    "finished_at": None,
                    "manifest_path": str(manifest_path),
                    "plan_hash": run["plan"]["plan_hash"],
                    "steps": [],
                    "contract_checks": {},
                    "artifacts": {},
                    "failure": None,
                }
            ),
            encoding="utf-8",
        )

        second_client = TestClient(create_app(settings=self.settings))
        fetched = second_client.get(f"/api/runs/{run['id']}").json()
        self.assertEqual(fetched["status"], "failed")
        self.assertIn("interrupted", fetched["result"]["failure"]["message"])
        self.assertTrue((Path(run["run_dir"]) / "execution_summary.md").is_file())
        self.assertIn("执行被中断", fetched["messages"][-1]["content"])

    def test_result_summary_keeps_paths_in_details(self) -> None:
        run_dir = self.test_root / "artifact_run"
        artifact_path = run_dir / "artifacts" / "dataset.h5"
        artifact_path.parent.mkdir(parents=True)
        artifact_path.write_bytes(b"dataset")
        record = {
            "run_dir": str(run_dir),
            "status": "completed",
            "plan": {"steps": [{"step_id": "signal_synthesis"}]},
            "result": {
                "status": "completed",
                "scientific_status": "not_assessed",
                "steps": [
                    {
                        "step_id": "signal_synthesis",
                        "order": 1,
                        "skill": "rf-signal-synthesis",
                        "exit_code": 0,
                        "duration_seconds": 1.0,
                        "log": "signal.log",
                    }
                ],
                "contract_checks": {"validate_dataset": True},
                "artifacts": {
                    "dataset": {
                        "path": str(artifact_path),
                        "exists": True,
                        "size_bytes": artifact_path.stat().st_size,
                    }
                },
                "failure": None,
                "manifest_path": str(run_dir / "agent_manifest.json"),
            },
        }
        content = result_message(record)
        self.assertIn("保存位置", content)
        self.assertIn("主要产物", content)
        self.assertIn("dataset.h5", content)
        self.assertNotIn(str(artifact_path), content)
        self.assertEqual(content.count(str(run_dir)), 1)
        view = result_view(record)
        self.assertEqual(view["artifacts"][0]["path"], str(artifact_path))
        self.assertEqual(view["status"], "completed")
        self.assertEqual(view["scientific_status"], "not_assessed")


if __name__ == "__main__":
    unittest.main()
