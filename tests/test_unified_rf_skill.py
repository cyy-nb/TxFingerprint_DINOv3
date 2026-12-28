from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "rf-fingerprint-agent" / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    from build_plan import CONDA_PYTHON, build_plan, validate_plan
    from build_run_checklist import build_checklist
    from evidence import read_json, write_json
    from run_planned_steps import run_partial_plan
    from validate_run_checklist import validate_checklist
finally:
    sys.path.remove(str(SCRIPTS))


class UnifiedRFSkillTests(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory(prefix="unified_rf_skill_")
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name).resolve()
        (self.root / "pyproject.toml").touch()
        self.contract = Path("skills/rf-fingerprint-contracts/scripts/validate.py")
        script = self.root / self.contract
        script.parent.mkdir(parents=True)
        script.touch()
        (self.root / "input.json").write_text("{}", encoding="utf-8")
        self.run_root = self.root / "run"
        self.draft = {
            "request": "只校验结果",
            "selected_functions": ["contracts"],
            "inputs": {
                "result": {"path": "input.json", "source": "user", "contract_status": "not_checked", "readable": True},
            },
            "execution": {
                "preset": "smoke",
                "run_root": str(self.run_root),
                "fresh_waveforms": True,
                "overwrite": False,
                "model_mode": "not_applicable",
            },
            "dependencies": [
                {
                    "step_id": "validate_result",
                    "function": "contracts",
                    "reason": "Explicit validation request",
                    "depends_on": [],
                    "expected_artifacts": [],
                    "command": [*CONDA_PYTHON, str(self.contract), "result", "input.json"],
                }
            ],
        }

    def seal(self):
        plan = build_plan(self.draft, self.root)
        path = self.run_root / "request_plan.json"
        write_json(path, plan)
        return plan, path

    def test_passed_command_records_log_and_checklist(self):
        plan, path = self.seal()
        with (
            patch("run_planned_steps.conda_executable", return_value="conda.exe"),
            patch("run_planned_steps.subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as child,
        ):
            manifest, exit_code = run_partial_plan(plan)
        self.assertEqual(exit_code, 0)
        child.assert_called_once()
        checklist = build_checklist(path, manifest)
        self.assertEqual(checklist["status"], "completed")
        step = checklist["steps"][0]
        self.assertEqual(step["command"], self.draft["dependencies"][0]["command"])
        self.assertEqual(step["exit_code"], 0)
        self.assertTrue(Path(step["log"]).is_file())
        self.assertEqual(validate_checklist(checklist, check_paths=True), [])

    def test_failed_contract_stops_before_next_step(self):
        second = copy.deepcopy(self.draft["dependencies"][0])
        second.update(step_id="validate_next", depends_on=["validate_result"])
        self.draft["dependencies"].append(second)
        plan, path = self.seal()
        with (
            patch("run_planned_steps.conda_executable", return_value="conda.exe"),
            patch("run_planned_steps.subprocess.run", return_value=subprocess.CompletedProcess([], 4)) as child,
        ):
            manifest, exit_code = run_partial_plan(plan)
        self.assertEqual(exit_code, 1)
        child.assert_called_once()
        checklist = build_checklist(path, manifest)
        self.assertEqual(checklist["status"], "incomplete")
        self.assertEqual(checklist["failure"]["step_id"], "validate_result")
        self.assertEqual(checklist["failure"]["exit_code"], 4)
        self.assertIsNone(checklist["steps"][1]["command"])
        self.assertEqual(checklist["steps"][1]["status"], "not_started")
        self.assertEqual(validate_checklist(checklist), [])

    def test_missing_log_prevents_claiming_completion(self):
        plan, path = self.seal()
        with (
            patch("run_planned_steps.conda_executable", return_value="conda.exe"),
            patch("run_planned_steps.subprocess.run", return_value=subprocess.CompletedProcess([], 0)),
        ):
            manifest, _ = run_partial_plan(plan)
        Path(read_json(manifest)["steps"][0]["log"]).unlink()
        checklist = build_checklist(path, manifest)
        self.assertEqual(checklist["status"], "incomplete")
        self.assertIn("log", checklist["failure"]["reason"])

    def test_formal_run_waits_for_confirmation(self):
        self.draft["execution"]["preset"] = "formal"
        plan, path = self.seal()
        self.assertEqual(plan["confirmation"]["reasons"], ["formal"])
        with self.assertRaisesRegex(ValueError, "User confirmation"):
            run_partial_plan(plan)
        self.assertFalse((self.run_root / "run_manifest.json").exists())
        self.assertEqual(build_checklist(path, None)["status"], "not_started")

    def test_automatic_input_cannot_escape_current_project(self):
        path = str(self.root.parent / "other_project" / "input.json")
        self.draft["inputs"]["result"].update(path=path, source="current_project", contract_status="passed")
        with self.assertRaisesRegex(ValueError, "escapes the current project"):
            build_plan(self.draft, self.root)

    def import_native_dry_run(self, *options):
        with patch.dict(os.environ, {"RFFI_PROJECT_ROOT": str(ROOT)}):
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "skills/rf-fingerprint-pipeline/scripts/run.py"),
                    "--preset",
                    "smoke",
                    "--run-root",
                    str(ROOT / "output" / self.root.name),
                    *options,
                    "--dry-run",
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                encoding="utf-8",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
        draft = {"request": "完整流程", "selected_functions": ["pipeline"], "inputs": {}}
        return build_plan(draft, ROOT, json.loads(result.stdout))

    def test_native_pipeline_dry_run_import(self):
        plan = self.import_native_dry_run()
        self.assertEqual(validate_plan(plan), [])
        self.assertEqual(len(plan["dependencies"]), 8)
        self.assertIn("--fresh", plan["dependencies"][0]["command"])
        self.assertFalse(plan["confirmation"]["required"])
        self.assertFalse(Path(plan["execution"]["run_root"]).exists())

    def test_custom_k_plan_preserves_values_and_requires_confirmation(self):
        plan = self.import_native_dry_run("--k-dbs=-3,3.5,9", "--conditions", "rician_k3p5,rician_k9")
        self.assertEqual(validate_plan(plan), [])
        self.assertEqual(plan["execution"]["rician_k_dbs"], [-3, 3.5, 9])
        self.assertEqual(plan["execution"]["conditions"], ["rician_k3p5", "rician_k9"])
        self.assertEqual(plan["confirmation"]["reasons"], ["custom_rician_k"])
        steps = {step["step_id"]: step["command"] for step in plan["dependencies"]}
        self.assertIn("--k-dbs=-3.0,3.5,9.0", steps["signal_synthesis"])
        self.assertIn("all", steps["image_export"])
        self.assertIn("rician_k3p5,rician_k9", steps["fingerprint_detect"])
