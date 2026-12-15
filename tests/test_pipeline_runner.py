from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "skills" / "rf-fingerprint-pipeline" / "scripts" / "run.py"
SPEC = importlib.util.spec_from_file_location("rf_pipeline_runner", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
PIPELINE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PIPELINE
SPEC.loader.exec_module(PIPELINE)


class PipelineRunnerTests(unittest.TestCase):
    def config(self, preset: str, root: Path, model_mode: str | None = None):
        preset_data = PIPELINE.PRESETS[preset]
        return PIPELINE.PipelineConfig(
            preset=preset,
            scenes=preset_data["scenes"],
            conditions=preset_data["conditions"],
            epochs=preset_data["epochs"],
            model_mode=model_mode or preset_data["model_mode"],
            fresh=preset_data["fresh"],
            modulation=preset_data["modulation"],
            run_root=root,
            profile=None,
            force=False,
            resume=False,
            dry_run=True,
        )

    def test_smoke_plan_is_fixed_and_uses_every_skill(self):
        plan = PIPELINE.build_plan(self.config("smoke", ROOT / "output" / "pipeline_unit_test_plan"))
        self.assertEqual(
            [step.step_id for step in plan],
            [
                "signal_synthesis",
                "validate_dataset",
                "image_check",
                "image_export",
                "fingerprint_detect",
                "validate_result",
                "report",
                "validate_report",
            ],
        )
        self.assertEqual(
            {step.skill for step in plan},
            {
                "rf-signal-synthesis",
                "rf-fingerprint-contracts",
                "rf-iq-imaging",
                "rf-fingerprint-detect",
                "rf-report",
            },
        )

    def test_smoke_uses_independent_pool_and_one_condition(self):
        plan = PIPELINE.build_plan(self.config("smoke", ROOT / "output" / "pipeline_unit_test_plan"))
        synthesis = plan[0].command
        detection = plan[4].command
        self.assertIn("--fresh", synthesis)
        self.assertEqual(
            synthesis[synthesis.index("--modulation") + 1],
            "qpsk",
        )
        self.assertEqual(detection[detection.index("--conditions") + 1], "awgn")

    def test_formal_plan_keeps_all_conditions(self):
        plan = PIPELINE.build_plan(self.config("formal", ROOT / "output" / "pipeline_unit_test_plan"))
        synthesis = plan[0].command
        detection = plan[4].command
        self.assertIn("--fresh", synthesis)
        self.assertEqual(
            detection[detection.index("--conditions") + 1],
            ",".join(PIPELINE.CONDITIONS),
        )

    def test_pipeline_can_reuse_formal_checkpoints_for_inference(self):
        plan = PIPELINE.build_plan(
            self.config(
                "smoke",
                ROOT / "output" / "pipeline_unit_test_plan",
                model_mode="use_formal_3000",
            )
        )
        command = plan[4].command
        self.assertEqual(command[command.index("--model-mode") + 1], "use_formal_3000")
        self.assertFalse(any("22_token_cross_attention.py" in part for part in command))

    def test_artifact_record_hashes_small_files(self):
        record = PIPELINE.artifact_record(ROOT / "README.md")
        self.assertTrue(record["exists"])
        self.assertEqual(len(record["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
