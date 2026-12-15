from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "skills" / "rf-fingerprint-detect" / "scripts" / "run.py"
SPEC = importlib.util.spec_from_file_location("rf_detect_runner", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
DETECT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = DETECT
SPEC.loader.exec_module(DETECT)
TEMPORARY_ROOT = ROOT / "output" / "agent_console_test_tmp"


class DetectRunnerTests(unittest.TestCase):
    def args(self, checkpoint_dir: Path, out: Path) -> SimpleNamespace:
        return SimpleNamespace(
            data="datasets/example.h5",
            cache_dir="work/example/token_cache",
            formal_checkpoint_dir=str(checkpoint_dir),
            target_pfa=0.01,
            batch_size=4,
            token_stride=1,
            out=str(out),
        )

    def test_formal_mode_scores_each_channel_without_training_and_merges_results(self) -> None:
        TEMPORARY_ROOT.mkdir(parents=True, exist_ok=True)
        root = TEMPORARY_ROOT / f"detect_runner_{uuid.uuid4().hex}"
        root.mkdir()
        try:
            checkpoint_dir = root / "formal_checkpoints"
            checkpoint_dir.mkdir()
            conditions = ["awgn", "rayleigh"]
            for condition in conditions:
                (checkpoint_dir / f"{condition}.pt").touch()
            out = root / "result" / "all_channels.json"
            calls: list[tuple[Path, list[str]]] = []

            def fake_run(script: Path, arguments: list[str]) -> None:
                calls.append((script, list(arguments)))
                condition = arguments[arguments.index("--condition") + 1]
                piece = Path(arguments[arguments.index("--out") + 1])
                piece.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "conditions": {
                        condition: {
                            "condition": condition,
                            "features": {},
                            "macro_auc": 0.8,
                            "macro_pd": 0.5,
                            "macro_pfa": 0.01,
                        }
                    },
                    "protocol": {
                        "fusion": "two-way token cross-attention",
                        "mode": "inference-only from checkpoint",
                        "checkpoint": str(checkpoint_dir / f"{condition}.pt"),
                        "token_stride": 1,
                        "tokens_per_branch": 784,
                        "target_pfa": 0.01,
                        "threshold_source": "validation negatives",
                        "scoring_mode": "eval (dropout disabled)",
                        "profile_id": "qpsk_nominal_v1",
                        "profile_sha256": "abc",
                        "conditions": [condition],
                    },
                }
                piece.write_text(json.dumps(payload), encoding="utf-8")

            with patch.object(DETECT, "run", side_effect=fake_run):
                DETECT.evaluate_with_formal_checkpoints(
                    self.args(checkpoint_dir, out),
                    conditions,
                )

            self.assertEqual(len(calls), 2)
            for script, arguments in calls:
                self.assertEqual(script.name, "predict.py")
                self.assertNotIn("--epochs", arguments)
                self.assertFalse(any("22_token_cross_attention.py" in part for part in arguments))

            combined = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(list(combined["conditions"]), conditions)
            protocol = combined["protocol"]
            self.assertTrue(protocol["training_reused"])
            self.assertEqual(protocol["conditions"], conditions)
            self.assertIn("formal 3000-sample checkpoints", protocol["mode"])
            self.assertNotIn("checkpoint", protocol)
            self.assertEqual(
                protocol["checkpoints"],
                {condition: str((checkpoint_dir / f"{condition}.pt").as_posix()) for condition in conditions},
            )
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_formal_mode_refuses_missing_checkpoints_before_scoring(self) -> None:
        TEMPORARY_ROOT.mkdir(parents=True, exist_ok=True)
        root = TEMPORARY_ROOT / f"detect_runner_{uuid.uuid4().hex}"
        root.mkdir()
        try:
            checkpoint_dir = root / "formal_checkpoints"
            checkpoint_dir.mkdir()
            out = root / "result" / "all_channels.json"
            with patch.object(DETECT, "run") as run:
                with self.assertRaises(SystemExit) as raised:
                    DETECT.evaluate_with_formal_checkpoints(
                        self.args(checkpoint_dir, out),
                        ["awgn"],
                    )
            self.assertIn("formal checkpoints are missing", str(raised.exception))
            run.assert_not_called()
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
