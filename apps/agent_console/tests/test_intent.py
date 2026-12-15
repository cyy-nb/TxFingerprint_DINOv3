from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from apps.agent_console.backend.intent import (
    IntentError,
    parse_intent_payload,
    resolve_intent,
)
from apps.agent_console.backend.model_client import ModelError
from apps.agent_console.backend.settings import Settings


ROOT = Path(__file__).resolve().parents[3]


class IntentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(
            project_root=ROOT,
            output_root=ROOT / "output" / "agent_console_test_tmp",
            static_dir=ROOT / "apps" / "agent_console" / "backend" / "static",
            model_base_url="http://127.0.0.1:9/v1",
            model_api_key="test",
            model_name="test-model",
        )

    def test_parse_valid_pipeline(self) -> None:
        intent = parse_intent_payload(
            {
                "mode": "pipeline",
                "stage": None,
                "preset": "smoke",
                "confidence": 0.9,
                "reason": "whole experiment",
            }
        )
        self.assertEqual(intent.mode, "pipeline")
        self.assertIsNone(intent.stage)
        self.assertEqual(intent.planner, "model")

    def test_parse_valid_stage(self) -> None:
        intent = parse_intent_payload(
            {
                "mode": "stage",
                "stage": "fingerprint_detect",
                "preset": "smoke",
                "confidence": 0.8,
                "reason": "detection only",
            }
        )
        self.assertEqual(intent.stage, "fingerprint_detect")

    def test_pipeline_with_stage_is_rejected(self) -> None:
        with self.assertRaises(IntentError):
            parse_intent_payload(
                {
                    "mode": "pipeline",
                    "stage": "report",
                    "preset": "smoke",
                    "confidence": 0.9,
                    "reason": "bad",
                }
            )

    def test_unknown_stage_and_extra_keys_are_rejected(self) -> None:
        with self.assertRaises(IntentError):
            parse_intent_payload(
                {
                    "mode": "stage",
                    "stage": "shell",
                    "preset": "smoke",
                    "confidence": 0.9,
                    "reason": "bad",
                }
            )
        with self.assertRaises(IntentError):
            parse_intent_payload(
                {
                    "mode": "pipeline",
                    "stage": None,
                    "preset": "smoke",
                    "confidence": 0.9,
                    "reason": "bad",
                    "command": "rm -rf /",
                }
            )

    def test_without_model_uses_heuristic(self) -> None:
        settings = Settings(
            project_root=self.settings.project_root,
            output_root=self.settings.output_root,
            static_dir=self.settings.static_dir,
        )
        intent = resolve_intent("只运行检测阶段", settings)
        self.assertEqual(intent.planner, "heuristic")
        self.assertEqual(intent.mode, "stage")
        self.assertEqual(intent.stage, "fingerprint_detect")

    def test_heuristic_signal_generation_extracts_scene_count(self) -> None:
        settings = Settings(
            project_root=self.settings.project_root,
            output_root=self.settings.output_root,
            static_dir=self.settings.static_dir,
        )
        intent = resolve_intent("生成30个信号", settings)
        self.assertEqual(intent.planner, "heuristic")
        self.assertEqual(intent.mode, "stage")
        self.assertEqual(intent.stage, "signal_synthesis")
        self.assertEqual(intent.scenes, 30)

    def test_parse_scene_count_for_signal_synthesis(self) -> None:
        intent = parse_intent_payload(
            {
                "mode": "stage",
                "stage": "signal_synthesis",
                "preset": "smoke",
                "scenes": 30,
                "confidence": 0.9,
                "reason": "generate 30 signals",
            }
        )
        self.assertEqual(intent.scenes, 30)

    def test_scene_count_is_rejected_for_other_stages(self) -> None:
        with self.assertRaises(IntentError):
            parse_intent_payload(
                {
                    "mode": "stage",
                    "stage": "report",
                    "preset": "smoke",
                    "scenes": 30,
                    "confidence": 0.9,
                    "reason": "bad",
                }
            )

    def test_model_formal_request_keeps_formal_preset(self) -> None:
        with patch(
            "apps.agent_console.backend.intent.complete_json",
            return_value={
                "mode": "stage",
                "stage": "report",
                "preset": "smoke",
                "confidence": 0.9,
                "reason": "report only",
            },
        ):
            intent = resolve_intent("跑 formal 报告阶段", self.settings)
        self.assertEqual(intent.planner, "model")
        self.assertEqual(intent.stage, "report")
        self.assertEqual(intent.preset, "formal")

    def test_model_failure_falls_back_to_heuristic(self) -> None:
        with patch(
            "apps.agent_console.backend.intent.complete_json",
            side_effect=ModelError("offline"),
        ):
            intent = resolve_intent("只运行检测阶段", self.settings)
        self.assertEqual(intent.planner, "heuristic")
        self.assertEqual(intent.stage, "fingerprint_detect")
        self.assertIn("model fallback", intent.reason)


if __name__ == "__main__":
    unittest.main()
