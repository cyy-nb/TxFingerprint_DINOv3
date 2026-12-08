"""Guard the report entry point and the main-result protocol."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "tx_fingerprint"


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ReportInputTests(unittest.TestCase):
    def test_default_report_reads_token_main_experiment(self) -> None:
        builder = load_module("tx_token_report_test", "26_build_token_report.py")
        self.assertEqual(
            builder.RESULT,
            ROOT / "results/tx_fingerprint/token_cross_attention/all_channels.json",
        )
        payload = json.loads((
            ROOT / "results/tx_fingerprint/token_cross_attention/all_channels.json"
        ).read_text(encoding="utf-8"))
        self.assertEqual(len(payload["conditions"]), 5)
        self.assertEqual(payload["protocol"]["tokens_per_branch"], 784)

    def test_token_main_result_contains_expected_counts(self) -> None:
        payload = json.loads(
            (
                ROOT / "results/tx_fingerprint/token_cross_attention/all_channels.json"
            ).read_text(encoding="utf-8")
        )
        for condition in payload["conditions"].values():
            for item in condition["features"].values():
                self.assertEqual(item["pd_count"][1], 450)
                self.assertEqual(item["pfa_count"][1], 450)

    def test_current_result_is_scored_in_eval_mode(self) -> None:
        payload = json.loads(
            (
                ROOT / "results/tx_fingerprint/token_cross_attention/all_channels.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(len(payload["conditions"]), 5)
        self.assertEqual(payload["protocol"]["tokens_per_branch"], 784)
        self.assertIn("eval", payload["protocol"]["scoring_mode"])
        self.assertAlmostEqual(
            payload["conditions"]["awgn"]["macro_auc"], 0.9529, places=4
        )
        self.assertAlmostEqual(
            payload["conditions"]["rayleigh"]["macro_auc"], 0.7723, places=4
        )

    def test_report_refuses_to_mix_fingerprint_profiles(self) -> None:
        report = load_module("rf_report_profile_guard", "../../skills/rf-report/scripts/report.py")
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            directory = Path(temporary)
            for name, profile in (("a.json", "qpsk_nominal_v1"), ("b.json", "qpsk_custom_test_v1")):
                (directory / name).write_text(
                    json.dumps(
                        {
                            "conditions": {},
                            "protocol": {"profile_id": profile, "profile_sha256": profile},
                        }
                    ),
                    encoding="utf-8",
                )
            with self.assertRaisesRegex(SystemExit, "refusing to mix"):
                report.load_sources([directory / "a.json", directory / "b.json"])

    def test_report_preserves_profile_metadata(self) -> None:
        report = load_module(
            "rf_report_profile_metadata", "../../skills/rf-report/scripts/report.py"
        )
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            path = Path(temporary) / "result.json"
            path.write_text(
                json.dumps(
                    {
                        "conditions": {},
                        "protocol": {
                            "profile_id": "qpsk_custom_test_v1",
                            "profile_sha256": "a" * 64,
                        },
                    }
                ),
                encoding="utf-8",
            )
            combined, _ = report.load_sources([path])
            self.assertEqual(combined["protocol"]["profile_id"], "qpsk_custom_test_v1")
            self.assertEqual(combined["protocol"]["profile_sha256"], "a" * 64)


if __name__ == "__main__":
    unittest.main()
