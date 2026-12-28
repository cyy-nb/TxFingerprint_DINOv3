"""Guard the report entry point and the main-result protocol."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "tx_fingerprint"


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ReportInputTests(unittest.TestCase):
    def test_report_includes_custom_k_with_numeric_order_and_labels(self) -> None:
        report = load_module("rf_report_custom_k", "../../skills/rf-report/scripts/report.py")
        source = ROOT / "results/tx_fingerprint/token_cross_attention/all_channels.json"
        example = json.loads(source.read_text(encoding="utf-8"))["conditions"]["rician_k0"]
        names = ("rician_k9", "rician_k3p5", "rician_k-3")
        payload = {"protocol": {"conditions": list(names)}, "conditions": dict.fromkeys(names, example)}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "custom.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            combined, spec = report.load_sources([path])
        markdown = report.markdown(combined, spec)
        labels = ["莱斯 K=-3 dB", "莱斯 K=3.5 dB", "莱斯 K=9 dB"]
        positions = [markdown.index(label) for label in labels]
        self.assertEqual(positions, sorted(positions))

    def test_line_chart_preserves_metric_values_and_contract_order(self) -> None:
        report = load_module("rf_report_line_chart", "../../skills/rf-report/scripts/report.py")
        combined, spec = report.load_sources([ROOT / "results/tx_fingerprint/token_cross_attention/all_channels.json"])
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image

        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            for conditions in (("awgn",), tuple(reversed(spec["conditions"]))):
                with self.subTest(conditions=conditions):
                    subset = {**combined, "conditions": {name: combined["conditions"][name] for name in conditions}}
                    original = json.dumps(subset)
                    output = Path(temporary) / "line_chart.png"
                    with patch.object(plt, "close"):
                        report.line_chart(subset, spec, output)
                        figure = plt.gcf()
                    try:
                        order = [name for name in spec["conditions"] if name in conditions]
                        self.assertEqual(len(figure.axes), 3)
                        for axis, metric in zip(figure.axes, ("auc", "pd", "pfa")):
                            data_lines = [line for line in axis.lines if line.get_gid() != "chance-reference"]
                            self.assertEqual(len(data_lines), len(order))
                            self.assertFalse(axis.spines["top"].get_visible())
                            self.assertFalse(axis.spines["right"].get_visible())
                            self.assertTrue(all(not line.get_visible() for line in axis.get_xgridlines()))
                            self.assertTrue(all(line.get_visible() for line in axis.get_ygridlines()))
                            self.assertEqual(len({line.get_marker() for line in data_lines}), len(order))
                            annotations = [text for text in axis.texts if text.get_gid() == "endpoint-label"]
                            self.assertEqual(len(annotations), len(order))
                            heights = sorted(annotation.get_position()[1] for annotation in annotations)
                            self.assertTrue(all(right - left >= 0.064 for left, right in zip(heights, heights[1:])))
                            for line, annotation, condition in zip(data_lines, annotations, order):
                                self.assertEqual(line.get_label(), spec["condition_labels"][condition])
                                self.assertGreaterEqual(line.get_linewidth(), 2.5)
                                self.assertEqual(annotation.get_text(), f"{line.get_ydata()[-1]:.3f}")
                                self.assertEqual(
                                    list(line.get_ydata()),
                                    [subset["conditions"][condition]["features"][feature][metric] for feature in spec["features"]],
                                )
                            baselines = [line for line in axis.lines if line.get_gid() == "chance-reference"]
                            self.assertEqual(len(baselines), 1 if metric == "auc" else 0)
                            if baselines:
                                self.assertEqual(list(baselines[0].get_ydata()), [0.5, 0.5])
                        self.assertEqual(
                            [tick.get_text() for tick in figure.axes[-1].get_xticklabels()],
                            [spec["feature_labels"][feature] for feature in spec["features"]],
                        )
                    finally:
                        plt.close(figure)
                    with Image.open(output) as image:
                        image.load()
                        self.assertEqual(image.format, "PNG")
                        self.assertGreaterEqual(image.width, 1000)
                        self.assertGreaterEqual(image.height, 1000)
                    self.assertEqual(json.dumps(subset), original)

    def test_report_entrypoint_embeds_chart_when_heatmaps_are_limited(self) -> None:
        report = load_module("rf_report_line_chart_main", "../../skills/rf-report/scripts/report.py")
        source = ROOT / "results/tx_fingerprint/token_cross_attention/all_channels.json"
        with tempfile.TemporaryDirectory(dir=ROOT / "work") as temporary:
            directory = Path(temporary)
            arguments = [str(Path(report.__file__)), str(source), "--out-dir", str(directory), "--metrics", "auc"]
            with patch("sys.argv", arguments):
                self.assertEqual(report.main(), 0)
            self.assertTrue((directory / "auc_heatmap.png").is_file())
            self.assertFalse((directory / "pd_heatmap.png").exists())
            self.assertTrue((directory / "line_chart.png").is_file())
            markdown = (directory / "report.md").read_text(encoding="utf-8")
            self.assertIn("![各信道的 AUC、检测率和实测虚警率折线图](line_chart.png)", markdown)
            self.assertIn("实测 PFA", markdown)
            result = json.loads((directory / "combined.json").read_text(encoding="utf-8"))
            self.assertEqual(result["conditions"], json.loads(source.read_text(encoding="utf-8"))["conditions"])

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
