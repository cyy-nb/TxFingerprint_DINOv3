from __future__ import annotations

import json
import shutil
import unittest
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

from apps.agent_console.backend.chat import result_view


class ResultSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        test_root = Path.cwd() / "output" / "agent_console_test_tmp"
        test_root.mkdir(parents=True, exist_ok=True)
        fixture = TemporaryDirectory(dir=test_root, prefix="result_view_")
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)

    def record(self, *, failed: bool = False, root: Path | None = None) -> dict:
        root = root or self.root
        image_dir = root / "iq_images"
        image_dir.mkdir(exist_ok=True)
        for index in range(20):
            (image_dir / f"scene_{index:04}.png").touch()
        names = [
            "source_pool.h5",
            "dataset.h5",
            "result/all_channels.json",
            "report/report.md",
            "report/combined.json",
            "report/auc.png",
            "report/pd.png",
        ] + [f"iq_images/scene_{index:04}.png" for index in range(20)]
        return {
            "id": "run_example",
            "run_dir": str(root),
            "plan": {"mode": "pipeline", "steps": [{}] * 8},
            "result": {
                "status": "failed" if failed else "completed",
                "scientific_status": "not_assessed",
                "steps": [{"exit_code": 0, "duration_seconds": 10}] * (4 if failed else 8),
                "artifacts": {name: {"path": str(root / name), "exists": True, "size_bytes": 1024} for name in names},
                "contract_checks": {"validate_dataset": True, "validate_result": not failed},
                "failure": {
                    "step_id": "fingerprint_detect",
                    "exit_code": 3,
                    "message": "synthetic error",
                    "log": str(root / "logs" / "detect.log"),
                }
                if failed
                else None,
            },
        }

    def test_many_files_have_bounded_summary_and_complete_details(self) -> None:
        record = self.record()
        view = result_view(record)
        summary = view["summary"]
        self.assertIn("完整流程已完成", summary)
        self.assertIn("8/8 步成功", summary)
        self.assertIn("耗时 1 分 20 秒", summary)
        self.assertIn("校验 2/2 通过", summary)
        self.assertIn("预览图：20 张", summary)
        self.assertIn("结果热图：2 张", summary)
        self.assertIn("汇总报告：report/report.md", summary)
        self.assertNotIn("scene_0019.png", summary)
        self.assertEqual(summary.count(record["run_dir"]), 1)
        self.assertLessEqual(len(summary.splitlines()), 17)
        self.assertEqual(len(view["artifacts"]), 27)
        self.assertEqual(view["artifacts"][-1]["relative_path"], "iq_images/scene_0019.png")
        self.assertEqual(view["image_total"], 22)
        self.assertEqual(
            [image["relative_path"] for image in view["images"]],
            ["iq_images/scene_0000.png", "iq_images/scene_0001.png"],
        )
        self.assertTrue(view["images"][0]["url"].startswith("/api/runs/run_example/images/iq_images/"))

    def test_successful_skills_explain_the_completed_work_before_listing_files(self) -> None:
        examples = (
            (
                "signal_synthesis",
                {"scenes": 30, "modulation": "qpsk", "fresh": True, "snr_db": 15},
                "已独立生成 30 个 QPSK 源信号，并构建包含 5 种信道"
                "（AWGN、Rayleigh、Rician K=0 dB、Rician K=6 dB、Rician K=12 dB）、"
                "7 种指纹变体的数据集（SNR 15 dB）。",
            ),
            (
                "signal_synthesis",
                {
                    "scenes": 300,
                    "modulation": "qpsk",
                    "dataset_conditions": ["rician_k15"],
                    "snr_db": 10,
                },
                "已生成 300 个 QPSK 源信号，并构建包含 1 种信道"
                "（Rician K=15 dB）、7 种指纹变体的数据集（SNR 10 dB）。",
            ),
            (
                "iq_imaging",
                {"condition": "all", "representation": "constellation", "color_mode": "color"},
                "已将全部信道的选定信号记录导出为 20 张彩色星座图。",
            ),
            (
                "fingerprint_detect",
                {"conditions": ["awgn", "rayleigh"], "epochs": 3},
                "已完成 2 种信道下的指纹模型训练与测试（训练 3 轮），检测结果已保存。",
            ),
            (
                "fingerprint_detect",
                {"conditions": ["awgn", "rayleigh"], "model_mode": "use_formal_3000", "epochs": 3},
                "已使用正式 3000 样本模型完成推理评估（范围：2 种信道），检测结果已保存；本次未重新训练。",
            ),
            (
                "report",
                {},
                "已汇总检测结果，生成实验报告、指标汇总数据及 2 张结果热图。",
            ),
        )
        for stage, config, expected in examples:
            with self.subTest(stage=stage):
                record = self.record()
                record["plan"].update(mode="stage", stage=stage, config=config)
                summary = result_view(record)["summary"]
                self.assertNotIn("_", summary.splitlines()[0])
                self.assertEqual(summary.splitlines()[2], expected)
                self.assertLess(summary.index(expected), summary.index("主要产物"))
                self.assertEqual(summary.count(record["run_dir"]), 1)

    def test_single_channel_imaging_uses_the_actual_representation_and_appearance(self) -> None:
        record = self.record()
        record["plan"].update(
            mode="stage",
            stage="iq_imaging",
            config={"condition": "rayleigh", "representation": "raw_iq", "color_mode": "grayscale"},
        )
        self.assertIn("20 张灰度原始 I/Q 图", result_view(record)["summary"])
        self.assertIn("已将 Rayleigh 信道的选定信号记录导出为 20 张灰度原始 I/Q 图", result_view(record)["summary"])

    def test_line_chart_is_counted_separately_and_previewed_first(self) -> None:
        for mode, stage in (("stage", "report"), ("pipeline", None)):
            with self.subTest(mode=mode):
                record = self.record()
                record["plan"].update(mode=mode, stage=stage)
                root = Path(record["run_dir"])
                record["result"]["artifacts"]["line_chart"] = {
                    "path": str(root / "report" / "line_chart.png"),
                    "exists": True,
                    "size_bytes": 2048,
                }
                view = result_view(record)
                self.assertIn("2 张结果热图", view["summary"])
                self.assertIn("1 张指标折线图", view["summary"])
                self.assertIn("指标折线图：report/line_chart.png", view["summary"])
                self.assertEqual(view["image_total"], 23)
                self.assertEqual(view["images"][0]["relative_path"], "report/line_chart.png")
                self.assertTrue(view["images"][0]["url"].endswith("/images/report/line_chart.png"))

    def test_missing_line_chart_is_not_reported_as_generated(self) -> None:
        record = self.record()
        record["plan"].update(mode="stage", stage="report")
        record["result"]["artifacts"]["line_chart"] = {
            "path": str(Path(record["run_dir"]) / "report" / "line_chart.png"),
            "exists": False,
            "size_bytes": 0,
        }
        view = result_view(record)
        self.assertNotIn("指标折线图", view["summary"])
        self.assertIn("1 个预期文件缺失", view["summary"])
        self.assertFalse(any(image["relative_path"].endswith("line_chart.png") for image in view["images"]))

    def test_pipeline_description_uses_the_signal_stage_count_and_actual_image_count(self) -> None:
        record = self.record()
        record["plan"].update(
            config={"scenes": 20},
            stage_params={"signal_synthesis": {"scenes": 500}},
        )
        summary = result_view(record)["summary"]
        self.assertIn("已完成信号生成 → 图像导出 → 指纹模型训练与测试 → 报告汇总", summary)
        self.assertIn("本次生成 500 个源信号、20 张预览图、2 张结果热图", summary)

    def test_pipeline_description_marks_reused_formal_checkpoints(self) -> None:
        record = self.record()
        record["plan"].update(
            config={"scenes": 3000, "model_mode": "use_formal_3000"},
            stage_params={
                "signal_synthesis": {"scenes": 3000},
                "fingerprint_detect": {"model_mode": "use_formal_3000", "epochs": 3},
            },
        )
        summary = result_view(record)["summary"]
        self.assertIn("检测阶段复用正式 3000 样本模型，未重新训练", summary)
        self.assertNotIn("指纹模型训练与测试", summary.split("检测阶段")[0])

    def test_missing_configuration_does_not_invent_counts_or_parameters(self) -> None:
        record = self.record()
        record["plan"].update(mode="stage", stage="signal_synthesis")
        summary = result_view(record)["summary"]
        self.assertIn("已生成 源信号", summary)
        self.assertNotIn("SNR", summary)
        self.assertNotIn("QPSK", summary)
        self.assertNotIn("已独立生成", summary)

    def test_failed_step_and_partial_outputs_are_not_presented_as_success(self) -> None:
        view = result_view(self.record(failed=True))
        summary = view["summary"]
        self.assertIn("完整流程未完成", summary)
        self.assertIn("失败步骤：指纹检测/训练", summary)
        self.assertNotIn("完整流程已完成", summary)
        self.assertNotIn("已完成信号生成", summary)
        self.assertEqual(view["failure"]["message"], "synthetic error")
        self.assertTrue(view["failure"]["log"].endswith("detect.log"))

    def test_detection_matrix_shows_fingerprint_metrics_in_channel_order(self) -> None:
        test_root = Path.cwd() / "output" / "agent_console_test_tmp"
        test_root.mkdir(parents=True, exist_ok=True)
        root = test_root / f"result_summary_{uuid.uuid4().hex}"
        root.mkdir()
        try:
            path = root / "result" / "all_channels.json"
            path.parent.mkdir()
            features = (
                "iq_amplitude",
                "iq_phase",
                "dc_offset",
                "cfo",
                "phase_noise",
                "nonlinear_amplifier",
            )

            def channel(auc: float, pd: float, pfa: float) -> dict:
                return {
                    "features": {feature: {"auc": auc, "pd": pd, "pfa": pfa} for feature in features},
                    "macro_auc": auc,
                    "macro_pd": pd,
                    "macro_pfa": pfa,
                }

            conditions = {
                "rayleigh": channel(0.75, 0.6, 0.03),
                "awgn": channel(0.78477366, 0.462963, 0.074074),
                "rician_k6": channel(0.82, 0.55, 0.04),
                "rician_k12": channel(0.88, 0.65, 0.02),
                "rician_k0": channel(0.79, 0.5, 0.05),
                "rician_k15": channel(0.91, 0.7, 0.01),
            }
            path.write_text(json.dumps({"conditions": conditions}), encoding="utf-8")
            record = self.record(root=root)
            view = result_view(record)
            summary = view["summary"]
            self.assertIn("检测指标（AUC / 检测率 / 虚警率）", summary)
            self.assertLess(summary.index("检测指标"), summary.index("主要产物"))
            self.assertNotIn("按信道宏平均", summary)

            detection = view["detection_metrics"]
            self.assertIsNotNone(detection)
            assert detection is not None
            self.assertEqual(
                [column["label"] for column in detection["columns"]],
                ["IQ 幅度", "IQ 相位", "DC 偏置", "CFO", "相位噪声", "功放非线性"],
            )
            self.assertEqual(
                [row["label"] for row in detection["rows"]],
                ["AWGN", "莱斯 K=12 dB", "莱斯 K=6 dB", "莱斯 K=0 dB", "瑞利", "莱斯 K=15 dB"],
            )
            self.assertEqual(
                detection["rows"][0]["cells"][0],
                {"auc": 0.78477366, "pd": 0.462963, "pfa": 0.074074},
            )
            self.assertEqual(len(detection["rows"][1]["cells"]), 6)

            failed = result_view(self.record(root=root, failed=True))
            self.assertNotIn("检测指标", failed["summary"])
            self.assertIsNone(failed["detection_metrics"])
            record["result"]["contract_checks"]["validate_result"] = False
            invalid_contract = result_view(record)
            self.assertNotIn("检测指标", invalid_contract["summary"])
            self.assertIsNone(invalid_contract["detection_metrics"])
            record["result"]["contract_checks"]["validate_result"] = True
            path.write_text('{"conditions": []}', encoding="utf-8")
            empty = result_view(record)
            self.assertNotIn("检测指标", empty["summary"])
            self.assertIsNone(empty["detection_metrics"])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_missing_files_and_missing_manifest_stay_visible(self) -> None:
        record = self.record()
        record["result"]["artifacts"]["dataset.h5"]["exists"] = False
        view = result_view(record)
        self.assertIn("1 个预期文件缺失", view["summary"])
        dataset = next(item for item in view["artifacts"] if item["name"] == "dataset.h5")
        self.assertFalse(dataset["exists"])
        unknown = result_view({"run_dir": record["run_dir"]})
        self.assertEqual(unknown["status"], "unknown")
        self.assertIn("暂时无法确认", unknown["summary"])
        self.assertEqual(unknown["images"], [])


if __name__ == "__main__":
    unittest.main()
