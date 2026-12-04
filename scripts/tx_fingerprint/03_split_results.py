"""Split formal fingerprint results into one file per input representation.

The formal run stores the fused result in one JSON and the two ablations in
another. This exporter writes a self-contained result set for each
representation, plus one comparison set, into a single directory:

* 03_results_fused/results.json / results.md / figures/
* 03_results_constellation_only/results.json / results.md / figures/
* 03_results_iq_only/results.json / results.md / figures/
* 03_results_comparison/comparison.json / comparison.md / comparison.csv

All percentages in CSV and Markdown are percentage points (98.9 means 98.9%).
Raw AUC/PD/PFA values remain fractions in JSON.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES = (
    "iq_amplitude",
    "iq_phase",
    "dc_offset",
    "cfo",
    "phase_noise",
    "nonlinear_amplifier",
)
FEATURE_LABELS = {
    "iq_amplitude": "IQ 幅度",
    "iq_phase": "IQ 相位",
    "dc_offset": "DC 偏置",
    "cfo": "CFO",
    "phase_noise": "相位噪声",
    "nonlinear_amplifier": "功放非线性",
}
CONDITIONS = ("awgn", "rician_k12", "rician_k6", "rician_k0", "rayleigh")
CONDITION_LABELS = {
    "awgn": "AWGN",
    "rician_k12": "莱斯 K=12 dB",
    "rician_k6": "莱斯 K=6 dB",
    "rician_k0": "莱斯 K=0 dB",
    "rayleigh": "瑞利",
}
REPRESENTATIONS = {
    "fused": {
        "source_key": "constellation_iq",
        "label": "融合：星座 + I + Q",
        "description": "一张 3 x 448 x 448 图，通道 0 星座密度、通道 1 原始 I、通道 2 原始 Q。",
    },
    "constellation_only": {
        "source_key": "constellation",
        "label": "仅星座图",
        "description": "只使用固定范围星座密度图；三个图像通道内容相同。",
    },
    "iq_only": {
        "source_key": "raw_iq",
        "label": "仅 I / Q",
        "description": "只使用原始 I/Q 平面；第三通道补零。",
    },
}


def _pct(value: float) -> str:
    return f"{100.0 * value:.1f}"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def _split_rows(dataset: dict) -> list[dict]:
    rows_per_scene = dataset["counts"]["captures"] // dataset["counts"]["scenes"]
    return [
        {
            "split": "train",
            "split_label": "训练集",
            "scenes": dataset["counts"]["train"] // rows_per_scene,
            "rows": dataset["counts"]["train"],
        },
        {
            "split": "validation",
            "split_label": "验证集",
            "scenes": dataset["counts"]["val"] // rows_per_scene,
            "rows": dataset["counts"]["val"],
        },
        {
            "split": "test",
            "split_label": "测试集",
            "scenes": dataset["counts"]["test"] // rows_per_scene,
            "rows": dataset["counts"]["test"],
        },
    ]


def _mean_auc(result: dict, feature: str) -> float:
    return sum(result[c][feature]["auc"] for c in CONDITIONS) / len(CONDITIONS)


def _result_rows(result: dict) -> list[dict]:
    rows = []
    for condition in CONDITIONS:
        for feature in FEATURES:
            item = result[condition][feature]
            power = item["power_only"]
            rows.append(
                {
                    "condition": condition,
                    "condition_label": CONDITION_LABELS[condition],
                    "feature": feature,
                    "feature_label": FEATURE_LABELS[feature],
                    "auc": f"{item['auc']:.4f}",
                    "threshold": f"{item['threshold']:.6f}",
                    "pd_pct": _pct(item["pd"]),
                    "pfa_pct": _pct(item["pfa"]),
                    "pd_ci95_low_pct": _pct(item["pd_ci95"][0]),
                    "pd_ci95_high_pct": _pct(item["pd_ci95"][1]),
                    "pfa_ci95_low_pct": _pct(item["pfa_ci95"][0]),
                    "pfa_ci95_high_pct": _pct(item["pfa_ci95"][1]),
                    "pd_hits": item["pd_count"][0],
                    "positives": item["pd_count"][1],
                    "false_alarms": item["pfa_count"][0],
                    "negatives": item["pfa_count"][1],
                    "val_pfa_pct": _pct(item["val_pfa"]),
                    "power_auc": f"{power['auc']:.4f}",
                    "power_pd_pct": _pct(power["pd"]),
                    "power_pfa_pct": _pct(power["pfa"]),
                }
            )
    return rows


def _power_rows(rows: list[dict]) -> list[dict]:
    return [
        {
            "condition": row["condition"],
            "condition_label": row["condition_label"],
            "feature": row["feature"],
            "feature_label": row["feature_label"],
            "dino_auc": row["auc"],
            "power_auc": row["power_auc"],
            "dino_pd_pct": row["pd_pct"],
            "power_pd_pct": row["power_pd_pct"],
            "power_pfa_pct": row["power_pfa_pct"],
        }
        for row in rows
    ]


def _mean_auc_rows(document: dict) -> list[dict]:
    return [
        {
            "feature": feature,
            "feature_label": FEATURE_LABELS[feature],
            "mean_auc": f"{document['mean_auc'][FEATURE_LABELS[feature]]:.4f}",
        }
        for feature in FEATURES
    ]


def _representation_document(
    key: str,
    source: dict,
    dataset: dict,
    target_pfa: float,
) -> tuple[dict, list[dict]]:
    spec = REPRESENTATIONS[key]
    result = source["representations"][spec["source_key"]]
    means = {feature: _mean_auc(result, feature) for feature in FEATURES}
    document = {
        "schema_version": 1,
        "representation": key,
        "source_representation": spec["source_key"],
        "label": spec["label"],
        "description": spec["description"],
        "data": "datasets/tx_fingerprint/formal_2048_600scene.h5",
        "image_size": source.get("image_size"),
        "target_pfa": target_pfa,
        "protocol": source.get("protocol"),
        "dataset_counts": dataset["counts"],
        "dataset_split": _split_rows(dataset),
        "mean_auc": {FEATURE_LABELS[f]: round(means[f], 6) for f in FEATURES},
        "results": result,
    }
    return document, _result_rows(result)


def _representation_markdown(
    key: str,
    document: dict,
    rows: list[dict],
) -> str:
    spec = REPRESENTATIONS[key]
    split = document["dataset_split"]
    lines = [
        f"# {spec['label']}",
        "",
        spec["description"],
        "",
        "## 数据与协议",
        "",
        "- 600 个独立 QPSK 场景，每场景 2048 点复 IQ，固定 10 dB SNR。",
        "- 五种信道：AWGN、瑞利、莱斯 K=0/6/12 dB。",
        f"- 目标虚警率：{100.0 * document['target_pfa']:.1f}%；阈值在验证集"
        "负样本上选择后冻结。",
        "- 检测任务是六种发射机指纹的存在性检测，不是设备分类。",
        "",
        "## 数据划分",
        "",
        "| 集合 | 场景数 | 记录数 |",
        "| --- | ---: | ---: |",
    ]
    for item in split:
        lines.append(
            f"| {item['split_label']} | {item['scenes']} | {item['rows']:,} |"
        )
    lines += [
        "",
        "场景与基础波形均不跨集合重叠；测试集不参与阈值或模型选择。",
        "",
        "## 测试集结果",
        "",
        "每个结果来自 90 个正样本和 90 个负样本。百分比为百分点。"
        "“功率 AUC/PD”是只看平均功率的对照。",
        "",
        "| 信道 | 指纹 | AUC | 检测率 PD | 测试 PFA | 命中/正样本 | 虚警/负样本 | 功率 AUC | 功率 PD |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['condition_label']} | {row['feature_label']} | "
            f"{row['auc']} | {row['pd_pct']}% | {row['pfa_pct']}% | "
            f"{row['pd_hits']}/{row['positives']} | "
            f"{row['false_alarms']}/{row['negatives']} | "
            f"{row['power_auc']} | {row['power_pd_pct']}% |"
        )

    lines += [
        "",
        "## 五种信道平均 AUC",
        "",
        "| 指纹 | 平均 AUC |",
        "| --- | ---: |",
    ]
    for feature in FEATURES:
        lines.append(
            f"| {FEATURE_LABELS[feature]} | {document['mean_auc'][FEATURE_LABELS[feature]]:.4f} |"
        )
    lines += [
        "",
        "## 注意",
        "",
        "- 验证集阈值迁移到测试集后，实际 PFA 不会精确等于目标值。",
        "- IQ 幅度的平均功率基线接近 AUC 1.0，这一项不能解释为幅度形状识别。",
        "- 本文件只描述单一输入表示，不与其他输入混合。",
        "",
    ]
    return "\n".join(lines)


def _comparison(
    documents: dict[str, dict],
) -> tuple[dict, list[dict]]:
    mean_rows = []
    for feature in FEATURES:
        values = {
            key: _mean_auc(
                documents[key]["results"],
                feature,
            )
            for key in REPRESENTATIONS
        }
        best_value = max(values.values())
        winners = [key for key in REPRESENTATIONS if values[key] >= best_value - 1e-12]
        best = winners[0]
        if len(winners) > 1:
            best_label = " / ".join(REPRESENTATIONS[key]["label"] for key in winners)
        else:
            best_label = REPRESENTATIONS[best]["label"]
        mean_rows.append(
            {
                "feature": feature,
                "feature_label": FEATURE_LABELS[feature],
                "fused_mean_auc": f"{values['fused']:.4f}",
                "constellation_mean_auc": f"{values['constellation_only']:.4f}",
                "iq_mean_auc": f"{values['iq_only']:.4f}",
                "best_representation": best,
                "best_label": best_label,
                "fused_minus_best": f"{values['fused'] - best_value:.4f}",
            }
        )

    condition_rows = []
    win_counts = {key: 0.0 for key in REPRESENTATIONS}
    tie_count = 0
    for condition in CONDITIONS:
        for feature in FEATURES:
            values = {
                key: documents[key]["results"][condition][feature]["auc"]
                for key in REPRESENTATIONS
            }
            best_value = max(values.values())
            winners = [
                key for key in REPRESENTATIONS if values[key] >= best_value - 1e-12
            ]
            best = winners[0]
            best_label = (
                "并列"
                if len(winners) > 1
                else REPRESENTATIONS[best]["label"]
            )
            if len(winners) > 1:
                tie_count += 1
                for key in winners:
                    win_counts[key] += 1.0 / len(winners)
            else:
                win_counts[best] += 1
            condition_rows.append(
                {
                    "condition": condition,
                    "condition_label": CONDITION_LABELS[condition],
                    "feature": feature,
                    "feature_label": FEATURE_LABELS[feature],
                    "fused_auc": f"{values['fused']:.4f}",
                    "constellation_auc": f"{values['constellation_only']:.4f}",
                    "iq_auc": f"{values['iq_only']:.4f}",
                    "fused_pd_pct": _pct(
                        documents["fused"]["results"][condition][feature]["pd"]
                    ),
                    "constellation_pd_pct": _pct(
                        documents["constellation_only"]["results"][condition][feature]["pd"]
                    ),
                    "iq_pd_pct": _pct(
                        documents["iq_only"]["results"][condition][feature]["pd"]
                    ),
                    "best_representation": best,
                    "best_label": best_label,
                    "ties": " / ".join(
                        REPRESENTATIONS[key]["label"] for key in winners
                    )
                    if len(winners) > 1
                    else "",
                }
            )

    comparison = {
        "schema_version": 1,
        "target_pfa": documents["fused"]["target_pfa"],
        "protocol": documents["fused"]["protocol"],
        "representations": {
            key: {
                "label": REPRESENTATIONS[key]["label"],
                "description": REPRESENTATIONS[key]["description"],
            }
            for key in REPRESENTATIONS
        },
        "mean_auc": mean_rows,
        "per_condition": condition_rows,
        "best_auc_win_counts": win_counts,
        "best_auc_ties": tie_count,
        "cell_count": len(condition_rows),
    }
    return comparison, condition_rows


def _comparison_markdown(
    comparison: dict,
    mean_rows: list[dict],
    condition_rows: list[dict],
) -> str:
    counts = comparison["best_auc_win_counts"]
    lines = [
        "# 三种输入表示对比",
        "",
        "融合、仅星座图、仅 I/Q 使用相同数据划分、相同冻结 DINOv3、相同阈值"
        "协议和相同测试集。比较指标为 AUC；PD 与 PFA 在单表示文件中列出。",
        "",
        "## 1. 五种信道平均 AUC",
        "",
        "| 指纹 | 融合 | 仅星座图 | 仅 I/Q | 最好 | 融合 - 最好 |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in mean_rows:
        lines.append(
            f"| {row['feature_label']} | {row['fused_mean_auc']} | "
            f"{row['constellation_mean_auc']} | {row['iq_mean_auc']} | "
            f"{row['best_label']} | {row['fused_minus_best']} |"
        )

    lines += [
        "",
        "## 2. 每种信道、每种指纹的 AUC",
        "",
        "| 信道 | 指纹 | 融合 | 仅星座图 | 仅 I/Q | 最好 |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in condition_rows:
        best_cell = row["best_label"]
        if row["ties"]:
            best_cell = f"并列：{row['ties']}"
        lines.append(
            f"| {row['condition_label']} | {row['feature_label']} | "
            f"{row['fused_auc']} | {row['constellation_auc']} | "
            f"{row['iq_auc']} | {best_cell} |"
        )

    total = comparison["cell_count"]
    lines += [
        "",
        "## 3. AUC 最优次数",
        "",
        "数值保留四位小数；仍完全相同的单元格按并列处理，并按并列均分计入。",
        "",
        "| 输入 | 最优次数 | 占全部单元格 |",
        "| --- | ---: | ---: |",
    ]
    for key in REPRESENTATIONS:
        count = counts[key]
        lines.append(
            f"| {REPRESENTATIONS[key]['label']} | {count:.1f} | "
            f"{100.0 * count / total:.1f}% |"
        )

    lines += [
        "",
        "## 4. 读法",
        "",
        "- 融合不是每项都最强：它把时间波形和星座结构放在同一张图里，"
        "适合需要同时保留两类线索的单一模型。",
        "- 仅星座图在幅度、CFO 和功放非线性上通常更强，但这些结果不能"
        "单独解释为纯形状识别，幅度项仍有平均功率捷径。",
        "- 仅 I/Q 在相位噪声上更有优势，说明时间波形的细微变化仍包含信息。",
        "- 表中所有比较都来自同一测试集，而不是不同随机种子或不同划分。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        default="results/tx_fingerprint/03_results_comparison/source/formal_original.json",
    )
    parser.add_argument(
        "--ablation",
        default="results/tx_fingerprint/03_results_comparison/source/ablation_original.json",
    )
    parser.add_argument(
        "--dataset", default="datasets/tx_fingerprint/formal_2048_600scene.json"
    )
    parser.add_argument("--out-dir", default="results/tx_fingerprint")
    args = parser.parse_args()

    main_payload = json.loads(Path(args.results).read_text(encoding="utf-8"))
    ablation_payload = json.loads(Path(args.ablation).read_text(encoding="utf-8"))
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = {
        "fused": main_payload,
        "constellation_only": ablation_payload,
        "iq_only": ablation_payload,
    }
    archive_dir = out_dir / "03_results_comparison" / "source"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for filename, payload in (
        ("formal_original.json", main_payload),
        ("ablation_original.json", ablation_payload),
    ):
        archived_payload = copy.deepcopy(payload)
        archived_payload["data"] = "datasets/tx_fingerprint/formal_2048_600scene.h5"
        archive = archive_dir / filename
        archive.write_text(
            json.dumps(archived_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"wrote {archive}")

    documents = {}
    for key, source in sources.items():
        rep_dir = out_dir / f"03_results_{key}"
        rep_dir.mkdir(parents=True, exist_ok=True)
        document, rows = _representation_document(
            key, source, dataset, float(main_payload["target_pfa"])
        )
        documents[key] = document
        json_path = rep_dir / "results.json"
        json_path.write_text(
            json.dumps(document, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"wrote {json_path}")
        _write_csv(
            rep_dir / "tables" / "detection_metrics.csv",
            list(rows[0]),
            rows,
        )
        power_rows = _power_rows(rows)
        _write_csv(
            rep_dir / "tables" / "power_control.csv",
            list(power_rows[0]),
            power_rows,
        )
        mean_rows = _mean_auc_rows(document)
        _write_csv(
            rep_dir / "tables" / "mean_auc.csv",
            list(mean_rows[0]),
            mean_rows,
        )
        split_rows = document["dataset_split"]
        _write_csv(
            rep_dir / "tables" / "dataset_split.csv",
            list(split_rows[0]),
            split_rows,
        )
        md_path = rep_dir / "results.md"
        md_path.write_text(
            _representation_markdown(key, document, rows),
            encoding="utf-8",
        )
        print(f"wrote {md_path}")
        readme = [
            f"# {REPRESENTATIONS[key]['label']}",
            "",
            REPRESENTATIONS[key]["description"],
            "",
            "| 文件 | 内容 |",
            "| --- | --- |",
            "| `results.json` | 该输入的完整指标与数据划分 |",
            "| `results.md` | 可阅读的完整结果表 |",
            "| `tables/detection_metrics.csv` | AUC、PD、PFA、置信区间与命中数 |",
            "| `figures/` | 热图、柱状图、信道趋势与功率对照图 |",
            "",
            "`tables/power_control.csv` 是与平均功率基线的对照；"
            "`tables/mean_auc.csv` 是六种指纹的五信道平均 AUC。"
            "数据划分统一见 `../03_results_shared/README.md` 和"
            " `../03_results_comparison/summary_tables.md`。",
            "",
        ]
        readme_path = rep_dir / "README.md"
        readme_path.write_text("\n".join(readme), encoding="utf-8")
        print(f"wrote {readme_path}")

    comparison, condition_rows = _comparison(documents)
    comparison_dir = out_dir / "03_results_comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    comparison_json = comparison_dir / "comparison.json"
    comparison_json.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {comparison_json}")
    _write_csv(
        comparison_dir / "comparison.csv",
        list(condition_rows[0]),
        condition_rows,
    )
    _write_csv(
        comparison_dir / "mean_auc.csv",
        list(comparison["mean_auc"][0]),
        comparison["mean_auc"],
    )
    comparison_md = comparison_dir / "comparison.md"
    comparison_md.write_text(
        _comparison_markdown(comparison, comparison["mean_auc"], condition_rows),
        encoding="utf-8",
    )
    print(f"wrote {comparison_md}")

    readme = [
        "# 正式实验结果",
        "",
        "本目录只包含单发射机指纹存在性检测的正式结果。"
        "数值来自同一数据划分、同一冻结 DINOv3 和同一测试集。",
        "",
        "| 顺序 | 目录 | 内容 |",
        "| ---: | --- | --- |",
        "| 1 | `03_results_fused/` | 主实验：一张三通道图，星座密度 + 原始 I + 原始 Q |",
        "| 2 | `03_results_constellation_only/` | 消融：只使用星座密度图 |",
        "| 3 | `03_results_iq_only/` | 消融：只使用原始 I/Q 平面 |",
        "| 4 | `03_results_comparison/` | 三种输入的横向对照、完整汇总表和原始冻结 JSON |",
        "| 5 | `03_results_scene_variants/` | 场景 0 的五种信道 x 七种检测组合视觉检查 |",
        "| 6 | `03_results_shared/` | 数据划分、波形、输入样例等共用图 |",
        "| 7 | `05_report/` | 中文技术报告（DOCX 与 PDF） |",
        "",
        "`datasets/tx_fingerprint/` 是实验输入；本目录是输出。"
        "主输入是一张 `3 x 448 x 448` 图，不是三张图分别输入。",
        "",
        "建议阅读顺序：先看 `05_report/技术报告.pdf` 了解问题、方法和结论；"
        "再看 `03_results_comparison/comparison.md` 与 `summary_tables.md` 核对"
        "主结果；最后按需进入三个输入目录和图表。",
        "",
        "每个输入目录只保留一份检测表 `tables/detection_metrics.csv`，"
        "另附功率对照和平均 AUC。原始权威结果在"
        " `03_results_comparison/source/`，可按 `03_split_results.py` 重建"
        "全部派生文件。",
        "",
        "JSON 保留原始比例值（0 到 1）；CSV 和 Markdown 使用百分比点。",
        "",
        "重建命令：",
        "",
        "```powershell",
        '$env:PYTHONPATH = "$PWD\\src"',
        "python scripts\\tx_fingerprint\\03_split_results.py",
        "python scripts\\tx_fingerprint\\04_export_tables.py",
        "python scripts\\tx_fingerprint\\05_visualize_results.py",
        "```",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"wrote {out_dir / 'README.md'}")


if __name__ == "__main__":
    main()
