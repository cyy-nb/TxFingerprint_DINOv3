"""Aggregate per-condition results and render tables and figures.

Reads any result JSON that satisfies the shared contract, so it is independent of
which detector produced the numbers. Per-condition files can be merged, or a
single combined file can be rendered directly.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from txfpdinov3.channel_conditions import ordered_conditions, rician_k_db


def project_root() -> Path:
    """Locate the experiment repository from an env var or by walking upward."""
    override = os.environ.get("RFFI_PROJECT_ROOT")
    if override:
        return Path(override).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (
            parent / "scripts" / "tx_fingerprint"
        ).is_dir():
            return parent
    return Path.cwd().resolve()


ROOT = project_root()


def contracts_dir() -> Path:
    """Prefer the sibling contract skill; fall back to the project copy."""
    sibling = Path(__file__).resolve().parents[2] / "rf-fingerprint-contracts"
    if (sibling / "contracts.json").is_file():
        return sibling
    return ROOT / "skills" / "rf-fingerprint-contracts"


CONTRACTS = contracts_dir() / "contracts.json"
VALIDATE = contracts_dir() / "scripts" / "validate.py"


def resolve(path: Path) -> Path:
    """Send an absolute path through unchanged; anchor a relative one."""
    return path if path.is_absolute() else ROOT / path


def contract() -> dict:
    return json.loads(CONTRACTS.read_text(encoding="utf-8"))


def load_sources(paths: list[Path]) -> tuple[dict, dict]:
    data = contract()
    conditions: dict[str, dict] = {}
    protocols: list[dict] = []

    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        protocols.append(payload.get("protocol", {}))
        for condition, entry in payload["conditions"].items():
            if condition in conditions:
                raise SystemExit(f"condition {condition} supplied twice")
            conditions[condition] = entry

    try:
        data["conditions"] = ordered_conditions([*data["conditions"], *conditions])
    except ValueError as error:
        raise SystemExit(str(error)) from error
    for condition in conditions.keys() - data["condition_labels"].keys():
        value = rician_k_db(condition)
        label = str(value).removesuffix(".0")
        data["condition_labels"][condition] = f"莱斯 K={label} dB"

    profile = {}
    first = dict(protocols[0]) if protocols else {}
    for key in ("profile_id", "profile_sha256"):
        profile[key] = first.get(key)
    first.pop("conditions", None)
    for key in ("profile_id", "profile_sha256"):
        first.pop(key, None)
    for other in protocols[1:]:
        candidate = dict(other)
        candidate.pop("conditions", None)
        for key in ("profile_id", "profile_sha256"):
            candidate.pop(key, None)
        if candidate != first:
            raise SystemExit("protocols differ across inputs; refusing to merge")
    for key in ("profile_id", "profile_sha256"):
        values = {protocol.get(key) for protocol in protocols}
        if len(values) > 1:
            raise SystemExit(
                f"{key} differs across inputs; refusing to mix transmitter profiles"
            )

    combined = {
        "conditions": conditions,
        "protocol": {
            **first,
            **profile,
            "conditions": list(conditions),
            "source_files": [path.name for path in paths],
        },
    }
    return combined, data


def markdown(combined: dict, spec: dict) -> str:
    feature_labels = spec["feature_labels"]
    condition_labels = spec["condition_labels"]
    order = [c for c in spec["conditions"] if c in combined["conditions"]]
    source = combined["protocol"].get("sig53_source")
    source_lines = [
        f"基带来源为 Sig53 {source['sig53_release']}，调制为 `{source.get('modulation', 'qpsk')}`，"
        f"LMDB 为 `{source['sig53_lmdb_relpath']}`。",
        "[逐条溯源清单](../sig53_provenance.csv) · [数据集元数据](../dataset.json)",
    ] if source else []

    lines = [
        "# 发射机指纹检测结果",
        "",
        f"条件数：{len(order)}；每个条件覆盖 {len(spec['features'])} 种指纹。",
        f"发射机剖面：{combined['protocol'].get('profile_id') or 'legacy/unspecified'}。",
        *source_lines,
        "阈值为验证集负样本在目标虚警率下的分位点，测试集只评估一次。",
        "",
        "## 逐指纹指标",
        "",
        "| 信道 | 指纹 | AUC | PD | PFA | PD 计数 | PFA 计数 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for condition in order:
        entry = combined["conditions"][condition]
        for feature in spec["features"]:
            values = entry["features"][feature]
            lines.append(
                f"| {condition_labels.get(condition, condition)} "
                f"| {feature_labels.get(feature, feature)} "
                f"| {values['auc']:.4f} | {values['pd']:.4f} "
                f"| {values['pfa']:.4f} "
                f"| {values['pd_count'][0]}/{values['pd_count'][1]} "
                f"| {values['pfa_count'][0]}/{values['pfa_count'][1]} |"
            )

    lines += [
        "",
        "## 信道宏平均",
        "",
        "| 信道 | 宏平均 AUC | 宏平均 PD | 宏平均 PFA |",
        "| --- | ---: | ---: | ---: |",
    ]
    for condition in order:
        entry = combined["conditions"][condition]
        lines.append(
            f"| {condition_labels.get(condition, condition)} "
            f"| {entry['macro_auc']:.4f} | {entry['macro_pd']:.4f} "
            f"| {entry['macro_pfa']:.4f} |"
        )
    lines += [
        "",
        "## 指标折线图",
        "",
        "横轴为六种指纹，每条线代表一个实际覆盖的信道；三个子图分别展示 AUC、PD（检测率）和实测 PFA（虚警率）。",
        "纵轴统一为 0–1，折线仅连接离散指纹类别，不表示连续变化或插值。",
        "",
        "![各信道的 AUC、检测率和实测虚警率折线图](line_chart.png)",
    ]
    return "\n".join(lines) + "\n"


def heatmap(combined: dict, spec: dict, out: Path, metric: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    order = [c for c in spec["conditions"] if c in combined["conditions"]]
    matrix = np.asarray(
        [
            [combined["conditions"][c]["features"][f][metric] for f in spec["features"]]
            for c in order
        ]
    )
    figure, axis = plt.subplots(figsize=(10.0, 0.7 * len(order) + 1.8), dpi=180)
    image = axis.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    axis.set_xticks(range(len(spec["features"])))
    axis.set_xticklabels(
        [spec["feature_labels"][f] for f in spec["features"]], fontsize=9, rotation=20, ha="right"
    )
    axis.set_yticks(range(len(order)))
    axis.set_yticklabels([spec["condition_labels"][c] for c in order], fontsize=9)
    axis.set_title(f"{metric.upper()} by channel and fingerprint", fontsize=11)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color="black" if matrix[row, column] < 0.6 else "white",
            )
    figure.colorbar(image, ax=axis, label=metric.upper())
    figure.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    plt.close(figure)


def line_chart(combined: dict, spec: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    order = [condition for condition in spec["conditions"] if condition in combined["conditions"]]
    positions = np.arange(len(spec["features"]))
    colors = ("#31699f", "#77618e", "#c4822c", "#b65343", "#4d8b82")
    markers = ("o", "s", "^", "D", "P")
    figure, axes = plt.subplots(3, 1, figsize=(11.5, 12.5), dpi=180, sharex=True)
    figure.set_facecolor("#fafaf8")
    for axis, metric, label in zip(
        axes, ("auc", "pd", "pfa"), ("AUC", "PD（检测率）", "PFA（实测虚警率）")
    ):
        endpoints = [combined["conditions"][condition]["features"][spec["features"][-1]][metric] for condition in order]
        label_order = sorted(range(len(order)), key=lambda index: endpoints[index])
        label_heights = {}
        previous_height = -0.03
        for index in label_order:
            height = max(float(np.clip(endpoints[index], 0.04, 0.96)), previous_height + 0.065)
            label_heights[index] = height
            previous_height = height
        overflow = max(0.0, previous_height - 0.96)
        label_heights = {index: height - overflow for index, height in label_heights.items()}
        for condition in order:
            condition_index = spec["conditions"].index(condition)
            color = colors[condition_index % len(colors)]
            values = [combined["conditions"][condition]["features"][feature][metric] for feature in spec["features"]]
            axis.plot(
                positions,
                values,
                marker=markers[condition_index % len(markers)],
                markersize=6.5,
                linewidth=2.5,
                color=color,
                zorder=3,
                label=spec["condition_labels"][condition],
            )
            label_height = label_heights[order.index(condition)]
            annotation = axis.annotate(
                f"{values[-1]:.3f}",
                xy=(positions[-1], values[-1]),
                xytext=(positions[-1] + 0.23, label_height),
                color=color,
                fontsize=10,
                fontweight="bold",
                va="center",
                arrowprops={"arrowstyle": "-", "color": color, "alpha": 0.55, "linewidth": 0.8}
                if abs(label_height - values[-1]) > 0.015 else None,
            )
            annotation.set_gid("endpoint-label")
        if metric == "auc":
            baseline = axis.axhline(0.5, color="#a8adb5", linestyle="--", linewidth=1.1, zorder=1)
            baseline.set_gid("chance-reference")
            axis.text(0.01, 0.51, "chance = 0.5", transform=axis.get_yaxis_transform(), color="#9299a3", fontsize=9)
        axis.set_facecolor("white")
        axis.set_title(label, loc="left", fontsize=13, pad=12)
        axis.set_ylabel(label, fontsize=11, labelpad=10)
        axis.set_ylim(-0.03, 1.03)
        axis.set_xlim(-0.15, positions[-1] + 0.95)
        axis.set_yticks(np.linspace(0, 1, 6))
        axis.tick_params(axis="both", labelsize=10, labelbottom=True)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e3e7ec", linewidth=1)
        axis.spines[["top", "right"]].set_visible(False)
        for spine in ("left", "bottom"):
            axis.spines[spine].set_color("#252525")
            axis.spines[spine].set_linewidth(1.1)
    axes[-1].set_xticks(positions)
    axes[-1].set_xticklabels([spec["feature_labels"][feature] for feature in spec["features"]])
    axes[-1].set_xlabel("指纹类型（离散类别）", fontsize=11, labelpad=12)
    figure.suptitle("各信道指纹检测指标对比", fontsize=17, y=0.985)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=3, frameon=False, fontsize=10)
    figure.tight_layout(rect=(0.02, 0.075, 0.99, 0.96), h_pad=2.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="result JSON file(s)")
    parser.add_argument("--out-dir", default="results/skill_report")
    parser.add_argument("--metrics", default="auc,pd")
    parser.add_argument("--sig53-dataset-metadata", type=Path)
    args = parser.parse_args()

    combined, spec = load_sources([resolve(path) for path in args.inputs])
    if args.sig53_dataset_metadata:
        dataset_metadata = json.loads(resolve(args.sig53_dataset_metadata).read_text(encoding="utf-8"))
        combined["protocol"]["sig53_source"] = {
            **dataset_metadata["baseband_source"],
            "modulation": dataset_metadata.get("modulation", "qpsk"),
        }
        combined["protocol"]["sig53_provenance"] = dataset_metadata["provenance"]
    out_dir = resolve(Path(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    combined_path = out_dir / "combined.json"
    combined_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    markdown_path = out_dir / "report.md"
    markdown_path.write_text(markdown(combined, spec), encoding="utf-8")

    for metric in [m for m in args.metrics.split(",") if m]:
        heatmap(combined, spec, out_dir / f"{metric}_heatmap.png", metric)
    line_chart(combined, spec, out_dir / "line_chart.png")

    result = subprocess.run(
        [sys.executable, str(VALIDATE), "result", str(combined_path)]
    )
    if result.returncode != 0:
        raise SystemExit("combined result failed contract validation")

    print(f"wrote {markdown_path}")
    print(f"conditions: {', '.join(combined['conditions'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
