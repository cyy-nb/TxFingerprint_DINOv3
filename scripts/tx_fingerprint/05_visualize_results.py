"""Visualize formal data, fused inputs, and detection results.

The script reads only the retained formal dataset, formal feature caches, and
formal result JSON. It writes:

* dataset_split.png: scene/record counts and leakage checks;
* sample_inputs.png: constellation and raw-I/Q source panels;
* waveform_constellation.png: time-domain I/Q and constellation views;
* results_heatmaps.png: AUC and PD heatmaps by channel and fingerprint;
* results_bars.png: grouped AUC bars with confidence intervals on PD;
* results_trends.png: channel trend lines by fingerprint;
* results_power_control.png: fused DINOv3 AUC versus the mean-power shortcut;
* results_ablation.png: fused input versus the two single-source inputs.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("NUMBA_CACHE_DIR", str(_PROJECT_ROOT / "work" / "cache" / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(_PROJECT_ROOT / "work" / "cache" / "matplotlib"))

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from txfpdinov3.data.tx_fp_images import make_tx_fp_images

FEATURES = (
    "iq_amplitude",
    "iq_phase",
    "dc_offset",
    "cfo",
    "phase_noise",
    "nonlinear_amplifier",
)
FEATURE_LABELS = (
    "IQ 幅度",
    "IQ 相位",
    "DC 偏置",
    "CFO",
    "相位噪声",
    "功放非线性",
)
CONDITIONS = ("awgn", "rician_k12", "rician_k6", "rician_k0", "rayleigh")
CONDITION_LABELS = (
    "AWGN",
    "莱斯 K=12 dB",
    "莱斯 K=6 dB",
    "莱斯 K=0 dB",
    "瑞利",
)
SPLIT_NAMES = ("训练集", "验证集", "测试集")
SPLIT_COLORS = ("#4C78A8", "#F2A541", "#D1495B")
CONDITION_COLORS = ("#2A9D8F", "#457B9D", "#7B6D8D", "#D08770", "#B23A48")
FEATURE_COLORS = (
    "#2A9D8F",
    "#E76F51",
    "#457B9D",
    "#6A4C93",
    "#8AB17D",
    "#B56576",
)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CFCFCF",
            "axes.linewidth": 0.7,
            "grid.color": "#E6E6E6",
            "grid.linewidth": 0.6,
            "savefig.facecolor": "white",
            "savefig.dpi": 180,
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"wrote {path}")


def _decode_strings(values: np.ndarray) -> np.ndarray:
    return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in values])


def load_dataset(path: Path) -> dict[str, np.ndarray]:
    """Load labels and split metadata only; IQ is read on demand."""
    with h5py.File(path, "r") as handle:
        return {
            "scene": handle["scene_id"][:].astype(np.int32),
            "base": handle["base_id"][:].astype(np.int32),
            "split": handle["split"][:].astype(np.int8),
            "condition": _decode_strings(handle["condition"][:]),
            "variant": _decode_strings(handle["variant"][:]),
        }


def read_iq(path: Path, indices: list[int]) -> np.ndarray:
    """Read only the requested captures from the HDF5 dataset."""
    rows = np.asarray(indices, dtype=np.int64)
    with h5py.File(path, "r") as handle:
        return np.asarray(handle["iq"][rows], dtype=np.complex64)


def dataset_overview(
    data: dict[str, np.ndarray], path: Path, output: Path
) -> None:
    """Show counts and prove scenes and base waveforms stay within one split."""
    split_counts = [int(np.sum(data["split"] == i)) for i in range(3)]
    scene_counts = [len(np.unique(data["scene"][data["split"] == i])) for i in range(3)]
    base_counts = [len(np.unique(data["base"][data["split"] == i])) for i in range(3)]
    scene_sets = [set(np.unique(data["scene"][data["split"] == i])) for i in range(3)]
    base_sets = [set(np.unique(data["base"][data["split"] == i])) for i in range(3)]
    overlaps = [
        len(scene_sets[i] & scene_sets[j])
        for i in range(3)
        for j in range(i + 1, 3)
    ]
    base_overlaps = [
        len(base_sets[i] & base_sets[j])
        for i in range(3)
        for j in range(i + 1, 3)
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13.2, 4.6),
        gridspec_kw={"width_ratios": [1.5, 1, 1]},
        constrained_layout=True,
    )
    x = np.arange(3)
    width = 0.36
    axes[0].bar(
        x - width / 2, scene_counts, width, color=SPLIT_COLORS, label="独立场景"
    )
    axes[0].bar(
        x + width / 2, base_counts, width, color="#A7A7A7", label="基础波形"
    )
    axes[0].set_xticks(x, SPLIT_NAMES)
    axes[0].set_title("按场景划分（共 600 个）")
    axes[0].set_ylabel("数量")
    axes[0].grid(axis="y", alpha=0.8)
    axes[0].legend(frameon=False)
    for i, value in enumerate(scene_counts):
        axes[0].text(
            i - width / 2, value + 6, str(value), ha="center", va="bottom", fontsize=8
        )

    axes[1].bar(x, split_counts, color=SPLIT_COLORS, width=0.58)
    axes[1].set_xticks(x, SPLIT_NAMES)
    axes[1].set_title(f"采集记录数（共 {len(data['split']):,} 条）")
    axes[1].set_ylabel("记录数")
    axes[1].grid(axis="y", alpha=0.8)
    for i, value in enumerate(split_counts):
        axes[1].text(i, value + 600, f"{value:,}", ha="center", va="bottom", fontsize=8)

    axes[2].axis("off")
    lines = [
        "泄漏检查",
        "",
        f"场景重叠：{overlaps[0]} / {overlaps[1]} / {overlaps[2]}",
        f"波形重叠：{base_overlaps[0]} / {base_overlaps[1]} / {base_overlaps[2]}",
        "",
        "每个场景包含：",
        "5 种信道 x 7 种指纹组合",
        "= 35 条记录",
        "",
        "检测配对：",
        "同场景 all_on 对 without_X",
    ]
    axes[2].text(
        0.02,
        0.98,
        "\n".join(lines),
        va="top",
        ha="left",
        family="Microsoft YaHei",
        fontsize=9,
        linespacing=1.45,
        color="#243447",
    )
    fig.suptitle(
        "正式数据集：按基础波形分组，不是逐行随机切分",
        x=0.04,
        y=1.05,
        ha="left",
        fontsize=13,
        weight="bold",
    )
    fig.supxlabel(
        f"数据文件：{path.as_posix()}  |  场景与基础波形重叠均为 0，测试集没有见过的波形",
        fontsize=7.5,
        color="#666666",
    )
    _save(fig, output)


def _pick_scene(
    data: dict[str, np.ndarray],
    split: int,
    feature: str,
    condition: str = "awgn",
) -> tuple[int, int]:
    scene = int(np.unique(data["scene"][data["split"] == split])[0])
    positive = np.nonzero(
        (data["scene"] == scene)
        & (data["split"] == split)
        & (data["condition"] == condition)
        & (data["variant"] == "all_on")
    )[0]
    negative = np.nonzero(
        (data["scene"] == scene)
        & (data["split"] == split)
        & (data["condition"] == condition)
        & (data["variant"] == f"without_{feature}")
    )[0]
    return int(positive[0]), int(negative[0])


def sample_comparison(
    data: dict[str, np.ndarray],
    data_path: Path,
    output: Path,
    feature: str = "cfo",
    split: int = 0,
) -> None:
    """Show the two source panels and the exact fused input sent to DINOv3."""
    positive, negative = _pick_scene(data, split, feature)
    iq = torch.from_numpy(read_iq(data_path, [positive, negative]))
    with torch.no_grad():
        fused = make_tx_fp_images(iq, "constellation_iq", image_size=448).cpu()

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.9), constrained_layout=True)
    rows = ("指纹开启：all_on", "指纹关闭：without_cfo")
    for row, title in enumerate(rows):
        image = fused[row].numpy()
        axes[row, 0].imshow(image[0], cmap="magma", vmin=0, vmax=1)
        axes[row, 0].set_title("通道 0：星座密度", fontsize=9)
        axes[row, 1].imshow(image[1], cmap="RdBu_r", vmin=0, vmax=1)
        axes[row, 1].set_title("通道 1：原始 I", fontsize=9)
        axes[row, 2].imshow(image[2], cmap="RdBu_r", vmin=0, vmax=1)
        axes[row, 2].set_title("通道 2：原始 Q", fontsize=9)
        for axis in axes[row]:
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_facecolor("#FFFFFF")
        axes[row, 0].set_ylabel(title, fontsize=10, labelpad=12)
    fig.suptitle(
        "一张三通道图送入 DINOv3，三个通道拼在同一次前向里",
        fontsize=14,
        weight="bold",
        x=0.04,
        ha="left",
    )
    fig.supxlabel(
        f"{SPLIT_NAMES[split]}  |  场景 {int(data['scene'][positive])}  |  AWGN  |  融合张量 {tuple(fused.shape[1:])}",
        fontsize=8,
        color="#666666",
    )
    _save(fig, output)


def source_panels(
    data: dict[str, np.ndarray],
    data_path: Path,
    output: Path,
    feature: str = "cfo",
    split: int = 2,
) -> None:
    """Contrast raw I/Q, constellation-only, and the fused input side by side."""
    positive, negative = _pick_scene(data, split, feature)
    iq = torch.from_numpy(read_iq(data_path, [positive, negative]))
    with torch.no_grad():
        raw = make_tx_fp_images(iq, "raw_iq", image_size=448).cpu()
        constellation = make_tx_fp_images(iq, "constellation", image_size=448).cpu()
        fused = make_tx_fp_images(iq, "constellation_iq", image_size=448).cpu()

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), constrained_layout=True)
    labels = ("原始 I 平面", "仅星座图", "融合通道 0", "融合通道 1 + 2")
    for row, name in enumerate(("all_on", "without_cfo")):
        axes[row, 0].imshow(raw[row, 0], cmap="RdBu_r", vmin=0, vmax=1)
        axes[row, 1].imshow(constellation[row, 0], cmap="magma", vmin=0, vmax=1)
        axes[row, 2].imshow(fused[row, 0], cmap="magma", vmin=0, vmax=1)
        raw_pair = fused[row, 1:].permute(1, 2, 0).numpy()
        axes[row, 3].imshow(
            np.dstack([raw_pair, np.zeros_like(raw_pair[..., :1])])
        )
        for col, axis in enumerate(axes[row]):
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(labels[col], fontsize=9)
        axes[row, 0].set_ylabel(name, fontsize=10, labelpad=12)
    fig.suptitle(
        "三种输入表示的直观对比", fontsize=14, weight="bold", x=0.04, ha="left"
    )
    fig.supxlabel(
        "正式实验使用融合图；左边两列只用来解释消融对照。",
        fontsize=8,
        color="#666666",
    )
    _save(fig, output)


def result_matrices(
    payload: dict,
    output: Path,
    representation: str = "constellation_iq",
    title: str = "正式融合输入：各信道、各指纹的检测效果",
    source_file: str | None = None,
) -> None:
    """AUC and PD heatmaps, keeping one cell per channel and fingerprint."""
    results = payload["representations"][representation]
    pd_hits = np.array(
        [[results[c][f]["pd_count"][0] for f in FEATURES] for c in CONDITIONS]
    )
    positives = np.array(
        [[results[c][f]["pd_count"][1] for f in FEATURES] for c in CONDITIONS]
    )
    auc = np.array([[results[c][f]["auc"] for f in FEATURES] for c in CONDITIONS])
    pd = np.array([[results[c][f]["pd"] for f in FEATURES] for c in CONDITIONS])
    cmap = LinearSegmentedColormap.from_list(
        "teal_amber", ["#F4F1EA", "#71A8A0", "#1D5C63"]
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8), constrained_layout=True)
    for axis, values, label, vmin in (
        (axes[0], auc, "AUC", 0.5),
        (axes[1], pd, "检测率 PD（虚警率 5%）", 0.0),
    ):
        image = axis.imshow(values, cmap=cmap, vmin=vmin, vmax=1.0, aspect="auto")
        axis.set_xticks(
            np.arange(len(FEATURES)), FEATURE_LABELS, rotation=24, ha="right"
        )
        axis.set_yticks(np.arange(len(CONDITIONS)), CONDITION_LABELS)
        axis.set_title(label)
        for row in range(values.shape[0]):
            for col in range(values.shape[1]):
                value = values[row, col]
                color = "white" if value > 0.72 else "#243447"
                if "检测率" in label:
                    value_text = (
                        f"{value:.2f}\n"
                        f"{pd_hits[row, col]}/{positives[row, col]}"
                    )
                else:
                    value_text = f"{value:.2f}"
                axis.text(
                    col,
                    row,
                    value_text,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=7.8,
                    linespacing=1.15,
                )
    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    fig.suptitle(
        title,
        fontsize=14,
        weight="bold",
        x=0.02,
        ha="left",
    )
    source_note = f"数据来源：{source_file}" if source_file else "数据来源：正式结果 JSON"
    fig.supxlabel(
        "检测率格：上方为 PD，下方为命中正样本数 / 90；每格另用 90 个负样本"
        f"测虚警率。\n{source_note}",
        fontsize=7.5,
        color="#666666",
    )
    _save(fig, output)


def result_bars(
    payload: dict,
    output: Path,
    representation: str = "constellation_iq",
    title: str = "融合输入 AUC；圆点为检测率及其 95% 置信区间",
) -> None:
    """AUC group bars with Wilson intervals drawn on the PD values."""
    results = payload["representations"][representation]
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.7), constrained_layout=True)
    for axis, feature, label in zip(axes.flat, FEATURES, FEATURE_LABELS):
        auc = [results[c][feature]["auc"] for c in CONDITIONS]
        low = np.clip(
            [
                results[c][feature]["pd"] - results[c][feature]["pd_ci95"][0]
                for c in CONDITIONS
            ],
            0.0,
            None,
        )
        high = np.clip(
            [
                results[c][feature]["pd_ci95"][1] - results[c][feature]["pd"]
                for c in CONDITIONS
            ],
            0.0,
            None,
        )
        pd = [results[c][feature]["pd"] for c in CONDITIONS]
        x = np.arange(len(CONDITIONS))
        bars = axis.bar(x, auc, color=CONDITION_COLORS, width=0.7)
        axis.errorbar(
            x,
            pd,
            yerr=np.array([low, high]),
            fmt="o",
            color="#243447",
            ms=4,
            capsize=3,
            lw=1.2,
        )
        axis.axhline(0.5, color="#8E8E8E", lw=1, ls="--")
        axis.set_ylim(0, 1.05)
        axis.set_xticks(x, CONDITION_LABELS, rotation=25, ha="right")
        axis.set_title(label)
        axis.set_ylabel("AUC" if feature == FEATURES[0] else "")
        axis.grid(axis="y", alpha=0.7)
        for bar, value in zip(bars, auc):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    fig.suptitle(
        title,
        fontsize=14,
        weight="bold",
        x=0.02,
        ha="left",
    )
    fig.supxlabel(
        "柱：AUC（0.5 相当于随机猜）；点：虚警率控制在约 5% 时的检测率。",
        fontsize=7.5,
        color="#666666",
    )
    _save(fig, output)


def result_trends(
    payload: dict,
    output: Path,
    representation: str = "constellation_iq",
    title: str = "信道趋势：从莱斯 K=12 到瑞利",
) -> None:
    """Line view for the K-dependent trend, one line per fingerprint."""
    results = payload["representations"][representation]
    x = np.arange(len(CONDITIONS))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)
    for axis, metric, label in (
        (axes[0], "auc", "AUC"),
        (axes[1], "pd", "检测率 PD（虚警率 5%）"),
    ):
        for color, feature, feature_label in zip(FEATURE_COLORS, FEATURES, FEATURE_LABELS):
            values = [results[c][feature][metric] for c in CONDITIONS]
            axis.plot(x, values, marker="o", color=color, lw=1.8, ms=5, label=feature_label)
        axis.set_xticks(x, CONDITION_LABELS, rotation=24, ha="right")
        axis.set_ylim(0, 1.04)
        axis.set_ylabel(label)
        axis.set_title(f"{label}随信道变化")
        axis.grid(axis="y", alpha=0.7)
        if metric == "auc":
            axis.axhline(0.5, color="#8E8E8E", ls="--", lw=1)
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(
        title,
        fontsize=14,
        weight="bold",
        x=0.02,
        ha="left",
    )
    fig.supxlabel(
        "横轴按视线分量由强到弱排列；AWGN 作为无衰落的理想上界。",
        fontsize=7.5,
        color="#666666",
    )
    _save(fig, output)


def power_control(
    payload: dict,
    output: Path,
    representation: str = "constellation_iq",
    title: str = "捷径检查：融合模型与“只看平均功率”的基线",
) -> None:
    """Show whether detection is just a mean-power shortcut."""
    results = payload["representations"][representation]
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.2), constrained_layout=True)
    for axis, feature, label in zip(axes.flat, FEATURES, FEATURE_LABELS):
        auc = [results[c][feature]["auc"] for c in CONDITIONS]
        power = [results[c][feature]["power_only"]["auc"] for c in CONDITIONS]
        x = np.arange(len(CONDITIONS))
        axis.plot(
            x, auc, marker="o", color="#1D5C63", lw=1.8, ms=5, label="DINOv3"
        )
        axis.plot(
            x,
            power,
            marker="s",
            color="#D1495B",
            lw=1.5,
            ms=4,
            label="仅平均功率",
        )
        axis.set_xticks(x, CONDITION_LABELS, rotation=26, ha="right")
        axis.set_ylim(0.4, 1.03)
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.7)
        if feature == FEATURES[0]:
            axis.legend(frameon=False, loc="lower left")
    fig.suptitle(
        title,
        fontsize=14,
        weight="bold",
        x=0.02,
        ha="left",
    )
    fig.supxlabel(
        "两条线接近时，DINOv3 的成绩可能只来自功率差异；分开才说明学到了更多结构信息。",
        fontsize=7.5,
        color="#666666",
    )
    _save(fig, output)


REPRESENTATION_SPECS = {
    "fused": {
        "key": "constellation_iq",
        "folder": "fused",
        "label": "融合：星座 + I + Q",
        "short": "融合输入",
    },
    "constellation_only": {
        "key": "constellation",
        "folder": "constellation_only",
        "label": "仅星座图",
        "short": "仅星座图",
    },
    "iq_only": {
        "key": "raw_iq",
        "folder": "iq_only",
        "label": "仅 I / Q",
        "short": "仅 I / Q",
    },
}


def representation_figures(
    payload: dict,
    name: str,
    output_dir: Path,
) -> None:
    """Render the four detection views for one input representation."""
    spec = REPRESENTATION_SPECS[name]
    output_dir.mkdir(parents=True, exist_ok=True)
    result_matrices(
        payload,
        output_dir / "results_heatmaps.png",
        spec["key"],
        f"{spec['label']}：各信道、各指纹的检测效果",
        "results.json",
    )
    result_bars(
        payload,
        output_dir / "results_bars.png",
        spec["key"],
        f"{spec['label']}：AUC 与检测率置信区间",
    )
    result_trends(
        payload,
        output_dir / "results_trends.png",
        spec["key"],
        f"{spec['short']}：信道趋势",
    )
    power_control(
        payload,
        output_dir / "results_power_control.png",
        spec["key"],
        f"{spec['short']}：与“只看平均功率”的对照",
    )
    index = [
        f"# {spec['label']} 图表",
        "",
        f"结果数据：`../{name}/results.json`，表格：`../{name}/tables/`。",
        "",
        "图表：",
        "",
        "- `results_heatmaps.png`：五种信道 x 六种指纹的 AUC 和检测率。",
        "- `results_bars.png`：分组 AUC 与检测率 95% 置信区间。",
        "- `results_trends.png`：从 AWGN 到瑞利信道的折线趋势。",
        "- `results_power_control.png`：DINOv3 与平均功率基线的对照。",
        "",
    ]
    (output_dir / "README.md").write_text("\n".join(index), encoding="utf-8")
    print(f"wrote {output_dir / 'README.md'}")


def ablation_summary(payload: dict, output: Path) -> None:
    """Compare the fused input with its two single-source ablations."""
    representations = (
        ("constellation_iq", "融合：星座 + I + Q", "#1D5C63"),
        ("raw_iq", "仅 I / Q", "#D08770"),
        ("constellation", "仅星座图", "#6A4C93"),
    )
    missing = [key for key, _, _ in representations if key not in payload["representations"]]
    if missing:
        print(f"skip ablation figure; missing {missing}")
        return

    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.6), constrained_layout=True)
    x = np.arange(len(CONDITIONS))
    for axis, feature, label in zip(axes.flat, FEATURES, FEATURE_LABELS):
        for key, name, color in representations:
            values = [
                payload["representations"][key][c][feature]["auc"] for c in CONDITIONS
            ]
            axis.plot(
                x,
                values,
                marker="o",
                color=color,
                lw=1.8,
                ms=5,
                label=name,
            )
        axis.axhline(0.5, color="#8E8E8E", lw=1, ls="--")
        axis.set_xticks(x, CONDITION_LABELS, rotation=26, ha="right")
        axis.set_ylim(0.4, 1.03)
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.7)
        if feature == FEATURES[0]:
            axis.set_ylabel("AUC")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
        ncol=3,
        fontsize=9,
    )
    fig.suptitle(
        "消融：一张融合图与两路单来源输入的 AUC 对比",
        fontsize=14,
        weight="bold",
        x=0.02,
        ha="left",
    )
    fig.supxlabel(
        "三张图的结构完全相同，唯一变化是送进 DINOv3 的通道内容。",
        fontsize=7.5,
        color="#666666",
        y=-0.065,
    )
    _save(fig, output)


def waveform_panels(
    data: dict[str, np.ndarray], data_path: Path, output: Path
) -> None:
    """Show the same capture as time-domain I/Q and a constellation scatter."""
    positive, negative = _pick_scene(data, 0, "cfo")
    captures = read_iq(data_path, [positive, negative])
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 7.0), constrained_layout=True)
    for row, name in enumerate(("指纹开启 all_on", "指纹关闭 without_cfo")):
        z = captures[row]
        t = np.arange(z.size)
        axes[row, 0].plot(t, z.real, color="#2A6F97", lw=0.9, label="I")
        axes[row, 0].plot(t, z.imag, color="#E07A5F", lw=0.9, alpha=0.85, label="Q")
        axes[row, 0].set_xlim(0, 320)
        axes[row, 0].set_title("前 320 个采样的时域波形")
        axes[row, 0].set_xlabel("采样点")
        axes[row, 0].set_ylabel("幅度")
        axes[row, 0].grid(alpha=0.35)
        axes[row, 0].legend(frameon=False, fontsize=8, ncol=2)

        axes[row, 1].scatter(
            z.real, z.imag, s=5, alpha=0.35, color="#4A6FA5", edgecolors="none"
        )
        axes[row, 1].set_xlim(-1.5, 1.5)
        axes[row, 1].set_ylim(-1.5, 1.5)
        axes[row, 1].set_aspect("equal")
        axes[row, 1].set_title("星座散点（固定范围 [-1.5, 1.5]）")
        axes[row, 1].set_xlabel("I")
        axes[row, 1].set_ylabel("Q")
        axes[row, 1].grid(alpha=0.35)

        axes[row, 2].hist2d(
            z.real,
            z.imag,
            bins=96,
            range=((-1.5, 1.5), (-1.5, 1.5)),
            cmap="magma",
        )
        axes[row, 2].set_xlim(-1.5, 1.5)
        axes[row, 2].set_ylim(-1.5, 1.5)
        axes[row, 2].set_aspect("equal")
        axes[row, 2].set_title("星座密度（实际送入通道 0）")
        axes[row, 2].set_xlabel("I")
        axes[row, 2].set_ylabel("Q")
        axes[row, 0].text(
            -0.2,
            1.02,
            name,
            transform=axes[row, 0].transAxes,
            ha="right",
            va="bottom",
            fontsize=10,
            weight="bold",
        )
    fig.suptitle(
        "同一条 2048 点 IQ 记录的三种读法",
        fontsize=14,
        weight="bold",
        x=0.02,
        ha="left",
    )
    fig.supxlabel(
        "左：时间顺序；中：丢掉时间顺序的复数平面；右：做成的密度图，也就是三通道融合图的第一个通道。",
        fontsize=7.5,
        color="#666666",
    )
    _save(fig, output)


def write_index(
    payload: dict,
    data: dict[str, np.ndarray],
    output: Path,
    representation: str = "constellation_iq",
) -> None:
    """A compact human-readable index beside the plots."""
    counts = [int(np.sum(data["split"] == i)) for i in range(3)]
    lines = [
        "# 正式实验图表",
        "",
        "主输入：一张 3 x 448 x 448 的融合图，通道 0 星座密度、通道 1 原始 I、通道 2 原始 Q。",
        "",
        "- 场景划分：600 个场景 = 420 训练 / 90 验证 / 90 测试。",
        f"- 记录划分：{counts[0]:,} / {counts[1]:,} / {counts[2]:,}；每场景 5 信道 x 7 指纹组合。",
        "- 场景和 `base_id` 不跨集合共享；测试集不参与阈值或模型选择。",
        "- 每个指纹的检测正样本是 `all_on`，负样本是同场景 `without_X`。",
        f"- 主表示：`{representation}`；`raw_iq` 和 `constellation` 只作为消融对照。",
        "",
        "图表：",
        "",
        "- `dataset_split.png`：场景/记录数量与泄漏检查。",
        "- `waveform_constellation.png`：同一条记录的时域波形、星座散点和密度图。",
        "- `source_panels.png`：原始 I、星座图、融合三通道的直观对比。",
        "- `sample_inputs.png`：指纹开/关时实际送入 DINOv3 的三通道图。",
        "- `results_heatmaps.png`：AUC 和 PD 热图。",
        "- `results_bars.png`：分组 AUC 与 PD 置信区间。",
        "- `results_trends.png`：从 AWGN 到 Rayleigh 的折线趋势。",
        "- `results_power_control.png`：融合模型与纯功率基线对照。",
        "- `results_ablation.png`：融合输入与仅 I/Q、仅星座图的消融对比。",
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", default="datasets/tx_fingerprint/formal_2048_600scene.h5"
    )
    parser.add_argument("--results-dir", default="results/tx_fingerprint")
    parser.add_argument("--figures", default="results/tx_fingerprint")
    parser.add_argument("--representation", default="constellation_iq")
    parser.add_argument(
        "--only",
        choices=("all", "fused", "constellation_only", "iq_only", "shared"),
        default="all",
    )
    args = parser.parse_args()

    _style()
    data_path = Path(args.data)
    data = load_dataset(data_path)
    results_dir = Path(args.results_dir)
    output_root = Path(args.figures)
    output_root.mkdir(parents=True, exist_ok=True)

    payloads = {}
    for name, spec in REPRESENTATION_SPECS.items():
        results_path = results_dir / f"03_results_{name}" / "results.json"
        if not results_path.exists():
            raise FileNotFoundError(
                f"missing {results_path}; run 03_split_results.py first"
            )
        payloads[name] = json.loads(results_path.read_text(encoding="utf-8"))

    if args.only in ("all", "shared"):
        shared = output_root / "03_results_shared"
        shared.mkdir(parents=True, exist_ok=True)
        dataset_overview(data, data_path, shared / "dataset_split.png")
        waveform_panels(data, data_path, shared / "waveform_constellation.png")
        source_panels(data, data_path, shared / "source_panels.png")
        sample_comparison(data, data_path, shared / "sample_inputs.png")
        (shared / "README.md").write_text(
            "\n".join(
                [
                    "# 共用图表",
                    "",
                    "- `dataset_split.png`：训练、验证、测试集规模与泄漏检查。",
                    "- `waveform_constellation.png`：同一条 IQ 的时域、散点与密度图。",
                    "- `source_panels.png`：原始 I/Q、仅星座图和融合通道的对比。",
                    "- `sample_inputs.png`：指纹开/关时实际送入 DINOv3 的三通道图。",
                    "",
                ]
            ),
            encoding="utf-8",
        )

    names = (
        tuple(REPRESENTATION_SPECS)
        if args.only == "all"
        else (() if args.only == "shared" else (args.only,))
    )
    for name in names:
        raw = payloads[name]["results"]
        wrapped = {
            "representations": {REPRESENTATION_SPECS[name]["key"]: raw}
        }
        representation_figures(
            wrapped,
            name,
            output_root / f"03_results_{name}" / "figures",
        )

    if args.only == "all":
        combined = {
            "representations": {
                spec["key"]: payloads[name]["results"]
                for name, spec in REPRESENTATION_SPECS.items()
            }
        }
        ablation_summary(
            combined,
            output_root / "03_results_comparison" / "results_ablation.png",
        )
    print(f"figures root: {output_root}")


if __name__ == "__main__":
    main()
