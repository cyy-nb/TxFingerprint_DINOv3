"""Visualize the seven detection combinations of one formal scene.

The formal dataset uses QPSK, not BPSK. One scene shares one clean base
waveform, one fading realisation, and one noise realisation across all 35
captures. This script produces:

* one overview per view with 7 columns (variants) and 6 rows
  (clean source plus five channels);
* one column-strip figure per channel so the 7 variants are readable;
* one row-strip figure per variant so the five channels are readable;
* a metrics CSV for the seven detection variants.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("NUMBA_CACHE_DIR", str(_PROJECT_ROOT / "work" / "cache" / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(_PROJECT_ROOT / "work" / "cache" / "matplotlib"))

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

FORMAL_DATA = _PROJECT_ROOT / "datasets/tx_fingerprint/formal_2048_600scene.h5"
SOURCE_DATA = _PROJECT_ROOT / "datasets/tx_fingerprint/source_qpsk_iq_len4096.h5"

CONDITIONS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")
CONDITION_LABELS = ("AWGN", "瑞利", "莱斯 K=0", "莱斯 K=6", "莱斯 K=12")
CONDITION_SHORT = ("AWGN", "瑞利", "K=0", "K=6", "K=12")
VARIANTS = (
    "all_on",
    "without_iq_amplitude",
    "without_iq_phase",
    "without_dc_offset",
    "without_cfo",
    "without_phase_noise",
    "without_nonlinear_amplifier",
)
VARIANT_LABELS = (
    "全开",
    "关 IQ 幅",
    "关 IQ 相",
    "关 DC",
    "关 CFO",
    "关相噪",
    "关功放",
)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 9,
            "savefig.facecolor": "white",
            "savefig.dpi": 150,
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"wrote {path}")


def load_scene(scene: int) -> tuple[np.ndarray, int, dict[tuple[str, str], np.ndarray]]:
    with h5py.File(FORMAL_DATA, "r") as handle:
        rows = np.nonzero(handle["scene_id"][:] == scene)[0]
        if rows.size != 35:
            raise RuntimeError(f"scene {scene} has {rows.size} captures, expected 35")
        base_id = int(handle["base_id"][rows[0]])
        conditions = np.array([v.decode() for v in handle["condition"][rows]])
        variants = np.array([v.decode() for v in handle["variant"][rows]])
        waveforms = np.asarray(handle["iq"][rows], dtype=np.complex64)

    captures = {
        (condition, variant): waveforms[index]
        for index, (condition, variant) in enumerate(zip(conditions, variants))
    }
    with h5py.File(SOURCE_DATA, "r") as handle:
        clean = np.asarray(handle["iq"][base_id, :2048], dtype=np.complex64)
    clean = clean / np.sqrt(np.mean(np.abs(clean) ** 2)).clip(1e-20)
    return clean.astype(np.complex64), base_id, captures


def _correlation(clean: np.ndarray, other: np.ndarray) -> float:
    denominator = np.linalg.norm(clean) * np.linalg.norm(other)
    return 0.0 if denominator <= 1e-20 else float(abs(np.vdot(clean, other)) / denominator)


def _constellation(axis: plt.Axes, z: np.ndarray) -> None:
    histogram, _, _ = np.histogram2d(
        z.real, z.imag, bins=64, range=((-1.5, 1.5), (-1.5, 1.5))
    )
    density = gaussian_filter(histogram, 2.2)
    axis.imshow(
        np.log1p(density.T) / np.log1p(max(density.max(), 1e-20)),
        origin="lower",
        extent=(-1.5, 1.5, -1.5, 1.5),
        cmap="magma",
        vmin=0.08,
        vmax=1.0,
    )
    axis.set_xlim(-1.5, 1.5)
    axis.set_ylim(-1.5, 1.5)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])


def _wave(axis: plt.Axes, values: np.ndarray, color: str, samples: int = 256) -> None:
    axis.plot(np.arange(samples), values[:samples], color=color, lw=0.7)
    axis.set_xlim(0, samples - 1)
    axis.set_ylim(-2.1, 2.1)
    axis.grid(alpha=0.25, lw=0.4)
    axis.tick_params(labelsize=6, length=2)


def full_grid(
    clean: np.ndarray,
    captures: dict[tuple[str, str], np.ndarray],
    output: Path,
    scene: int,
    view: str,
) -> None:
    """5 x 7 overview with the clean source shown in a full-width top row."""
    fig = plt.figure(figsize=(26, 14), constrained_layout=True)
    grid = fig.add_gridspec(6, 7, height_ratios=[1.3, 1, 1, 1, 1, 1])

    header = fig.add_subplot(grid[0, :])
    header.axis("off")
    if view == "constellation":
        inset = header.inset_axes([0.0, 0.0, 0.09, 1.0])
        _constellation(inset, clean)
        header.text(0.12, 0.88, "原始 QPSK", fontsize=15, weight="bold", va="top",
                    transform=header.transAxes)
        header.text(
            0.12, 0.48,
            f"场景 {scene} 的源波形，2048 点，未加损伤、未过信道、未加噪声\n"
            "下方 5 行 = 同一条波形经过 5 种信道；7 列 = 检测用的 7 种指纹开关组合",
            fontsize=11, va="top", color="#444444", transform=header.transAxes,
        )
    else:
        component = "I" if view == "I" else "Q"
        color = "#2A6F97" if component == "I" else "#C65D3B"
        _wave(
            header,
            clean.real if component == "I" else clean.imag,
            color,
            samples=512,
        )
        header.set_title(
            f"原始 QPSK 的 {component} 时域（前 512 点，无损伤、无信道、无噪声）",
            fontsize=12, loc="left",
        )

    for row, condition in enumerate(CONDITIONS):
        for col in range(len(VARIANTS)):
            axis = fig.add_subplot(grid[row + 1, col])
            z = captures[(condition, VARIANTS[col])]
            if view == "constellation":
                _constellation(axis, z)
            else:
                values = z.real if view == "I" else z.imag
                _wave(axis, values, "#2A6F97" if view == "I" else "#C65D3B")
            if row == 0:
                axis.set_title(VARIANT_LABELS[col], fontsize=9)
            if col == 0:
                axis.set_ylabel(CONDITION_LABELS[row], fontsize=10)

    titles = {
        "constellation": "星座密度",
        "I": "I 时域",
        "Q": "Q 时域",
    }
    fig.suptitle(
        f"场景 {scene}：5 种信道 x 7 种指纹组合的{ titles[view] }总览",
        fontsize=20, weight="bold", x=0.01, ha="left",
    )
    fig.supxlabel(
        "所有面板使用固定坐标范围。第 1 列为全开，第 2-7 列依次只关闭一种指纹。",
        fontsize=10.5, color="#444444",
    )
    _save(fig, output)


def per_condition(
    clean: np.ndarray,
    captures: dict[tuple[str, str], np.ndarray],
    output: Path,
    scene: int,
    view: str,
) -> None:
    """One row per channel, 7 columns; easier to compare variants."""
    fig, axes = plt.subplots(5, 7, figsize=(18, 8.2), constrained_layout=True)
    for row, condition in enumerate(CONDITIONS):
        for col in range(len(VARIANTS)):
            z = captures[(condition, VARIANTS[col])]
            if view == "constellation":
                _constellation(axes[row, col], z)
            else:
                values = z.real if view == "I" else z.imag
                _wave(
                    axes[row, col],
                    values,
                    "#2A6F97" if view == "I" else "#C65D3B",
                )
            if row == 0:
                axes[row, col].set_title(VARIANT_LABELS[col], fontsize=10)
            if col == 0:
                axes[row, col].set_ylabel(CONDITION_LABELS[row], fontsize=11)
    label = {"constellation": "星座密度", "I": "I 时域", "Q": "Q 时域"}[view]
    fig.suptitle(
        f"场景 {scene}：按信道分行的{label}（每行 7 种组合）",
        fontsize=18, weight="bold", x=0.01, ha="left",
    )
    _save(fig, output)


def per_variant(
    clean: np.ndarray,
    captures: dict[tuple[str, str], np.ndarray],
    output: Path,
    scene: int,
    view: str,
) -> None:
    """One row per variant, five channel columns plus the clean reference."""
    fig, axes = plt.subplots(7, 6, figsize=(15, 16), constrained_layout=True)
    for row, (variant, label) in enumerate(zip(VARIANTS, VARIANT_LABELS)):
        axis = axes[row, 0]
        if view == "constellation":
            _constellation(axis, clean)
        else:
            values = clean.real if view == "I" else clean.imag
            _wave(axis, values, "#2A6F97" if view == "I" else "#C65D3B")
        axis.set_ylabel(f"{label}", fontsize=10)
        if row == 0:
            axis.set_title("原始 QPSK", fontsize=10)
        for col, condition in enumerate(CONDITIONS, start=1):
            z = captures[(condition, variant)]
            axis = axes[row, col]
            if view == "constellation":
                _constellation(axis, z)
            else:
                values = z.real if view == "I" else z.imag
                _wave(axis, values, "#2A6F97" if view == "I" else "#C65D3B")
            if row == 0:
                axis.set_title(CONDITION_LABELS[col - 1], fontsize=10)
    label = {"constellation": "星座密度", "I": "I 时域", "Q": "Q 时域"}[view]
    fig.suptitle(
        f"场景 {scene}：按指纹组合分行的{label}（每行 5 种信道）",
        fontsize=18, weight="bold", x=0.01, ha="left",
    )
    _save(fig, output)


def detail(
    clean: np.ndarray,
    captures: dict[tuple[str, str], np.ndarray],
    output: Path,
    scene: int,
) -> None:
    """The detection variants across five channels, large enough to read."""
    selected = (
        "all_on",
        "without_iq_amplitude",
        "without_iq_phase",
        "without_dc_offset",
        "without_cfo",
        "without_phase_noise",
        "without_nonlinear_amplifier",
    )
    labels = ("全开", "关 IQ 幅", "关 IQ 相", "关 DC", "关 CFO", "关相噪", "关功放")
    fig, axes = plt.subplots(6, 7, figsize=(18, 14), constrained_layout=True)
    for row, (condition, condition_label) in enumerate(
        zip(("clean",) + CONDITIONS, ("原始 QPSK",) + CONDITION_LABELS)
    ):
        for col, variant in enumerate(selected):
            z = clean if condition == "clean" else captures[(condition, variant)]
            _constellation(axes[row, col], z)
            if row == 0:
                axes[row, col].set_title(labels[col], fontsize=12)
            if col == 0:
                axes[row, col].set_ylabel(condition_label, fontsize=11)
    fig.suptitle(
        f"场景 {scene}：关键组合放大对比（星座密度）",
        fontsize=18, weight="bold", x=0.01, ha="left",
    )
    fig.supxlabel("同一行使用同一信道与噪声实现。CFO 使星座整体旋转；功放非线性压缩外围幅度。", fontsize=10.5, color="#444444")
    _save(fig, output)


def metrics(
    clean: np.ndarray,
    captures: dict[tuple[str, str], np.ndarray],
    output: Path,
) -> None:
    rows = []
    for condition, condition_label in zip(CONDITIONS, CONDITION_LABELS):
        for variant, variant_label in zip(VARIANTS, VARIANT_LABELS):
            z = captures[(condition, variant)]
            power = float(np.mean(np.abs(z) ** 2))
            rows.append(
                {
                    "condition": condition,
                    "condition_label": condition_label,
                    "variant": variant,
                    "variant_label": variant_label,
                    "power_db": 10.0 * np.log10(max(power, 1e-20)),
                    "mean_i": float(np.mean(z.real)),
                    "mean_q": float(np.mean(z.imag)),
                    "rms_i": float(np.std(z.real)),
                    "rms_q": float(np.std(z.imag)),
                    "corr_with_clean": _correlation(clean, z),
                }
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {output}")

    lines = [
        "# 各信道检测组合统计",
        "",
        "| 信道 | 组合 | 功率 dB | 平均 I | 平均 Q | 与原始波形相关 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['condition_label']} | {row['variant_label']} | "
            f"{row['power_db']:.2f} | {row['mean_i']:+.4f} | "
            f"{row['mean_q']:+.4f} | {row['corr_with_clean']:.3f} |"
        )
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=int, default=0)
    parser.add_argument(
        "--out", default="results/tx_fingerprint/03_results_scene_variants"
    )
    args = parser.parse_args()

    _style()
    clean, base_id, captures = load_scene(args.scene)
    out = Path(args.out)
    prefix = f"scene{args.scene:03d}"

    for view, name in (("constellation", "constellation"), ("I", "I"), ("Q", "Q")):
        full_grid(clean, captures, out / f"{prefix}_{name}_grid.png", args.scene, view)
        per_condition(
            clean, captures, out / f"{prefix}_{name}_by_condition.png", args.scene, view
        )
        per_variant(
            clean, captures, out / f"{prefix}_{name}_by_variant.png", args.scene, view
        )
    detail(clean, captures, out / f"{prefix}_constellation_detail.png", args.scene)
    metrics(clean, captures, out / f"{prefix}_metrics.csv")
    print(f"scene={args.scene} base_id={base_id}")


if __name__ == "__main__":
    main()
