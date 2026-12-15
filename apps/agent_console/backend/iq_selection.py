from __future__ import annotations

from collections.abc import Iterable


IQ_VARIANTS = (
    ("all_on", "全部指纹损伤开启"),
    ("without_iq_amplitude", "关闭 I/Q 增益误差"),
    ("without_iq_phase", "关闭 I/Q 相位误差"),
    ("without_dc_offset", "关闭 DC 偏置"),
    ("without_cfo", "关闭载波频偏"),
    ("without_phase_noise", "关闭相位噪声"),
    ("without_nonlinear_amplifier", "关闭功放非线性"),
)


def describe_iq_rows(rows: Iterable[int]) -> str:
    by_scene: dict[int, list[int]] = {}
    for row in rows:
        scene, variant = divmod(int(row), len(IQ_VARIANTS))
        by_scene.setdefault(scene, []).append(variant)

    descriptions: list[str] = []
    for scene, variants in by_scene.items():
        if sorted(set(variants)) == list(range(len(IQ_VARIANTS))):
            descriptions.append(f"场景 {scene} / 全部 7 个变体")
            continue
        labels = [IQ_VARIANTS[index][1] for index in variants if 0 <= index < len(IQ_VARIANTS)]
        descriptions.append(f"场景 {scene} / {'、'.join(labels)}")
    return "；".join(descriptions) or "-"
