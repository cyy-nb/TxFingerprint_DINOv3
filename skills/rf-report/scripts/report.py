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

    lines = [
        "# 发射机指纹检测结果",
        "",
        f"条件数：{len(order)}；每个条件覆盖 {len(spec['features'])} 种指纹。",
        f"发射机剖面：{combined['protocol'].get('profile_id') or 'legacy/unspecified'}。",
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="result JSON file(s)")
    parser.add_argument("--out-dir", default="results/skill_report")
    parser.add_argument("--metrics", default="auc,pd")
    args = parser.parse_args()

    combined, spec = load_sources([resolve(path) for path in args.inputs])
    out_dir = resolve(Path(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    combined_path = out_dir / "combined.json"
    combined_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    markdown_path = out_dir / "report.md"
    markdown_path.write_text(markdown(combined, spec), encoding="utf-8")

    for metric in [m for m in args.metrics.split(",") if m]:
        heatmap(combined, spec, out_dir / f"{metric}_heatmap.png", metric)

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
