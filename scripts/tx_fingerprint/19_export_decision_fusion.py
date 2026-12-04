"""Export readable tables for decision-level fusion."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/tx_fingerprint/03_results_comparison/source"
OUT = ROOT / "results/tx_fingerprint/03_results_comparison"

FEATURE_LABELS = {
    "iq_amplitude": "IQ 幅度",
    "iq_phase": "IQ 相位",
    "dc_offset": "DC 偏置",
    "cfo": "CFO",
    "phase_noise": "相位噪声",
    "nonlinear_amplifier": "功放非线性",
}
CONDITION_LABELS = {
    "awgn": "AWGN",
    "rayleigh": "瑞利",
    "rician_k0": "莱斯 K=0",
    "rician_k6": "莱斯 K=6",
    "rician_k12": "莱斯 K=12",
}
STRATEGY_LABELS = {
    "two_decision_equal": "两分支决策等权",
    "two_decision_learned": "两分支决策学习权重",
    "three_decision_equal": "三分支决策等权",
    "three_decision_learned": "三分支决策学习权重",
}


def pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def main() -> None:
    data = json.loads(
        (SOURCE / "decision_fusion.json").read_text(encoding="utf-8")
    )
    bootstrap = json.loads(
        (SOURCE / "decision_fusion_bootstrap.json").read_text(encoding="utf-8")
    )
    features = data["features"]
    conditions = data["conditions"]

    table = [
        "| 输入方式 | 融合位置 | 六指纹 x 五信道宏平均 AUC |",
        "| --- | --- | ---: |",
        "| 两分支 | 特征层拼接 | 0.8109 |",
        "| 两分支 | 决策层等权 | "
        f"{data['summary']['two_decision_equal']['macro_auc']:.4f} |",
        "| 两分支 | 决策层学习权重 | "
        f"{data['summary']['two_decision_learned']['macro_auc']:.4f} |",
        "| 三分支 | 特征层拼接 | 0.8144 |",
        "| 三分支 | 决策层等权 | "
        f"{data['summary']['three_decision_equal']['macro_auc']:.4f} |",
        "| 三分支 | 决策层学习权重 | "
        f"{data['summary']['three_decision_learned']['macro_auc']:.4f} |",
    ]

    rows = [
        "| 指纹 | 特征层 AUC | 决策学习权重 AUC | 配对差值（决策 - 特征） | 95% 区间 | 稳定结论 | 决策平均 PD | 决策平均 PFA |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |",
    ]
    for feature in features:
        summary = bootstrap["summary"]["three_decision_learned"][feature]
        interval = f"[{summary['ci95'][0]:+.4f}, {summary['ci95'][1]:+.4f}]"
        verdict = "决策更好" if summary["excludes_zero"] and summary["delta"] > 0 else (
            "特征更好" if summary["excludes_zero"] else "无稳定差异"
        )
        entry = data["summary"]["three_decision_learned"]["features"][feature]
        rows.append(
            f"| {FEATURE_LABELS[feature]} | {summary['mean_auc_feature']:.4f} | "
            f"{summary['mean_auc_decision']:.4f} | {summary['delta']:+.4f} | "
            f"{interval} | {verdict} | {pct(entry['mean_pd'])} | "
            f"{pct(entry['mean_pfa'])} |"
        )

    lines = [
        "# 决策级融合结果",
        "",
        "五个分支输入与之前的特征层实验完全相同。区别只在于：这里每个输入分支",
        "先各自训练一个逻辑回归检测头，得到概率后再融合；之前是把 DINOv3 特征",
        "先拼起来，再训练一个检测头。",
        "",
        "学习权重没有用训练集的样本内分数，而是用按场景分组的交叉拟合分数训练",
        "一个小逻辑回归。验证集只负责选择检测阈值，测试场景只评分一次。",
        "",
        "## 总体对照",
        "",
        *table,
        "",
        "## 三分支学习权重逐指纹结果",
        "",
        *rows,
        "",
        "## 怎样解释",
        "",
        "- 三通道、两分支、三分支之间的宏平均差异很小，不能只凭小数点后第三位",
        "  宣布某种融合方式全面胜出。",
        "- 三分支决策学习权重稳定提升的是相位噪声；稳定下降的是 CFO 和 IQ 幅度。",
        "- 等权融合在弱分支很差时会拖累强分支。例如瑞利信道下，计算星座分支的",
        "  分数与 I/Q 分数的简单平均，会让 CFO 和相位噪声变差。",
        "- 学习权重让模型按指纹类型重新分配信任：CFO 更依赖星座，相位噪声更依赖",
        "  I/Q。这与单分支 AUC 的规律一致，但权重本身不是物理量。",
        "- 不同信道的检测难度差异远大于不同融合方式的差异。瑞利信道下很多指纹",
        "  本身已接近不可检测，融合方式无法凭空恢复丢失的信息。",
        "",
        "## 产物",
        "",
        "- `source/decision_fusion.json`：逐分支、逐策略、逐信道、逐指纹的完整指标与分数。",
        "- `source/decision_fusion_bootstrap.json`：决策融合与特征融合在同一测试场景上的配对区间。",
        "- `scripts/tx_fingerprint/17_decision_fusion.py`：训练各分支头并融合分数。",
        "- `scripts/tx_fingerprint/18_decision_fusion_bootstrap.py`：配对 bootstrap。",
        "- `scripts/tx_fingerprint/19_export_decision_fusion.py`：生成本说明和表格。",
        "",
        "## 复现",
        "",
        "```powershell",
        '$env:PYTHONPATH = "$PWD\\src"',
        "python scripts\\tx_fingerprint\\17_decision_fusion.py",
        "python scripts\\tx_fingerprint\\18_decision_fusion_bootstrap.py",
        "python scripts\\tx_fingerprint\\19_export_decision_fusion.py",
        "```",
        "",
    ]
    (OUT / "decision_fusion.md").write_text("\n".join(lines), encoding="utf-8")

    csv_rows = [
        "condition,feature,strategy,auc,pd,pfa,"
        "delta_vs_feature_condition,mean_delta_vs_feature,"
        "mean_delta_ci_low,mean_delta_ci_high"
    ]
    for strategy in STRATEGY_LABELS:
        for condition in conditions:
            for feature in features:
                entry = data["results"][condition][feature]["strategies"][strategy]
                boot = bootstrap["summary"][strategy][feature]
                boot_rows = [
                    row
                    for row in bootstrap["rows"]
                    if row["strategy"] == strategy
                    and row["feature"] == feature
                    and row["condition"] == condition
                ]
                assert len(boot_rows) == 1
                condition_delta = boot_rows[0]["delta"]
                csv_rows.append(
                    f"{condition},{feature},{strategy},{entry['auc']:.8f},"
                    f"{entry['pd']:.8f},{entry['pfa']:.8f},"
                    f"{condition_delta:.8f},"
                    f"{boot['delta']:.8f},"
                    f"{boot['ci95'][0]:.8f},{boot['ci95'][1]:.8f}"
                )
    (OUT / "decision_fusion.csv").write_text(
        "\n".join(csv_rows) + "\n", encoding="utf-8"
    )
    print(f"wrote {OUT / 'decision_fusion.md'}")
    print(f"wrote {OUT / 'decision_fusion.csv'}")


if __name__ == "__main__":
    main()
