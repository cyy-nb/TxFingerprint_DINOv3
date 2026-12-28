---
name: rf-report
description: Aggregate transmitter fingerprint detection results and render markdown tables, heatmaps, and a line chart. Use when turning per-channel result JSON into a report, and when numbers from a different detector need the same presentation.
metadata:
  short-description: Report fingerprint results
---

# RF Result Report

Presentation only. It never retrains, rescales, or re-thresholds; it reads result
JSON that already satisfies the shared contract.

## 前置条件

This stage is CPU-only, but it still reads the repository contract and calls its
validator.

- Activate the project environment (see `environment.yml`). Reporting needs
  `numpy`, `matplotlib`, and the shared contract skill.
- Install the project from the repository root: `pip install -e .`. Add the
  `report` extra only if you also export the Word report:
  `pip install -e ".[report]"`.
- Set `RFFI_PROJECT_ROOT` to the absolute repository path:
  ```powershell
  $env:RFFI_PROJECT_ROOT = "D:\path\to\TxFingerprint_DINOv3"
  ```
  ```bash
  export RFFI_PROJECT_ROOT=/path/to/TxFingerprint_DINOv3
  ```
- The input is a result JSON, not raw IQ. Produce it with
  `rf-fingerprint-detect`, or supply any contract-valid result file. No weights
  and no GPU are required.

## 快速开始

复制下面的请求，只替换方括号中的值。执行前先展示参数摘要和固定项。

```text
使用 $rf-report 汇总发射机指纹检测结果。

请先展示可改参数和固定规则，等我确认后再执行。
结果文件：[results/tx_fingerprint/token_cross_attention/all_channels.json]
输出目录：[results/skill_report]
热图指标：[auc,pd]

请沿用契约规定的信道和指纹顺序，并保留每个条件的宏平均。
```


## 本阶段判断

先阅读 docs/tx_fingerprint/研究任务书.md。本阶段只回答一个判断：

> 现有结果能否按统一口径报告？

检查三条证据线中与本阶段直接相关的项目：

- **结果与统计线**：数值可追溯到源 JSON 和缓存元数据；PD 不脱离实测 PFA；
  宏平均是对六指纹取均值；不同口径（如固定 C vs 验证集选 C）不混用；
  功率基线对照已执行。

完成后，将一句话判断回填到任务书的【当前判断记录】表中。
格式：支持 / 不支持 / 证据不足 + 一句依据 + 一句限制。

## 可以自定义
| 设置 | 默认值 | 说明 |
| --- | --- | --- |
| result inputs | required | One combined JSON or several per-condition JSON files. |
| `--out-dir` | `results/skill_report` | Destination for `report.md`, `combined.json`, heatmaps, and `line_chart.png`. |
| `--metrics` | `auc,pd` | Comma-separated heatmap metrics; `auc`, `pd`, and `pfa` are supported. |

## 不能自定义

- Condition order and feature order come from the contract, not JSON insertion
  order.
- Macro averages are taken within a condition across the six fingerprints. Do
  not average every channel-by-fingerprint cell into one number.
- PD is never reported without measured PFA.
- Inputs with different protocols, `profile_id`, or `profile_sha256` are
  rejected. Do not merge them by hand.
- The combined output must pass contract validation. Do not manually edit its
  numbers to make tables look cleaner.
- Report only the conditions actually covered. These are simulated results with
  an ideal receiver and fixed 10 dB SNR; do not label them as over-the-air or
  cross-device generalization.

## 命令

```bash
python skills/rf-report/scripts/report.py \
  results/tx_fingerprint/token_cross_attention/all_channels.json \
  --out-dir results/skill_report

# merge per-condition files instead
python skills/rf-report/scripts/report.py \
  results/tx_fingerprint/token_cross_attention/awgn.json \
  results/tx_fingerprint/token_cross_attention/rayleigh.json \
  --out-dir results/skill_report
```

Outputs `report.md`, `combined.json`, one heatmap per requested metric, and
`line_chart.png` embedded in the markdown report. The line chart always includes
AUC, PD, and measured PFA in three panels, even when only AUC or PD heatmaps are
requested. Each line is one covered channel; the horizontal axis follows the
contract's six-fingerprint order. Categories are discrete, so the connecting
lines do not imply interpolation. A single covered channel is supported.
The reference-style presentation uses muted colors, distinct marker shapes,
horizontal gridlines, a bottom legend, and three-decimal endpoint labels.
Overlapping endpoint labels are separated with leader lines; their displayed
values are unchanged. Only the AUC panel has a labeled chance baseline at 0.5.

## Scope

This produces markdown and PNG. Paper typesetting, PDF layout, and DOCX styling
are a separate concern; hand the markdown and figures to the document toolchain
rather than rebuilding them here.

## Upstream

Consumes output from [rf-fingerprint-detect](../rf-fingerprint-detect/SKILL.md).
Validate any third-party result with
[rf-fingerprint-contracts](../rf-fingerprint-contracts/SKILL.md) first.
