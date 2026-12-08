---
name: rf-report
description: Aggregate transmitter fingerprint detection results and render markdown tables plus heatmaps. Use when turning per-channel result JSON into a report, and when numbers from a different detector need the same presentation.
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

Multiple per-condition JSON files can be supplied instead of one combined file.
Do not mix files from different transmitter profiles or protocols.

## 可以自定义

| 设置 | 默认值 | 说明 |
| --- | --- | --- |
| result inputs | required | One combined JSON or several per-condition JSON files. |
| `--out-dir` | `results/skill_report` | Destination for `report.md`, `combined.json`, and heatmaps. |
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

Outputs `report.md`, `combined.json`, and one heatmap per requested metric.

## Scope

This produces markdown and PNG. Paper typesetting, PDF layout, and DOCX styling
are a separate concern; hand the markdown and figures to the document toolchain
rather than rebuilding them here.

## Upstream

Consumes output from [rf-fingerprint-detect](../rf-fingerprint-detect/SKILL.md).
Validate any third-party result with
[rf-fingerprint-contracts](../rf-fingerprint-contracts/SKILL.md) first.
