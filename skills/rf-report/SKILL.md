---
name: rf-report
description: Aggregate transmitter fingerprint detection results and render markdown tables plus heatmaps. Use when turning per-channel result JSON into a report, and when numbers from a different detector need the same presentation.
metadata:
  short-description: Report fingerprint results
---

# RF Result Report

Presentation only. It never retrains, rescales, or re-thresholds; it reads result
JSON that already satisfies the shared contract.

## Run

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

## Rules

- Condition order and feature order come from the contract, not from dictionary
  insertion order, so tables stay stable across runs.
- Macro averages are taken within a condition across the six fingerprints. Do not
  average all channel-by-fingerprint cells into one number.
- PD is only meaningful together with the measured PFA; tables always print both.
- Inputs whose protocols differ are rejected instead of merged. Results with a
  different `profile_id` or `profile_sha256` are never placed in one table.
- The combined output is validated against the contract before success is
  reported.

## Scope

This produces markdown and PNG. Paper typesetting, PDF layout, and DOCX styling
are a separate concern; hand the markdown and figures to the document toolchain
rather than rebuilding them here.

## Upstream

Consumes output from [rf-fingerprint-detect](../rf-fingerprint-detect/SKILL.md).
Validate any third-party result with
[rf-fingerprint-contracts](../rf-fingerprint-contracts/SKILL.md) first.

## Interpretation

Report the conditions the experiment actually covered. This project uses
simulated data, one transmitter profile per table, an ideal receiver, and a
fixed 10 dB SNR for the main run; do not present the numbers as cross-device or
over-the-air generalization.
