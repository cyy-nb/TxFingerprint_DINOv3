---
name: rf-fingerprint-contracts
description: Canonical constants and artifact schemas for the transmitter RF fingerprint experiment; validate dataset, token cache, and result JSON before any downstream stage consumes them.
metadata:
  short-description: Validate RF fingerprint artifacts
---

# RF Fingerprint Contracts

Shared dependency for the four pipeline skills. It owns the single definition of
feature names, channel names, variant naming, and artifact schemas, so the stages
never drift apart.

## 前置条件

This skill is self-contained for contract checks: it reads `contracts.json` from
its own directory and needs only `numpy`.

- Install the five sibling skills together so the other stages can find
  `contracts.json`. `scripts/common/install_skills.py` copies this directory
  automatically whenever anything else is selected.
- Keep `contracts.json` in step with the repository. If the canonical contract
  moves, reinstall the skills rather than editing the installed copy.

## 快速开始

复制下面的请求，只替换方括号中的值。执行前先展示参数摘要和固定项。

```text
使用 $rf-fingerprint-contracts 校验产物。

请先展示可改参数和固定规则，等我确认后再执行。
产物类型：[dataset]
产物路径：[datasets/tx_fingerprint/token_2048_3000scene.h5]

请先展示校验结果；只有退出码为 0 才继续后续处理。
```

For a token cache, use type `cache`, confirm the condition, and point
`产物路径` at the cache directory. Full cache coverage requires `--data`.

## 可以自定义

| 设置 | 默认值 | 说明 |
| --- | --- | --- |
| artifact type | required | `dataset`, `cache`, or `result`. |
| artifact path | required | HDF5 file, token-cache directory, or result JSON. |

## 本阶段判断

先阅读 docs/tx_fingerprint/研究任务书.md。本阶段只回答一个判断：

> 这个产物能否被下游安全消费？

检查三条证据线中与本阶段直接相关的项目：

- **协议与契约线**：所有不变量通过，exit code 为 0。若失败，报告首个失败原因
  和修复方向，不继续传递产物。

完成后，将一句话判断回填到任务书的【当前判断记录】表中。
格式：支持 / 不支持 / 证据不足 + 一句依据 + 一句限制。

## 不能自定义
- The source of truth is `contracts.json`. Do not copy constant lists into
  stage scripts or edit them in one stage.
- Feature order, channel order, variant names, required fields, token shape, and
  dtype are canonical.
- Do not weaken checks or accept partial artifacts for reported results.
- A profile may change only impairment strengths. Feature names, variant names,
  channel conditions, and artifact schemas require a new contract version.

## When to use

Use before running any stage that consumes an existing artifact, and after
producing a new one. This skill also settles questions such as "which channel
order is correct" or "is this variant name truncated".

## 命令

```bash
python skills/rf-fingerprint-contracts/scripts/validate.py dataset <data.h5>
python skills/rf-fingerprint-contracts/scripts/validate.py cache <cache_dir> --condition awgn
python skills/rf-fingerprint-contracts/scripts/validate.py result <result.json>
```

Exit code 0 means every invariant holds. Non-zero prints one line per failure.

## Invariants enforced

Dataset:

- All required datasets and attributes exist.
- `profile_id` and `profile_sha256` must either both be absent (legacy data) or
  both be present and well formed. A profile changes only impairment strengths,
  not feature names, variant names, or channel conditions.
- `variant` contains exactly `all_on` plus six `without_<feature>` names. A name
  missing here usually means a fixed-width HDF5 string truncated it.
- Every scene maps to exactly one split and one base waveform, and no base
  waveform appears in two splits.
- Every scene/condition pair contains all seven variants.
- For a dataset with `k_dbs` metadata, check that each scene covers AWGN,
  Rayleigh, and every declared Rician K condition. Verify the channel labels
  and per-capture K values against the declared list. Legacy datasets without
  `k_dbs` use the published channel names.
- `all_on` activates all six features; each `without_X` deactivates only `X`.

Token cache:

- `complete` is true and the condition matches.
- Row map is strictly increasing and matches the row count in metadata.
- Tensor shape equals `(rows, 2, tokens_per_branch, hidden_size)` and dtype is
  float16.

Result:

- Every condition carries all six features with `auc`, `pd`, `pfa`, `threshold`.
- Metrics lie in `[0, 1]`, and each macro value equals the mean of its features.

## Downstream

Upstream of [rf-signal-synthesis](../rf-signal-synthesis/SKILL.md),
[rf-iq-imaging](../rf-iq-imaging/SKILL.md),
[rf-fingerprint-detect](../rf-fingerprint-detect/SKILL.md), and
[rf-report](../rf-report/SKILL.md).

Do not copy the constant lists into a stage script. Read them from
`contracts.json` so a rename happens in one place.
