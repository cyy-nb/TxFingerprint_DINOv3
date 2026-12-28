---
name: rf-signal-synthesis
description: Generate the paired transmitter RF fingerprint dataset for a user-selected modulation, including the fresh source pool, AWGN/Rayleigh/Rician channels, and six switchable hardware impairments. Use when creating or regenerating simulation data for fingerprint presence detection.
metadata:
  short-description: Generate paired RF fingerprint data
---

# RF Signal Synthesis

Turns a clean modulated source pool into a paired detection dataset. One scene carries one
base waveform, one noise realisation, one NLOS tap set, and one Rician LOS phase,
so every channel condition and fingerprint variant inside that scene differs
only in what the experiment intends to test.

## 前置条件

This skill only orchestrates scripts that live in the experiment repository. It
does not carry the scientific code, the Python environment, or model weights.

- Activate the project environment first. The repository ships
  `environment.yml` (`txfp_dinov3`, Python 3.11, `torch==2.7.1+cu126`) and
  `environment.lock.yml` for the exact validated versions.
- Install the project and this stage's extra from the repository root:
  `pip install -e ".[synth]"`. `torchsig` is only in the `synth` and `full`
  extras, so a plain `pip install -e .` cannot render a source pool.
- Point the skill at the checkout. The installed copy lives under
  `$CODEX_HOME/skills`, which cannot see the repository by walking upward, so
  set `RFFI_PROJECT_ROOT` to the absolute repository path:
  ```powershell
  $env:RFFI_PROJECT_ROOT = "D:\path\to\TxFingerprint_DINOv3"
  ```
  ```bash
  export RFFI_PROJECT_ROOT=/path/to/TxFingerprint_DINOv3
  ```
- Check the environment before generating:
  `python scripts/common/check_environment.py`. A zero exit code means every
  probe imported. Nothing here needs DINOv3 weights.
- No dataset ships with the repository. This skill regenerates it; the source
  pool is created locally from a deterministic seed.

## 快速开始

复制下面的请求，只替换方括号中的值。被调用后先向用户展示
[生成前提示模板](references/parameter-prompt.md)，不要把“确认”当成对未展示参数的授权。

```text
使用 $rf-signal-synthesis 生成发射机指纹数据集。

请先展示完整提示模板，列出可改参数、8 项指纹强度、固定规则和默认值；
等我确认 profile 与强度后再执行。
模式：[all]
场景数：[20]
调制方式：[qpsk；也可选 bpsk、16qam、64qam、16apsk 等]
波形池：[work/custom/source_<modulation>_iq_len4096_20.h5]
输出文件：[work/custom/custom.h5]
生成方式：[独立新池，固定]
指纹强度选择：[沿用 qpsk_nominal_v1 / 自定义]

其余参数使用默认值：
- length：2048
- snr-db：10
- tau-rms-us：5
- taps：20
- k-dbs：0,6,12（可自定义，单位 dB）

保留 AWGN、瑞利、指纹类型和配对协议，完成后执行契约校验。
```

生成前必须执行以下检查：

1. 读取 [生成前提示模板](references/parameter-prompt.md)，向用户展示完整的
   “任务参数”“8 项指纹强度”“固定规则”三部分。8 项强度必须写出名称、默认值、
   单位和合法范围，不能只展示 `--profile` 路径。
2. 先确认调制方式。每次运行只生成一种调制；需要多种调制时分别运行并写入不同产物。
3. 询问用户选择沿用 `qpsk_nominal_v1`，还是为六类损伤设置自定义强度。自定义时，
   先根据用户的 8 个值生成新 profile JSON，并展示 `profile_id`、文件路径和将要写入的
   强度；不要直接改 nominal 文件。
4. 只有用户明确确认调制方式和最终 profile（沿用或自定义）后，才能调用生成命令。仅确认场景数、
   输出路径，或笼统回复“确认”而未看到强度摘要时，不算确认。
5. 结束后报告产物路径、调制方式、实际 `profile_id`、`profile_sha256` 和契约校验结果。

Use `dataset` only when explicitly consuming an existing compatible pool, or `all` to
independently synthesise a new pool and generate impaired captures. All new
generation requests use a new `--pool` path and fresh synthesis. The former
600-waveform base pool was removed at the user's request; never restore or load
it for generation. `qpsk_nominal_v1` selects transmitter strengths, not an old
source pool.

## 本阶段判断

先阅读 `docs/tx_fingerprint/研究任务书.md`。本阶段只回答一个判断：

> 这批数据能否支持目标比较？

检查三条证据线中与本阶段直接相关的项目：

- **协议与契约线**：数据集字段、属性、`profile_id` / `profile_sha256` 完整；
  场景按 `base_id` 划分且无波形泄漏；每场景 x 信道包含全部七种变体。

完成后，将一句话判断回填到任务书的【当前判断记录】表中。
格式：`支持 / 不支持 / 证据不足` + 一句依据 + 一句限制。

## 可以自定义

| 设置 | 默认值 | 说明 |
| --- | --- | --- |
| stage | `all` | `pool`, `dataset`, or `all`. |
| `--scenes` | `3000` | Number of scenes. When building or reusing a pool, the pool must have exactly `--pool-scenes` (default `--scenes`) unique waveforms. |
| `--dataset` | `datasets/tx_fingerprint/token_2048_3000scene.h5` | Output HDF5. |
| `--modulation` | `qpsk` | One TorchSig constellation per dataset, such as `bpsk`, `qpsk`, `8psk`, `16qam`, `64qam`, `16apsk`, `32ask`, or `1024qam`. |
| `--pool` | `datasets/tx_fingerprint/source_<modulation>_iq_len4096_<scenes>.h5` | Intermediate modulated waveform pool. |
| `--pool-scenes` | same as `--scenes` | Required pool capacity. It is checked before reuse and never inferred from a filename. |
| `--fresh` | always on | Generate every pool waveform from `--pool-seed`; retained for CLI compatibility. |
| `--profile` | `qpsk_nominal_v1` | Versioned transmitter impairment profile. Change only the eight strength values. |
| `--length` | `2048` | Captured IQ length. |
| `--snr-db` | `10` | Signal-to-noise ratio. |
| `--tau-rms-us` | `5` | RMS delay spread in microseconds. |
| `--taps` | `20` | Number of channel taps. |
| `--pool-seed`, `--dataset-seed` | `20261128`, `20261122` | Reproducibility seeds. |
| `--force` | off | Overwrite existing artifacts instead of reusing them. |

For custom impairment strengths, copy
`configs/transmitter_profiles/qpsk_custom_template.json`, assign a new
`profile_id`, and edit only the eight impairment values. The resulting dataset
records both `profile_id` and `profile_sha256`.

## 指纹强度

强度由下面 8 个值决定。`qpsk_nominal_v1` 是可复现论文主实验的预设；自定义时保持
字段名不变，只修改数值，并分配新的 `profile_id`。

| 字段 | nominal 默认值 | 单位与含义 | 合法范围 |
| --- | ---: | --- | --- |
| `iq_amplitude_db` | 0.9 | dB，I/Q 两路增益比 | `>= 0` |
| `iq_phase_deg` | 3.0 | deg，I/Q 正交误差 | `>= 0` |
| `dc_offset_db` | -22.0 | dB，相对信号 RMS 的 DC 幅度 | `<= 0` |
| `dc_offset_phase_rad` | 2.25 | rad，DC 偏置相位 | 无脚本硬限制 |
| `phase_noise_deg` | 6.0 | deg，每样本相位抖动的标准差 | `>= 0` |
| `carrier_frequency_offset_hz` | 63.0 | Hz，载波频偏 | `>= 0` |
| `pa_backoff_db` | 2.0 | dB，功放输出饱和相对平均输入功率 | `<= 60` |
| `am_pm_deg` | 3.0 | deg，饱和点附近的 AM/PM 相移 | `>= 0` |

总增益固定为 `1`。六类损伤与这 8 个参数是多对一关系：`dc_offset` 对应幅度和相位
两个值，`nonlinear_amplifier` 对应 `pa_backoff_db` 和 `am_pm_deg` 两个值。

## 不能自定义

- Keep the six impairment types and seven variants. The default channels are
  AWGN, Rayleigh, and Rician K=`0,6,12` dB. Use `--k-dbs=-3,3.5,9` to
  replace just the Rician K list, or `--dataset-conditions rayleigh,rician_k15`
  to select the exact generated channels. Show the full list before approval.
  The dataset records the explicit selection and its Rician K values.
- Splits are assigned per base waveform before scenes are drawn; no waveform may
  cross train/validation/test.
- Every scene/condition pair must contain all seven variants. `without_X` must
  deactivate exactly `X`, and `all_on` must activate all six features.
- The nominal fingerprint-free output fixes a common power scale for the whole
  scene/channel. Do not introduce per-capture normalisation.
- Do not exceed the number of unique waveforms in the pool, or one waveform can
  leak across splits. A custom run must name its own `--pool`; `--fresh` must be
  explicit when the pool is independent of the published base waveforms.

## 命令

```bash
python skills/rf-signal-synthesis/scripts/run.py all
python skills/rf-signal-synthesis/scripts/run.py dataset --scenes 20 \
  --modulation 16qam \
  --pool work/smoke/source_16qam_iq_len4096_20.h5 \
  --dataset work/smoke/smoke.h5
```

`pool` builds the requested number of independently synthesised waveforms, `dataset`
builds the impaired captures, `all` runs both. Existing artifacts are reused
unless `--force` is passed. `--scenes` sets the number of scenes and the
default pool capacity; `pool` no longer silently resizes a mismatched pool.

Independent custom pool:

```bash
python skills/rf-signal-synthesis/scripts/run.py all --scenes 6000 \
  --fresh \
  --modulation 64qam \
  --pool work/custom/source_64qam_iq_len4096_6000.h5 \
  --dataset work/custom/custom_6000.h5
```

`--fresh` creates all requested waveforms from `--pool-seed`; it does not read
or extend the published base pool. The pool sidecar and the dataset record the
waveform SHA-256, so a reused path cannot silently point at different waves.

Custom strengths:

```bash
python skills/rf-signal-synthesis/scripts/run.py all --scenes 200 \
  --fresh \
  --modulation 16qam \
  --pool work/custom/source_16qam_iq_len4096_200.h5 \
  --profile configs/transmitter_profiles/qpsk_custom_template.json \
  --dataset work/custom/custom.h5
```

Defaults reproduce the 3000-scene study: 105000 captures, 5 conditions, 7
variants, 10 dB SNR, 5 us RMS delay spread, 20 taps.

## What the dataset contains

Per capture: complex IQ plus `scene_id`, `condition`, `channel`, `k_db`, `split`,
`base_id`, `variant`, `fp_mask`, `fp_active`, and `common_gain_db`. The file also
stores the 20-tap Rayleigh realisation and LOS phase per scene, so the channel
can be audited without regeneration. The file-level `modulation` attribute records
the single constellation used for every waveform in that dataset.

Variants are `all_on` and `without_<feature>` for each of the six features.

The generated file is validated against
[rf-fingerprint-contracts](../rf-fingerprint-contracts/SKILL.md) before the
wrapper reports success. If a fixed-width string truncates a variant name such as
`without_nonlinear_amplifier`, validation fails immediately.

## Downstream

Feed the dataset to [rf-iq-imaging](../rf-iq-imaging/SKILL.md) for visual
inspection, or straight to
[rf-fingerprint-detect](../rf-fingerprint-detect/SKILL.md).

## Notes

For a quick smoke test use `--scenes 20`; this independently generates 20 source
waveforms and produces `20 x 5 x 7 = 700` captures. The default remains QPSK so the
published fingerprint protocol can be reproduced. Results from another modulation
use the same engineering contract but are a separate scientific comparison.
