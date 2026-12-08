---
name: rf-iq-imaging
description: Convert complex baseband IQ into the fixed-scale constellation-density and raw I/Q images used by a frozen vision backbone. Use for previewing captures, exporting paper figures, or validating that an image front end preserves amplitude and DC information.
metadata:
  short-description: Render IQ to fixed-scale images
---

# RF IQ Imaging

Turns complex IQ into images a pretrained vision model can consume, without
destroying the amplitude and DC cues that fingerprint detection depends on.

## 前置条件

This skill calls the image functions in the experiment repository; it does not
carry its own copy of them.

- Activate the project environment (see `environment.yml`). The image front end
  needs `torch`, `numpy`, and `Pillow` (installed with `matplotlib`).
- Install the project from the repository root: `pip install -e .`. This stage
  has no extra of its own; the core dependencies are enough.
- Set `RFFI_PROJECT_ROOT` to the absolute repository path when the skill is
  installed under `$CODEX_HOME/skills`:
  ```powershell
  $env:RFFI_PROJECT_ROOT = "D:\path\to\TxFingerprint_DINOv3"
  ```
  ```bash
  export RFFI_PROJECT_ROOT=/path/to/TxFingerprint_DINOv3
  ```
- Input IQ can come from a dataset produced by `rf-signal-synthesis`, from an
  existing HDF5 file, or from any complex `.npy` array. No DINOv3 weights and no
  GPU are required.

## 快速开始

先阅读并展示 [imaging_brief.md](references/imaging_brief.md) 中的请求模板与规则，
等用户确认输入和 representation 后再执行导出。不要先写文件。

日常使用只改输入文件、condition、rows、representation 和输出目录；
`image-size`、`length` 和文件名前缀通常保持默认。HDF5 的 `rows` 是
condition 内偏移，不是全局行号。`.npy` 输入不需要 condition。

## 可以自定义

| 设置 | 默认值 | 说明 |
| --- | --- | --- |
| input `--data` / `--npy` | none | Choose one. HDF5 must contain an `iq` dataset; `.npy` must contain complex IQ. |
| `--condition` | none | HDF5 only. Current data: `awgn`, `rayleigh`, `rician_k0`, `rician_k6`, `rician_k12`. |
| `--rows` | `0` | Condition-relative offsets when `--condition` is used; global row numbers otherwise. One PNG is written per row. |
| `--representation` | `constellation_iq` | `constellation_iq`, `constellation`, `raw_iq`, `i_only`, or `q_only`. |
| `--out-dir` | `work/iq_images` | Created if absent. Existing files with the same names are overwritten. |
| `--prefix` | `scene` | Output names are `<prefix>_0000.png`, numbered by export order. |
| `--image-size` | `448` | Advanced. Keep 448 for the DINOv3 experiment; other sizes change the patch grid. |
| `--length` | `2048` | Advanced. I/Q grid representations require exactly 2048 samples; only pure `constellation` accepts another length. |

## 不能自定义

- Constellation density uses a fixed `[-1.5, 1.5]` range with 128 bins.
- Gaussian smoothing, `log1p`, and density scale `4.0` are fixed.
- Raw I and Q keep one measured sample per `64 x 32` grid cell, then resize to
  the requested canvas. Resizing changes display resolution, not sample count.
- Never apply per-image contrast stretch, min-max scaling, histogram
  equalisation, or per-channel standardisation. The dataset already applies one
  common power scale per scene/channel.
- Channel construction is fixed. `constellation_iq` is density, I, Q.
  Single-plane representations repeat the plane across RGB only to satisfy the
  backbone's three-channel input; this adds no information.
- Output remains RGB PNG with values clamped to `[0, 1]`. ImageNet mean/std
  standardisation belongs after this stage, at the backbone boundary.

The function-level `bins`, `range_limit`, `density_scale`, `grid`, and `iq_scale`
arguments are not CLI options. Do not edit them for this workflow: that breaks
the fixed-scale guarantee and comparability with existing DINOv3 inputs.

## 命令

```bash
# one fused 3-channel image: constellation density, raw I, raw Q
python skills/rf-iq-imaging/scripts/render.py export \
  --data datasets/tx_fingerprint/token_2048_3000scene.h5 \
  --condition awgn --rows 0 1 2 --out-dir work/iq_images

# verify determinism and that a gain change still shows up in the image
python skills/rf-iq-imaging/scripts/render.py check \
  --data datasets/tx_fingerprint/token_2048_3000scene.h5 --condition awgn
```

`--npy` accepts any complex IQ array, so this skill also works outside the
fingerprint experiment.

`check` fails if rendering is non-deterministic, changes the output shape, leaves
`[0, 1]`, or stops responding to a gain change.

## Downstream

Produces inputs for [rf-fingerprint-detect](../rf-fingerprint-detect/SKILL.md).
Upstream data comes from [rf-signal-synthesis](../rf-signal-synthesis/SKILL.md).
