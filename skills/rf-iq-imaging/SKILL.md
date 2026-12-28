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


## 本阶段判断

先阅读 docs/tx_fingerprint/研究任务书.md。本阶段只回答一个判断：

> 图像前端是否保留了检测所需线索？

检查三条证据线中与本阶段直接相关的项目：

- **表征与模型线**：固定 [-1.5, 1.5] 范围、128 bins、固定平滑和密度缩放；
  未逐图做对比度拉伸或直方图均衡；原始 I/Q 每格一个实测采样；
  RGB PNG 值夹紧到 [0, 1]；渲染确定性通过。

完成后，将一句话判断回填到任务书的【当前判断记录】表中。
格式：支持 / 不支持 / 证据不足 + 一句依据 + 一句限制。

## 可以自定义

Web Agent 的图像生成用于用户可视化。图像类型和颜色独立选择：所有类型均可导出
灰度或彩色，网页默认彩色。`--color-mode grayscale` 将亮度复制到 RGB；
`--color-mode color` 用固定 Turbo 色表映射亮度（融合图先取 RGB 加权亮度），
不做逐图归一化。颜色只影响导出的预览 PNG，不改变信号、检测输入或训练缓存。
命令行默认 `--color-mode native` 保留原通道，兼容已有调用。
| 设置 | 默认值 | 说明 |
| --- | --- | --- |
| input `--data` / `--npy` | none | Choose one. HDF5 must contain an `iq` dataset; `.npy` must contain complex IQ. |
| `--condition` | none | HDF5 only. Choose any condition present in the dataset or `all`. Custom labels include `rician_k-3` and `rician_k3p5` for K=-3 and 3.5 dB. |
| `--rows` | `0` | Condition-relative offsets when `--condition` is used; global row numbers otherwise. The separate-export mode writes two PNGs per row. Other modes write one. |
| `--representation` | `constellation_iq` | `constellation_iq` fuses density, I, and Q. `constellation_and_iq` exports separate PNGs to `constellation/` and `raw_iq/`. Single outputs use `constellation`, `raw_iq`, `i_only`, or `q_only`. |
| `--out-dir` | `work/iq_images` | Created if absent. Existing files with the same names are overwritten. |
| `--prefix` | `scene` | Experiment HDF5 names include scene and variant, for example `<prefix>_scene0003_without_cfo.png`. Files without scene/variant metadata fall back to numbered names. |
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
- Native channel construction is fixed. `constellation_iq` is density, I, Q.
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
