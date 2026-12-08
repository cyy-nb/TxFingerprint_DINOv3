---
name: rf-fingerprint-detect
description: Extract frozen DINOv3 tokens from IQ-derived images and train or apply the token cross-attention detector for transmitter fingerprint presence. Use when running, resuming, or re-scoring the detection experiment.
metadata:
  short-description: Detect transmitter fingerprints
---

# RF Fingerprint Detection

Two hands-off stages over frozen DINOv3 features:

1. `featurize` renders each condition's images and stores 784 patch tokens per
   branch, keeping only the frozen backbone in the loop.
2. `train` fits the two-way cross-attention head and freezes a 5% PFA threshold
   from validation negatives before a single test pass.

## 前置条件

This is the heaviest stage. It needs the repository, a CUDA-capable PyTorch
build, the gated DINOv3 weights, and room for the token cache.

- Activate the project environment (see `environment.yml`, `torch==2.7.1+cu126`).
  The stage needs a visible NVIDIA GPU; a 6 GB card is enough for the frozen
  backbone and the small head.
- Install the project and this stage's extra: `pip install -e ".[detect]"`. The
  extra carries `huggingface-hub` for the weight download.
- Set `RFFI_PROJECT_ROOT` to the absolute repository path:
  ```powershell
  $env:RFFI_PROJECT_ROOT = "D:\path\to\TxFingerprint_DINOv3"
  ```
  ```bash
  export RFFI_PROJECT_ROOT=/path/to/TxFingerprint_DINOv3
  ```
- Weights are gated and not committed to Git. Accept the DINOv3 license on
  Hugging Face, authenticate with `hf auth login` (or `HF_TOKEN`), then run
  `python scripts/common/download_backbone.py`. The checkpoint lands in
  `models/facebook/dinov3-vits16-pretrain-lvd1689m`; the repository's
  `models/README.md` covers the license and download details.
- Token cache size scales with scenes: about 23.6 GiB per condition at 3000
  scenes, so the five-condition run needs roughly 118 GiB. Point `--cache-dir`
  at a volume with that much free space before a full run.
- The input dataset is not bundled. Regenerate it with `rf-signal-synthesis`, or
  point `--data` at an existing contract-valid HDF5 file.

## 快速开始

复制下面的请求，只替换方括号中的值。执行前先展示参数摘要和固定项。

```text
使用 $rf-fingerprint-detect 运行发射机指纹检测。

请先展示可改参数和固定规则，等我确认后再执行。
数据集：[datasets/tx_fingerprint/token_2048_3000scene.h5]
condition：[awgn]
token 缓存目录：[work/tx_fingerprint/token_cache]
检查点目录：[work/tx_fingerprint/token_checkpoints]
结果文件：[results/tx_fingerprint/token_cross_attention/awgn.json]

其余参数使用默认值：
- epochs：3
- target-pfa：0.05
- image-size：448
- token-stride：1

先校验数据集和缓存，再训练；测试评分必须使用 eval 模式。
```

Use `--checkpoint-dir` whenever the dataset is not the formal dataset. The
wrapper refuses to overwrite the formal checkpoint directory from a smoke or
third-party dataset. When running one condition, use a condition-named result
such as `results/tx_fingerprint/token_cross_attention/awgn.json`; do not point
several single-condition runs at `all_channels.json`.

## 可以自定义

| 设置 | 默认值 | 说明 |
| --- | --- | --- |
| stage | required | `featurize`, `train`, `all`, or `validate`. |
| `--data` | `datasets/tx_fingerprint/token_2048_3000scene.h5` | Contract-valid HDF5 dataset. |
| `--conditions` | all five | Comma-separated subset of `awgn`, `rayleigh`, `rician_k0`, `rician_k6`, `rician_k12`. |
| `--cache-dir` | `work/tx_fingerprint/token_cache` | Token cache root. Use a separate directory for custom data. |
| `--checkpoint-dir` | `work/tx_fingerprint/token_checkpoints` | Must be overridden for non-formal data. |
| `--out` | `results/tx_fingerprint/token_cross_attention/all_channels.json` | Result JSON. |
| `--epochs` | `3` | Training epochs. |
| `--target-pfa` | `0.05` | Validation-negative quantile used to freeze the threshold. |
| `--batch-size` | `8` | Feature-extraction batch size. |
| `--train-batch-size` | `2` | Training scenes per step. |
| `--image-size` | `448` | Advanced; changing it changes token count and cache shape. |
| `--token-stride` | `1` | Advanced; values above 1 discard tokens and are not the formal 784-token protocol. |
| `--seed` | `20261128` | Training seed. |
| `--overwrite`, `--resume` | off | Rebuild or continue a token cache. `--resume` continues a preallocated cache. |

For scoring only, `scripts/predict.py` accepts a checkpoint, dataset, cache, and
output path. Reuse a frozen checkpoint rather than retraining when reproducing
reported numbers.

## 不能自定义

- Dataset constants, feature names, channel names, and variant names come from
  [rf-fingerprint-contracts](../rf-fingerprint-contracts/SKILL.md). Do not
  rewrite them inside the detector.
- Branches are constellation density and raw I/Q. The formal protocol keeps all
  784 tokens per branch with `--token-stride 1`.
- Positives are `all_on`; negatives are same-scene `without_X`. Do not train on
  `without_X` as six all-negative examples. Only dimension `X` is negative and
  the other five dimensions are masked.
- The threshold comes from validation negatives at the target PFA and is frozen
  before the single test pass. Test PFA is measured, not assumed.
- Scoring must run in `model.eval()`: dropout is disabled before threshold
  selection and before testing.
- Do not use `--allow-partial` for reported results. It exists for pipeline
  smoke tests only.
- Do not pass `--allow-formal-checkpoint` for a custom dataset unless replacing
  the formal checkpoints is genuinely intended.

Changing the model split, labels, threshold protocol, or token representation
creates a different experiment. Record that change separately; do not present
its numbers as the formal protocol.

## 命令

```bash
python skills/rf-fingerprint-detect/scripts/run.py featurize --conditions awgn
python skills/rf-fingerprint-detect/scripts/run.py train --conditions awgn
python skills/rf-fingerprint-detect/scripts/run.py validate
```

Featurizing all five conditions takes hours and about 118 GiB of cache. Use
`--conditions` to work one channel at a time, and `--resume` to continue an
interrupted preallocated cache.

For anything other than the formal dataset, always pass `--checkpoint-dir`.
The wrapper refuses to write the formal checkpoint directory from a non-formal
dataset; `--allow-formal-checkpoint` overrides that only when you mean it.

```bash
python skills/rf-fingerprint-detect/scripts/run.py train \
  --data work/smoke/smoke.h5 --cache-dir work/smoke/token_cache \
  --checkpoint-dir work/smoke/checkpoints --conditions awgn --epochs 1
```

Score with an existing checkpoint:

```bash
python skills/rf-fingerprint-detect/scripts/predict.py \
  --condition awgn \
  --checkpoint work/tx_fingerprint/token_checkpoints/awgn.pt \
  --cache-dir work/tx_fingerprint/token_cache \
  --data datasets/tx_fingerprint/token_2048_3000scene.h5 \
  --out work/smoke/awgn_rescore.json
```

## Guards before training

Each condition's cache is validated first:

- `complete` flag is true, condition matches, dtype and shape match metadata.
- The row map covers every dataset row for that condition. A cache built with
  `--limit` therefore cannot be trained against the full label table.
- Every scene in the cache holds all seven paired variants.

A failed check stops the run. `--allow-partial` exists only for pipeline smoke
tests and must not be used for reported results.

Checkpoints record condition, token count, and features so a mismatched cache is
refused rather than scored.

## Upstream and downstream

Consumes the dataset from [rf-signal-synthesis](../rf-signal-synthesis/SKILL.md)
and rendering rules from [rf-iq-imaging](../rf-iq-imaging/SKILL.md). Writes
result JSON consumed by [rf-report](../rf-report/SKILL.md).

## Notes

The detector is a frozen-backbone probe, not full fine-tuning; 6 GB of VRAM fits
feature extraction and a small head. CUDA determinism is not forced, so a rerun
is expected to agree statistically rather than bit-for-bit.
