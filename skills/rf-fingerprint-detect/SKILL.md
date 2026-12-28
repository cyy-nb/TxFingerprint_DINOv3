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

The same stage supports two model sources:

- `train_new` (default): train a new detection head from the selected dataset.
- `use_formal_3000`: reuse the existing formal 3000-scene, five-channel
  checkpoints for inference-only evaluation. The selected dataset is still
  featurized, but the detection head is not trained or overwritten.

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
模型来源：[train_new / use_formal_3000]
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


## 本阶段判断

先阅读 docs/tx_fingerprint/研究任务书.md。本阶段是唯一跨三条线的技能，回答：

> 检测结果是否可信？

检查项目：

- **协议与契约线**：token 缓存 complete、condition 匹配、形状和 dtype 符合契约；
  训练/验证/测试无泄漏。
- **表征与模型线**：每分支 784 patch token、交叉注意力头按正式协议训练、
  without_X 只激活 X 的损失；阈值冻结自验证集 5% PFA；评分时 model.eval()。
- **结果与统计线**：AUC/PD/PFA 来自测试集、PD 不脱离实测 PFA、功率捷径已对照、
  指纹间异质性已识别。

完成后，将一句话判断（含三条线各自状态和交叉判断）回填到任务书的
【当前判断记录】表中。格式：支持 / 不支持 / 证据不足 + 一句依据 + 一句限制。

## 可以自定义

| 设置 | 默认值 | 说明 |
| --- | --- | --- |
| stage | required | `featurize`, `train`, `all`, or `validate`. |
| `--data` | `datasets/tx_fingerprint/token_2048_3000scene.h5` | Contract-valid HDF5 dataset. |
| `--conditions` | all dataset conditions | Comma-separated subset of actual dataset labels, including custom labels such as `rician_k-3` and `rician_k3p5`. |
| `--cache-dir` | `work/tx_fingerprint/token_cache` | Token cache root. Use a separate directory for custom data. |
| `--model-mode` | `train_new` | `train_new` trains on the selected dataset; `use_formal_3000` reuses the formal checkpoints and only evaluates. |
| `--checkpoint-dir` | `work/tx_fingerprint/token_checkpoints` | New-training output directory. Must be overridden for non-formal data. |
| `--formal-checkpoint-dir` | `work/tx_fingerprint/token_checkpoints` | Read-only source of the five formal 3000-scene checkpoints when `--model-mode use_formal_3000`. |
| `--out` | `results/tx_fingerprint/token_cross_attention/all_channels.json` | Result JSON. |
| `--epochs` | `3` | Training epochs; ignored when `--model-mode use_formal_3000`. |
| `--target-pfa` | `0.05` | Validation-negative quantile used to freeze the threshold. |
| `--batch-size` | `8` | Feature-extraction batch size. |
| `--train-batch-size` | `2` | Training scenes per step. |
| `--image-size` | `448` | Advanced; changing it changes token count and cache shape. |
| `--token-stride` | `1` | Advanced; values above 1 discard tokens and are not the formal 784-token protocol. |
| `--seed` | `20261128` | Training seed. |
| `--overwrite`, `--resume` | off | Rebuild or continue a token cache. `--resume` continues a preallocated cache. |

For scoring only, `scripts/predict.py` accepts a checkpoint, dataset, cache, and
output path. The `use_formal_3000` mode calls this script once per selected
channel and merges the channel results into one contract-valid JSON.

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
- `use_formal_3000` is inference-only. Do not describe it as retraining,
  fine-tuning, or reproducing the original formal test set.

Changing the model split, labels, threshold protocol, or token representation
creates a different experiment. Record that change separately; do not present
its numbers as the formal protocol.

## 命令

```bash
python skills/rf-fingerprint-detect/scripts/run.py featurize --conditions awgn
python skills/rf-fingerprint-detect/scripts/run.py train --conditions awgn
python skills/rf-fingerprint-detect/scripts/run.py validate
```

Featurizing all five baseline conditions for the formal dataset takes hours and about 118 GiB of cache. Use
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

Reuse the formal 3000-scene model on another dataset:

```bash
python skills/rf-fingerprint-detect/scripts/run.py all \
  --data output/agent_runs/my_dataset/dataset.h5 \
  --cache-dir output/agent_runs/my_detection/token_cache \
  --conditions awgn,rayleigh \
  --model-mode use_formal_3000 \
  --out output/agent_runs/my_detection/result/all_channels.json
```

This still extracts tokens for the new dataset. It does not reuse the formal
token cache and does not reproduce the original 3000-scene test split. The
result is a cross-dataset evaluation with the formal detection head. Formal
checkpoints are read-only in this mode; `epochs` and `--checkpoint-dir` have no
training effect.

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
