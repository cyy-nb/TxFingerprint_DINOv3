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

## Run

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

Score with an existing checkpoint instead of retraining:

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

## Protocol

- Branches are constellation density and raw I/Q; both use all 784 tokens when
  `--token-stride 1`.
- Positives are `all_on`, negatives are `without_X` from the same scene.
- Threshold is the validation-negative quantile at the target PFA, frozen before
  test evaluation. Test PFA is reported as measured, not assumed to be 5%.
- Checkpoints record condition, token count, and features so a mismatched cache
  is refused rather than scored.
- Scoring runs with the network in eval mode; dropout is disabled before
  validation-threshold selection and before the test pass.

## Upstream and downstream

Consumes the dataset from [rf-signal-synthesis](../rf-signal-synthesis/SKILL.md)
and rendering rules from [rf-iq-imaging](../rf-iq-imaging/SKILL.md). Writes
result JSON consumed by [rf-report](../rf-report/SKILL.md).

## Notes

The detector is a frozen-backbone probe, not full fine-tuning; 6 GB of VRAM fits
feature extraction and a small head. CUDA determinism is not forced, so a rerun
is expected to agree statistically rather than bit-for-bit.
