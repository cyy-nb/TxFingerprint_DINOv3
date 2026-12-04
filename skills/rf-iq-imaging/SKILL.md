---
name: rf-iq-imaging
description: Convert complex baseband IQ into the fixed-scale constellation-density and raw I/Q images used by a frozen vision backbone. Use for previewing captures, exporting paper figures, or validating that an image front end preserves amplitude and DC information.
metadata:
  short-description: Render IQ to fixed-scale images
---

# RF IQ Imaging

Turns complex IQ into images a pretrained vision model can consume, without
destroying the amplitude and DC cues that fingerprint detection depends on.

## Run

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

Representations: `constellation_iq` (default, 3 channels), `constellation`,
`raw_iq`, `i_only`, `q_only`.

## Fixed-scale rules

These are the whole point of the skill; breaking them silently wipes out the
signal being measured.

- Constellation density uses a fixed `[-1.5, 1.5]` range with 128 bins.
- Raw I and Q each keep one measured sample per 64x32 grid cell, then resize to
  448. Resizing changes display resolution, not sample count.
- No per-image contrast stretch, min-max scaling, or per-channel standardisation.
  The dataset already applies one common power scale per scene/channel.
- Single-plane representations repeat the plane across RGB so the pretrained
  patch embedding has three input channels. That adds no new information.

`check` fails if rendering is non-deterministic, changes the output shape, leaves
`[0, 1]`, or stops responding to a gain change.

## Downstream

Produces inputs for [rf-fingerprint-detect](../rf-fingerprint-detect/SKILL.md).
Upstream data comes from [rf-signal-synthesis](../rf-signal-synthesis/SKILL.md).

## Notes

Image tensors are returned in `[0, 1]`. ImageNet mean/std standardisation happens
afterwards, at the backbone boundary, and is not part of this skill.
