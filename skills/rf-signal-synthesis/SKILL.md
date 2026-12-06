---
name: rf-signal-synthesis
description: Generate the paired transmitter RF fingerprint dataset, including the QPSK source pool, AWGN/Rayleigh/Rician channels, and six switchable hardware impairments. Use when creating or regenerating simulation data for fingerprint presence detection.
metadata:
  short-description: Generate paired RF fingerprint data
---

# RF Signal Synthesis

Turns a clean QPSK pool into a paired detection dataset. One scene carries one
base waveform, one noise realisation, one NLOS tap set, and one Rician LOS phase,
so every channel condition and fingerprint variant inside that scene differs
only in what the experiment intends to test.

## Run

```bash
python skills/rf-signal-synthesis/scripts/run.py all
python skills/rf-signal-synthesis/scripts/run.py dataset --scenes 20 \
  --pool datasets/tx_fingerprint/source_qpsk_iq_len4096.h5 \
  --dataset work/smoke/smoke.h5
```

`pool` builds the 3000 unique QPSK waveforms if they are missing, `dataset`
builds the impaired captures, `all` runs both. Existing artifacts are reused
unless `--force` is passed.

Defaults reproduce the 3000-scene study: 105000 captures, 5 conditions, 7
variants, 10 dB SNR, 5 us RMS delay spread, 20 taps.

## Transmitter profiles

The six impairment *types* and the seven paired variants are fixed by the
shared contract. Their physical strengths are configurable through a versioned
JSON profile:

```bash
python skills/rf-signal-synthesis/scripts/run.py dataset --scenes 200 \
  --profile configs/transmitter_profiles/qpsk_cfo_2x_v1.json \
  --dataset work/cfo2x/cfo2x.h5
```

Omit `--profile` to reproduce the published `qpsk_nominal_v1` transmitter.
Each dataset records `profile_id` and `profile_sha256` in both HDF5 attributes
and the JSON metadata. A profile must contain all eight impairment values and
cannot add or remove a fingerprint. Changing feature names, variant names, or
channel conditions requires a new contract version rather than a new profile.

The channel set is fixed at AWGN, Rayleigh, and Rician K=0/6/12 dB. `--k-dbs`
is retained only for explicit contract checking; values other than `0,6,12`
are rejected before generation.

## What the dataset contains

Per capture: complex IQ plus `scene_id`, `condition`, `channel`, `k_db`, `split`,
`base_id`, `variant`, `fp_mask`, `fp_active`, and `common_gain_db`. The file also
stores the 20-tap Rayleigh realisation and LOS phase per scene, so the channel
can be audited without regeneration.

Variants are `all_on` and `without_<feature>` for each of the six features.

## Invariants the wrapper enforces

- Split is assigned per base waveform before scenes are drawn, so no waveform
  crosses train/validation/test.
- The nominal fingerprint-free output sets a common power scale for the whole
  scene/channel, fixing SNR at 10 dB without erasing relative gain changes.
- Every scene/condition pair must contain all seven variants, and `without_X`
  must deactivate exactly `X`.

The generated file is validated against
[rf-fingerprint-contracts](../rf-fingerprint-contracts/SKILL.md) before the
wrapper reports success. If a fixed-width string truncates a variant name such as
`without_nonlinear_amplifier`, validation fails immediately.

## Downstream

Feed the dataset to [rf-iq-imaging](../rf-iq-imaging/SKILL.md) for visual
inspection, or straight to
[rf-fingerprint-detect](../rf-fingerprint-detect/SKILL.md).

## Notes

`--scenes` must not exceed the number of unique waveforms in the pool; otherwise
the same waveform would appear in more than one scene and leak across splits.
For a quick smoke test use `--scenes 20` with the committed 600-waveform base
pool, which still produces `20 x 5 x 7 = 700` captures.
