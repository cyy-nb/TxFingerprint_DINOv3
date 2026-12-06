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

## When to use

Use before running any stage that consumes an existing artifact, and after
producing a new one. This skill also settles questions such as "which channel
order is correct" or "is this variant name truncated".

## Validate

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
