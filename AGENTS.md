# Codex Agent Instructions

## Purpose

This repository is a controlled RF fingerprint experiment. Keep scientific code,
data splits, and experiment definitions unchanged unless the user explicitly asks
for an experiment change.

## Skill routing

- Whole experiment, end to end, from signal generation to result summary: use
  `$rf-fingerprint-pipeline`.
- One stage only: use `$rf-signal-synthesis`, `$rf-iq-imaging`,
  `$rf-fingerprint-detect`, or `$rf-report`.
- Artifact validation only: use `$rf-fingerprint-contracts`.

Do not manually recreate the whole command chain when the pipeline skill applies.
Do not bypass a stage skill to call experiment internals for a standard operation.

## Execution environment

Use the validated environment:

```powershell
conda run -n txfp_dinov3 python ...
```

Set `RFFI_PROJECT_ROOT` to this checkout when invoking installed skills outside
the repository.

## Evidence standard

Do not report a stage or the whole pipeline as successful unless:

1. the command exited 0;
2. the expected artifacts exist and are readable;
3. all applicable contract checks exited 0;
4. the evidence paths are available to the user.

Engineering success and scientific success are different claims. The agent may
certify the former. The user decides the latter from the generated report.

## Interaction

During requirement elicitation, ask one question at a time. Before a formal run,
high-cost run, overwrite, profile change, or reused run root, show the exact
configuration and obtain confirmation.

## Web Agent maintenance

All new signal-generation requests must independently synthesise fresh waveforms
in a new run root, including formal and full-pipeline requests. The user explicitly
requested removing the 600-waveform base pool. Never restore, extend, or sample
from it. Preserve explicit random seeds for reproducibility.

After updating the Web Agent, inspect and clean obsolete empty plans, stale
configuration dialogue, and dedicated Web Agent test files. Keep completed
experiment data, reports, checkpoints, evidence, model settings, and failures
with useful artifacts or diagnostics unless the user explicitly requests their
removal. Never clean while a run or test is active. Check resolved paths before
recursive deletion. Use `python -m apps.agent_console.maintenance` to preview
the cleanup, then `--apply` to perform it and record the cleanup report.
