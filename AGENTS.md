# Codex Agent Instructions

## Purpose

This repository is a controlled RF fingerprint experiment. Keep scientific code,
data splits, and experiment definitions unchanged unless the user explicitly asks
for an experiment change.

## Skill routing

- Use `$rf-fingerprint-agent` as the single user-facing entry point for natural-
  language experiment requests. It internally routes to the stage and contract
  modules below.
- Internal implementation routing only: whole-DAG execution uses
  `$rf-fingerprint-pipeline`.
- Internal implementation routing only: individual stages use
  `$rf-signal-synthesis`, `$rf-iq-imaging`, `$rf-fingerprint-detect`, or
  `$rf-report`.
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

Use local Sig53 clean training IQ as the baseband for every new Web Agent
experiment dataset, including standalone signal synthesis and formal runs.
Read from `datasets/sig53/` and write derived outputs in a new run root. Block
plans when Sig53 selection fails. Keep the retired 600-waveform pool out of the
workflow. Preserve explicit random seeds for reproducibility.

After updating the Web Agent, inspect and clean obsolete empty plans, stale
configuration dialogue, and dedicated Web Agent test files. Keep completed
experiment data, reports, checkpoints, evidence, model settings, and failures
with useful artifacts or diagnostics unless the user explicitly requests their
removal. Never clean while a run or test is active. Check resolved paths before
recursive deletion. Use `python -m apps.agent_console.maintenance` to preview
the cleanup, then `--apply` to perform it and record the cleanup report.
