---
name: rf-fingerprint-pipeline
description: Run the complete transmitter-fingerprint experiment as one fixed DAG, from signal synthesis through contract checks, IQ imaging, DINOv3 detection, and result reporting. Use when the request is to run, resume, audit, or reproduce the whole experiment rather than one stage.
metadata:
  short-description: Run the complete RF fingerprint experiment
---

# RF Fingerprint Pipeline

This is the Codex-harness orchestration skill. It invokes the five existing
skills in a fixed order and does not reimplement their scientific logic.

```text
rf-signal-synthesis
  -> rf-fingerprint-contracts (dataset)
  -> rf-iq-imaging (check + preview)
  -> rf-fingerprint-detect
  -> rf-fingerprint-contracts (result)
  -> rf-report
  -> rf-fingerprint-contracts (combined report)
```

The DAG is fixed. The agent may select a preset and paths, but it must not skip a
step, insert an unplanned experiment, retrain after a negative result, or change
the scientific protocol on its own.

## Responsibility boundary

The pipeline reports engineering success only:

- every planned command exits with code 0;
- every stage artifact exists and is readable;
- dataset, result, and combined report pass the shared contract;
- the markdown report and heatmaps are generated;
- `run_manifest.json` and `execution_summary.md` record the evidence.

It does not decide whether the experimental result is scientifically strong,
weak, positive, or negative. That judgment belongs to the user.

## Presets

| Preset | Scenes | Conditions | Epochs | Modulation | Pool |
| --- | ---: | --- | ---: | --- | --- |
| `smoke` | 20 | `awgn` | 1 | QPSK default | independent 20-waveform pool |
| `formal` | 3000 | all five | 3 | QPSK default | independent 3000-waveform pool |

`smoke` is the default because it verifies the complete chain without consuming
the 118 GiB formal token cache. Use `formal` only when the user explicitly asks
for the full experiment and has confirmed the resource budget.

Detection has two model-source choices:

| `--model-mode` | Behavior |
| --- | --- |
| `train_new` | Default. Train a new detector on this run's dataset. |
| `use_formal_3000` | Reuse the existing five-channel formal checkpoints and run inference only. The new dataset is still featurized; the formal checkpoints are not copied, trained, or overwritten. |

`use_formal_3000` is a cross-dataset evaluation with the formal detection head.
It is not a rerun of the original formal test split. `epochs` has no training
effect in this mode.

All run artifacts are written under `output/codex_pipeline/<run_id>/`. The pipeline
never writes the formal checkpoint directory.

Both presets always generate a fresh source pool. The former 600-waveform base
pool was removed at the user's request and must not be restored or used as a
generation dependency. Reusing a seed reproduces the waveforms without loading
an older pool.

Set a custom Rician list with `--k-dbs=-3,3.5,9`, or select the exact generated
channels with `--dataset-conditions rayleigh,rician_k15`. With a custom list the
pipeline checks and exports previews for every generated condition. Detection
uses every generated condition by default. Pass `--conditions` to select
a subset using the dataset labels, such as `rician_k-3,rician_k3p5`.
Use new training for K values that lack matching formal checkpoints.

## 快速开始

```powershell
conda run -n txfp_dinov3 python skills/rf-fingerprint-pipeline/scripts/run.py --preset smoke
```

Plan without executing:

```powershell
python skills/rf-fingerprint-pipeline/scripts/run.py --preset smoke --dry-run
```

Select another modulation explicitly:

```powershell
python skills/rf-fingerprint-pipeline/scripts/run.py --preset smoke --modulation 16qam --dry-run
```

One run uses one modulation. The contract and detector DAG stay fixed, so a
non-QPSK result is a separate scientific comparison, not a reproduction of the
QPSK baseline.

Formal run after explicit confirmation:

```powershell
conda run -n txfp_dinov3 python skills/rf-fingerprint-pipeline/scripts/run.py --preset formal
```

Reuse the formal 3000-scene detector while generating a new dataset:

```powershell
conda run -n txfp_dinov3 python skills/rf-fingerprint-pipeline/scripts/run.py --preset formal --model-mode use_formal_3000
```

Resume an interrupted run root:

```powershell
conda run -n txfp_dinov3 python skills/rf-fingerprint-pipeline/scripts/run.py --preset smoke --run-root output/codex_pipeline/my_run --resume
```

## Required behavior in Codex

1. Read this skill and the sibling skill contracts before execution.
2. Show the preset, conditions, scene count, model source, run root, and whether
   formal checkpoints can be touched. For `use_formal_3000`, state explicitly
   that the mode is inference-only and does not reproduce the original test set.
3. Ask for confirmation before `formal`, a non-nominal profile, `--force`, or a
   reused run root.
4. Run the orchestrator; do not manually issue a different command sequence.
5. Verify success from the manifest, contract exit codes, artifact list, and
   generated report. A printed "DONE" line alone is not evidence.
6. Report failures with the first failing step, its log path, and the artifact
   that could not be produced.

For a single-stage request, use that stage's own skill instead. This orchestration
skill is only for the complete chain.

## Outputs

```text
<run-root>/
  dataset.h5
  run_manifest.json
  execution_summary.md
  iq_images/
  token_cache/
  checkpoints/          # train_new only
  result/all_channels.json
  report/report.md
  report/combined.json
  report/*.png
  logs/*.log
```
