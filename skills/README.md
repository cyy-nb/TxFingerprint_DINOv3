# RF Fingerprint Skills

## Unified entry point

Use [`rf-fingerprint-agent`](rf-fingerprint-agent/SKILL.md) as the single
user-facing skill. It interprets natural-language requests, selects only the
required internal functions, searches only the current project for validated
inputs, stops at the first failed command or contract check, and returns a run
checklist with commands, exit codes, artifacts, validations, logs, and failure
reasons.

The stage skill directories remain as internal implementation modules and
backward-compatible references. They are not separate choices for the unified
agent.

Four composable stages, one shared contract, and one fixed DAG orchestrator. Each
stage reads and writes files, so it can run alone or be chained; no stage imports
another's internals.

```text
rf-signal-synthesis  ->  dataset.h5
rf-iq-imaging        ->  PNG previews / 448x448 tensors
rf-fingerprint-detect ->  token cache + result.json
rf-report            ->  markdown + heatmaps
rf-fingerprint-pipeline -> one fixed end-to-end run with an evidence manifest
rf-fingerprint-agent-console -> local web planner/executor with approval gates
```

`rf-fingerprint-contracts` is a dependency, not a business stage. It holds the
single definition of feature names, channel names, variant naming, and artifact
schemas, and validates each handoff.

`rf-fingerprint-pipeline` is the Codex-harness orchestration skill. It calls the
five skills above in a fixed order and writes `run_manifest.json` plus
`execution_summary.md`. It does not replace the individual skills.

`research-agent-brief` is the reusable meta-skill for defining a research agent
before building it. It enforces one-question elicitation, professional rewriting,
an explicit decision and evidence contract, and engineering/scientific boundary
separation.

## Locating the project

The scripts are installed outside the repository, so they locate it in this
order: the `RFFI_PROJECT_ROOT` environment variable, an upward search for
`pyproject.toml` plus `scripts/tx_fingerprint/`, then the current directory.
Set the variable when the skills live somewhere unrelated to the experiment:

```powershell
$env:RFFI_PROJECT_ROOT = "D:\Research_Projects\TxFingerprint_DINOv3"
```

```bash
export RFFI_PROJECT_ROOT=/path/to/TxFingerprint_DINOv3
```

Relative CLI paths are resolved against that root, so `--data
datasets/...` works from any working directory.

## Prerequisites

A skill is a thin wrapper: the scientific code, the environment, and the model
weights all stay in the repository. Clone and prepare the repository first, then
install the skills. Nothing below is done by the skill itself.

| Stage | Install from repo root | Weights | GPU |
| --- | --- | --- | --- |
| `rf-signal-synthesis` | `pip install -e ".[synth]"` | no | no |
| `rf-iq-imaging` | `pip install -e .` | no | no |
| `rf-fingerprint-detect` | `pip install -e ".[detect]"` | yes | yes |
| `rf-report` | `pip install -e .` (`".[report]"` for Word) | no | no |
| `rf-fingerprint-contracts` | (installed with the others) | no | no |

The validated environment is `environment.yml`/`environment.lock.yml`
(`txfp_dinov3`, Python 3.11, `torch==2.7.1+cu126`). Run
`python scripts/common/check_environment.py` to see which packages and assets
are present; it exits non-zero when something is missing.

Datasets and token caches are not committed. Regenerate them with the skills
instead of expecting large files in the checkout. DINOv3 weights are gated; see
the repository's `models/README.md` for the license and download steps.

## Install into Codex

Install all five sibling directories by default; the stage scripts look for the
contract validator next to themselves:

```powershell
python scripts/common/install_skills.py --dry-run
python scripts/common/install_skills.py
```

To use just one stage, select it by name. The shared contract is installed
automatically:

```powershell
python scripts/common/install_skills.py --only rf-signal-synthesis
```

The default destination is `$env:CODEX_HOME\skills` or
`$env:USERPROFILE\.codex\skills`. Use `--force` to replace an older installed
copy. The project itself still has to be installed as a Python package and
`RFFI_PROJECT_ROOT` has to point at its checkout.

## Order

```bash
python skills/rf-signal-synthesis/scripts/run.py all
python skills/rf-iq-imaging/scripts/render.py check --data datasets/tx_fingerprint/token_2048_3000scene.h5 --condition awgn
python skills/rf-fingerprint-detect/scripts/run.py all
python skills/rf-report/scripts/report.py results/tx_fingerprint/token_cross_attention/all_channels.json --out-dir results/skill_report
```

## Whole experiment

```powershell
pip install -e ".[full]"
conda run -n txfp_dinov3 python skills/rf-fingerprint-pipeline/scripts/run.py --preset smoke
```

Use `--preset formal` only after confirming the roughly 118 GiB token-cache
requirement. Both presets write under `output/codex_pipeline/<run_id>/`.

## Verify a handoff

```bash
python skills/rf-fingerprint-contracts/scripts/validate.py dataset <data.h5>
python skills/rf-fingerprint-contracts/scripts/validate.py cache <cache_dir> --condition awgn --data <data.h5>
python skills/rf-fingerprint-contracts/scripts/validate.py result <result.json>
```

## Smoke test

The full run needs about 118 GiB of token cache and hours of GPU time. Use a
20-scene subset for a pipeline check, and always give it a separate checkpoint
directory:

```bash
python skills/rf-signal-synthesis/scripts/run.py all --scenes 20 --fresh --pool work/smoke/source_qpsk_iq_len4096_20.h5 --dataset work/smoke/smoke.h5
python skills/rf-fingerprint-detect/scripts/run.py featurize --data work/smoke/smoke.h5 --cache-dir work/smoke/token_cache --conditions awgn
python skills/rf-fingerprint-detect/scripts/run.py train --data work/smoke/smoke.h5 --cache-dir work/smoke/token_cache --checkpoint-dir work/smoke/checkpoints --conditions awgn --epochs 1 --out work/smoke/awgn.json
python skills/rf-report/scripts/report.py work/smoke/awgn.json --out-dir work/smoke/report
```
