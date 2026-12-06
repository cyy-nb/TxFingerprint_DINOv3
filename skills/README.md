# RF Fingerprint Skills

Four composable stages plus one shared contract. Each stage reads and writes files,
so it can run alone or be chained; no stage imports another's internals.

```text
rf-signal-synthesis  ->  dataset.h5
rf-iq-imaging        ->  PNG previews / 448x448 tensors
rf-fingerprint-detect ->  token cache + result.json
rf-report            ->  markdown + heatmaps
```

`rf-fingerprint-contracts` is a dependency, not a business stage. It holds the
single definition of feature names, channel names, variant naming, and artifact
schemas, and validates each handoff.

## Locating the project

The scripts are installed outside the repository, so they locate it in this
order: the `RFFI_PROJECT_ROOT` environment variable, an upward search for
`pyproject.toml` plus `scripts/tx_fingerprint/`, then the current directory.
Set the variable when the skills live somewhere unrelated to the experiment:

```powershell
$env:RFFI_PROJECT_ROOT = "D:\Research_Projects\TxFingerprint_DINOv3"
```

Relative CLI paths are resolved against that root, so `--data
datasets/...` works from any working directory.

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
python skills/rf-signal-synthesis/scripts/run.py dataset --scenes 20 --pool datasets/tx_fingerprint/source_qpsk_iq_len4096.h5 --dataset work/smoke/smoke.h5
python skills/rf-fingerprint-detect/scripts/run.py featurize --data work/smoke/smoke.h5 --cache-dir work/smoke/token_cache --conditions awgn
python skills/rf-fingerprint-detect/scripts/run.py train --data work/smoke/smoke.h5 --cache-dir work/smoke/token_cache --checkpoint-dir work/smoke/checkpoints --conditions awgn --epochs 1 --out work/smoke/awgn.json
python skills/rf-report/scripts/report.py work/smoke/awgn.json --out-dir work/smoke/report
```
