# Reproducing the experiment

## 1. Environment

```powershell
conda env create -f environment.yml
conda activate txfp_dinov3
pip install -e .
python scripts/common/check_environment.py
```

The lock file `environment.lock.yml` records the original Windows/CUDA
environment. A 6 GB GPU is enough for frozen feature extraction and the small
detection head; full ViT fine-tuning is not part of this project.

`environment.yml` installs every dependency at once. If you prefer a smaller
environment, install the project per stage instead:

| Stage | Command | Extra packages |
| --- | --- | --- |
| `rf-signal-synthesis` | `pip install -e ".[synth]"` | `torchsig` |
| `rf-iq-imaging` | `pip install -e .` | core only |
| `rf-fingerprint-detect` | `pip install -e ".[detect]"` | `huggingface-hub` |
| `rf-report` | `pip install -e ".[report]"` | `python-docx` for Word export |

`check_environment.py` probes each dependency instead of importing everything at
the top level, so a partial install still prints a readable list of what is
missing. It exits non-zero when a required package, the weights, or the config is
absent.

## 2. Backbone

The DINOv3 checkpoint is gated. Accept the license on Hugging Face, then run:

```powershell
hf auth login
python scripts/common/download_backbone.py
```

The expected local directory is
`models/facebook/dinov3-vits16-pretrain-lvd1689m`.

## 3. Smoke test

A 20-scene run checks the interfaces without touching formal checkpoints:

```powershell
$env:RFFI_PROJECT_ROOT = (Get-Location).Path
python scripts/common/install_skills.py --dry-run
python scripts/common/install_skills.py
python skills/rf-signal-synthesis/scripts/run.py dataset --scenes 20 `
  --pool datasets/tx_fingerprint/source_qpsk_iq_len4096.h5 `
  --dataset work/smoke/smoke.h5
python skills/rf-fingerprint-detect/scripts/run.py all `
  --data work/smoke/smoke.h5 `
  --cache-dir work/smoke/token_cache `
  --checkpoint-dir work/smoke/checkpoints `
  --conditions awgn --epochs 1 `
  --out work/smoke/awgn.json
python skills/rf-report/scripts/report.py work/smoke/awgn.json --out-dir work/smoke/report
```

The repository checkout must stay on disk because the installed skills call the
scripts here. On Linux, replace the first line with
`export RFFI_PROJECT_ROOT="$PWD"`.

Use the report and image skill independently when inspecting an existing
capture or a third-party result.

## 4. Full run

This regenerates the 3000-scene dataset from the committed 600-waveform base
pool. The token cache is about 118 GiB and the full run takes hours on the
reference GPU.

```powershell
python skills/rf-signal-synthesis/scripts/run.py all --scenes 3000
python skills/rf-fingerprint-detect/scripts/run.py all
python skills/rf-report/scripts/report.py `
  results/tx_fingerprint/token_cross_attention/all_channels.json `
  --out-dir results/skill_report
```

### Fingerprint-strength profiles

Keep the default profile for the published main results. To run a paired
strength-sensitivity study, copy the template at
`configs/transmitter_profiles/qpsk_custom_template.json`, assign a new
`profile_id`, change only the eight impairment values, and pass it to the
synthesis skill:

```powershell
python skills/rf-signal-synthesis/scripts/run.py dataset --scenes 200 `
  --profile configs/transmitter_profiles/qpsk_custom_v1.json `
  --dataset work/custom/custom.h5
```

The template uses the nominal values as a valid starting point. Values outside
the documented hard bounds are rejected by the profile loader before generation
starts.

Do not compare thresholds fitted under different profiles without recalibration.
Use AUC for paired strength comparisons, and refit the 5% target-PFA threshold on
each profile's validation negatives. The dataset records the profile identifier
and SHA-256 digest so results cannot be silently mixed.

To score with a checkpoint rather than retrain, use
`skills/rf-fingerprint-detect/scripts/predict.py`; the entry point refuses
mismatched data, condition, token count, or cache shape.

## 5. Verification

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -v
python skills/rf-fingerprint-contracts/scripts/validate.py result results/tx_fingerprint/token_cross_attention/all_channels.json
```

The reported numbers apply to simulated data, one virtual transmitter, an ideal
receiver, and a fixed 10 dB SNR. They are not over-the-air or cross-device
generalization results.
