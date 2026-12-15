# TxFingerprint_DINOv3

Transmitter-fingerprint presence detection with frozen DINOv3 representations.
The repository contains the data generator, IQ image front end, token detector,
result report, four reusable Codex stage skills, and one whole-pipeline
orchestration skill.

This is a controlled simulation study, not an over-the-air device recognition
system. It uses one virtual transmitter, an ideal receiver, QPSK baseband
captures, and a fixed 10 dB SNR.

## What the experiment does

Each scene pairs a transmitter with all impairments enabled (`all_on`) against
six captures that disable one impairment at a time (`without_X`). A detector
therefore answers a presence question for each fingerprint rather than
classifying a device identity.

```text
Independently synthesized QPSK waveforms (fresh per request)
    -> AWGN / Rayleigh / Rician K=0,6,12 dB
    -> paired all_on / without_X captures
    -> constellation-density and raw-IQ images
    -> frozen DINOv3 ViT-S/16 patch tokens
    -> two-way token cross-attention
    -> per-fingerprint AUC, PD, and PFA
```

The main run contains 3000 independent scenes, 105,000 captures, and a
2100/450/450 scene split. Scene and base-waveform leakage is checked before
training. The validation negatives select a 5% target PFA threshold; the test
split is scored once with the network in evaluation mode.

## Transmitter profiles

The six impairment types, seven paired variants, and five channel conditions are
fixed experimental definitions. The strength of each impairment can be changed
with a versioned profile without touching the downstream skills:

Start a custom run from
`configs/transmitter_profiles/qpsk_custom_template.json`, give the copied file a
new `profile_id`, and change the impairment strengths you want to test.

```powershell
python skills/rf-signal-synthesis/scripts/run.py dataset --scenes 200 `
  --profile configs/transmitter_profiles/qpsk_custom_v1.json `
  --dataset work/custom/custom.h5
```

Omitting `--profile` uses `qpsk_nominal_v1`, which is numerically identical to
the published main experiment. Outputs record `profile_id` and
`profile_sha256`; the image, detection, and report skills still consume the same
HDF5 schema. `--k-dbs` accepts only the published `0,6,12`; custom channel sets
require a new contract version rather than a partially supported CLI value.

## Main results

Six fingerprints, five channel conditions, measured on the held-out test split:

| Channel | Macro AUC | Macro PD | Macro PFA |
| --- | ---: | ---: | ---: |
| AWGN | 0.9529 | 0.8337 | 0.0615 |
| Rayleigh | 0.7723 | 0.4930 | 0.0619 |
| Rician K=0 dB | 0.7754 | 0.4770 | 0.0452 |
| Rician K=6 dB | 0.7769 | 0.5052 | 0.0400 |
| Rician K=12 dB | 0.8168 | 0.5704 | 0.0478 |

The macro average hides important heterogeneity. IQ amplitude and PA
nonlinearity remain strong under fading, CFO degrades sharply without a LOS
component, and IQ phase and DC offset are near the chance level in the tested
fading conditions. See the
[full result table](results/tx_fingerprint/token_cross_attention/all_channels.md)
and [experiment overview](docs/tx_fingerprint/论文实验总览.md).

## Quick start

```powershell
git clone https://github.com/cyy-nb/TxFingerprint_DINOv3.git
cd TxFingerprint_DINOv3
conda env create -f environment.yml
conda activate txfp_dinov3
pip install -e ".[agent]"
```

### Web Agent / 网页实验工作台

在仓库根目录启动（Windows PowerShell 和 Linux 均可）：

```bash
conda run --no-capture-output -n txfp_dinov3 python -m apps.agent_console.run
```

浏览器打开 <http://127.0.0.1:8765>，保持启动终端运行。选择技能、调整参数，
生成计划后确认执行；支持单阶段和完整流程。无需 Codex 或大模型 API key。
可选的大模型连接可在网页右上角“模型设置”中填写自己的 URL、key 和模型名。

首次使用可选择“结果报告”，手动指定仓库内的
`results/tx_fingerprint/token_cross_attention/all_channels.json`，在 CPU 上生成
报告、热图和折线图。信号生成也使用 CPU，每次独立生成新波形。
指纹检测需要按下文下载 DINOv3 权重；新克隆请选择“新数据集重新训练”。
“使用正式 3000 样本模型”需要自行提供训练检查点，仓库不包含这些文件。

历史任务、生成数据和模型连接设置在首次启动后保存在本机 `output/`，
不会随克隆同步。新机器安装和故障处理详见
[Web Agent 使用说明](apps/agent_console/README.md)。

Dependencies are split by pipeline stage, so you only install what you use.
From the repository root, with the environment active:

```powershell
pip install -e ".[synth]"    # rf-signal-synthesis (adds torchsig)
pip install -e .             # rf-iq-imaging and rf-report (core only)
pip install -e ".[detect]"   # rf-fingerprint-detect (adds huggingface-hub)
pip install -e ".[report]"   # Word report export (adds python-docx)
pip install -e ".[full]"     # everything, matches environment.lock.yml
```

`environment.yml` already installs the full set, so the stage extras matter when
you build a smaller environment yourself. Run
`python scripts/common/check_environment.py` to list versions, missing packages,
weights, and data; it exits non-zero if anything required is absent.

The DINOv3 checkpoint is gated. Accept its license on Hugging Face, then
download it into the expected local directory:

```powershell
hf auth login
python scripts/common/download_backbone.py
```

Datasets and token caches are not committed to Git. Regenerate the dataset with
`rf-signal-synthesis`; the detector writes its own token cache. A 3000-scene
five-condition cache is roughly 118 GiB, so plan the target volume first.

Run a 20-scene interface check without touching the formal checkpoints:

```powershell
$env:RFFI_PROJECT_ROOT = (Get-Location).Path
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

The full cache is about 118 GiB and takes hours. Exact commands, smoke-test
expectations, and verification steps are in [docs/REPRODUCING.md](docs/REPRODUCING.md).
For a machine that has never seen this project, including skill installation and
per-stage setup, follow [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md).

## Reusable skills

The pipeline is split into four independent business stages, one shared artifact
contract, one whole-pipeline orchestrator, and one reusable agent-design skill:

| Skill | Input | Output |
| --- | --- | --- |
| `rf-signal-synthesis` | QPSK source pool and channel settings | paired HDF5 dataset |
| `rf-iq-imaging` | complex IQ | fixed-scale 448 x 448 images |
| `rf-fingerprint-detect` | dataset and images | token cache, checkpoint, result JSON |
| `rf-report` | result JSON | markdown tables and heatmaps |
| `rf-fingerprint-contracts` | dataset, cache, or result | format and invariant check |
| `rf-fingerprint-pipeline` | preset or explicit paths | fixed end-to-end run plus evidence manifest |
| `research-agent-brief` | experiment request | evidence-driven agent specification and reusable skill |

Optionally install the eight sibling skill directories into Codex with:

```powershell
python scripts/common/install_skills.py --dry-run
python scripts/common/install_skills.py
```

For one stage only, pass `--only rf-signal-synthesis`; its shared contract is
installed automatically.

Run the complete chain through Codex with:

```powershell
conda run -n txfp_dinov3 python skills/rf-fingerprint-pipeline/scripts/run.py --preset smoke
```

The orchestrator invokes the existing stage skills, validates every handoff, and
writes `output/codex_pipeline/<run_id>/run_manifest.json`. Engineering success is
reported separately from scientific interpretation.

See [skills/README.md](skills/README.md) for standalone use and handoff
details. The project checkout must remain available because the skills reuse
the scientific implementation in `src/txfpdinov3` and
`scripts/tx_fingerprint`.

## Data and model files

The 18.8 MB base QPSK pool is included. Derived datasets, token caches,
checkpoints, and DINOv3 weights are excluded from Git. They are reproducible
from the commands above; see
[datasets/tx_fingerprint/README.md](datasets/tx_fingerprint/README.md) and
[models/README.md](models/README.md).

## Repository layout

```text
src/txfpdinov3/            channels, impairments, imaging, models, metrics
scripts/tx_fingerprint/    numbered experiment entry points
scripts/common/            environment, backbone, and skill install helpers
skills/                    four pipeline skills plus shared contracts
configs/                   project path and seed settings
docs/                      reproduction and paper-facing experiment notes
results/                   frozen metrics, figures, and technical reports
tests/                     core, report, and inference-mode regressions
```

## Scope and limitations

- The detector is a frozen-backbone probe, not a fine-tuned ViT.
- Receiver impairments, real RF front ends, and over-the-air channels are not
  modeled.
- The experiment uses one virtual transmitter profile, so the results do not
  establish cross-device generalization.
- PD must be read together with the measured PFA; the target is 5%, not a
  guarantee that every condition achieves exactly 5%.
- CUDA determinism is not forced. Re-runs are expected to agree statistically,
  not bit-for-bit.

## License

Project code is released under the MIT License. DINOv3 weights and model files
remain under the upstream DINOv3 license; they are not redistributed here.
Third-party reference papers are linked rather than copied into the repository.
