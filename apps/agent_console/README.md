# TxFingerprint Agent Console

Local single-user web console for the RF fingerprint experiment. Select a skill,
adjust its parameters, then confirm the generated plan in the conversation.
Each run stores engineering evidence.

IQ imaging and fingerprint detection can match a dataset from a completed
Web Agent task or use a manually supplied file path. Reporting likewise accepts
a matched or manually supplied detection result. The plan shows the selected
input path before execution. Use the all-channels checkbox in detection to
select all five channels, or select an individual subset.

Fingerprint detection exposes a model-source selector:

- `新数据集重新训练` trains a new detection head on the selected dataset.
- `使用正式 3000 样本模型（仅评估）` reuses the existing five-channel formal
  checkpoints for inference only. It still extracts tokens for the new dataset,
  but does not train or overwrite the formal model. This is a cross-dataset
  evaluation, not a rerun of the original formal test set; training epochs are
  disabled in this mode.

Every skill offers automatic saving or a custom destination. With a custom
destination, select an existing directory. The console creates a dedicated
task folder inside it for outputs, logs and evidence. The plan and result
show that folder's path.

The complete-flow panel contains four parameter groups: signal synthesis,
IQ imaging, fingerprint detection, and reporting. `smoke` and `formal` initialize
the values; each group can then be edited. Switching presets preserves manually
edited values. Dataset and result paths connect automatically within a fresh
run directory. The existing dual-branch detector uses 2048 IQ samples, so that
length stays fixed in the complete flow. Imaging choices affect previews only.
Image type and appearance are separate: every type supports grayscale or Turbo
pseudocolor (the Web Agent default). These choices change exported PNG previews,
not the signal data, model inputs, or detection caches.

Completed messages first describe what the selected skill accomplished, including
available signal counts, modulation, SNR, image type and count, or detection training
settings. They also show a short status, timing, key outputs, and one save
directory. Expand the file/details section to see every artifact, file sizes,
contract results, evidence, and failure logs. Directory and file paths can be
copied using the adjacent buttons. Historical results use the same presentation.
Reports include a `report/line_chart.png` figure with AUC, detection rate (PD),
and measured false-alarm rate (PFA) in three panels. Each channel is a separate
line across the six fingerprint categories, including reports for a single
channel. Heatmap metric selection does not remove any of these three panels.
The markdown report embeds the chart. The chat bubble previews up to two PNGs,
prioritizing the line chart, followed by IQ previews and heatmaps. Click a preview
to open the full image; all files remain in the collapsed artifact list.

Signal generation always creates an independent fresh pool for the requested
number of waveforms, for both standalone and complete-flow runs and both presets.
The original 600-waveform base pool has been removed at the user's request.
Extension requests and legacy plans without independent generation are rejected.
An identical seed and configuration remain reproducible; each new request writes
to a new run directory.

The signal-synthesis form also exposes a modulation selector. Each dataset uses
exactly one TorchSig constellation selected by the user (`qpsk` by default, plus
BPSK, higher-order PSK/QAM/APSK, ASK, and OOK). The selected modulation is written
to both the source-pool metadata and dataset attributes. The existing contract and
dual-DINOv3 fingerprint protocol are unchanged; changing modulation creates a new
scientific comparison rather than reproducing the QPSK baseline.

## What Works

- Fixed DAG planning through `skills/rf-fingerprint-pipeline/scripts/run.py
  --dry-run`.
- Single-stage planning through the same DAG, with missing upstream artifacts
  added automatically.
- Standalone signal synthesis recognizes requests such as `生成30个信号` and
  overrides the dry-run `--scenes` value within 1–10000.
- Existing-but-invalid artifacts and existing target outputs block execution
  instead of being silently regenerated or overwritten.
- Background execution with per-step logs, SSE streaming, an
  `agent_manifest.json`, and `execution_summary.md`.
- Artifact existence, size, SHA256, and contract results in the manifest.
- `formal` plans require a second high-cost confirmation before execution.
- OpenAI-compatible intent parsing with strict JSON validation; invalid or
  unavailable model output falls back to the keyword heuristic.
- Chat-style transcript: every request gets a natural-language plan reply,
  running progress, and a final engineering summary after completion.

The exploratory read-only tool loop is not connected yet.

## Install

On a new machine, clone the repository and create the validated environment:

```bash
git clone https://github.com/cyy-nb/TxFingerprint_DINOv3.git
cd TxFingerprint_DINOv3
conda env create -f environment.yml
conda activate txfp_dinov3
pip install -e ".[agent]"
```

If the project environment already exists, update the editable installation:

```powershell
conda run -n txfp_dinov3 pip install -e ".[agent]"
```

## Run

From the repository root:

```powershell
conda run --no-capture-output -n txfp_dinov3 python -m apps.agent_console.run
```

Open <http://127.0.0.1:8765>.

Keep the terminal running. Stop with Ctrl+C. Run the command from the repository
root; the console uses the checkout's `apps/` and `skills/` directories. A Codex
installation and copying skills to `~/.codex/skills` are not required for the web UI.

### First task on a fresh clone

1. Select **结果报告**.
2. Select manual input and enter
   `results/tx_fingerprint/token_cross_attention/all_channels.json`.
3. Keep automatic saving, generate the plan, review it, and confirm execution.
4. The result shows the report path, heatmaps, and the AUC/PD/PFA line chart.

This first task needs only CPU and bundled result JSON. It summarizes the
published result; new data and model training are separate tasks. Signal
generation also runs on CPU and always synthesizes fresh waveforms. Detection
needs the gated DINOv3 backbone: accept its license, run `hf auth login`, then
`python scripts/common/download_backbone.py`. Use a CUDA-capable GPU for the
validated detector workflow. Start with the smoke preset before larger runs.

The formal 3000-sample detection heads under
`work/tx_fingerprint/token_checkpoints` are not included in Git. On a fresh clone,
select **新数据集重新训练**. The reuse option only works after separately providing
compatible checkpoints at that location.

No model connection is needed for skill buttons and parameter panels. Optional
model URL, key, and name can be configured in **模型设置**. Each user supplies their
own credentials. The local settings file is `output/agent_console_model.json`;
generated data, settings, logs, and SQLite history are ignored by Git.

### Troubleshooting startup

- `No module named apps`: change into the repository root before starting.
- Missing `fastapi`, `uvicorn`, or `httpx`: run `pip install -e ".[agent]"`
  in the same environment as the server.
- Browser cannot connect: check the terminal for an error and leave it running.
  If port 8765 is occupied, set `AGENT_CONSOLE_PORT` to another port and use that
  port in the browser URL.
- Missing dataset or checkpoints: select the appropriate existing input file,
  or run signal generation / training first. A clone starts with empty history.

## Configuration

| Variable | Purpose |
| --- | --- |
| `RFFI_PROJECT_ROOT` | Repository checkout |
| `AGENT_CONSOLE_OUTPUT_ROOT` | Run state and artifacts; defaults to `output/agent_runs` |
| `AGENT_CONSOLE_HOST` | Bind address; defaults to `127.0.0.1` |
| `AGENT_CONSOLE_PORT` | Port; defaults to `8765` |
| `AGENT_MODEL_BASE_URL` | OpenAI-compatible endpoint |
| `AGENT_MODEL_API_KEY` | Server-side API key |
| `AGENT_MODEL_NAME` | Model name |

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Backend, execution, planner, and model status |
| `GET` | `/api/tools` | Registered tool capabilities |
| `GET` | `/api/runs` | Recent runs |
| `POST` | `/api/runs` | Plan a request |
| `GET` | `/api/runs/{id}` | Run state and plan |
| `DELETE` | `/api/runs/{id}` | Permanently remove one confirmed task and its run directory |
| `GET` | `/api/runs/{id}/evidence` | Manifest and execution summary |
| `POST` | `/api/runs/{id}/execute` | Start an approved plan |
| `GET` | `/api/runs/{id}/events` | SSE execution stream |

Execute requires the run to be `planned`, the exact `plan_hash`, and
`confirmation: true`. A `formal` plan also requires
`high_cost_confirmation: true`.

Each history task has a Delete action. The dialog shows the task ID and absolute
directory. Click `确认删除` to proceed. Deletion removes the entire
task directory (data, images, reports, checkpoints, caches, logs, and evidence),
its database record, events, linked messages, and matching draft. This cannot be
undone. External input files, other tasks, and model configuration are preserved.
Deletion is refused while any task is planning/running, for unsafe paths/links,
or when existing outputs lie outside the task directory. The API requires
`{"confirmation": true, "run_id": "<the same id as the URL>"}`.

## Test

```powershell
conda run -n txfp_dinov3 python -m unittest discover -s apps/agent_console/tests -t . -v
```

## Update Cleanup

After a Web Agent update, stop its service and finish any tests, then preview
and apply maintenance:

```powershell
conda run -n txfp_dinov3 python -m apps.agent_console.maintenance
conda run -n txfp_dinov3 python -m apps.agent_console.maintenance --apply
```

This deletes empty unexecuted plans, obsolete chat dialogue, and the dedicated
`output/agent_console_test_tmp` tree. Completed runs, failures and their artifacts,
plans containing files, and model settings are retained. Final result/error
messages remain available. Planned runs saved outside the default task root and
their linked dialogue are retained for explicit deletion from the history panel.
The latest audit is written to
`output/agent_console_cleanup_latest.json`. Restart the web service afterwards.

## Evidence Standard

A run is reported as engineering-complete only when:

1. every command exits 0;
2. expected artifacts exist and are readable;
3. applicable contract checks pass;
4. the manifest and summary paths are available.

Engineering success is not scientific success. The manifest keeps
`scientific_status: "not_assessed"`; the user interprets the generated report.

## Current Boundary

- Signal synthesis supports one user-selected modulation per independent dataset;
  the default remains QPSK. Profiles, splits, channels, variants, contracts, and
  the dual-DINOv3 detection definition are unchanged.
- The model planner only classifies intent. If `AGENT_MODEL_*` is unset or the
  model fails validation, the keyword heuristic still recognizes pipeline,
  signal synthesis, IQ imaging, detection, and report requests.
- `formal`, high-cost work, blocked/overwritten outputs, and new experiments
  require explicit user confirmation before execution.
- The exploratory agent loop and external literature search are not implemented.
