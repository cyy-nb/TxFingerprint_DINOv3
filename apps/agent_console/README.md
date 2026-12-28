# TxFingerprint Agent Console

Local single-user web console for the RF fingerprint experiment. Describe an
experiment in **和 Agent 对话**. The model selected in **模型设置** interprets each
request. The conversation shows questions and replies, while **输出结果** shows
the plan, progress and artifacts. Use **参数面板 · 完整流程** to enter exact
parameters manually or submit the complete workflow.

In the parameter panel, select a skill, adjust its parameters, then click
**提交任务**. Normal executable tasks start
immediately after the server builds and validates the plan. Formal/high-cost
tasks and custom transmitter-profile changes still require explicit confirmation
of their exact configuration in the conversation. Blocked plans never run.
Each run stores its plan and engineering evidence. Refreshing the page or opening
history never executes a pending plan; older ordinary plans retain a single
**执行** button without a checkbox or confirmation popup.

API clients can opt in with `auto_execute: true` on
`POST /api/skills/{skill_id}/plan`; the default remains plan-only. The server
independently checks risk and profile changes, so this flag never authorizes a
high-cost run. Explicit execution still requires the matching plan hash and,
when applicable, high-cost confirmation.

## Projects and conversations

The sidebar organizes conversations into projects and a recent-conversations
list. Create a project for an experiment, then use **新聊天** to start another
conversation in that project. A conversation can contain multiple skill runs;
their plans, results and artifacts appear chronologically in the conversation
output, without a second history-navigation bar. Each task keeps its own status
and explicit deletion confirmation.
Creating a project or conversation never launches an experiment or creates
signal data.

Search the sidebar to find conversations. Conversation settings let you rename
a conversation or move it into another project (or out of projects). Existing
conversation history remains available as **历史会话** after upgrading. Project
membership is organizational metadata: it does not move, copy or delete any
dataset, checkpoint, report or run directory. Conversation menus close when the
pointer leaves, on outside clicks, on keyboard focus leaving, or on Escape.
**删除聊天** takes effect immediately without a second confirmation and removes the conversation from both sidebar
lists, clearing its pending draft. It retains experiment files, runs and internal
evidence links using a persistent soft-delete marker. **删除项目** also takes effect
immediately, removing the project and all its conversations from both sidebar
lists without moving them to **未分组**. Their server and browser parameter drafts
are cleared; experiment files, runs and internal evidence associations remain
intact using persistent soft-delete markers. If the current conversation is
removed, the console switches to another available conversation or an empty
workspace. Both operations
are blocked while an experiment is running. The existing explicit task-data
deletion confirmation remains separate because that operation deletes files.

For panel-based skills, automatic input matching inside a project uses completed
artifacts from that project, including its other conversations. If there is no
matching artifact, select an input file explicitly or run the upstream skill.
Conversations outside projects retain the existing global automatic matching.
Manual paths can deliberately reference data outside the current project;
projects are not a filesystem or security sandbox. Legacy free-text API input
discovery is unchanged.

Unsubmitted parameter drafts are remembered separately for each conversation in
the same browser, including the preset and custom output destination. Switching
conversations or refreshing the page does not submit or execute a draft.

Projects and conversations are stored in the console's existing SQLite database
under `output/agent_runs`. They are local history, not separate Git repositories,
and are not published to GitHub.

Workspace regression checks (no model training):

```powershell
conda run -n txfp_dinov3 python -m unittest apps.agent_console.tests.test_workspace -v
node --test apps/agent_console/tests/test_workspace_frontend.cjs
```

In **信号生成** or **完整流程**, use **生成信道** to toggle AWGN and
Rayleigh and enter the Rician K values in dB. For a K=15-only dataset, clear
both checkboxes and enter `15`. The new dataset uses local Sig53 baseband.
The Web Agent does not apply an implicit five-channel default. If generation
channels are missing, chat asks one question and the panel requires an explicit
selection. The full pipeline uses the exact planned channels to populate
imaging and detection, and defaults both to every generated channel unless the
user narrows their scope. Adding a channel appends it to the current selection;
changing a K value replaces only the selected old value. Completion summaries
and result tables are built from the channels recorded in that run, including
custom K.

Each conversation has its own pending-request state. While one conversation is
waiting for the model or planning a task, another conversation can still be
selected and used. Cloud-model conversations can progress concurrently; local
model requests remain serialized to protect GPU memory.

IQ imaging and fingerprint detection can match a dataset from a completed
Web Agent task or use a manually supplied file path. Reporting likewise accepts
a matched or manually supplied detection result. The plan shows the selected
input path before execution. Use the all-channels checkbox in detection to
select every channel in the selected dataset, or select a subset.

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
The chart uses muted colors and distinct markers, thicker lines, horizontal
gridlines, a bottom legend, and three-decimal endpoint labels. Only AUC shows
the chance baseline at 0.5. Presentation changes do not modify result values;
existing completed report files are not overwritten by an update.
The markdown report embeds the chart. The chat bubble previews up to two PNGs,
prioritizing the line chart, followed by IQ previews and heatmaps. Click a preview
to open the full image; all files remain in the collapsed artifact list.

Standalone signal generation and the complete workflow read baseband IQ from
the local Sig53 clean training split under `datasets/sig53/`. The modulation
selector lists the categories and sample counts in that dataset. Each plan uses
one modulation, with QPSK as the default. Ask for all 53 modulations in chat to
prepare separate plans by category. Each plan records the source selection and
writes derived outputs to its own run directory after confirmation.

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

### Windows one-click launch

After installing the environment, double-click `Start Web Agent.cmd` in the
repository root. It starts a hidden background server, waits until the local
health check passes, then opens the default browser. Repeated launches reuse
the running server instead of starting duplicates. Closing the browser does
not stop the server; restarting Windows does. No experiment starts automatically.

To create a desktop shortcut (one time), run from the repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File apps/agent_console/start.ps1 -InstallShortcut
```

If Conda is not found automatically, append
`-CondaExe "C:\your-conda\Scripts\conda.exe"`. The shortcut remembers this path
and the checkout location. Recreate it if either is moved. The execution-policy
option applies only to this launcher process; it does not change Windows policy.
Startup failures show diagnostics; server logs are under
`output/agent_console_service/launcher_*/`. An occupied port belonging to a
different service or checkout is reported, not killed or reused. For diagnostics,
`-NoBrowser` checks/starts the service without opening a browser; `-Port 8766`
uses another loopback port. The default remains `127.0.0.1:8765`.

### Terminal launch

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
published result; new data and model training are separate tasks. Constructing
derived datasets from local Sig53 also runs on CPU. Detection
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

### Cloud / local model switching

In **模型设置**, choose **云端模型** or **本地 Ollama**, then click
**使用已保存配置** (or **保存并使用** after editing). Merely changing the
dropdown does not change the active provider. The cloud URL, model and key stay
in the original `output/agent_console_model.json`; local settings and the active
provider are separate in `output/agent_console_model_profiles.json`. Cloud keys
are never inherited by local requests. No API returns a key.

The local preset is `qwen3.5:4b` at `http://127.0.0.1:11434/v1`, without a key.
It uses Ollama's native JSON API, disables thinking for intent routing, and
keeps the model cached for 10 idle minutes (`keep_alive: "10m"`). Context is limited
to 8192 tokens. Consecutive requests reuse loaded weights and Ollama's prompt cache.
Opening the console with the local provider active starts an empty Ollama chat
request in the background with the same context and cache settings. The page
remains usable during this preload. Switching to a saved local model also
preloads it. A message sent during preload waits for loading to finish.
Local requests are paused during experiments. An experiment waits for any in-flight
local request, unloads the models used by this Web Agent, and verifies they are
absent from Ollama's loaded-model list before executing any experiment command.
Failure to confirm unloading prevents execution. The key-free registry at
`output/agent_runs/local_model_sessions.json` survives Web Agent restarts and
provider switches. Idle expiry also releases the model. Opening the page starts
a cold load earlier. Once weights are loaded, a new message can reuse them until
idle expiry or experiment startup.

On this installation, Ollama and weights are under `D:\AI\Ollama`, with weights
in its `models` subdirectory. The desktop launcher also starts the loopback-only
Ollama service if `output/agent_console_local_runtime.json` exists. It contains
`executable` and `models_dir` absolute paths and is machine-local, not committed.
Optional `llm_library`, `flash_attention` and `kv_cache_type` fields select the
machine's Ollama backend. This GTX 1660 Ti installation uses `cuda_v12`, Flash
Attention off, and `f16` cache for compatibility. Ollama cloud features are disabled;
this does not affect the Web Agent's separate cloud-provider configuration.
Other clones need their own Ollama installation and model download; they do not
require this machine's D-drive layout. The service starts without loading a model;
after a request its GPU model memory remains cached until idle expiry or the next
experiment. No Windows startup task is added.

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

- Each new experiment dataset uses one user-selected local Sig53 modulation.
  The QPSK default uses the existing transmitter profile and detection protocol.
- The model planner only classifies intent. If `AGENT_MODEL_*` is unset or the
  model fails validation, the keyword heuristic still recognizes pipeline,
  signal synthesis, IQ imaging, detection, and report requests.
- `formal`, high-cost work, blocked/overwritten outputs, and new experiments
  require explicit user confirmation before execution.
- The exploratory agent loop and external literature search are not implemented.
