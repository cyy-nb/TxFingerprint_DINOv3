---
name: rf-fingerprint-agent-console
description: Launch and operate the local web agent console for the RF fingerprint experiment. Use when the request is to plan, confirm, execute, monitor, or audit experiment runs through the chat-style console rather than calling a stage script directly.
metadata:
  short-description: Operate the local RF fingerprint agent console
---

# RF Fingerprint Agent Console

Local single-user FastAPI + SSE console at <http://127.0.0.1:8765>. It wraps the
existing fixed DAG and stage skills; it does not reimplement scientific logic.

## Start

From the repository root:

```powershell
conda run -n txfp_dinov3 python -m apps.agent_console.run
```

Optional OpenAI-compatible intent parsing:

```powershell
$env:AGENT_MODEL_BASE_URL = "https://api.example.com/v1"
$env:AGENT_MODEL_API_KEY = "..."
$env:AGENT_MODEL_NAME = "model-name"
```

If the model is unset, unreachable, or returns invalid JSON, the keyword
heuristic is used. The model only classifies intent; it never writes shell
commands.

## Fixed DAG

Whole-experiment requests come from
`skills/rf-fingerprint-pipeline/scripts/run.py --dry-run`:

```text
signal_synthesis
validate_dataset
image_check
image_export
fingerprint_detect
validate_result
report
validate_report
```

Single-stage requests use the same DAG and add missing upstream steps:

- signal synthesis accepts an explicit count such as `生成30个信号`; the
  dry-run `--scenes` value is overridden and shown in the plan before approval;
- the signal-synthesis panel exposes one modulation selection per dataset
  (`qpsk` by default, plus BPSK, PSK/QAM/APSK, ASK, and OOK); the chosen value is
  written into the pool and dataset metadata;
- detection/report missing `dataset.h5` -> add synthesis + dataset contract;
- report missing a result -> add detection + result contract;
- existing upstream artifact passes its contract -> skip regeneration;
- existing artifact fails its contract -> block, do not silently regenerate;
- target artifact already exists -> block, do not silently overwrite.

## Approval Gates

- Every execution requires the exact `plan_hash` and `confirmation: true`.
- `formal` also requires `high_cost_confirmation: true`.
- Show scenes, conditions, epochs, token-cache estimate (~118 GiB), run root,
  and checkpoint directory before a formal approval.
- Never bypass the formal gate through automatic upstream completion.
- Never overwrite checkpoints, run roots, or existing targets without explicit
  user approval.

## Evidence

Each run writes under `output/agent_runs/<run_id>/`:

```text
agent_manifest.json
execution_summary.md
logs/NN_<step>.log
artifacts/...
```

The manifest records command, exit code, duration, log path, artifact existence,
size, SHA256, contract results, failure step, and
`scientific_status: "not_assessed"`.

Report engineering success only when:

1. every command exits 0;
2. expected artifacts exist and are readable;
3. applicable contract checks pass;
4. manifest and summary paths are available.

Scientific interpretation belongs to the user.

## Current Boundary

Implemented: fixed-DAG planning, stage planning with upstream completion,
approval gates, background execution, SSE logs, evidence manifest, formal
second confirmation, and model/heuristic intent parsing.

Not implemented: the exploratory autonomous read-only tool loop and external
literature or web search.
