---
name: rf-fingerprint-agent
description: Plan or run RF fingerprint experiments from natural-language requests using one skill. Use for signal synthesis, IQ or constellation imaging, fingerprint detection or training, experiment reports, artifact validation, and complete runs. Select the smallest requested function set and return auditable engineering evidence for execution.
metadata:
  short-description: Run and verify RF fingerprint experiments
---

# RF Fingerprint Agent

## Goal and boundary

Use this single entry point. The repository stage scripts implement the internal
functions and own scientific algorithms, dataset splits, and experiment defaults.
Certify execution and artifact integrity. Leave scientific interpretation to the user.

## Request interpretation

Use [intent routing](references/intent-routing.md) and the
[parameter catalog](references/parameter-catalog.md). An explicit single-function
request runs that function and its applicable checks. If a required input is
missing, ask one focused question. For a broad request, include only stages
needed for the requested outcome. Select `pipeline` only for the complete experiment.

## Invocation modes

Both modes use `$rf-fingerprint-agent`. Choose the mode from the user's request
separately from the functions selected for the task.

### Plan only (只生成实验计划)

For requests such as “先给我一个生成 30 个 QPSK 信号的计划” or “先预演”,
complete planning steps 1–3 below. Return the `request_plan.json` path and
summarize the inputs, parameters, planned commands, expected artifacts, and any
confirmation requirements. Stop after planning. Proceed to execution only on a
later request from the user, with the same confirmation rules as an execution request.

### Execute (实际执行实验)

For requests such as “直接生成 30 个 QPSK 信号” or “按上面的计划执行”,
create a validated plan or recheck the existing plan before execution. Apply the
confirmation rules, run the approved steps, and return the artifact paths, check
results, and `run_checklist.json`.

## Current-project information contract

Follow [current-project discovery](references/current-project-discovery.md).
Automatically reuse only readable, validated artifacts from this checkout that
match the request. Ask for a path when no match exists. Recheck the appropriate
input contract before consumption when the evidence is unavailable or stale.
Honor user-provided paths and record their provenance.

Work from the verified checkout with `RFFI_PROJECT_ROOT` set to it when invoking
an installed skill. Run from the `txfp_dinov3` Conda environment.

## Fixed DAG and stopping rule

1. Use `scripts/preflight.py --project-root .` to check local prerequisites.
2. Resolve parameters, provenance, the run directory, and exact stage argv into
   a draft. See [the contracts-only draft](examples/contracts-only.md). Include output
   validators as steps and link them using `contract_steps`. Give each output a
   concrete expected path. For a complete experiment use the canonical
   `skills/rf-fingerprint-pipeline/scripts/run.py ... --dry-run` with the same
   arguments intended for execution. Store its JSON outside the new run directory.
3. Seal the draft with the agent's plan builder:

   ```powershell
   conda run -n txfp_dinov3 python skills/rf-fingerprint-agent/scripts/build_plan.py draft.json --project-root .
   ```

   Add `--pipeline-dry-run native_plan.json` for the complete experiment. It
   imports the native runner's ordered child commands. The builder writes
   `request_plan.json` into the run directory.
4. For execution requests, apply the confirmation rules below. For partial work run
   `scripts/run_planned_steps.py <request_plan.json>` in the same environment.
   For the complete experiment run the canonical pipeline command with the same
   arguments and without `--dry-run`. Both routes produce `run_manifest.json`.
5. Stop at the first failed command, missing or unreadable required artifact,
   or failed contract. Mark the task incomplete, report the first failure, and
   preserve earlier verified artifacts. Follow [failure recovery](references/failure-recovery.md).

## Execution profiles and confirmation

Follow [confirmation gates](references/confirmation-gates.md). In execution mode,
ordinary smoke requests run automatically once planned. For formal, high-cost, custom-profile,
custom Rician K synthesis, formal-3000 evaluation, overwrite, and reuse, show the exact plan and obtain explicit
approval before `scripts/build_plan.py <request_plan.json> --approve`. Use a new
plan if anything material changes after approval. For all signal generation,
use fresh independent waveforms with an unused run directory. Honor explicit
seeds and keep the previous waveform pool out of the workflow.

## Evidence contract

Follow the [evidence contract](references/evidence-contract.md). Produce and check
the task checklist after successful or failed execution:

```powershell
conda run -n txfp_dinov3 python skills/rf-fingerprint-agent/scripts/build_run_checklist.py <request_plan.json> <run_manifest.json>
conda run -n txfp_dinov3 python skills/rf-fingerprint-agent/scripts/validate_run_checklist.py <run_checklist.json> --kind checklist --check-paths
```

If execution cannot start after a plan exists, generate a checklist from the
plan with `--blocked-reason` and the specific reason. Use `--kind plan` or
`--kind manifest` to validate those documents individually. Before distributing a
skill update, run `scripts/validate_skill.py`.

## Final response format

State engineering status, executed functions, and important artifact paths.
Link the run directory, checklist, and relevant logs. For failure, name the
first failed step and the specific reason. The user decides what the scientific
results mean.

## Examples

- [Fresh signals](examples/signal-generation.md)
- [IQ or constellation imaging](examples/iq-imaging.md)
- [Detection and model choice](examples/detection.md)
- [Reporting and chart](examples/report.md)
- [Single artifact validation](examples/contracts-only.md)
- [Complete experiment](examples/full-experiment.md)
