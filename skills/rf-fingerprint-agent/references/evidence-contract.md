# Evidence Contract

The run checklist documents engineering evidence for both complete and
incomplete tasks. The user evaluates scientific meaning.

## Plan, manifest, and checklist

1. `request_plan.json` stores the resolved request and planned work before any
   experiment command. It identifies the project and run roots, selected
   functions, inputs and provenance, ordered dependencies, exact argument arrays,
   expected outputs, and confirmation state. For a full experiment, use the
   existing pipeline's `--dry-run` to obtain its resolved step commands.
2. `run_manifest.json` records what actually happened. The existing pipeline
   produces it for a full run. For a partial run, `scripts/run_planned_steps.py`
   records each attempted stage or validator from its real process result and log.
3. `run_checklist.json` reconciles the manifest with the plan. It shows actual
   step commands and exit codes, readable output paths, contract results, logs,
   and the first failure. The plan still shows any commands that were scheduled
   for later steps.

## Checklist rows

Each attempted row identifies the step and internal function, the exact command
as an argument array, the exit code, the recorded log path, and timestamps when
available. It gives artifact paths and their observed readability. An
applicable contract has its result and the validator command and exit code
when attempted. For `not_started` rows, actual command, exit code, and log are
`null`. Preserve observed evidence for a failed row and label its reason.

## Success gates

Mark `工程完成` only when every planned step exits 0, every expected artifact
exists and is readable, every applicable contract passes, and evidence paths are
available. A manifest's status alone is insufficient. If the checklist finds a
missing output or log after a zero exit code, report `未完成` with the specific
missing evidence. When a check cannot run, identify it as `未验证`.

## Scientific boundary

Do not infer a scientific conclusion from AUC, PD, PFA, a chart, a successful
command, or a generated report. Report those artifacts and metrics as evidence
for the user to interpret.
