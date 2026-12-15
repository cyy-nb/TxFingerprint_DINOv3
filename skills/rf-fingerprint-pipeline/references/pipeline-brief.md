# Pipeline Brief

## Fixed stage contract

| Order | Skill | Required result |
| ---: | --- | --- |
| 1 | `rf-signal-synthesis` | contract-valid paired HDF5 dataset |
| 2 | `rf-fingerprint-contracts` | dataset validation exits 0 |
| 3 | `rf-iq-imaging` | deterministic fixed-scale rendering check exits 0 |
| 4 | `rf-iq-imaging` | at least three PNG previews |
| 5 | `rf-fingerprint-detect` | token cache, checkpoint, and result JSON |
| 6 | `rf-fingerprint-contracts` | result validation exits 0 |
| 7 | `rf-report` | markdown, combined JSON, and heatmaps |
| 8 | `rf-fingerprint-contracts` | combined report validation exits 0 |

## Decision rules

- A command failure stops the DAG. No automatic model or data changes follow.
- A contract failure stops the DAG. The failing artifact is not passed onward.
- A scientifically poor metric is still an engineering success if every stage
  completes and every artifact validates. The pipeline must say so explicitly.
- An engineering success is not a positive scientific conclusion.
- Only the user decides how to interpret the reported metrics.

## Evidence to inspect

1. `run_manifest.json`: status, commands, exit codes, timestamps, logs, sizes,
   and hashes for small artifacts.
2. Contract validation steps: all must have exit code 0.
3. `execution_summary.md`: engineering status and artifact inventory.
4. `report/report.md`: the existing `rf-report` scientific presentation.

Do not infer success from console wording, an existing checkpoint, or a report
that predates the current run root.
