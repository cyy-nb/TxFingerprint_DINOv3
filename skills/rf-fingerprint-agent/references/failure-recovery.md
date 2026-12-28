# Failure Recovery

The first failure is authoritative. Stop the planned task at that step and
preserve all artifacts produced by earlier passing steps.

## Failure classes

| Failure | Required action |
| --- | --- |
| missing dependency or environment probe | stop before the affected step; report remediation |
| invalid input or contract failure | stop; do not pass the artifact downstream |
| command exits non-zero | stop; capture stderr, exit code, command, and log |
| expected artifact missing/unreadable | stop even if the process exited 0 |
| GPU/disk/resource failure | stop; retain logs and completed artifacts |
| ambiguous request | ask one question before creating a run |
| execution canceled by the user | mark incomplete with the interruption reason and preserve verified artifacts |

## Recovery rules

- Do not silently retry with different parameters.
- A retry is a new plan unless the user explicitly requests resume and confirms
  the reused run root.
- Do not delete a failed run. Keep diagnostics and partial artifacts.
- A failed upstream stage blocks all dependent stages.
- Contract failure blocks downstream consumption even if files exist.
- If a command ran without enough recorded evidence, report `未验证` and identify
  the missing log, exit code, artifact, or contract check.
- In the checklist, use `not_started` for later planned steps. Their actual
  command, exit code, and log are `null` because execution never reached them.

## Failure summary

Always identify:

```text
首个失败步骤
实际命令
退出码
日志路径
失败原因
已完成并保留的产物
未启动的后续步骤
```
