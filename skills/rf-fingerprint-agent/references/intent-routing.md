# Intent Routing

This reference maps natural-language goals to internal functions. Route the
smallest function set that can produce the requested deliverable.

## Function map

| Signals in the request | Function | Required upstream |
| --- | --- | --- |
| 生成/合成/造信号、波形、数据集 | `signal_synthesis` | none |
| 星座图、IQ 图、成像、预览、导出图片 | `iq_imaging` | validated dataset or the IQ file format supported by the requested operation |
| 指纹检测、训练、识别、AUC、PD、PFA | `fingerprint_detect` | validated dataset |
| 报告、折线图、热图、汇总指标 | `report` | validated result JSON |
| 校验/检查数据、缓存、结果 | `contracts` | artifact path |
| 完整流程/从头到报告/全实验 | `pipeline` | fixed DAG |

## Routing rules

1. Treat an explicit `只用/只做/仅` constraint as the execution scope. `只画星座图`
   permits imaging and its applicable input and output checks. If its input
   is missing, ask for it.
2. A desired deliverable determines dependencies. `生成报告` requires a result
   JSON. If no validated result is found in the current project, ask for a
   result path. For a broadly scoped request, the user can choose to add
   detection.
3. `用最近的数据/这次的数据` means current-project discovery. It never means
   global history or another project.
4. `完整流程` selects the fixed pipeline DAG. Do not silently omit a contract
   check or add an unrelated experiment.
5. If two interpretations produce different artifacts or costs, ask one focused
   question before planning.

## Routing examples

- `生成 30 个 QPSK 信号` → `signal_synthesis` → `contracts(dataset)`.
- `用当前项目最近的数据画 AWGN 星座图` → `contracts(dataset)` →
  `iq_imaging`.
- `只做 AWGN 指纹检测` → `contracts(dataset)` → `fingerprint_detect` →
  `contracts(result)`. The detector also checks its token cache before use.
- `检测完成后生成报告` → `contracts(dataset)` → `fingerprint_detect` →
  `contracts(result)` → `report` → `contracts(combined report)`.
- `校验这个 result.json` → `contracts(result)` only.
- `从信号生成到报告全部完成` → fixed `pipeline`.

## Ambiguity questions

Ask only the missing decision with the lowest cost to resolve:

- Image target unclear: `要画星座图、原始 IQ 图，还是融合图？`
- Detection input absent for a single-function request: `当前项目没有通过校验的数据集，请提供要检测的 dataset.h5 路径。`
- Report input absent for a single-function request: `当前项目没有通过校验的检测结果，请提供要汇总的结果 JSON 路径。`
- Full versus partial unclear: `你要只执行这个阶段，还是从信号生成一路做到报告？`
