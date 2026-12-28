# Example: Report

## User request

```text
用这次指纹检测结果生成报告，并包含折线图。
```

## Agent plan

```text
功能：contracts(result) -> report -> contracts(combined report)
input：current conversation result, otherwise current-project validated result JSON
output：new report directory
metrics：auc,pd (measured pfa retained in line chart)
```

The expected artifacts include `report.md`, `combined.json`, `line_chart.png`,
and the heatmaps requested in the plan. If no validated result exists in the
current project, ask for the result path. Run detection only if the user adds
it to the request.
