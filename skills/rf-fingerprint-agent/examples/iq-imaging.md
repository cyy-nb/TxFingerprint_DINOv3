# Example: IQ Imaging

## User request

```text
用当前项目最近通过校验的数据画 AWGN 星座图，只生成第 0 行。
```

## Agent plan

```text
功能：contracts(dataset) -> iq_imaging
输入：当前项目中最近的已完成、可读、契约通过 dataset.h5
condition：awgn
representation：constellation
rows：0
输出：新 run root / iq_images/
```

If no current-project dataset passes validation, ask `请提供要画图的数据集路径。`
The request's scope covers imaging and its checks.

## Variant

`只做 IQ 成像，不要检测` runs the dataset contract and imaging. The plan names
the expected PNG path and the checklist records the generated file.
