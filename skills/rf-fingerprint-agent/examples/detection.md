# Example: Fingerprint Detection

## User request

```text
用当前项目的数据做 AWGN 指纹检测，重新训练模型，smoke 即可。
```

## Agent plan

```text
功能：contracts(dataset) -> fingerprint_detect -> contracts(result)
condition：awgn
model_mode：train_new
preset：smoke
input：current-project validated dataset.h5
checkpoint：new run-local directory
```

Use a new cache/checkpoint/result destination. Stop if the dataset contract,
token cache, or result contract fails. Report the first failing step and retain
validated upstream artifacts.

## Formal model variant

For `用新数据评估正式 3000 样本模型`, show `use_formal_3000`, the exact read-only
checkpoint paths, the new cache and result paths, and the estimated cost.
Wait for confirmation. Use the existing detector in inference-only mode.
