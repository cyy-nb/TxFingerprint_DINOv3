# Example: Signal Generation

## User request

```text
生成 30 个 QPSK 信号，使用默认指纹强度。
```

## Agent plan

```text
功能：signal_synthesis → contracts(dataset)
preset：smoke
scenes：30
modulation：qpsk
profile：qpsk_nominal_v1
run root：新建
confirmation：不需要（普通 smoke、nominal、无覆盖）
```

Run the synthesis module with `all --fresh`, explicit `--scenes 30`,
`--modulation qpsk`, and new `--pool` and `--dataset` paths. Then validate
`dataset.h5`. Return the new waveform pool, dataset, manifest, contract result,
and logs in the checklist.

## Confirmation variant

For `生成 3000 个信号，修改 phase_noise_deg=8` show the full profile and cost
before execution. Wait for confirmation because the task is formal/custom.
