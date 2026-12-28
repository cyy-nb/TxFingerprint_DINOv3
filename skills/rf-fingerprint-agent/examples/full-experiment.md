# Example: Full Experiment

## User request

```text
从信号生成开始，完成一次 smoke 实验，最后生成检测报告。
```

## Agent plan

Use the fixed pipeline:

```text
signal_synthesis
→ contracts(dataset)
→ iq_imaging check + previews
→ fingerprint_detect
→ contracts(result)
→ report
→ contracts(combined report)
```

From the checkout root, get the canonical commands with the pipeline runner's
`--dry-run`, using the same options and new run root intended for execution.

```powershell
$runRoot = Join-Path 'output' ('agent_smoke_' + [guid]::NewGuid().ToString('N'))
conda run -n txfp_dinov3 python skills/rf-fingerprint-pipeline/scripts/run.py --preset smoke --run-root $runRoot --dry-run
```

Resolve the run root, scenes, modulation, conditions, model source, cache and
checkpoint locations, and expected artifacts before writing the plan. Then
invoke the pipeline runner with the same options and without `--dry-run`.
Use its `run_manifest.json` as the source for the checklist. A failed command
or contract marks the whole run `未完成`; retain earlier verified artifacts
and list later steps as `not_started`.

## Formal variant

`完成 formal 全流程` requires explicit confirmation after the exact formal
configuration and resource estimate are shown.

## Custom Rician K

For “用莱斯 K=-3、3.5、9 dB 做完整实验，先出计划”, add
`--k-dbs=-3,3.5,9` to the dry run. The dataset includes AWGN, Rayleigh, and
the three specified Rician conditions. The pipeline exports images for all
generated conditions. To train and detect on the three Rician conditions
only, add `--conditions rician_k-3,rician_k3p5,rician_k9`. The report uses the
conditions covered by the detector. Show the resolved plan and wait for approval
before executing this custom configuration.
