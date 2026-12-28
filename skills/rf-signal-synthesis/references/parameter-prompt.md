# 生成前提示模板

在生成任何数据之前，向用户完整展示下面的模板。不要把字段留空后直接执行；
用户必须看到 8 项指纹强度，并明确选择“沿用 nominal”或给出自定义值。

```text
使用 $rf-signal-synthesis 生成发射机指纹数据集。

请先展示完整参数模板和固定规则，等我确认后再生成。

【任务参数】
- stage：[all]
- scenes：[20]
- modulation：[qpsk；可选 bpsk、8psk、16qam、64qam、16apsk 等]
- pool：[work/custom/source_<modulation>_iq_len4096_20.h5]
- generation：[fresh，独立新池]
- dataset：[work/custom/custom.h5]
- length：[2048]
- snr-db：[10]
- tau-rms-us：[5]
- taps：[20]
- k-dbs：[0,6,12，可自定义，单位 dB]
- dataset-seed：[20261122]

【指纹强度】
- 选择：[沿用 qpsk_nominal_v1 / 自定义]
- profile_id：[qpsk_nominal_v1]
- iq_amplitude_db：[0.9] dB
- iq_phase_deg：[3.0] deg
- dc_offset_db：[-22.0] dB
- dc_offset_phase_rad：[2.25] rad
- phase_noise_deg：[6.0] deg
- carrier_frequency_offset_hz：[63.0] Hz
- pa_backoff_db：[2.0] dB
- am_pm_deg：[3.0] deg

【固定规则】
- 保留六类损伤、七种变体以及 AWGN 和瑞利信道。
- 莱斯 K 值默认 0、6、12 dB。自定义时先核对本次使用的集合。
- 每个场景/信道必须包含 all_on 和六个 without_<feature>。
- 同一场景的条件与变体共用基础波形、噪声、衰落和 LOS 相位。
- 训练/验证/测试按基础波形划分，不跨集合。
- 使用场景/信道统一功率尺度，不逐捕获归一化。
- 场景数不能超过源池唯一波形数；池容量必须与 `--pool-scenes` 显式一致。
- 独立自定义实验使用新池路径和 `--fresh`，不默认继承 600/3000 波形池。
- 生成后执行数据集契约校验。

请先告诉我你为 8 项指纹强度选择的值；如果沿用默认值，请明确回复“沿用 nominal”。
我展示最终 profile 摘要后，你再回复“确认生成”。
```

展示时还要补充当前 profile 摘要。沿用 nominal 时显示其路径和 8 个实际值；自定义时
必须显示新 `profile_id`、临时或最终 JSON 路径、8 个实际值，以及是否存在合法范围
问题。不要只展示 profile 文件名。
