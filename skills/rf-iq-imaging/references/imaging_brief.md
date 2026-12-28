# Imaging Brief

在 `export` 或 `check` 前展示本请求模板和固定规则。等用户确认输入与
representation 后再写文件；如果只是询问规则，不要渲染。

## Copyable request

```text
使用 $rf-iq-imaging 导出 QPSK IQ 图像。

请先展示可改参数和固定规则，等我确认后再执行。
- 模式：export
- 输入：[datasets/tx_fingerprint/token_2048_3000scene.h5]
- condition：[awgn]
- rows：[0 1 2]
- representation：[constellation_iq]
- image-size：448
- length：2048
- 输出目录：[work/iq_images]
- 文件名前缀：scene

导出后报告图像数量、形状、数值范围和输出路径。
```

## 只改这些

- 输入文件：HDF5 或 complex `.npy`。
- condition：数据集中实际存在的信道，或 `all`（全部信道）。
  如 K=3.5 dB 对应 `rician_k3p5`。使用 `.npy` 输入时省略。
- rows：HDF5 condition 内偏移。分别导出时每行生成两张图，其他模式每行生成一张。
  选择 `all` 时，每个信道分别使用这些编号，输出文件名包含信道名称。
- representation：星座图和原始 I/Q 图分别导出用 `constellation_and_iq`，融合图用 `constellation_iq`。
  单种图用 `constellation`、`raw_iq`、`i_only` 或 `q_only`。
- 输出目录和文件名前缀。

`image-size=448` 和 `length=2048` 通常保持默认。用于 DINOv3 时应保持
448；I/Q 网格表示必须保持 2048 个采样点。

## 固定规则

| 项目 | 固定值 |
| --- | --- |
| 主表示 | `constellation_iq`，3 通道 |
| 星座范围 | `[-1.5, 1.5]`，128 bins |
| 星座变换 | 高斯平滑、`log1p`、density scale `4.0` |
| 原始 I/Q 布局 | `64 x 32` 网格，每格一个实测样本 |
| 画布缩放 | 双线性插值 |
| 默认图像尺寸 | `448 x 448` |
| 默认 IQ 长度 | `2048` |
| 输出 | RGB PNG，数值夹紧到 `[0, 1]` |

禁止逐图对比度拉伸、min-max 归一化、直方图均衡或逐通道标准化。
`constellation`、`i_only`、`q_only` 会复制平面到 RGB，仅用于满足
三通道输入，不增加信息。ImageNet mean/std 归一化在 DINOv3 边界进行。

`constellation_iq` 的通道顺序固定为星座密度、I、Q；`raw_iq` 为
I、Q、零平面。不要修改函数内部的 `bins`、`range_limit`、
`density_scale`、`grid` 或 `iq_scale`。
