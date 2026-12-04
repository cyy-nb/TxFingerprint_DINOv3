# 场景 0：同一基础波形的 5 种信道 × 7 种检测组合

数据来自正式数据集 `formal_2048_600scene.h5` 的场景 0，
对应的 `base_id = 17`。这条记录是 **QPSK**，不是 BPSK。

该场景的 35 条记录共享：

- 同一条 2048 点源波形；
- 同一个 20 抽头衰落实现；
- 同一个噪声实现；
- 同一个功率归一化尺度。

因此行与行、列与列之间的差别只来自信道类型和指纹开关。

## 坐标与色标

- 星座图范围固定为 `[-1.5, 1.5]`，与正式 DINOv3 输入一致；
- 每个面板使用 64 x 64 直方图加高斯平滑，再取 `log1p`；
- I/Q 时域固定纵轴 `[-2.1, 2.1]`，显示前 256 点。

## 文件

| 文件 | 内容 |
| --- | --- |
| `scene000_constellation_grid.png` | 星座总览：上方为原始 QPSK，下方 5 行信道 x 7 列组合 |
| `scene000_constellation_by_condition.png` | 星座图，每行一个信道，7 列组合横向对照 |
| `scene000_constellation_by_variant.png` | 星座图，每行一个组合，5 个信道纵向对照 |
| `scene000_constellation_detail.png` | 六项全开与依次关闭单项指纹的检测组合放大 |
| `scene000_I_grid.png` | I 时域总览 |
| `scene000_I_by_condition.png` | I 时域，按信道分行 |
| `scene000_I_by_variant.png` | I 时域，按组合分行 |
| `scene000_Q_grid.png` | Q 时域总览 |
| `scene000_Q_by_condition.png` | Q 时域，按信道分行 |
| `scene000_Q_by_variant.png` | Q 时域，按组合分行 |
| `scene000_metrics.csv` | 35 条记录各自的功率、I/Q 均值、RMS 和与原始波形相关 |
| `scene000_metrics.md` | 各信道检测组合的摘要 |

## 怎么看

- **先看 `constellation_detail.png`**：最能看清 CFO 旋转和功放压缩。
- **再看 `constellation_by_condition.png`**：比较 AWGN、瑞利、莱斯 K 值。
- **最后看 `I_by_variant.png` / `Q_by_variant.png`**：理解时域上信道和指纹怎样叠加。
