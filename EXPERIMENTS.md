# 实验导航

当前只保留单发射机指纹存在性检测实验。模型已冻结，正在整理论文；旧的
RFFI、设备分类、CFO 回归和早期探针实验已移除。它们共用过的
`src/txfpdinov3/` 公共模块继续保留，因为当前实验的数据生成和特征提取
仍依赖这些模块。

论文写作先读：

- `docs/tx_fingerprint/论文实验总览.md`：研究问题、实验矩阵、结果、
  可主张边界、限制和论文结构。
- `docs/tx_fingerprint/论文图表索引.md`：主表、主图、补充图及来源。

## 目录约定

```text
datasets/
  tx_fingerprint/
    source_qpsk_iq_len4096_3000.h5  3000 场景主实验源波形池
    token_2048_3000scene.h5         3000 场景、105,000 条主实验 IQ
    token_2048_3000scene.json       主实验数据、信道和表示参数
    source_qpsk_iq_len4096.h5       600 scene 消融源波形池
    formal_2048_600scene.h5         600 scene、21,000 条 IQ 与标签
    formal_2048_600scene.json       消融实验数据、信道和表示参数
scripts/
  common/                          环境检查与激活脚本
  tx_fingerprint/                  01-07、15-24 编号的正式实验脚本
docs/tx_fingerprint/               正式实验脚本导读
results/tx_fingerprint/            正式结果、图表与报告
work/tx_fingerprint/02_feature_cache/  可重建的冻结 DINOv3 特征缓存
src/txfpdinov3/                   信道、指纹、图像和 DINOv3 公共模块
```

## 当前实验：单发射机指纹存在性检测

### 已证伪：STFT 四宫格（2026-11-26）

曾把星座密度、STFT 对数幅度、原始 I、原始 Q 摆成 2 x 2 空间拼接做消融。
六种指纹的五信道平均 AUC 增益区间全部跨过 0，IQ 幅度、CFO、功放非线性
反而显著变差，因此该路线作废，实验代码、数据和结果已全部删除。
结论与原因见 `KNOWLEDGE.md`。

目标：固定一台发射机和一台理想接收机，在 AWGN、Rayleigh 和 Rician
K=0/6/12 dB 五种信道下，分别判断 IQ 幅度、IQ 相位、DC、CFO、相位噪声
和功放非线性这六种发射机指纹是否可检测。任务是存在性检测，不是设备分类。

### Token 级交叉注意力主实验（2026-12-04 重建完成）

为避免 600 场景下过拟合，使用 3000 个独立 QPSK 场景，按
2100/450/450 做场景划分。星座密度图和原始 I/Q 图分别经过冻结
DINOv3 ViT-S/16，每支保留 448 输入下的全部 784 个 patch token；
双向交叉注意力后，每支四个可学习查询 token 聚合并接六指纹检测头。
验证集负例选择 5% PFA 阈值，测试集只评分一次。验证评分和测试评分均在
`model.eval()` 下执行，dropout 关闭。

| 信道 | 宏平均 AUC | 宏平均 PD | 宏平均 PFA |
| --- | ---: | ---: | ---: |
| AWGN | 0.9529 | 0.8337 | 0.0615 |
| 瑞利 | 0.7723 | 0.4930 | 0.0619 |
| 莱斯 K=0 | 0.7754 | 0.4770 | 0.0452 |
| 莱斯 K=6 | 0.7769 | 0.5052 | 0.0400 |
| 莱斯 K=12 | 0.8168 | 0.5704 | 0.0478 |

对应文件：

- 数据：[token_2048_3000scene.h5](datasets/tx_fingerprint/token_2048_3000scene.h5)
- 源波形：[source_qpsk_iq_len4096_3000.h5](datasets/tx_fingerprint/source_qpsk_iq_len4096_3000.h5)
- 构建源池：[20_build_qpsk_pool.py](scripts/tx_fingerprint/20_build_qpsk_pool.py)
- Token 提取：[21_extract_tokens.py](scripts/tx_fingerprint/21_extract_tokens.py)
- 训练评估：[22_token_cross_attention.py](scripts/tx_fingerprint/22_token_cross_attention.py)
- 合并报告：[24_aggregate_token_results.py](scripts/tx_fingerprint/24_aggregate_token_results.py)
- 总结果：[all_channels.md](results/tx_fingerprint/token_cross_attention/all_channels.md)
- 热图：[all_channels.png](results/tx_fingerprint/token_cross_attention/all_channels.png)

该实验是论文主线，固定 3 epoch，五信道使用统一协议。修复前生成的瑞利
早停结果已随历史回收清理移除，不进入论文结论。
详细写作口径见
[论文实验总览.md](docs/tx_fingerprint/论文实验总览.md)。

### 600 scene 前期输入与融合消融

数据：600 个独立 QPSK 场景，每场景 2048 点复 IQ，1 MHz。每个场景生成
5 种信道 x 7 种指纹开关组合，共 21,000 条记录。固定 SNR 10 dB，RMS
时延扩展 5 us，20 抽头块状衰落，不含接收机损伤。按 `base_id` 做
420/90/90 场景划分，波形和信道实现不跨集合共享。

检测协议：对每个指纹使用同场景配对的 `all_on` 和 `without_X`，在验证集
负样本上按 5% 目标虚警率选阈值，冻结后在 90 个正负测试对上计算 PD、PFA
和 AUC。

此阶段主输入：**一张 3 x 448 x 448 三通道图**，通道 0 为固定范围 (I, Q) 星座密度，
通道 1 为原始 I，通道 2 为原始 Q。I/Q 按 64 x 32 实测采样网格铺开并缩放到
448，三通道拼成一张图后只送入冻结 DINOv3 ViT-S/16 一次，取 CLS 与平均
patch 特征拼接，训练逻辑回归检测头。仅 I/Q 与仅星座图作为消融，不再是主输入。

### 特征层融合（2026-11-27）

保留五项输入对照，使用同一数据划分、冻结 DINOv3、训练/验证/测试协议：

| 对照 | 输入 | 六项宏平均 AUC |
| --- | --- | ---: |
| 原三通道融合 | 一张图：星座 + I + Q，早期融合 | 0.7706 |
| 仅星座图 | 星座密度复制到三通道 | 0.7682 |
| 仅 I/Q | 原始 I、Q 两个平面 | 0.7082 |
| 两分支融合 | 星座特征 + I/Q 特征 | 0.8109 |
| 三分支融合 | 星座特征 + I 特征 + Q 特征 | 0.8144 |

两分支和三分支分别调用同一个冻结 DINOv3 两次和三次，在特征层对 `CLS +
patch mean` 拼接，每个分支先按训练集统计量标准化，再训练逻辑回归检测头。
三分支相对两分支只提高 0.0035；按测试场景配对 bootstrap，只有相位噪声的
增量跨过 0：`+0.0191`，95% 区间 `[+0.0004, +0.0371]`。因此三分支不是
全面优于两分支，主要收益集中在相位噪声，代价是三倍前向。

### 决策级融合（2026-11-28）

每个输入分支先独立训练逻辑回归检测头，再融合概率分数。等权融合按
`0.5/0.5` 或 `1/3+1/3+1/3`；学习权重用训练场景的交叉拟合分数训练一个
小逻辑回归，避免拿样本内分数训练融合器。验证集只定阈值，测试集只评分
一次。

| 输入方式 | 融合位置 | 六指纹 x 五信道宏平均 AUC |
| --- | --- | ---: |
| 两分支 | 特征层拼接 | 0.8109 |
| 两分支 | 决策层等权 | 0.8008 |
| 两分支 | 决策层学习权重 | 0.8114 |
| 三分支 | 特征层拼接 | 0.8144 |
| 三分支 | 决策层等权 | 0.8051 |
| 三分支 | 决策层学习权重 | 0.8176 |

三分支学习权重比特征层高 `0.0032`，但总体差异不足以说明全面胜出。
逐指纹配对比较中，相位噪声稳定提高 `+0.0203`（95% 区间
`[+0.0049, +0.0356]`）；CFO 稳定下降 `-0.0136`，IQ 幅度稳定下降
`-0.0097`。等权融合明显受弱分支拖累，例如瑞利信道 CFO 从特征层的
0.728 降到 0.644。

对应文件：

- 两分支与三分支：[source/feature_fusion.json](results/tx_fingerprint/03_results_comparison/source/feature_fusion.json)
- 仅 CLS 复核：[source/feature_fusion_cls.json](results/tx_fingerprint/03_results_comparison/source/feature_fusion_cls.json)
- 两分支/三分支配对 bootstrap：[source/feature_fusion_bootstrap.json](results/tx_fingerprint/03_results_comparison/source/feature_fusion_bootstrap.json)
- 融合脚本：[15_feature_fusion.py](scripts/tx_fingerprint/15_feature_fusion.py)
- 融合 bootstrap：[16_fusion_bootstrap.py](scripts/tx_fingerprint/16_fusion_bootstrap.py)
- 决策融合：[source/decision_fusion.json](results/tx_fingerprint/03_results_comparison/source/decision_fusion.json)
- 决策融合配对区间：[source/decision_fusion_bootstrap.json](results/tx_fingerprint/03_results_comparison/source/decision_fusion_bootstrap.json)
- 决策融合说明：[decision_fusion.md](results/tx_fingerprint/03_results_comparison/decision_fusion.md)
- 决策融合脚本：[17_decision_fusion.py](scripts/tx_fingerprint/17_decision_fusion.py)

对应文件：

- 数据：[datasets/tx_fingerprint/formal_2048_600scene.h5](datasets/tx_fingerprint/formal_2048_600scene.h5)
- 元数据：[datasets/tx_fingerprint/formal_2048_600scene.json](datasets/tx_fingerprint/formal_2048_600scene.json)
- QPSK 源波形池：[datasets/tx_fingerprint/source_qpsk_iq_len4096.h5](datasets/tx_fingerprint/source_qpsk_iq_len4096.h5)
- 数据生成：[scripts/tx_fingerprint/01_generate_dataset.py](scripts/tx_fingerprint/01_generate_dataset.py)
- 特征与检测：[scripts/tx_fingerprint/02_extract_features_and_detect.py](scripts/tx_fingerprint/02_extract_features_and_detect.py)
- 图像前端：[src/txfpdinov3/data/tx_fp_images.py](src/txfpdinov3/data/tx_fp_images.py)
- 结果入口：[results/tx_fingerprint/README.md](results/tx_fingerprint/README.md)
- 摘要：[results/tx_fingerprint/03_results_comparison/summary.md](results/tx_fingerprint/03_results_comparison/summary.md)

主实验复现命令：

```powershell
.\scripts\common\activate.ps1
python scripts\tx_fingerprint\21_extract_tokens.py --condition awgn
python scripts\tx_fingerprint\22_token_cross_attention.py --conditions `
  awgn,rayleigh,rician_k0,rician_k6,rician_k12
python scripts\tx_fingerprint\24_aggregate_token_results.py
python scripts\tx_fingerprint\07_build_report.py
```

`07_build_report.py` 默认生成 3000 场景主报告；`--legacy` 才生成归档的
600 场景报告。主实验结果位于 `results/tx_fingerprint/token_cross_attention/`。

600 场景输入消融的复现命令：

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:NUMBA_CACHE_DIR = "$PWD\work\cache\numba"
python scripts\tx_fingerprint\02_extract_features_and_detect.py `
  --reason constellation_iq --batch-size 8
```

两路消融：

```powershell
python scripts\tx_fingerprint\02_extract_features_and_detect.py `
  --reason ablation --batch-size 8
```

图表：

```powershell
python scripts\tx_fingerprint\03_split_results.py
python scripts\tx_fingerprint\04_export_tables.py
python scripts\tx_fingerprint\05_visualize_results.py
python scripts\tx_fingerprint\06_visualize_scene.py
```

检测脚本会复用 `work/tx_fingerprint/02_feature_cache/formal_*cls_patch.*`；
如需从原始 IQ 重新提特征，先把 `--reason` 和 `--out` 指向新的文件名，再
运行 `02_extract_features_and_detect.py`。当前缓存保留五项对照所需的
五份完整 NPZ，没有保留中断续跑用的分片目录。

## 数据与结果位置

| 路径 | 内容 |
| --- | --- |
| `datasets/tx_fingerprint/formal_2048_600scene.h5` | 正式实验 21,000 条 IQ 与标签 |
| `datasets/tx_fingerprint/formal_2048_600scene.json` | 数据规模、参数和表示说明 |
| `work/tx_fingerprint/02_feature_cache/formal_*` | 五项保留对照的冻结 DINOv3 CLS+patch 特征 |
| `results/tx_fingerprint/03_results_fused/` | 融合主实验的 JSON、表格和图表 |
| `results/tx_fingerprint/03_results_constellation_only/` | 仅星座图消融的 JSON、表格和图表 |
| `results/tx_fingerprint/03_results_iq_only/` | 仅 I/Q 消融的 JSON、表格和图表 |
| `results/tx_fingerprint/03_results_comparison/` | 输入对照、融合消融、原始权威 JSON 和汇总文档 |
| `results/tx_fingerprint/03_results_scene_variants/` | 场景 0 的信道与指纹组合视觉检查 |
| `results/tx_fingerprint/03_results_shared/` | 数据划分、波形和输入样例等共用图 |
| `results/tx_fingerprint/token_cross_attention/` | 3000 场景主实验 JSON、Markdown 与热图 |
| `work/tx_fingerprint/token_cache/` | 五信道双分支 token 缓存，约 117.75 GiB |
| `results/tx_fingerprint/05_report/` | 中文技术报告 DOCX 与 PDF |

## 已删除的实验线

以下旧实验已按需求移除，数据和脚本不再保留：

- 2026-11-10 Custom AMR（12 类调制识别，自定义 TorchSig 数据集）；
- RFFI 强指纹与弱指纹设备分类、224/448 分辨率与 patch 池化消融；
- RFFI 块状瑞利信道设备分类；
- 早期 BPSK/CFO 回归、stage-A pilot 与临时 smoke 数据；
- 旧 dino-cfo、v2 探针及其 token、权重、图表。

`PROGRESS.md`、`KNOWLEDGE.md` 和 `SESSION_LOG.md` 保留历史日期记录的原因
是它们记录过当时的判断与修正；其中旧路径属于当时事实。当前可执行路径和
交付物以本文、`README.md` 和 `results/tx_fingerprint/README.md` 为准。
