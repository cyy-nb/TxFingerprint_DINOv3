# 输入表示与特征融合对照

本目录用于横向比较保留的输入与融合实验：原三通道融合、仅星座图、
仅 I/Q、两分支特征融合、三分支特征融合，以及对应的决策级分数融合。

| 文件 | 内容 |
| --- | --- |
| `comparison.json` | 三种图像输入的平均 AUC 与逐信道逐指纹对照 |
| `comparison.csv` | 同一比较的表格版，30 个信道与指纹组合 |
| `comparison.md` | 可阅读的完整对照表与结论 |
| `results_ablation.png` | 三种图像输入的 AUC 消融曲线 |
| `summary.md` | 原正式实验摘要，含协议、主结果和结论 |
| `summary_tables.md` | 原汇总表，含数据划分、主结果和消融明细 |
| `source/formal_original.json` | 未拆分的正式结果原始 JSON |
| `source/ablation_original.json` | 未拆分的消融结果原始 JSON |
| `source/feature_fusion.json` | 仅星座、I/Q、早期融合、I、Q、两分支、三分支的完整结果 |
| `source/feature_fusion_cls.json` | 同一策略只用 CLS 特征的复核结果 |
| `source/feature_fusion_bootstrap.json` | 两分支与三分支的场景级配对 bootstrap |
| `source/decision_fusion.json` | 各分支独立检测头、等权与学习权重分数融合的完整结果 |
| `source/decision_fusion_bootstrap.json` | 决策融合相对特征融合的同场景配对区间 |
| `decision_fusion.md` | 决策级融合的对照表、指标和解释 |
| `decision_fusion.csv` | 决策级融合的逐信道逐指纹表格 |

原始 JSON 保留完整字段，供复核、重新导出和后续复现使用。单独输入的完整结果、
表格和图表分别位于上一级的 `03_results_fused/`、`03_results_constellation_only/`
和 `03_results_iq_only/`。原融合和两路消融的拆分结果可从对应的原始 JSON 重新
生成。特征层融合主结果在 `source/feature_fusion.json`，用
`15_feature_fusion.py` 和 `16_fusion_bootstrap.py` 复算。决策级融合由
`17_decision_fusion.py`、`18_decision_fusion_bootstrap.py` 和
`19_export_decision_fusion.py` 生成，同样复用现有特征缓存，不需要重新
提取 DINOv3 特征。
