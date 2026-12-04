# 融合：星座 + I + Q

一张 3 x 448 x 448 图，通道 0 星座密度、通道 1 原始 I、通道 2 原始 Q。

| 文件 | 内容 |
| --- | --- |
| `results.json` | 该输入的完整指标与数据划分 |
| `results.md` | 可阅读的完整结果表 |
| `tables/detection_metrics.csv` | AUC、PD、PFA、置信区间与命中数 |
| `figures/` | 热图、柱状图、信道趋势与功率对照图 |

`tables/power_control.csv` 是与平均功率基线的对照；`tables/mean_auc.csv` 是六种指纹的五信道平均 AUC。数据划分统一见 `../03_results_shared/README.md` 和 `../03_results_comparison/summary_tables.md`。
