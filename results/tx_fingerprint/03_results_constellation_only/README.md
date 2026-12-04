# 仅星座图

只使用固定范围星座密度图；三个图像通道内容相同。

| 文件 | 内容 |
| --- | --- |
| `results.json` | 该输入的完整指标与数据划分 |
| `results.md` | 可阅读的完整结果表 |
| `tables/detection_metrics.csv` | AUC、PD、PFA、置信区间与命中数 |
| `figures/` | 热图、柱状图、信道趋势与功率对照图 |

`tables/power_control.csv` 是与平均功率基线的对照；`tables/mean_auc.csv` 是六种指纹的五信道平均 AUC。数据划分统一见 `../03_results_shared/README.md` 和 `../03_results_comparison/summary_tables.md`。
