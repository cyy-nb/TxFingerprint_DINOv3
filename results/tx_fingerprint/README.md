# 正式实验结果

本目录只包含单发射机指纹存在性检测的正式结果。数值来自同一数据划分、同一冻结 DINOv3 和同一测试集。

| 顺序 | 目录 | 内容 |
| ---: | --- | --- |
| 1 | `03_results_fused/` | 主实验：一张三通道图，星座密度 + 原始 I + 原始 Q |
| 2 | `03_results_constellation_only/` | 消融：只使用星座密度图 |
| 3 | `03_results_iq_only/` | 消融：只使用原始 I/Q 平面 |
| 4 | `03_results_comparison/` | 三种输入的横向对照、完整汇总表和原始冻结 JSON |
| 5 | `03_results_scene_variants/` | 场景 0 的五种信道 x 七种检测组合视觉检查 |
| 6 | `03_results_shared/` | 数据划分、波形、输入样例等共用图 |
| 7 | `05_report/` | 中文技术报告（DOCX 与 PDF） |

`datasets/tx_fingerprint/` 是实验输入；本目录是输出。主输入是一张 `3 x 448 x 448` 图，不是三张图分别输入。

建议阅读顺序：先看 `05_report/技术报告.pdf` 了解问题、方法和结论；再看 `03_results_comparison/summary.md` 与 `summary_tables.md` 核对主结果；最后按需进入三个输入目录和图表。

每个输入目录只保留一份检测表 `tables/detection_metrics.csv`，另附功率对照和平均 AUC。原始权威结果在 `03_results_comparison/source/`，可按 `03_split_results.py` 重建全部派生文件。

JSON 保留原始比例值（0 到 1）；CSV 和 Markdown 使用百分比点。

重建命令：

```powershell
$env:PYTHONPATH = "$PWD\src"
& F:\anaconda3\envs\txfp_dinov3\python.exe scripts\tx_fingerprint\03_split_results.py
& F:\anaconda3\envs\txfp_dinov3\python.exe scripts\tx_fingerprint\04_export_tables.py
& F:\anaconda3\envs\txfp_dinov3\python.exe scripts\tx_fingerprint\05_visualize_results.py
```
