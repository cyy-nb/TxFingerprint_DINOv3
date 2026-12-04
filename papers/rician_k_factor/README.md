# 莱斯信道 K 因子：开放获取论文合集

共 21 篇，全部为可合法免费下载的版本（arXiv 预印本、MDPI/OJ-COMS/IEEE Access 等 gold OA、中文期刊公开全文）。
下载时间：2026-11-26。所有文件均已校验 PDF 头与页数。

## 一、K 因子估计与测量（实测数据，可直接取 K 值做仿真参数）

| 文件 | 标题 | 出处 | 与 K 的关系 |
|---|---|---|---|
| `ieee_tmlcn_kfactor_snr_2024.pdf` | Joint SNR and Rician K-Factor Estimation Using Multimodal Network Over Mobile Fading Channels | IEEE TMLCN, 2024, DOI 10.1109/TMLCN.2024.3412054 | 用多模态监督学习联合估计 SNR 与 K，替代矩估计/MLE，低 K 区间优势明显 |
| `mdpi_drones_9_86.pdf` | Measurement and Analysis of the Rician K-Factor for Low-Altitude UAV Air-to-Ground Communications at 2.5 GHz | Drones, 2025, 9(2):86 | 低空 A2G 实测 K 统计与分布拟合，给出随距离/高度的变化规律 |
| `2601.15863.pdf` | Time-Varying Rician K-factor in Measured Vehicular Channels at cmWave and mmWave Bands | arXiv:2601.15863 (EuCAP 2025) | V2I 实测，K 随时间和频段变化，cmWave 与 mmWave 对比（K 从约 9 dB 起变化） |
| `2607.00541.pdf` | Measurement-Based Characterization and Statistical Modeling of 6G Urban Low-Altitude A2G Channels across FR1 and FR3 | arXiv:2607.00541, 2026 | 6G 城市低空 A2G，FR1/FR3 分频段的 K 因子统计建模 |
| `mdpi_drones_10_104_uav_a2a.pdf` | Simultaneous A2A and A2G Channel Measurement System for UAV Communications | Drones, 2026, 10(2):104 | 同时测 A2A/A2G，K 作为通信质量指标之一 |
| `mdpi_sensors_23_4998.pdf` | Channel Characterization and Modeling for 6G UAV-Assisted Emergency Communications in Complicated Mountainous Scenarios | Sensors, 2023, 23(11):4998 | 山区应急场景，K 因子与路损/时延扩展联合建模 |
| `joconline_terahz_channel_2022.pdf` | 太赫兹电波传播及信道特性 | 通信学报, 2022, 43(1) | 中文综述型，含莱斯 K 因子在 THz 频段的取值与建模讨论 |
| `2405.14640.pdf` | K-factor Evaluation in a Hybrid Reverberation Chamber plus CATR OTA Testing Setup | arXiv:2405.14640, 2024 | OTA 暗室中可控地生成指定 K 值，做测试方法学 |
| `2505.08447.pdf` | A Practical Approach to Generating First-Order Rician Channel Statistics in a RC plus CATR Chamber at mmWave | arXiv:2505.08447, 2025 | 同上团队的扩展：可调 K 值的一阶莱斯统计生成方法 |
| `2312.00199.pdf` | Over-the-Air Emulation of Electronically Adjustable Rician MIMO Channels in a Programmable-Metasurface-Stirred Reverberation Chamber | arXiv:2312.00199, 2023 | 用可编程超表面电子调节 K，实验验证 K 对 MIMO 统计的影响 |

## 二、把 K 作为自变量的性能分析（容量/速率/中断/检测）

| 文件 | 标题 | 出处 | 与 K 的关系 |
|---|---|---|---|
| `2410.07159.pdf` | On the Spectral Efficiency of D-MIMO Networks under Rician Fading | arXiv:2410.07159, 2024 | 明确给出 K 增大 → 信道相关性上升 → 频谱效率折中的机理 |
| `2411.01878.pdf` | Rician Channel Modelling for Super Wideband MIMO Communications | arXiv:2411.01878；期刊版见 `ieee_ojcoms_superwideband_2026.pdf` | 建立频率相关 K 的物理一致模型，K 随频率变化、高频 LoS 更主导 |
| `2505.15200.pdf` | Performance Analysis of Fluid Antenna System under Spatially-Correlated Rician Fading Channels | arXiv:2505.15200, 2025 | 以 K 为参数推导流体天线的中断/容量，分析空间相关与 K 的耦合 |
| `2511.21649.pdf` | Optimal Bit Detection in Thermal Noise Communication Systems Under Rician Fading | arXiv:2511.21649, 2025 | 莱斯衰落下的最优比特检测，K 影响误码性能 |
| `2211.11859.pdf` | Capacity Analysis of the Fluctuating Double-Rayleigh with Line-of-Sight Fading Channel | arXiv:2211.11859, 2022 | LoS 分量强度（等价 K）对容量的解析影响 |
| `2107.10937.pdf` | Reconfigurable Intelligent Surfaces Aided Communication: Capacity and Performance Analysis Over Rician Fading Channel | arXiv:2107.10937, 2021 | RIS 辅助下的容量分析，K 与衰落参数联合影响遍历容量 |
| `2412.16747.pdf` | Space-Air-Ground Integrated Networks: Their Channel Model and Performance Analysis | arXiv:2412.16747, 2024 | Shadowed-Rician 中用 K 与 m 共同刻画 LoS/散射比 |
| `1804.08101.pdf` | Rician K-Factor-Based Analysis of XLOS Service Probability in 5G Outdoor Ultra-Dense Networks | arXiv:1804.08101, 2018 | 直接用 K 建模超视距服务概率，方法可迁移 |
| `ieee_access_aoa_rician_2025.pdf` | Controlling AoA Estimation Errors in Rician Fading via Measurement Quality Classification | IEEE Access, 2025, DOI 10.1109/ACCESS.2025.3580273 | K 决定 LoS 主导程度，进而影响 AoA 估计误差 |
| `2507.15969.pdf` | Modeling and Analysis of Land-to-Ship Maritime Wireless Channels at 5.8 GHz | IEEE Trans. Wireless Commun., 2026, 25: 10051-10065, DOI 10.1109/TWC.2025.3634176 | 海上信道实测+建模，K 作为稀疏度指标 |
| `ieee_ojcoms_superwideband_2026.pdf` | Super Wideband MIMO Systems: Channel Modeling and Performance Analysis | IEEE OJ-COMS, 2026, DOI 10.1109/OJCOMS.2026.3729196 | `2411.01878` 的期刊版，含频率相关 K 的完整性能分析 |

## 三、使用提示

- 想要“不同 K 值（0/3/6/10 dB）直接对比曲线”的，优先看 `2410.07159`、`2505.15200`、`2211.11859`、`2107.10937`。
- 想要“实测 K 取值作为仿真参数依据”的，优先看 `mdpi_drones_9_86`、`2601.15863`、`2607.00541`、`mdpi_sensors_23_4998`。
- 想要“K 估计方法对比”的，看 `ieee_tmlcn_kfactor_snr_2024`，再配 2003 年 Tepedelenlioglu 的经典文献做基线。
- 想要“实验台里可控生成指定 K”的，看 `2405.14640`、`2505.08447`、`2312.00199` 这三篇同一研究线的工作。

## 四、未能直接下载的条目（需机构订阅）

以下论文确实相关但目前没有免费全文，仅列出处供你通过学校 VPN 获取：

- 申瑜等，《智能超表面辅助的5G高铁场景信道特性》，北京交通大学学报，2023（分场景 K 均值 8.56 / 4.98 / 3.20 dB，很值得引用）
- 《复杂低空空地无线信道测量与分析》，系统工程与电子技术，2024(12)
- 《低空无线信道小尺度衰落特性研究》，空军工程大学学报，2023(5)
- Tepedelenlioglu et al., "The Ricean K factor: estimation and performance analysis," IEEE TWC, 2003（经典基线，IEEE 订阅）
