---
name: rf-fingerprint-sig53
description: >
  Internal workflow for the existing RF Fingerprint Web Agent when an RF
  fingerprint experiment uses local Sig53 IQ as its transmitter baseband source.
  Plan and validate the run, apply execution gates, and return row-level evidence.
---

# Sig53 发射机指纹检测

本文件记录已确认的 Sig53 接入流程。完整信息契约和本地 `sig53.json` 示例见 [Sig53 Agent 规格](../../docs/tx_fingerprint/sig53-agent-spec.md)。

## 触发与路由

现有 Web Agent 为所有新实验数据集使用本地 Sig53 基带，包括单独信号生成和完整流程。
自然语言实验入口沿用 `$rf-fingerprint-agent`。
整链由 `$rf-fingerprint-pipeline` 提供计划。
读取各阶段 skill 和 `$rf-fingerprint-contracts` 的当前定义。
使用 `conda run -n txfp_dinov3 python ...`。
从仓库外调用时将 `RFFI_PROJECT_ROOT` 指向当前 checkout。

## 输入与预检

- 默认数据根目录 `datasets/sig53/`。通过 `Sig53LMDB` 只读访问。
- 读取该目录的 `sig53.json`，核实 `release`、`variant=clean`、`train_lmdb`
  和发行说明中的采样时基。Web Agent 面板入口为「完整流程」中的「本地 Sig53 IQ」。
- 从本地 clean 训练划分读取实际调制清单与每类记录数。每次实验可选择清单中的一种调制，
  通过种子无放回选样或指定原始样本索引。默认按种子 `20261128` 选择 20 条 QPSK（如已提供）。
  记录调制、版本、LMDB 相对路径、原始划分、样本索引、IQ 内容哈希和实际采样时基。
- 检查 Sig53 接入已可用、数据可读、候选数量充足、IQ 兼容、
  本地模型权重和资源就绪，以及运行目录满足执行条件。
- 缺少数据时返回「待就绪」及路径。来源不兼容、接入未实现
  或无法验证时返回具体阻塞原因。预检阶段禁止下载、训练和写实验产物。
- 只生成计划的请求只展示有效配置及先决条件。
  禁止回退到 TorchSig 生成、历史波形池或其他数据源。
- 聊天中要求使用 Sig53 全部调制时，按本地清单逐类生成独立计划。每类使用自己的运行目录和只读预检，
  批次只规划，后续执行按计划单独确认。

## 执行授权

仅在用户从 Web Agent 明确发起小样本验收、只读预检通过、
使用默认配置且运行根目录全新时直接执行。
正式或高成本运行、覆盖、变更配置档、复用目录均须展示完整计划，
并通过 Web Agent 获得绑定 `plan_hash` 的确认。
计划或已验证输入发生实质变化时，重新预检并应用授权规则。

## 固定流程

1. 用现有 pipeline 按选定的 Sig53 调制和取样方式生成确定性计划。
2. 读取并物化本次选中的源 IQ，保存源样本映射。
   通过 `rf-signal-synthesis` 应用现有单发射机指纹及信道协议。
   默认档案为 `qpsk_nominal_v1`，接收机模型为 `none`。
3. 输出 `dataset.h5`、元数据和 `sig53_provenance.csv`。
   校验现有数据集契约、逐条溯源、基带内容和实验划分无泄漏。
4. 通过 `rf-iq-imaging` 检查确定性成像并输出预览。
5. 通过 `rf-fingerprint-detect` 校验缓存并训练、评估六种指纹。
   默认 smoke 评估 AWGN，使用 `train_new`、1 epoch、目标 PFA 0.05。
   在验证集冻结阈值，在测试集报告 AUC、PD 和实测 PFA。
6. 校验结果，通过 `rf-report` 生成报告和热图，再校验汇总 JSON。
7. 核对工程验收证据并返回路径。

## 溯源与验收

每条派生 IQ 在 `sig53_provenance.csv` 中有唯一的零基 `row_index`。
其余必填列为 `scene_id`、`base_id`、`condition`、`variant`、
`experiment_split`、`sig53_release`、`sig53_lmdb_relpath`、`sig53_split`、
`sig53_index`、`source_iq_sha256`、`profile_id`、`profile_sha256`、`fp_mask`。
档案快照保存解析后的强度值，计划和运行清单保存随机种子。
校验器核对 HDF5 每行、源映射、配置哈希和实验划分。

全部命令退出 0、预期产物可读、适用契约通过、证据路径可用后，
方可报告工程通过。返回六项评估报告、结果 JSON、溯源 CSV、
运行清单、执行摘要和日志路径。首个失败点出现后停止后续节点，
保留已有证据并说明缺失或未验证项。科学结论由用户判断。
