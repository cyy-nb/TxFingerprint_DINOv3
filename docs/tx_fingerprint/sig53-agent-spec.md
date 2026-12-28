# Sig53 发射机指纹检测 Agent 规格

目标是验证换用 Sig53 基带 IQ 后，现有流程能否检出同一台发射机的六种指纹。主入口为现有 Web Agent。训练和评估使用从 Sig53 读取基带 IQ、再按原有规则注入指纹得到的数据。接收机指纹暂不纳入。沿用现有评估指标和判定规则，如实报告结果，暂不设额外性能门槛。

默认输入路径为 `D:\Research_Projects\TxFingerprint_DINOv3\datasets\sig53`，规格确认时本地尚无数据。Web Agent 的「完整流程」面板可将「基带来源」设为「本地 Sig53 IQ」。只读预检会显示实际就绪状态。[项目路径记录](../../PROGRESS.md#下一步唯一优先任务) · [Sig53 读取器](../../src/txfpdinov3/data/lmdb_dataset.py) · [现有 pipeline](../../skills/rf-fingerprint-pipeline/scripts/run.py)

## 1. 执行入口与权限

- **Web Agent** 接收请求、展示确切计划、校验授权、流式显示日志和返回证据。自然语言实验请求沿用 `$rf-fingerprint-agent` 的路由规则。整链 DAG 由 `$rf-fingerprint-pipeline` 提供，单阶段请求走对应阶段 skill 和适用契约。
- **小样本验收**只有在用户从 Web Agent 明确发起、只读预检通过、所有参数为默认值且运行目录全新时，才可直接执行。这次明确发起即为该次默认小样本验收的授权。数据就绪本身不会触发运行。
- **正式、高成本、覆盖、变更配置档或复用目录**均须先展示确切配置并获得用户确认。确认绑定计划哈希。数据来源、样本选择、阶段参数或目标路径变化后，重新预检并按新计划判定授权。
- **计划需展示**数据路径和版本、实际使用的 LMDB 划分、样本选择规则、场景数、实验划分、信道、指纹档案及哈希、随机种子、模型来源、训练轮次、资源估计、运行目录和预期产物。运行使用 `conda run -n txfp_dinov3 python ...`。从仓库外调用已安装 skill 时，设置 `RFFI_PROJECT_ROOT` 为当前 checkout。

Web Agent 已有计划哈希、运行确认和高成本确认机制，Sig53 路径接入这些机制。[Web Agent 审批入口](../../apps/agent_console/backend/app.py) · [Agent 路由与证据规则](../../skills/rf-fingerprint-agent/SKILL.md)

## 2. 固定 DAG

| 顺序 | 节点 | 输入、动作与通过条件 |
| --- | --- | --- |
| 0 | 只读预检与授权 | 检查 Sig53 路径、版本、LMDB 可读性、合格样本容量、环境、权重、资源及目标路径。解析并展示计划，应用授权规则。预检未通过时停在此处。 |
| 1 | `signal_synthesis` | 用 `Sig53LMDB` 读取选中的 IQ，在新运行目录内形成 `source_pool.h5` 及源样本映射。沿用阶段 skill 构造单发射机配对场景，输出 `dataset.h5`、数据集元数据和逐条溯源清单。 |
| 2 | `validate_dataset` | 运行现有 HDF5 契约和新增的 Sig53 溯源校验。验证来源与 IQ 行一一对应、实验划分无泄漏、七种变体及掩码完整。 |
| 3 | `image_check` → `image_export` | 按现有规则校验确定性成像，导出至少三张 IQ 预览。 |
| 4 | `fingerprint_detect` | 提取冻结的 DINOv3 特征。各评估信道的缓存先通过契约检查，再训练检测头、在验证集冻结阈值、对测试集评分。 |
| 5 | `validate_result` | 校验 `result/all_channels.json` 的信道覆盖、六项指标、阈值和宏平均。 |
| 6 | `report` → `validate_report` | 生成 `report/report.md`、`report/combined.json` 和热图，校验汇总 JSON。 |
| 7 | 证据验收 | 核对计划、实际命令、退出码、日志、产物及哈希，发布工程状态和证据链接。 |

Sig53 接入放在第 1 步的基带输入处。每次获准运行均直接从 Sig53 选取样本，并在自己的运行目录生成派生数据。Sig53 来源不可用时停止，禁止回退到 TorchSig 生成或读取已废弃的 600 波形池。任一命令非零退出、必需产物缺失或不可读、契约失败时，停止后续节点，保留已生成的证据并报告第一个失败点。[现有 DAG 定义](../../skills/rf-fingerprint-pipeline/scripts/run.py) · [共享契约](../../skills/rf-fingerprint-contracts/contracts.json)

## 3. 信息契约与默认配置

| 项目 | 规格 |
| --- | --- |
| 数据源与身份 | 根目录默认 `datasets/sig53/`。使用现有 `Sig53LMDB` 只读打开经核实的官方版本，读取 `data` 和 `label`。来源身份由数据集版本、LMDB 相对路径、Sig53 原始划分和样本索引组成。Sig53 的调制标签与源 SNR 用于筛选、审计和报告。 |
| 小样本来源 | 从本地 **clean 训练划分**读取调制清单和各类样本数。每次可选择一个可用调制，按固定种子无放回选样，也可填写零基原始索引。小样本默认 20 条 QPSK（如已提供）。计划记录实际 LMDB 子目录。版本、clean 属性或样本容量无法核实时，预检阻塞并报告原因。 |
| IQ 兼容性 | 使用有限、非零功率的复数 IQ，至少覆盖现有的 2048 点输入。裁切和功率处理沿用数据集构造阶段。若发行说明确认源是归一化离散 IQ，可显式记录现有 1 MHz 仿真时基。源物理采样率与仿真设置冲突，或数据语义无法核实时，停止并报告。自动重采样需要另行授权。 |
| 实验划分 | Sig53 **原始划分**用于溯源，**实验划分**沿用现有按基带分组的 70/15/15 规则。20 个场景对应 14/3/3。同一来源 IQ 的全部派生行归入同一个实验划分，并检查有效基带内容重复导致的跨划分泄漏。 |
| 指纹与信道 | 默认 `qpsk_nominal_v1`，记录实际解析的配置和哈希，`receiver_model=none`。每个场景与信道生成 `all_on` 和六个 `without_<feature>` 配对变体。六种指纹使用各自的档案强度，消融变体只关断目标维度。同一指纹另设多档强度属于配置档变更，须确认。 |
| 小样本执行档 | 沿用现有 `smoke` 的 20 场景、AWGN 检测、`train_new`、1 epoch 和目标 PFA `0.05`。数据构造沿用现有五信道、七变体，共 700 条派生 IQ。报告只列实际评估的 AWGN。Sig53 选样默认种子取原基带阶段种子 `20261128`，派生数据和检测沿用现有默认种子，计划记录实际值。 |
| 判定规则 | 六种指纹分别评估。对每一项，`all_on` 是正例，同场景 `without_X` 是该项的配对负例。沿用验证集负例阈值规则，在测试前冻结阈值，报告测试集 AUC、PD、实测 PFA 和最终阈值。 |

六项的名称与顺序以 `contracts.json` 为准，分别为 IQ 幅度失衡、IQ 相位失衡、DC 偏置、载波频偏、相位噪声和功放非线性。原有输入表示、特征提取和检测由各阶段 skill 负责。[数据集构造与划分](../../scripts/tx_fingerprint/01_generate_dataset.py) · [Web Agent 默认配置](../../apps/agent_console/backend/skills_catalog.py) · [检测协议](../../skills/rf-fingerprint-detect/SKILL.md) · [特征顺序](../../skills/rf-fingerprint-contracts/contracts.json)

### 本地 Sig53 描述文件

在可信的官方数据放入 `datasets/sig53/` 后，按实际发行说明填写同目录的 `sig53.json`。`train_lmdb` 是该目录下实际的 clean 训练 LMDB 相对路径，所指目录包含 `data.mdb`。

```json
{
  "release": "<实际发行版本或归档名>",
  "variant": "clean",
  "train_lmdb": "<实际 clean 训练 LMDB 子目录>",
  "normalized_iq": true
}
```

仅在发行说明确认数据没有物理采样率且使用归一化 IQ 时填写 `normalized_iq: true`。若发行说明给出 1 MHz，则填写 `sample_rate_hz: 1000000`。预检会记录实际 LMDB 路径、选样种子、有效 IQ 哈希和选样哈希。执行前重读同一次选样，来源身份或内容变化时需要重新计划。

## 4. 验收证据

Web Agent 运行目录使用 `output/agent_runs/<run_id>/`。以下产物和检查均须在计划中绑定具体路径。

| 证据 | 验收要求 |
| --- | --- |
| Web 计划、`agent_manifest.json`、`execution_summary.md` 和 `logs/NN_<step>.log` | 记录计划哈希、实际命令、运行时间、退出码、检查结果、产物路径和首个失败点。使用 pipeline 原生执行入口时，同时保留其 `run_manifest.json`。 |
| `source_pool.h5`、`source_pool.json` | 记录版本、实际 LMDB 路径、选样种子、源 `base_id` 映射、源 IQ 内容哈希和有效基带矩阵 SHA-256。来源文件应能与计划记录对应。 |
| `dataset.h5`、`dataset.json`、`sig53_provenance.csv` | 数据集可打开，现有契约通过。UTF-8 CSV 每条派生 IQ 一行，按从 0 开始的 `row_index` 与 HDF5 对齐。记录行数、CSV SHA-256 和溯源校验结果。 |
| `iq_images/`、`token_cache/`、`checkpoints/` | 预览可读。每个评估信道的缓存覆盖与数据集行号匹配，并通过 `cache --condition <condition> --data <dataset.h5>` 校验。新模型检查点位于本次运行目录。 |
| `result/all_channels.json`、`report/combined.json`、`report/report.md`、热图 | 两份 JSON 均通过 `result` 契约，覆盖计划中的所有评估信道和六种指纹。Markdown 和热图可读。报告可追溯到结果 JSON、数据版本和溯源清单。 |

### 溯源 CSV 必填列

```text
row_index,scene_id,base_id,condition,variant,experiment_split,sig53_release,sig53_lmdb_relpath,sig53_split,sig53_index,source_iq_sha256,profile_id,profile_sha256,fp_mask
```

`profile_id`、`profile_sha256` 和 `fp_mask` 共同定位该行的指纹注入配置。档案解析后的强度值和派生种子须随运行证据保存。校验器逐行核对 HDF5 的 `scene_id`、`base_id`、`condition`、`variant`、`split` 和 `fp_mask`，并核对源样本映射、划分归属及档案哈希。Sig53 新增校验和既有契约都须返回退出码 `0`，实际命令写入运行清单。[现有验证命令](../../skills/rf-fingerprint-contracts/SKILL.md) · [Web 运行证据](../../skills/rf-fingerprint-agent-console/SKILL.md#evidence)

**工程通过**要求所有计划命令退出 `0`，必需产物存在且可读，所有适用契约通过，用户能打开报告和证据路径。Sig53 版本、配置、溯源清单和结果的内容身份须可核对。任何缺失的检查都要标为未验证并说明原因。

**科学判断由用户保留。** 小样本验收证明整链可执行并可审计。六种指纹的检测效果以实际报告为准。

## 5. 可复用 skill

Sig53 的触发条件、授权、执行步骤、产物和验证规则见 [SKILL.md 草案](../../skills/rf-fingerprint-sig53/SKILL.md)。
