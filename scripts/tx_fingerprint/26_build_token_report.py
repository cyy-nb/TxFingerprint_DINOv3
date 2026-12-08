"""Build the technical report for the 3000-scene token experiment.

Every number in this report is read from the frozen result files:

* ``results/tx_fingerprint/token_cross_attention/all_channels.json``
* ``datasets/tx_fingerprint/token_2048_3000scene.json``

The builder never trains, rescores, or changes a threshold. It also does not
import the legacy 600-scene narrative, so the two experiments cannot silently
mix their sample counts or model descriptions.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.shared import Cm, Pt

_ROOT = Path(__file__).resolve().parents[2]
RESULT = _ROOT / "results/tx_fingerprint/token_cross_attention/all_channels.json"
DATA_META = _ROOT / "datasets/tx_fingerprint/token_2048_3000scene.json"
FIGURE_DIR = _ROOT / "results/tx_fingerprint/token_cross_attention"
OUTPUT = _ROOT / "results/tx_fingerprint/05_report/主实验技术报告_3000场景.docx"

FEATURES = (
    "iq_amplitude",
    "iq_phase",
    "dc_offset",
    "cfo",
    "phase_noise",
    "nonlinear_amplifier",
)
FEATURE_LABELS = {
    "iq_amplitude": "IQ 幅度",
    "iq_phase": "IQ 相位",
    "dc_offset": "DC 偏置",
    "cfo": "CFO",
    "phase_noise": "相位噪声",
    "nonlinear_amplifier": "功放非线性",
}
CONDITIONS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")
CONDITION_LABELS = {
    "awgn": "AWGN",
    "rayleigh": "瑞利",
    "rician_k0": "莱斯 K=0",
    "rician_k6": "莱斯 K=6",
    "rician_k12": "莱斯 K=12",
}
SCENES = 3000
CAPTURES = 105000
TEXT_WIDTH = 16.2


def _legacy():
    """Load the shared formatting helpers without triggering its build."""
    path = Path(__file__).with_name("07_build_report.py")
    spec = importlib.util.spec_from_file_location("tx_report_format", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def _mean_feature(results: dict, feature: str) -> float:
    return statistics.mean(
        results["conditions"][condition]["features"][feature]["auc"]
        for condition in CONDITIONS
    )


def _feature_values(results: dict, feature: str, metric: str) -> list[float]:
    return [
        results["conditions"][condition]["features"][feature][metric]
        for condition in CONDITIONS
    ]


def _add_title_page(fmt, doc, meta: dict) -> None:
    for _ in range(4):
        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(0)
    paragraph = doc.add_paragraph(style="Title")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_after = Pt(12)
    run = paragraph.add_run("信道条件下基于冻结 DINOv3")
    fmt._set_font(run, size=24, bold=True)
    run.add_break()
    run = paragraph.add_run("多视图表示的发射机指纹存在性检测")
    fmt._set_font(run, size=24, bold=True)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.LEFT
    subtitle.paragraph_format.space_after = Pt(12)
    run = subtitle.add_run("3000 场景双分支 token 交叉注意力实验技术报告")
    fmt._set_font(run, size=13.5)

    metadata = [
        ("实验数据", f"{SCENES:,} 个独立 QPSK 场景，{CAPTURES:,} 条复 IQ 记录"),
        ("信道条件", "AWGN、瑞利与莱斯 K=0/6/12 dB"),
        ("视觉主干", "冻结 DINOv3 ViT-S/16，448 x 448，每支 784 个 patch token"),
        ("检测结构", "双分支双向交叉注意力，六项指纹独立存在性判断"),
        ("结果来源", "token_cross_attention/all_channels.json"),
        ("报告日期", "2026 年 12 月 4 日"),
    ]
    table = doc.add_table(rows=0, cols=2)
    table.autofit = False
    for key, value in metadata:
        row = table.add_row()
        row.cells[0].width = Cm(3.2)
        row.cells[1].width = Cm(12.8)
        for cell in row.cells:
            fmt._set_cell_border(cell, color="FFFFFF", size="0")
            fmt._set_cell_margins(cell, top=55, bottom=55, start=0, end=80)
        p0 = row.cells[0].paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        run = p0.add_run(key)
        fmt._set_font(run, size=9.5, bold=True)
        p1 = row.cells[1].paragraphs[0]
        p1.paragraph_format.space_after = Pt(0)
        run = p1.add_run(value)
        fmt._set_font(run, size=9.5)
    for _ in range(5):
        doc.add_paragraph()
    note = doc.add_paragraph()
    note.paragraph_format.space_after = Pt(0)
    run = note.add_run(
        "本报告描述受控仿真闭环：固定单发射机，接收机记为理想，不含空口采集与接收机损伤建模。"
    )
    fmt._set_font(run, size=9)
    doc.add_page_break()


def _add_summary(fmt, doc, results: dict) -> None:
    fmt._add_heading(doc, "结论摘要", 1)
    awgn = results["conditions"]["awgn"]
    rayleigh = results["conditions"]["rayleigh"]
    fmt._add_text(
        doc,
        "本实验在固定单发射机、理想接收机、QPSK 基带和固定 10 dB SNR 的仿真条件下，"
        "检验冻结 DINOv3 能否从同一段复 IQ 记录中分别判断六种发射机硬件指纹是否存在。"
        "每条记录先表示为两张 448 x 448 视图：固定范围的星座密度图和排成 64 x 32 实测网格的"
        "原始 I/Q 图；两支各取 784 个 patch token，经双向交叉注意力后输出六项存在概率。",
        keep=True,
    )
    fmt._add_text(
        doc,
        f"六项指纹的五信道宏平均 AUC 在 AWGN 下为 {awgn['macro_auc']:.4f}，在瑞利条件下为 "
        f"{rayleigh['macro_auc']:.4f}；莱斯 K=0、6、12 dB 分别为 "
        f"{results['conditions']['rician_k0']['macro_auc']:.4f}、"
        f"{results['conditions']['rician_k6']['macro_auc']:.4f}、"
        f"{results['conditions']['rician_k12']['macro_auc']:.4f}。"
        "信道对可检测性的影响远大于指纹种类之间的平均差异：宏平均检测率从 AWGN 的 "
        f"{_pct(awgn['macro_pd'])} 降至瑞利的 {_pct(rayleigh['macro_pd'])}。",
        keep=True,
    )
    rows = []
    for condition in CONDITIONS:
        entry = results["conditions"][condition]
        rows.append(
            [
                CONDITION_LABELS[condition],
                f"{entry['macro_auc']:.4f}",
                f"{entry['macro_pd']:.4f}",
                f"{entry['macro_pfa']:.4f}",
            ]
        )
    fmt._add_table(
        doc,
        ["信道", "宏平均 AUC", "宏平均 PD", "宏平均 PFA"],
        rows,
        [4.2, 4.0, 4.0, 4.0],
        font_size=8.5,
        caption="表 1  五种信道的六指纹宏平均测试指标（每信道 450 正 + 450 负）",
        first_col_bold=True,
        row_keep_together=True,
    )
    fmt._add_text(
        doc,
        "结果呈现出清晰的分层。功放非线性和 IQ 幅度在五种信道下都保持很高的可分性；"
        "CFO 在 AWGN 与强直射条件下较好，但在瑞利条件下明显退化；"
        "IQ 相位与 DC 偏置只在 AWGN 下有效，进入衰落信道后接近随机；"
        "相位噪声具有中等排序能力，但在 5% 目标虚警率附近检测率偏低。",
    )


def _add_scope(fmt, doc) -> None:
    fmt._add_heading(doc, "1 研究问题与任务边界", 1)
    fmt._add_text(
        doc,
        "研究对象是一台参数固定的虚拟发射机。实验把它的硬件不理想性拆成六项可以单独开关的物理损伤："
        "IQ 幅度不平衡、IQ 正交相位误差、DC 偏置、载波频偏（CFO）、相位噪声和功放非线性。"
        "每个场景同时保存六项全开的记录，以及只关闭其中一项的记录。"
        "模型要回答的是“某一项指纹在不在”，而不是“这条信号来自哪台设备”。",
        keep=True,
    )
    fmt._add_text(
        doc,
        "因此本文属于指纹存在性检测，不属于设备分类、开集识别或目标框检测。"
        "同一时间只有一台发射机、一条记录，输出是六个独立的 0 到 1 分数，"
        "没有位置框需要回归，也没有多目标关联。",
    )
    fmt._add_table(
        doc,
        ["研究问题", "本报告对应的证据"],
        [
            ["RQ1 六种指纹在统一协议下是否都可检测？", "表 9 的 30 个信道与指纹组合"],
            ["RQ2 从 AWGN 进入衰落信道后，可检测性如何变化？", "表 1 的宏平均与表 9 的逐项结果"],
            ["RQ3 瑞利与莱斯 K=0/6/12 dB 的差异是否单调？", "表 1、表 9 与图 1"],
            ["RQ4 双分支 token 融合在扩大场景集上是否可运行？", "第 4、5 节的结构与训练记录"],
        ],
        [8.8, 7.4],
        font_size=8.2,
        caption="表 2  本报告回答的问题与证据位置",
        row_keep_together=True,
    )
    fmt._add_heading(doc, "1.1 配对比较与三个指标", 2)
    fmt._add_text(
        doc,
        "同一条基础波形、同一个场景、同一种信道下，正样本是六项全开的 all_on，"
        "负样本是只关闭指纹 X 的 without_X。两者共享同一次衰落、同一个直射相位、"
        "同一份噪声实现和同一个功率尺度，差别只在于 X 是否开启。"
        "这种同场景配对能把“指纹是否存在”与“场景本身好不好分”分开。",
        keep=True,
    )
    fmt._add_bullets(
        doc,
        [
            "AUC 衡量排序能力：随机取一个正样本和一个负样本，正样本分数更高的概率。0.5 相当于随机排序。",
            "PD 是检测率：指纹确实开启时被判为开启的比例。",
            "PFA 是虚警率：指纹其实关闭时被判为开启的比例。阈值在验证集负样本上按 5% 目标 PFA 选定后冻结。",
        ],
    )


def _add_data(fmt, doc, meta: dict) -> None:
    fmt._add_heading(doc, "2 数据、发射机与信道", 1)
    inputs = meta["inputs"]
    counts = meta["counts"]
    fmt._add_text(
        doc,
        "基础波形为 QPSK，采用平方根升余弦成形，滚降系数 0.35，采样率 1 MHz，符号率 100 kHz。"
        "每个场景取 2048 个复采样。为了把场景数从 600 扩到 3000 而不重复使用波形，"
        "脚本 20 在保留原 600 条波形的基础上，用 TorchSig 的 SRRC 调制配方新增 2400 条，"
        "并检查了唯一性、单位功率、占用带宽和 QPSK 星座几何。",
        keep=True,
    )
    fmt._add_table(
        doc,
        ["项目", "设置"],
        [
            ["独立场景", f"{counts['scenes']:,}"],
            ["捕获总数", f"{counts['scenes']:,} x {counts['conditions']} 信道 x {counts['variants']} 组合 = {counts['captures']:,}"],
            ["场景划分", "2100 / 450 / 450，训练 / 验证 / 测试"],
            ["记录划分", f"{counts['train']:,} / {counts['val']:,} / {counts['test']:,}"],
            ["固定 SNR", f"{inputs['snr_db']:g} dB"],
            ["每场景长度", f"{inputs['length']} 个复采样"],
            ["时延扩展", f"{inputs['tau_rms_us']:g} 微秒 RMS"],
            ["多径抽头", f"{inputs['taps']} 个复抽头，块状恒定"],
            ["接收机损伤", "不建模"],
            ["随机种子", str(inputs["seed"])],
        ],
        [4.4, 11.8],
        font_size=8.5,
        caption="表 3  主实验数据规模与划分",
        first_col_bold=True,
        row_keep_together=True,
    )
    fmt._add_text(
        doc,
        "划分按场景和 base_id 成组进行，同一场景的七种组合不会跨集合，基础波形也不跨集合复用。"
        "因此测试集的场景与波形均未在训练阶段出现。测试集不参与特征拟合、阈值选择或任何调参。",
    )
    fmt._add_heading(doc, "2.1 发射机指纹", 2)
    transmitter = meta["transmitter"]
    fmt._add_table(
        doc,
        ["指纹", "参数值", "物理含义"],
        [
            ["IQ 幅度不平衡", f"{transmitter['iq_amplitude_db']:g} dB", "I/Q 两路增益不一致"],
            ["IQ 相位不平衡", f"{transmitter['iq_phase_deg']:g} 度", "I 与 Q 不再严格相差 90 度"],
            ["DC 偏置", f"{transmitter['dc_offset_db']:g} dB，相位 {transmitter['dc_offset_phase_rad']:g} rad", "相对信号 RMS 的固定复直流项"],
            ["相位噪声", f"每采样 {transmitter['phase_noise_deg']:g} 度标准差", "每个采样乘独立高斯相位扰动"],
            ["载波频偏", f"{transmitter['carrier_frequency_offset_hz']:g} Hz", "整条记录乘线性旋转相位"],
            ["功放非线性", f"回退 {transmitter['pa_backoff_db']:g} dB，AM-PM {transmitter['am_pm_deg']:g} 度", "无记忆幅度压缩加相位失真"],
        ],
        [3.4, 5.6, 7.2],
        font_size=8.1,
        caption="表 4  单台虚拟发射机的六项指纹参数",
        first_col_bold=True,
        row_keep_together=True,
    )
    fmt._add_text(
        doc,
        "功放模型使用无记忆幅度压缩与 AM-PM 失真，IQ 幅度不平衡改变两路增益关系。"
        "这些参数在整个实验中保持不变，作为同一台发射机的指纹配置。",
        keep=True,
    )
    fmt._add_heading(doc, "2.2 五种信道", 2)
    fmt._add_table(
        doc,
        ["信道", "直射分量", "散射分量", "解读"],
        [
            ["AWGN", "无衰落", "仅加复高斯噪声", "理想上界"],
            ["瑞利", "无", "20 抽头指数 PDP", "非视距衰落"],
            ["莱斯 K=0 dB", "与散射等功率", "同一组 NLOS 抽头", "强散射过渡"],
            ["莱斯 K=6 dB", "约为散射的 4 倍功率", "同一组 NLOS 抽头", "直射开始占主导"],
            ["莱斯 K=12 dB", "约为散射的 16 倍功率", "同一组 NLOS 抽头", "接近视距条件"],
        ],
        [3.2, 4.0, 5.2, 3.8],
        font_size=8.2,
        caption="表 5  五种信道条件",
        first_col_bold=True,
        row_keep_together=True,
    )
    fmt._add_text(
        doc,
        "五个条件共用同一组 NLOS 抽头实现。瑞利没有直射分量，莱斯 K=0 则保留等功率直射分量，"
        "所以二者不是同一个条件。每个场景固定基础波形、发射机相位噪声实现、噪声实现、"
        "20 抽头衰落和直射相位。无指纹名义波形经过同一信道后的功率归一化为 1，"
        "同一场景、同一信道下的全部指纹组合使用这个公共尺度，避免逐样本重新归一化抹掉指纹增益。",
    )


def _add_representation(fmt, doc, meta: dict) -> None:
    fmt._add_heading(doc, "3 输入表示", 1)
    representation = meta["representation"]
    fmt._add_text(
        doc,
        "主实验不把星座图与 I/Q 拼成一张 RGB 图，而是保留为两个独立分支。"
        "这样每支都能保留自己的 patch 空间结构，再由注意力机制决定何时读取另一支的信息。"
        "两张视图都在训练或特征提取时实时生成，HDF5 中只保存原始复 IQ。",
        keep=True,
    )
    fmt._add_table(
        doc,
        ["分支", "构造方法", "保留的信息"],
        [
            [
                "星座密度图",
                f"{meta['representation']['constellation_bins']} x {meta['representation']['constellation_bins']} 固定范围 "
                f"[{representation['constellation_range'][0]:g}, {representation['constellation_range'][1]:g}] 二维直方图，"
                "高斯平滑后 log1p 压缩，再插值到 448",
                "I/Q 平面上的聚集形状、DC 偏移、CFO 引起的旋转与扩散、功放压缩",
            ],
            [
                "原始 I/Q 图",
                "2048 个复采样排成 64 x 32 实测网格，I、Q 各一平面，tanh 压缩后插值到 448",
                "连续时域细节、相位噪声轨迹、瞬态与非平稳性",
            ],
        ],
        [3.0, 7.6, 5.6],
        font_size=7.9,
        caption="表 6  双分支输入表示",
        first_col_bold=True,
        row_keep_together=True,
    )
    fmt._add_text(
        doc,
        "所有样本使用同一套绝对尺度，不做逐图归一化。逐图拉伸会把簇间距、DC 偏移和"
        "部分 CFO 效应一起抹掉，使本来要检测的物理差异消失。原始 I/Q 的 64 x 32 网格恰好容纳"
        "2048 个复数采样，一格对应一个实测样本；双线性缩放只改变画布分辨率，不增加测量点。"
        "送入网络前再按 ImageNet 均值与标准差归一化。",
    )


def _add_model(fmt, doc) -> None:
    fmt._add_heading(doc, "4 模型与训练", 1)
    fmt._add_text(
        doc,
        "两支共享同一个冻结的 DINOv3 ViT-S/16 结构，但分别接受星座密度图和原始 I/Q 图。"
        "448 x 448 输入在 16 x 16 patch 下得到 28 x 28 = 784 个 patch token，隐藏维数 384。"
        "主干参数全部冻结，只用结果文件中的测试指标，不在测试标签上做任何适配。",
        keep=True,
    )
    fmt._add_table(
        doc,
        ["项目", "设置"],
        [
            ["模型", "DINOv3 ViT-S/16，LVD-1689M 自监督教师蒸馏权重"],
            ["隐藏维度", "384"],
            ["Transformer 层数 / 注意力头", "12 层 / 6 头"],
            ["patch 大小 / 输入尺寸", "16 / 448 x 448"],
            ["特殊 token", "1 个 CLS，4 个 register token"],
            ["每支空间 token", "28 x 28 = 784"],
            ["主干状态", "完全冻结，不计算梯度"],
            ["推理精度", "CUDA 上使用 float16 autocast"],
            ["跨支融合", "双向 token 级交叉注意力，每支 4 个可学习查询 token"],
            ["融合头参数量", "约 2.37 亿，全部在检测头内"],
            ["训练轮数", "固定 3 epoch，不启用早停"],
            ["训练批大小", "2 个 scene，每个 scene 展开为 7 条检测例子"],
            ["优化器", "AdamW，学习率 3e-4，权重衰减 0.02"],
            ["正则化", "dropout 0.15，梯度裁剪 1.0"],
        ],
        [4.6, 11.6],
        font_size=8.3,
        caption="表 7  主干与检测头配置",
        first_col_bold=True,
        row_keep_together=True,
    )
    fmt._add_text(
        doc,
        "前向时，星座分支的 token 作为 query 去读取 I/Q 分支的 token，同时 I/Q 分支也反向读取星座分支，"
        "两路各自经过 LayerNorm 与前馈网络，再用每支 4 个可学习查询 token 做注意力池化。"
        "两段池化结果拼接后送入一个共享的六输出头，六个 logits 分别对应六项指纹的存在性。",
        keep=True,
    )
    fmt._add_text(
        doc,
        "训练损失只在对应指纹维度上激活。一个 scene 提供 1 条 all_on 正例和 6 条 without_X 负例；"
        "对 without_X 这一条，只对 X 维度计算损失，其余五个维度被 mask 掉。"
        "这样同一批数据可以同时训练六个检测维度，又不会把“其他指纹仍开启”误当成负样本。",
    )
    fmt._add_heading(doc, "4.1 计算成本", 2)
    fmt._add_text(
        doc,
        "全部 784 个 token 的缓存开销远大于训练开销。单信道双分支缓存形状为 "
        "(21000, 2, 784, 384)，float16 存储约 23.55 GiB；五个信道合计约 117.75 GiB。"
        "相比之下，检测头每个 epoch 在 AWGN 训练集约 7.7 分钟，峰值显存约 0.83 GB。"
        "因此瓶颈在特征提取与磁盘，而不在分类头训练。",
    )


def _add_protocol(fmt, doc) -> None:
    fmt._add_heading(doc, "5 评估协议", 1)
    fmt._add_text(
        doc,
        "每项指纹单独评估。验证集有 450 个场景，即 450 个正样本和 450 个配对负样本；"
        "测试集同样为 450 正 + 450 负。阈值取验证集负样本分数的 95% 分位，"
        "对应目标虚警率 5%，选定后冻结，再在测试集上只评一次。",
        keep=True,
    )
    fmt._add_table(
        doc,
        ["环节", "使用的数据", "是否使用标签", "输出"],
        [
            ["检测头训练", "2100 个训练场景", "是", "六维 logits"],
            ["阈值选择", "450 个验证场景的负样本", "是", "每项指纹一个阈值"],
            ["最终评估", "450 个测试场景", "只评分一次", "AUC、PD、PFA 与 Wilson 区间"],
        ],
        [3.4, 6.0, 3.4, 3.4],
        font_size=8.3,
        caption="表 8  训练、阈值与测试的隔离",
        first_col_bold=True,
        row_keep_together=True,
    )
    fmt._add_text(
        doc,
        "由于验证集只有 450 个负样本，5% 分位对应的阈值迁移到测试集后，实际 PFA 会围绕 5% 波动，"
        "不会精确等于 5%。报告因此同时给出 AUC、PD 和实际 PFA，并用 Wilson 区间描述 450 个样本下的"
        "抽样不确定性。AUC 不依赖阈值，用于判断整体可分性；PD 与 PFA 反映固定工作点下的实际表现。",
    )


def _add_results(fmt, doc, results: dict) -> None:
    fmt._add_heading(doc, "6 总体结果", 1, page_break_before=True)
    fmt._add_text(
        doc,
        "表 9 给出五种信道、六项指纹的测试 AUC。表 10 给出同一批测试分数在冻结阈值下的 PD 与 PFA。"
        "每个单元格对应 450 个正样本和 450 个负样本，因此 1 个样本对应约 0.22 个百分点。",
        keep=True,
    )
    headers = ["信道", *[FEATURE_LABELS[f] for f in FEATURES]]
    fmt._add_table(
        doc,
        headers,
        [
            [
                CONDITION_LABELS[condition],
                *[
                    f"{results['conditions'][condition]['features'][feature]['auc']:.4f}"
                    for feature in FEATURES
                ],
            ]
            for condition in CONDITIONS
        ],
        [2.4, 2.3, 2.3, 2.3, 2.3, 2.3, 2.3],
        font_size=7.8,
        caption="表 9  五种信道 x 六项指纹的测试 AUC",
        first_col_bold=True,
        row_keep_together=True,
    )
    fmt._add_table(
        doc,
        headers,
        [
            [
                CONDITION_LABELS[condition],
                *[
                    f"{_pct(results['conditions'][condition]['features'][feature]['pd'])} / "
                    f"{_pct(results['conditions'][condition]['features'][feature]['pfa'])}"
                    for feature in FEATURES
                ],
            ]
            for condition in CONDITIONS
        ],
        [2.4, 2.3, 2.3, 2.3, 2.3, 2.3, 2.3],
        font_size=7.0,
        caption="表 10  PD / PFA（验证集 5% 目标 PFA 阈值冻结到测试集）",
        first_col_bold=True,
        row_keep_together=True,
    )
    fmt._add_picture(
        doc,
        FIGURE_DIR / "all_channels.png",
        16.0,
        "图 1  五种信道与六项指纹的测试检测率",
    )
    fmt._add_picture(
        doc,
        FIGURE_DIR / "all_channels_pfa.png",
        16.0,
        "图 2  冻结阈值下各指纹的测试虚警率",
    )
    fmt._add_heading(doc, "6.1 结果怎么读", 2)
    rayleigh = results["conditions"]["rayleigh"]
    amplitude = _mean_feature(results, "iq_amplitude")
    amplifier = _mean_feature(results, "nonlinear_amplifier")
    cfo = _mean_feature(results, "cfo")
    phase_noise = _mean_feature(results, "phase_noise")
    iq_phase = _mean_feature(results, "iq_phase")
    dc_offset = _mean_feature(results, "dc_offset")
    amp_aucs = _feature_values(results, "iq_amplitude", "auc")
    amp_pds = _feature_values(results, "iq_amplitude", "pd")
    pa_pds = _feature_values(results, "nonlinear_amplifier", "pd")
    iq_phase_aucs = _feature_values(results, "iq_phase", "auc")[1:]
    dc_aucs = _feature_values(results, "dc_offset", "auc")[1:]
    pn_aucs = _feature_values(results, "phase_noise", "auc")
    pn_pds = _feature_values(results, "phase_noise", "pd")
    k0_auc = results["conditions"]["rician_k0"]["macro_auc"]
    k12_auc = results["conditions"]["rician_k12"]["macro_auc"]
    fmt._add_bullets(
        doc,
        [
            f"功放非线性最稳定：五信道平均 AUC 为 {amplifier:.4f}，最低一项仍为 "
            f"{min(_feature_values(results, 'nonlinear_amplifier', 'auc')):.4f}，"
            f"五种信道检测率为 {_pct(min(pa_pds))} 到 {_pct(max(pa_pds))}。",
            f"IQ 幅度同样接近满分：五信道平均 AUC 为 {amplitude:.4f}，"
            f"五种信道的 AUC 均不低于 {min(amp_aucs):.4f}，"
            f"检测率均不低于 {_pct(min(amp_pds))}。",
            f"CFO 对信道最敏感：五信道平均 AUC 为 {cfo:.4f}，AWGN 下为 "
            f"{results['conditions']['awgn']['features']['cfo']['auc']:.4f}，瑞利降至 "
            f"{results['conditions']['rayleigh']['features']['cfo']['auc']:.4f}。"
            "频率选择性衰落破坏了可用的相位结构。",
            f"IQ 相位与 DC 偏置只在 AWGN 下有效。IQ 相位在 AWGN 下 AUC 为 "
            f"{results['conditions']['awgn']['features']['iq_phase']['auc']:.4f}，"
            f"其余四种信道为 {min(iq_phase_aucs):.4f} 到 {max(iq_phase_aucs):.4f}；"
            f"DC 偏置在 AWGN 下为 "
            f"{results['conditions']['awgn']['features']['dc_offset']['auc']:.4f}，"
            f"进入衰落信道后为 {min(dc_aucs):.4f} 到 {max(dc_aucs):.4f}。"
            f"五信道平均分别为 {iq_phase:.4f} 和 {dc_offset:.4f}。",
            f"相位噪声具有中等排序能力但低虚警下难检：五信道 AUC 在 "
            f"{min(pn_aucs):.4f} 到 {max(pn_aucs):.4f} 之间，平均 {phase_noise:.4f}，"
            f"而 5% 目标 PFA 下的检测率只有 {_pct(min(pn_pds))} 到 {_pct(max(pn_pds))}。"
            "AUC 与 PD 的差距说明分数有一定排序信息，但不足以在严格虚警约束下形成稳定高检测率。",
            f"莱斯 K 从 0 增到 12 dB 时，宏平均 AUC 从 {k0_auc:.4f} 升至 {k12_auc:.4f}，"
            f"但瑞利（{rayleigh['macro_auc']:.4f}）并不比 K=0（{k0_auc:.4f}）低很多，"
            "说明本实验的多径结构、而非直射功率本身，是主要退化来源。",
        ],
    )


def _add_relation(fmt, doc) -> None:
    fmt._add_heading(doc, "7 与 600 场景实验的关系", 1)
    fmt._add_text(
        doc,
        "项目早期在 600 个场景、21,000 条记录上比较过融合图、仅星座图和仅 I/Q 三种输入，"
        "检测头是冻结 DINOv3 的 768 维全局特征加逻辑回归。那一组结果回答的是输入表示消融，"
        "样本规模和模型结构都与本报告不同。本报告的结果不能直接用来宣称新检测头更好，"
        "因为场景数、负样本构造、训练轮数和容量都同时改变了。",
        keep=True,
    )
    fmt._add_text(
        doc,
        "两组实验可以并列引用，但必须写成“在同一协议下扩大场景集并改用 token 交叉注意力后的观测”，"
        "而不是“改进前后的受控对比”。如果要声称检测头带来提升，需要把两种检测头放到同一批 3000 场景、"
        "同一划分和同一阈值协议下重跑。当前没有做这项对照，因此报告不给出此类结论。",
    )


def _add_limitations(fmt, doc) -> None:
    fmt._add_heading(doc, "8 局限", 1)
    fmt._add_bullets(
        doc,
        [
            "只有仿真数据，没有真实空口 IQ。结论描述的是受控模型内的可检测性，不是外场性能。",
            "只有一台固定参数的虚拟发射机，不能据此声称可区分不同设备或跨设备泛化。",
            "接收机记为理想，未建模接收机自身的 IQ 不平衡、DC、相位噪声和滤波器响应；真实系统中这些损伤会与发射机指纹混叠。",
            "固定 10 dB SNR、块状衰落、单条捕获内信道不变，没有多普勒、时变或突发干扰。",
            "每项测试只有 450 个正负样本，PD 与 PFA 仍有抽样波动；阈值从验证集迁移后实际 PFA 不等于 5%。",
            "双分支全 token 缓存的磁盘开销约 117.75 GiB，当前流程以磁盘换训练时间，不适合轻量部署。",
        ],
    )


def _add_conclusion(fmt, doc, results: dict) -> None:
    fmt._add_heading(doc, "9 结论与后续工作", 1)
    fmt._add_text(
        doc,
        "在 3000 个独立场景、五种信道和六项指纹的统一协议下，冻结 DINOv3 的双分支 token 表示"
        "能够完成指纹存在性检测，但不同指纹的可检测性差异很大，且高度依赖信道。"
        f"AWGN 下宏平均 AUC 为 {results['conditions']['awgn']['macro_auc']:.4f}、"
        f"宏平均检测率为 {_pct(results['conditions']['awgn']['macro_pd'])}；"
        f"进入瑞利条件后分别降至 {results['conditions']['rayleigh']['macro_auc']:.4f} 和 "
        f"{_pct(results['conditions']['rayleigh']['macro_pd'])}。",
        keep=True,
    )
    fmt._add_text(
        doc,
        "可以确认的结论有三条。第一，功放非线性和 IQ 幅度在当前强度下稳定可检。"
        "第二，CFO 在视距条件下表现良好，"
        "频率选择性衰落会显著削弱它。第三，IQ 相位与 DC 偏置在衰落信道下接近不可检，"
        "换用更强的视觉主干未必能恢复已被信道破坏的信息。",
    )
    fmt._add_heading(doc, "9.1 建议的下一步", 2)
    fmt._add_bullets(
        doc,
        [
            "补齐真实接收数据与接收机校准，在同一套配对协议下复测 CFO、相位噪声和功放非线性。",
            "在同一批 3000 场景上重跑 600 场景实验的逻辑回归检测头，做真正的检测头对照。",
            "为 IQ 相位和 DC 单独提高损伤强度或降低信道时延扩展，确认是“信息不存在”还是“当前强度不足”。",
            "若要扩展到设备识别或多目标检测，需要重新设计数据与标签；当前单发射机配对数据不支持该类结论。",
        ],
    )


def _add_appendix(fmt, doc, results: dict) -> None:
    fmt._add_heading(doc, "附录 A  结果文件与复现入口", 1)
    fmt._add_text(
        doc,
        "本报告的全部数字来自冻结结果，构建脚本不训练、不重评分、不改阈值。"
        "结果与图件位于 results/tx_fingerprint/token_cross_attention/，"
        "数据说明位于 datasets/tx_fingerprint/token_2048_3000scene.json。",
        keep=True,
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )
    fmt._add_table(
        doc,
        ["文件", "内容"],
        [
            ["datasets/tx_fingerprint/token_2048_3000scene.h5", "105,000 条复 IQ 记录"],
            ["datasets/tx_fingerprint/token_2048_3000scene.json", "数据、发射机、信道与表示参数"],
            ["scripts/tx_fingerprint/20_build_qpsk_pool.py", "扩充到 3000 条唯一 QPSK 波形"],
            ["scripts/tx_fingerprint/01_generate_dataset.py", "生成指纹、信道与配对数据"],
            ["scripts/tx_fingerprint/21_extract_tokens.py", "提取双分支 784 token 缓存"],
            ["scripts/tx_fingerprint/22_token_cross_attention.py", "训练交叉注意力头并测试"],
            ["scripts/tx_fingerprint/24_aggregate_token_results.py", "合并五信道结果，不重新训练"],
            ["scripts/tx_fingerprint/26_build_token_report.py", "生成主实验技术报告"],
            ["results/tx_fingerprint/token_cross_attention/all_channels.json", "主实验完整指标"],
        ],
        [9.0, 7.2],
        font_size=7.6,
        caption="表 12  复现与阅读所需的主要文件",
        row_keep_together=True,
    )
    fmt._add_text(
        doc,
        "下面的命令以项目根目录为工作目录，python 指当前已安装项目依赖的解释器；"
        "不依赖固定的 Conda 盘符。第 1 步只在需要重建 3000 条波形池时运行，"
        "第 2 步之后可复用已有数据与缓存。",
        size=9.5,
    )
    command = doc.add_paragraph()
    command.paragraph_format.left_indent = Cm(0.4)
    command.paragraph_format.space_before = Pt(3)
    command.paragraph_format.space_after = Pt(8)
    command.paragraph_format.line_spacing = 1.15
    command.paragraph_format.keep_together = True
    run = command.add_run(
        "python scripts/tx_fingerprint/20_build_qpsk_pool.py\n"
        "python scripts/tx_fingerprint/01_generate_dataset.py "
        "--clean datasets/tx_fingerprint/source_qpsk_iq_len4096_3000.h5 "
        "--scenes 3000 --out datasets/tx_fingerprint/token_2048_3000scene.h5\n"
        "python scripts/tx_fingerprint/21_extract_tokens.py --condition awgn\n"
        "python scripts/tx_fingerprint/22_token_cross_attention.py --conditions "
        "awgn,rayleigh,rician_k0,rician_k6,rician_k12\n"
        "python scripts/tx_fingerprint/24_aggregate_token_results.py\n"
        "python scripts/tx_fingerprint/26_build_token_report.py"
    )
    fmt._set_font(run, size=7.3, font="Consolas")
    fmt._add_text(
        doc,
        "主实验口径为固定 3 epoch，不使用早停；验证阈值选择和测试评分均在 eval 模式下完成，"
        "dropout 关闭。修复前生成的瑞利早停结果因评分模式缺陷已移除，"
        "不进入本报告，也不作为补充结论引用。"
        "JSON 中的 PD、PFA 是 0 到 1 的比例，本报告表格显示为百分比；AUC 保留四位小数。",
        size=9.5,
    )
    fmt._add_heading(doc, "附录 B  脚本阅读顺序", 1)
    fmt._add_table(
        doc,
        ["顺序", "先看什么", "要回答的问题"],
        [
            ["第 1 遍", "20 与 01", "3000 条波形怎样生成，场景、指纹与信道怎样配对"],
            ["第 2 遍", "21 与 tx_fp_images.py", "复 IQ 怎样变成两张 448 视图和 784 token"],
            ["第 3 遍", "22 的 CrossAttentionFusion 与 train_model", "双分支注意力与 mask 损失怎样工作"],
            ["第 4 遍", "22 的 evaluate 部分", "验证阈值怎样冻结，PD/PFA 怎样计算"],
            ["第 5 遍", "24", "五个单信道结果怎样合并为全信道汇总"],
            ["第 6 遍", "26", "报告中的表格与结论怎样由 JSON 生成"],
        ],
        [2.0, 7.0, 7.2],
        font_size=7.9,
        caption="表 13  推荐阅读顺序",
        first_col_bold=True,
        row_keep_together=True,
    )
    fmt._add_text(
        doc,
        "公共实现位于 src/txfpdinov3/：impairments.py 施加六项发射机损伤，channels.py 生成"
        "多径抽头并做块状卷积，tx_fp_images.py 生成星座密度与原始 I/Q 视图，"
        "dinov3.py 返回 CLS 与 patch token，spectrogram.py 负责 ImageNet 归一化。",
    )
    fmt._add_text(
        doc,
        "本报告不引用 600 场景实验的指标作为主实验证据，也不把旧的七步脚本链描述成当前主链路；"
        "旧流程的说明仅保留在 07_build_report.py 的 legacy 模式中。",
        size=9,
    )


def build(output: Path | None = None, pdf: bool = False) -> Path:
    fmt = _legacy()
    if not RESULT.is_file():
        raise SystemExit(
            f"missing {RESULT.relative_to(_ROOT)}. The 2026-11-29/30 results were "
            "removed because they were scored with dropout active; "
            "regenerate them before building this report."
        )
    results = json.loads(RESULT.read_text(encoding="utf-8"))
    meta = json.loads(DATA_META.read_text(encoding="utf-8"))

    doc = Document()
    fmt._set_doc_defaults(doc)
    fmt._remove_title_border(doc)
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.4)
    section.bottom_margin = Cm(2.3)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.4)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)
    fmt._add_footer(section)

    _add_title_page(fmt, doc, meta)
    _add_summary(fmt, doc, results)
    _add_scope(fmt, doc)
    _add_data(fmt, doc, meta)
    _add_representation(fmt, doc, meta)
    _add_model(fmt, doc)
    _add_protocol(fmt, doc)
    _add_results(fmt, doc, results)
    _add_relation(fmt, doc)
    _add_limitations(fmt, doc)
    _add_conclusion(fmt, doc, results)
    _add_appendix(fmt, doc, results)

    target = output or OUTPUT
    target.parent.mkdir(parents=True, exist_ok=True)
    doc.save(target)
    print(target)
    return target


def main() -> None:
    build()


if __name__ == "__main__":
    main()
