"""Build the technical report for the current 3000-scene experiment.

The archived 600-scene report remains available behind ``--legacy``. Keeping
one entry point prevents a stale report from being mistaken for the main
experiment's output.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "results/tx_fingerprint/03_results_fused/results.json"
COMPARISON = ROOT / "results/tx_fingerprint/03_results_comparison/comparison.json"
OUTPUT = ROOT / "results/tx_fingerprint/05_report/技术报告.docx"
FIG_DIR = ROOT / "results/tx_fingerprint/03_results_shared"
FUSED_FIG_DIR = ROOT / "results/tx_fingerprint/03_results_fused/figures"
COMPARISON_FIG_DIR = ROOT / "results/tx_fingerprint/03_results_comparison"
SCENE_FIG_DIR = ROOT / "results/tx_fingerprint/03_results_scene_variants"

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
CONDITIONS = ("awgn", "rician_k12", "rician_k6", "rician_k0", "rayleigh")
CONDITION_LABELS = {
    "awgn": "AWGN",
    "rician_k12": "莱斯 K=12 dB",
    "rician_k6": "莱斯 K=6 dB",
    "rician_k0": "莱斯 K=0 dB",
    "rayleigh": "瑞利",
}

FONT_CN = "Microsoft YaHei"
FONT_SERIF = "SimSun"
INK = RGBColor(0, 0, 0)
TABLE_HEADER = "24465A"
TABLE_TINT = "EEF3F5"
TABLE_BORDER = "D9D9D9"
TEXT_WIDTH_CM = 17.0


def _set_cell_border(cell, color: str = TABLE_BORDER, size: str = "4") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = borders.find(qn(f"w:{edge}"))
        if element is None:
            element = OxmlElement(f"w:{edge}")
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def _shade(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)
    shd.set(qn("w:val"), "clear")


def _set_cell_margins(cell, top=90, start=100, bottom=90, end=100) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for tag, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def _keep_with_next(paragraph) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    keep = OxmlElement("w:keepNext")
    p_pr.append(keep)


def _remove_title_border(doc) -> None:
    style = doc.styles["Title"]
    p_pr = style.element.get_or_add_pPr()
    border = p_pr.find(qn("w:pBdr"))
    if border is not None:
        p_pr.remove(border)


def _set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def _set_font(run, size=10.5, bold=False, font=FONT_CN, color=INK) -> None:
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)


def _style_paragraph(paragraph, size=10.5, space_after=6, line=1.35) -> None:
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(space_after)
    fmt.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    fmt.line_spacing = line
    for run in paragraph.runs:
        _set_font(run, size=size)


def _add_text(
    doc,
    text: str,
    *,
    size=10.5,
    bold=False,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_after=6,
    keep=False,
) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = align
    run = paragraph.add_run(text)
    _set_font(run, size=size, bold=bold)
    _style_paragraph(paragraph, size=size, space_after=space_after)
    if keep:
        _keep_with_next(paragraph)


def _add_bullets(doc, items: list[str]) -> None:
    for text in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.left_indent = Cm(0.55)
        paragraph.paragraph_format.first_line_indent = Cm(-0.3)
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(text)
        _set_font(run, size=10.5)
        _style_paragraph(paragraph, size=10.5, space_after=3)


def _add_heading(doc, text: str, level=1, page_break_before=False) -> None:
    paragraph = doc.add_paragraph(style=f"Heading {level}")
    run = paragraph.add_run(text)
    size = 16 if level == 1 else 12.5
    _set_font(run, size=size, bold=True)
    paragraph.paragraph_format.space_before = Pt(13 if level == 1 else 9)
    paragraph.paragraph_format.space_after = Pt(5)
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.line_spacing = 1.2
    if page_break_before:
        paragraph.paragraph_format.page_break_before = True


def _start_page(doc) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.add_run().add_break(WD_BREAK.PAGE)


def _add_caption(doc, text: str, source: bool = False) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(8 if not source else 3)
    run = paragraph.add_run(text)
    _set_font(run, size=8.5 if source else 9)
    if source:
        run.font.color.rgb = RGBColor(90, 90, 90)


def _add_table(
    doc,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    *,
    font_size=8.3,
    caption: str | None = None,
    first_col_bold=False,
    highlight_rows: set[int] | None = None,
    row_keep_together: bool = False,
) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.allow_autofit = False
    header_row = table.rows[0]
    _set_repeat_table_header(header_row)
    for index, (cell, header) in enumerate(zip(header_row.cells, headers)):
        cell.width = Cm(widths[index])
        _shade(cell, TABLE_HEADER)
        _set_cell_margins(cell)
        _set_cell_border(cell)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.12
        run = paragraph.add_run(header)
        _set_font(run, size=font_size, bold=True, color=RGBColor(255, 255, 255))
    for r_index, values in enumerate(rows):
        row = table.add_row()
        if row_keep_together:
            tr_pr = row._tr.get_or_add_trPr()
            cant_split = OxmlElement("w:cantSplit")
            cant_split.set(qn("w:val"), "true")
            tr_pr.append(cant_split)
        for c_index, cell in enumerate(row.cells):
            cell.width = Cm(widths[c_index])
            _set_cell_margins(cell)
            _set_cell_border(cell)
            if r_index % 2 == 1:
                _shade(cell, TABLE_TINT)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT
                if c_index == 0 and not values[0].replace(".", "").replace("%", "").isdigit()
                else WD_ALIGN_PARAGRAPH.CENTER
            )
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.13
            run = paragraph.add_run(values[c_index])
            _set_font(
                run,
                size=font_size,
                bold=first_col_bold and c_index == 0,
            )
    if caption:
        _add_caption(doc, caption)


def _add_picture(doc, path: Path, width_cm: float, caption: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(3)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    _add_caption(doc, caption)


def _add_picture_pair(
    doc,
    left: Path,
    left_caption: str,
    right: Path,
    right_caption: str,
) -> None:
    table = doc.add_table(rows=2, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = (8.25, 8.25)
    for row in table.rows:
        for index, cell in enumerate(row.cells):
            cell.width = Cm(widths[index])
            _set_cell_border(cell, color="FFFFFF", size="0")
            _set_cell_margins(cell, top=30, bottom=30, start=35, end=35)
    for index, (path, caption) in enumerate(
        ((left, left_caption), (right, right_caption))
    ):
        cell = table.rows[0].cells[index]
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.add_run().add_picture(str(path), width=Cm(8.0))
        caption_cell = table.rows[1].cells[index]
        caption_paragraph = caption_cell.paragraphs[0]
        caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption_paragraph.paragraph_format.space_after = Pt(0)
        run = caption_paragraph.add_run(caption)
        _set_font(run, size=8.2)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)


def _tighten_picture(doc) -> None:
    """Collapse the empty paragraph left after a full-width picture."""
    last = doc.paragraphs[-1]
    if not last.text.strip():
        last.paragraph_format.space_after = Pt(0)


def _add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run._r.append(fld)
    _set_font(run, size=8.5)


def _set_doc_defaults(doc) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = FONT_CN
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = INK
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.35
    for level in (1, 2, 3):
        style = doc.styles[f"Heading {level}"]
        style.font.name = FONT_CN
        style.font.color.rgb = INK
        style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
    title = doc.styles["Title"]
    title.font.name = FONT_CN
    title.font.color.rgb = INK
    title.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)


def _add_footer(section) -> None:
    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.clear()
    _add_page_number(paragraph)


def _pct(value: float, digits=1) -> str:
    return f"{100 * value:.{digits}f}%"


def _mean_auc(results: dict, feature: str) -> float:
    return sum(results[c][feature]["auc"] for c in CONDITIONS) / len(CONDITIONS)


def _add_title_page(doc) -> None:
    for _ in range(4):
        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(0)
    paragraph = doc.add_paragraph(style="Title")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_after = Pt(12)
    run = paragraph.add_run("单发射机指纹存在性检测\n仿真实验技术报告")
    _set_font(run, size=26, bold=True)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.LEFT
    subtitle.paragraph_format.space_after = Pt(12)
    run = subtitle.add_run("数据、信道、模型、检测、脚本与结果")
    _set_font(run, size=14)

    metadata = [
        ("实验数据", "600 个独立 QPSK 场景，21,000 条复 IQ 记录"),
        ("信道条件", "AWGN、瑞丽与莱斯 K=0/6/12 dB"),
        ("视觉主干", "冻结 DINOv3 ViT-S/16，输入 3 x 448 x 448"),
        ("检测任务", "六种发射机指纹的独立存在性判断"),
        ("代码入口", "七步脚本链与脚本导读文档"),
        ("报告日期", "2026 年 11 月 24 日"),
    ]
    table = doc.add_table(rows=0, cols=2)
    table.autofit = False
    for key, value in metadata:
        row = table.add_row()
        row.cells[0].width = Cm(3.2)
        row.cells[1].width = Cm(12.8)
        for cell in row.cells:
            _set_cell_border(cell, color="FFFFFF", size="0")
            _set_cell_margins(cell, top=55, bottom=55, start=0, end=80)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p0 = row.cells[0].paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(key)
        _set_font(r0, size=9.5, bold=True)
        p1 = row.cells[1].paragraphs[0]
        p1.paragraph_format.space_after = Pt(0)
        r1 = p1.add_run(value)
        _set_font(r1, size=9.5)
    for _ in range(5):
        spacer = doc.add_paragraph()
    note = doc.add_paragraph()
    note.paragraph_format.space_after = Pt(0)
    run = note.add_run("本报告描述仿真闭环，不包含真实接收机采集与接收机损伤建模。")
    _set_font(run, size=9)
    doc.add_page_break()


def _add_summary(doc, fused: dict, comparison: dict) -> None:
    _add_heading(doc, "结论摘要", 1)
    _add_text(
        doc,
        "这项实验回答一个具体问题：在固定 10 dB SNR、已知发射机损伤开启和关闭的配对条件下，"
        "冻结的 DINOv3 能否从一段复 IQ 信号中分别判断六种发射机指纹是否存在。"
        "主输入不是三张图，而是一张 3 x 448 x 448 的融合图，三个通道分别是星座密度、"
        "原始 I 和原始 Q。三个通道在同一次前向中进入 DINOv3，检测头只接收这一次输出的特征。",
        keep=True,
    )
    _add_text(
        doc,
        "结果表明，融合图像可以同时承载时间波形和星座结构，但六种指纹的可检测性差异很大。"
        "功放非线性和 CFO 在 AWGN 下最容易发现；进入衰落信道后，CFO 的性能下降最明显。"
        "IQ 相位和 DC 偏置在当前损伤强度与 5% 目标虚警率下接近不可检测。",
        keep=True,
    )
    _add_table(
        doc,
        ["信道", "IQ 幅度", "IQ 相位", "DC 偏置", "CFO", "相位噪声", "功放非线性"],
        [
            [
                CONDITION_LABELS[c],
                *[
                    f"{fused['results'][c][f]['auc']:.3f}"
                    for f in FEATURES
                ],
            ]
            for c in CONDITIONS
        ],
        [2.4, 2.4, 2.4, 2.4, 2.4, 2.5, 2.5],
        font_size=7.6,
        caption="表 1  融合三通道在五种信道下的测试 AUC",
    )
    _add_text(
        doc,
        "最稳妥的结论是：仿真闭环已经跑通，数据、冻结特征、阈值和测试划分都可复核；"
        "但当前结果仍属于机制验证，不能直接当成真实空口性能。真实部署还需要真实接收机采集、"
        "接收机指纹校准和跨域验证。",
    )


def _add_problem(doc) -> None:
    _add_heading(doc, "1 研究问题与任务边界", 1)
    _add_heading(doc, "1.1 要判断什么", 2)
    _add_text(
        doc,
        "研究对象是一台参数固定的虚拟发射机。实验把发射机指纹拆成六项可以单独开关的物理损伤："
        "IQ 幅度不平衡、IQ 正交相位误差、DC 偏置、载波频偏（CFO）、相位噪声和功放非线性。"
        "每项指纹都有一个“开”和“关”的版本；模型的任务是看一条 IQ 记录后，分别给出六项指纹"
        "各自存在的概率。",
    )
    _add_text(
        doc,
        "这里的“检测”是存在性二分类，不是目标框检测。每条记录只有一个已知发射机，"
        "没有画框位置需要回归；输出是六个 0 到 1 的分数，而不是图像上的六个区域。"
        "“目标是什么、在哪里、经过什么信道”属于后续多目标场景，不能直接套用到这份单目标数据上。",
        keep=True,
    )
    _add_heading(doc, "1.2 配对比较为什么重要", 2)
    _add_text(
        doc,
        "同一条基础波形、同一个场景、同一种信道下，实验同时保存 all_on 和 without_X 两条记录。"
        "两者的差别只在于指纹 X 是否开启，其余条件共享同一次衰落、同一个 LOS 相位、"
        "同一个噪声实现和同一个归一化尺度。训练时把这一对作为正负样本，可以让模型学习"
        "“这项指纹在不在”，而不是学习“这是哪一台设备”。",
    )
    _add_text(
        doc,
        "数据文件只保存 all_on 和六种 without_X，共七种检测组合。nominal 只用于生成时"
        "计算公共功率尺度，不保存为检测记录。",
    )
    _add_heading(doc, "1.3 三个核心指标", 2)
    _add_bullets(
        doc,
        [
            "AUC：把所有正负样本按分数排序时，模型把正样本排在负样本前面的能力。0.5 表示接近随机，1.0 表示排序完全正确。它不受某一个固定阈值影响，适合先比较不同指纹的整体可分性。",
            "检测率 PD：指纹确实开启，模型也判为开启的比例。",
            "虚警率 PFA：指纹其实关闭，模型却判为开启的比例。只在 PD 高、PFA 也受控时，结果才有实际意义。",
        ],
    )


def _add_terms(doc) -> None:
    _add_heading(doc, "2 关键术语的通俗解释", 1)
    _add_text(
        doc,
        "IQ 信号可以理解为两路同步采样的实数序列：I 是实部，Q 是虚部。把每个采样点画在"
        "以 I 为横轴、Q 为纵轴的平面上，就得到星座图。通信波形在时间上连续变化，"
        "星座图则丢掉了时间顺序，只保留复数样本在平面上的分布。",
        keep=True,
    )
    _add_table(
        doc,
        ["术语", "直观含义", "在本实验中的作用"],
        [
            ["SNR / AWGN", "信噪比；只有白噪声、无多径的理想信道", "固定 10 dB，作为理想上界"],
            ["瑞利 / 莱斯", "无直射多径；直射加多径，K 越大直射越强", "比较非视距与视距衰落"],
            ["时延扩展 / 抽头", "多径到达时间的分散程度；信道的延迟表示", "5 微秒、20 复抽头，形成频率选择性"],
            ["特征", "DINOv3 从图像中提取的一串数值", "每个样本得到 768 维向量"],
            ["检测头 / 阈值", "接在特征后的分类器；切分有无的界线", "六项各一个逻辑回归，验证集选 5% PFA"],
        ],
        [2.4, 7.0, 7.2],
        font_size=8.0,
        caption="表 2  报告中反复出现的术语",
        row_keep_together=True,
    )


def _add_dataset(doc, fused: dict) -> None:
    _add_heading(doc, "3 数据集设计与划分", 1)
    _add_heading(doc, "3.1 基础波形与场景", 2)
    _add_text(
        doc,
        "基础波形池来自 datasets/tx_fingerprint/source_qpsk_iq_len4096.h5，共 600 条 QPSK 复 IQ，"
        "采样率 1 MHz，每条原始长度 4096 点。正式实验取每条的前 2048 点，并先归一化到单位功率。"
        "正式数据全部使用 QPSK；四个星座点更适合观察 IQ 不平衡和 CFO。",
    )
    _add_text(
        doc,
        "每个场景对应一条独立基础波形。场景内固定同一个发射机参数、同一个 20 抽头衰落实现、"
        "同一个 LOS 相位、同一个噪声实现和同一个归一化尺度，然后遍历五种信道和七种指纹组合。"
        "这样同一场景内的差异主要来自信道类型与指纹开关，适合做配对分析。",
        keep=True,
    )
    _add_table(
        doc,
        ["集合", "场景数", "记录数", "用途"],
        [
            ["训练集", "420", "14,700", "拟合六个逻辑回归检测头"],
            ["验证集", "90", "3,150", "选择检测阈值"],
            ["测试集", "90", "3,150", "只做最终评估"],
            ["合计", "600", "21,000", "5 种信道 x 7 种组合"],
        ],
        [3.0, 3.0, 3.5, 7.0],
        font_size=8.7,
        caption="表 3  正式数据集的场景级划分",
        first_col_bold=True,
        row_keep_together=True,
    )
    _add_text(
        doc,
        "划分按场景和 base_id 成组进行，而不是逐条随机抽取。场景重叠和基础波形重叠均为 0，"
        "所以测试集的波形没有在训练阶段出现过。测试集不参与特征拟合、阈值选择或任何调参。",
        keep=True,
    )
    _add_picture(
        doc,
        FIG_DIR / "dataset_split.png",
        16.4,
        "图 1  按场景与基础波形分组的训练、验证和测试规模",
    )
    _add_heading(doc, "3.2 七种检测组合", 2)
    _add_text(
        doc,
        "每个场景保存 all_on（全开）和六种 without_X（只关一项），合计七种。"
        "检测任务使用 all_on 作为正样本、without_X 作为同一场景的负样本，"
        "六项指纹共形成六组配对。600 个场景共 21,000 条记录。",
        keep=True,
    )
    _add_table(
        doc,
        ["记录类型", "指纹状态", "在本次检测中的作用"],
        [
            ["all_on", "六项全部开启", "六组配对共用的正样本"],
            ["without_X", "只关闭指纹 X", "指纹 X 的配对负样本"],
        ],
        [3.5, 6.0, 7.0],
        font_size=8.7,
        caption="表 4  七种组合的用途",
    )
    _add_picture(
        doc,
        FIG_DIR / "sample_inputs.png",
        15.7,
        "图 2  同一场景的 all_on 与 without_cfo：三个通道被拼成一张三通道图",
    )


def _add_transmitter(doc) -> None:
    _add_heading(doc, "4 虚拟发射机与六种指纹", 1)
    _add_text(
        doc,
        "发射机使用一套固定的损伤参数，不随场景变化。参数强度参考了已有 QPSK 先导实验。"
        "六项损伤按固定顺序施加：IQ 不平衡、DC 偏置、相位噪声、CFO、功放非线性，最后乘固定增益。"
        "实验没有接收机损伤模型，所有记录都视为同一台理想接收机采到的基带复信号。",
        keep=True,
    )
    _add_table(
        doc,
        ["指纹", "参数值", "物理含义与建模方式"],
        [
            ["IQ 幅度不平衡", "0.9 dB", "I/Q 两路增益不一致，使用 K1*x + K2*conj(x) 模型"],
            ["IQ 正交相位误差", "3.0 度", "I 与 Q 不再严格相差 90 度"],
            ["DC 偏置", "-22 dB，相位 2.25 rad", "相对信号 RMS 的固定复直流项"],
            ["相位噪声", "每采样 6.0 度标准差", "每个采样乘一个独立高斯相位扰动"],
            ["载波频偏 CFO", "63 Hz", "整条记录乘线性旋转相位"],
            ["功放非线性", "回退 2.0 dB，AM-PM 3.0 度", "无记忆 tanh 幅度压缩加相位失真，不重新归一化功率"],
        ],
        [3.2, 4.3, 9.1],
        font_size=8.2,
        caption="表 5  单台虚拟发射机的六项指纹参数",
    )
    _add_text(
        doc,
        "功放模型使用无记忆幅度压缩与 AM-PM 失真，IQ 幅度不平衡改变两路增益关系。"
        "这些参数在实验中保持不变，作为同一台虚拟发射机的固定指纹配置。",
        keep=True,
    )


def _add_channel(doc) -> None:
    _add_heading(doc, "5 信道模型与参数", 1)
    _add_text(
        doc,
        "五种信道共享同一套多径抽头生成方式：指数功率延迟分布、RMS 时延扩展 5 微秒、20 个复高斯抽头、"
        "块状衰落。一次 2048 点采集内信道保持不变，不考虑多普勒和时变。"
        "信号采样率 1 MHz，2048 点时长约 2.048 毫秒；5 微秒的时延扩展相对于信号带宽是明显的频率选择性信道。",
    )
    _add_table(
        doc,
        ["信道", "直射分量", "散射分量", "本实验的解读"],
        [
            ["AWGN", "无衰落", "仅加复高斯噪声", "理想上界，不含多径"],
            ["瑞利", "无", "20 抽头指数 PDP", "非视距衰落，最容易破坏波形结构"],
            ["莱斯 K=0 dB", "与散射等功率", "同一组 NLOS 抽头", "直射与散射各占一半"],
            ["莱斯 K=6 dB", "约为散射的 4 倍功率", "同一组 NLOS 抽头", "直射开始占主导"],
            ["莱斯 K=12 dB", "约为散射的 16 倍功率", "同一组 NLOS 抽头", "接近视距条件"],
        ],
        [3.0, 3.8, 5.2, 6.0],
        font_size=8.2,
        caption="表 6  五种信道条件与莱斯 K 因子",
    )
    _add_text(
        doc,
        "所有正式记录固定 10 dB SNR。归一化时先计算无指纹名义波形经过同一信道后的功率，"
        "再用这个共同尺度缩放同场景、同信道的全部指纹组合。这样不会把每一条受损波形的功率差抹掉，"
        "指纹造成的增益变化仍然保留。",
    )
    _add_picture(
        doc,
        FIG_DIR / "waveform_constellation.png",
        15.8,
        "图 3  同一条 IQ 记录的时域波形、星座散点与输入通道 0 的星座密度",
    )


def _add_representation(doc) -> None:
    _add_heading(doc, "6 从 IQ 到 DINOv3 三通道输入", 1)
    _add_text(
        doc,
        "三通道不是把三张独立图片分别送进网络。每条记录在训练和特征提取时实时生成一张 3 x 448 x 448 的"
        "浮点图，三个通道共享同一个空间坐标，再作为一张 RGB 形状的张量做一次 DINOv3 前向。"
        "HDF5 中保留原始复 IQ，不保存 PNG，避免图片格式压缩和重复存储。",
        keep=True,
    )
    _add_table(
        doc,
        ["通道", "内容", "构造方法", "保留了什么"],
        [
            ["0", "星座密度", "128 x 128 固定范围 [-1.5, 1.5] 二维直方图，5 x 5 高斯平滑，log1p 压缩，再插值到 448", "I/Q 平面上的聚集形状、DC 偏移、CFO 旋转"],
            ["1", "原始 I", "2048 个 I 样本排成 64 x 32，一格一个实测采样，0.5+0.5*tanh(I) 后插值到 448", "时间顺序、幅度起伏、相位噪声造成的细纹理"],
            ["2", "原始 Q", "与通道 1 相同，只换成 Q 样本", "与 I 联合形成复数轨迹，保留两路不平衡"],
        ],
        [1.5, 2.5, 8.8, 5.0],
        font_size=7.9,
        caption="表 7  融合输入的三个通道",
        row_keep_together=True,
    )
    _add_text(
        doc,
        "所有样本使用同一套绝对尺度和固定的星座范围，不做逐图归一化。逐图拉伸对比度会把功率差、"
        "DC 偏移和部分 CFO 效应一起抹掉，使本来要检测的物理差异消失。原始 I/Q 的 64 x 32 网格恰好容纳"
        "2048 个复数采样，插值只改变画布分辨率，不增加新的测量点。送入网络前再按 ImageNet 均值与标准差归一化。",
    )
    _add_picture(
        doc,
        SCENE_FIG_DIR / "scene000_constellation_detail.png",
        13.2,
        "图 4  同一场景六项全开与依次关闭单项指纹的星座细节",
    )
    _add_heading(doc, "6.1 三项输入对照", 2)
    _add_text(
        doc,
        "为了判断性能来自哪类信息，实验保留两个消融输入：仅星座图只使用通道 0 的密度平面；"
        "仅 I/Q 只使用原始 I 和 Q 两个平面。三者使用同一数据划分、同一冻结 DINOv3、"
        "同一阈值协议和同一测试集，因此差异可以归因于输入表示，而不是训练随机性。",
    )


def _add_dinov3(doc) -> None:
    _add_heading(doc, "7 DINOv3 的设计与参数", 1, page_break_before=True)
    _add_text(
        doc,
        "使用本地权重 models/facebook/dinov3-vits16-pretrain-lvd1689m，模型为 ViT-S/16，"
        "权重由 LVD-1689M 自监督 ViT-7B 教师蒸馏得到。本实验把它当作固定的视觉特征提取器：全部参数冻结，"
        "不更新主干，也不在测试标签上做任何适配。输入 448 x 448、patch 大小 16，"
        "得到 28 x 28 的空间 patch 网格。",
        keep=True,
    )
    _add_table(
        doc,
        ["项目", "设置"],
        [
            ["模型", "DINOv3 ViT-S/16，LVD-1689M 自监督教师蒸馏权重"],
            ["隐藏维度", "384"],
            ["Transformer 层数 / 注意力头", "12 层 / 6 头"],
            ["patch 大小 / 输入尺寸", "16 / 448 x 448"],
            ["特殊 token", "1 个 CLS，4 个 register token"],
            ["空间网格", "28 x 28 个 patch"],
            ["主干状态", "完全冻结，不计算梯度"],
            ["推理精度", "CUDA 上使用 float16 autocast"],
            ["批大小", "8"],
            ["输出特征", "CLS 的 384 维与非 CLS token 平均的 384 维，拼接成 768 维"],
        ],
        [5.0, 11.7],
        font_size=8.8,
        caption="表 8  DINOv3 主干配置",
        first_col_bold=True,
    )
    _add_text(
        doc,
        "需要说明一个实现细节：这里的“非 CLS 平均”实际是对 last_hidden_state 的索引 1 之后所有 token 求平均，"
        "因此包含 4 个 register token，而不只是 28 x 28 个 patch token。它仍是稳定的全局图像表示，"
        "但不能在报告中写成“纯 patch 平均”。如果后续需要空间定位，应改用保留 patch token 的输出接口。",
    )
    _add_heading(doc, "7.1 为什么保持主干冻结", 2)
    _add_text(
        doc,
        "冻结主干把问题缩小为“DINOv3 的通用图像特征本身是否含有指纹信息”。若同时微调主干和检测头，"
        "模型可能记住场景、噪声或功率尺度，难以区分性能来自预训练表示还是对这份数据的有监督适配。"
        "固定主干也让 21,000 条记录只需提取一次特征，六个检测头可以复用同一份缓存。"
        "代价是 DINOv3 没有针对 IQ 图像微调，部分细粒度变化可能未被充分表达。",
    )


def _add_head(doc, fused: dict) -> None:
    _add_heading(doc, "8 检测头与评估协议", 1)
    _add_text(
        doc,
        "六种指纹各训练一个独立的逻辑回归检测头。输入是同一张融合图经过 DINOv3 得到的 768 维特征，"
        "先做标准化，再拟合带类别平衡权重的逻辑回归。六个头互不共享标签，因此可以出现“CFO 有、"
        "相位噪声没有”这样的组合输出。",
        keep=True,
    )
    _add_table(
        doc,
        ["项目", "设置"],
        [
            ["检测头数量", "6 个，每种指纹一个"],
            ["输入", "768 维 DINOv3 特征"],
            ["预处理", "StandardScaler 标准化"],
            ["分类器", "LogisticRegression，max_iter=3000，C=0.1，class_weight=balanced"],
            ["每个头的训练样本", "420 正 + 420 负 = 840 条"],
            ["验证 / 测试", "每个头 180 / 180 条，来自 90 个场景的配对"],
            ["阈值", "验证集负样本分数的 95% 分位，即目标 PFA=5%"],
        ],
        [5.0, 11.7],
        font_size=8.8,
        caption="表 9  检测头与阈值设置",
        first_col_bold=True,
        row_keep_together=True,
    )
    _add_text(
        doc,
        "阈值在验证集上选定后冻结，再用于测试集。这样测试集不参与工作点选择，得到的 PD 和 PFA 才是"
        "独立评估。由于验证集只有 180 个负样本，5% 分位对应的阈值迁移到测试集后，实际 PFA 会有抽样波动，"
        "不会精确等于 5%。报告因此同时列出 AUC、PD 和实际 PFA。",
    )
def _add_pipeline(doc) -> None:
    _add_heading(doc, "9 技术路线与总体思路", 1)
    _add_text(
        doc,
        "整条路线可以按信号流向来读：先确定一条场景波形，再叠加发射机指纹，再经过指定信道并加噪，"
        "然后把复 IQ 同时编码成星座密度、I 和 Q 三个平面，最后由冻结 DINOv3 提取特征、"
        "六个逻辑回归头输出存在概率。",
        keep=True,
    )
    _add_table(
        doc,
        ["步骤", "输入", "处理", "输出"],
        [
            ["1 生成场景", "4096 点 QPSK 池", "取前 2048 点，单位功率归一化", "600 条基础波形"],
            ["2 加指纹", "基础波形 + 损伤开关", "按固定顺序施加六项损伤", "7 种指纹组合"],
            ["3 过信道", "指纹波形", "AWGN / 瑞利 / 莱斯，固定 10 dB SNR", "21,000 条复 IQ"],
            ["4 做图像", "2048 点复 IQ", "星座密度 + 原始 I + 原始 Q", "3 x 448 x 448 张量"],
            ["5 提特征", "三通道图", "冻结 DINOv3 一次前向", "768 维向量"],
            ["6 判存在", "768 维向量", "六个逻辑回归头 + 验证阈值", "六项概率与有无判断"],
            ["7 做对照", "同一测试集", "仅星座图 / 仅 I/Q", "输入表示消融"],
            ["8 评估", "冻结的测试分数", "AUC、PD、PFA、Wilson 区间", "按信道和指纹汇总"],
        ],
        [2.6, 4.0, 6.2, 4.4],
        font_size=7.7,
        caption="表 10  从原始波形到检测输出的完整链路",
        row_keep_together=True,
    )
    _add_text(
        doc,
        "这套设计把“物理因素”和“视觉模型”分开：数据生成端控制指纹与信道，模型端只负责从固定表示里"
        "提取可分类信息。由于每个场景内共享噪声和衰落，配对样本的差异更干净；代价是同一场景的多次发送"
        "并非完全独立，真实系统中独立噪声下的绝对性能可能更低。",
    )


def _add_software(doc) -> None:
    _add_heading(doc, "10 脚本、框架与库", 1)
    _add_text(
        doc,
        "这次实验不是一段程序从头跑到尾，而是按数据生成、特征与检测、结果整理、绘图和报告生成"
        "拆成七步。每一步都有独立输入与输出，可以单独重跑。下面先说整条脚本链，再说明每个脚本"
        "负责什么，最后列出真正被调用的框架、第三方库和 Python 标准库。完整源码位于 scripts/tx_fingerprint/，"
        "公共实现位于 src/txfpdinov3/。逐文件中文导读和环境摘要位于 docs/tx_fingerprint/。",
        keep=True,
    )
    _add_heading(doc, "10.1 七步脚本链", 2)
    _add_text(
        doc,
        "七个脚本按运行先后排列。前两步生成数据和模型结果，中间两步整理数字，后三步绘图和排版。"
        "任何一步都可以单独重跑，已有结果和特征缓存不会因为查看下游图表而改变。",
        keep=True,
    )
    _add_text(
        doc,
        "阅读时建议先看 01，弄清一条数据怎样从干净波形变成带指纹、带信道、带噪声的样本；"
        "再看 02 的 main()，顺着它依次找到特征提取、配对、训练和评估；之后看 03 和 04 怎样把"
        "嵌套结果摊平成表；05 和 06 只负责把数据和结果画出来；07 只负责排版，不参与任何训练或指标计算。"
        "如果不熟悉 Python，可以先读函数名、文件开头说明和本节的用途表，不必从第一行语法读起。",
        keep=True,
    )
    _add_table(
        doc,
        ["顺序", "脚本", "主要任务", "主要输出"],
        [
            ["1", "01_generate_dataset.py", "生成场景、指纹和五种信道数据", "正式 HDF5 与 JSON"],
            ["2", "02_extract_features_and_detect.py", "三通道成图、DINOv3 特征、六头训练评估", "特征缓存与结果 JSON"],
            ["3", "03_split_results.py", "拆分三套输入并生成横向对比", "三套结果与对照表"],
            ["4", "04_export_tables.py", "把冻结结果导出为汇总表", "Markdown 汇总表"],
            ["5", "05_visualize_results.py", "画数据、样例、热图、趋势和消融图", "报告主要图件"],
            ["6", "06_visualize_scene.py", "放大一个场景的全部组合", "场景细节图与统计"],
            ["7", "07_build_report.py", "读取结果和图片生成 Word", "Word 技术报告"],
        ],
        [1.2, 6.1, 5.2, 4.1],
        font_size=7.8,
        caption="表 11  正式实验的七步脚本链",
        first_col_bold=True,
        row_keep_together=True,
    )
    _add_heading(doc, "10.2 每个脚本做什么", 2)
    _add_text(
        doc,
        "下表的“关键函数”不是要求逐个记住，而是给出进入代码的入口。先看 main() 或 build() 的调用顺序，"
        "再按需要跳到对应函数即可。",
        keep=True,
    )
    _add_table(
        doc,
        ["文件", "具体职责", "关键函数或类"],
        [
            ["01_generate_dataset.py", "读取 600 条干净 QPSK，施加六项损伤、五种信道和固定 SNR，写 21,000 条记录", "transmitter_profile, build_detection_masks, channel_taps, main"],
            ["02_extract_features_and_detect.py", "把 IQ 做成一张三通道图，提取冻结特征，训练六个逻辑回归头并评估", "extract_features, pair_indices, train_probe, evaluate_condition"],
            ["03_split_results.py", "把融合与消融原始 JSON 拆成独立结果，并统计三种输入谁更好", "_representation_document, _comparison, main"],
            ["04_export_tables.py", "只读结果 JSON，生成便于查阅的汇总表，不改变指标", "main_rows, ablation_rows, markdown_tables"],
            ["05_visualize_results.py", "生成报告中的数据划分、输入样例、热图、柱状图、趋势和消融图", "dataset_overview, result_matrices, result_trends"],
            ["06_visualize_scene.py", "把一个场景的五信道乘七组合画成总览、分行图和放大图", "full_grid, per_condition, detail, metrics"],
            ["07_build_report.py", "读取结果与图片，设置页面、字体、表格、图注和页码，输出 Word 报告", "_add_software, _add_results, build"],
        ],
        [5.2, 6.9, 4.5],
        font_size=7.4,
        caption="表 12  七个脚本的职责与入口函数",
        row_keep_together=True,
    )
    _add_text(
        doc,
        "除了七个可执行脚本，还有六个被调用的自研模块，它们相当于实验的专用工具箱。"
        "impairments.py 实现六项发射机损伤；channels.py 生成多径抽头并实现 AWGN、瑞利和莱斯信道；"
        "tx_fp_images.py 把复 IQ 转成星座密度、原始 I 和原始 Q 三个通道；dinov3.py 加载冻结主干并"
        "返回特征；spectrogram.py 提供 ImageNet 归一化及历史输入编码参考；constants.py 保存归一化常数。"
        "这些文件不能单独完成实验，但决定了数据怎样生成、图像怎样构造、特征怎样取出。",
        keep=True,
    )
    _add_heading(doc, "10.3 框架与依赖库", 2, page_break_before=True)
    _add_text(
        doc,
        "下表列出本实验使用的 Python 运行时、框架，以及直接导入并参与数据生成、模型推理、指标计算、绘图或排版的第三方库。"
        "精确版本见后文环境摘要。",
        keep=True,
    )
    _add_table(
        doc,
        ["框架或库", "在本实验中的实际用途"],
        [
            ["Python 3.11", "运行全部脚本和模块"],
            ["PyTorch 2.7.1", "复 IQ 张量、图像插值、DINOv3 GPU 前向"],
            ["Transformers 5.19.0", "从本地权重目录加载 DINOv3 ViT-S/16"],
            ["NumPy 2.4", "复数波形、随机数、信道抽头、损伤和指标数组"],
            ["h5py 3.16", "保存与读取 21,000 条复 IQ、场景和标签"],
            ["scikit-learn 1.9", "StandardScaler、LogisticRegression、ROC AUC"],
            ["SciPy 1.17", "星座图与场景图的高斯平滑"],
            ["Matplotlib 3.11", "热图、柱状图、折线图和样例图"],
            ["python-docx 1.2", "Word 段落、表格、图片、字体和页码"],
            ["Pillow 12.3", "读取图片并辅助报告图像处理"],
        ],
        [4.8, 11.9],
        font_size=8.0,
        caption="表 13  本实验直接使用的框架和库",
        first_col_bold=True,
        row_keep_together=True,
    )
    _add_table(
        doc,
        ["Python 标准库", "在本实验中的实际用途"],
        [
            ["argparse", "读取 --scenes、--reason、--scene 等命令参数"],
            ["pathlib", "用统一的对象表示和拼接数据、模型与结果路径"],
            ["json", "保存和读取数据说明、指标及消融结果"],
            ["csv", "把逐项指标和汇总结论写成 CSV 表格"],
            ["math", "计算尺度、区间和图表所需的数学量"],
            ["copy", "在拆分结果时复制嵌套的 JSON 结构"],
            ["hashlib", "为特征缓存生成与输入配置绑定的摘要"],
            ["os", "读取环境变量并处理少量系统路径"],
            ["concurrent.futures", "并行读取批次和提取特征"],
            ["threading / Queue", "协调批量预处理与 GPU 推理的流水线"],
            ["time", "记录分片缓存和推理进度"],
            ["dataclasses", "定义发射机损伤参数的数据结构"],
        ],
        [4.4, 12.3],
        font_size=7.8,
        caption="表 14  本实验直接使用的 Python 标准库",
        first_col_bold=True,
        row_keep_together=True,
    )
    _add_text(
        doc,
        "Python 标准库随 Python 一起安装，不需要额外下载；上表只列正式脚本和自研模块实际导入的标准库。"
        "项目环境中还装有 torchsig、lightning、opencv-python、numba、lmdb、pandas 和 soundfile，"
        "但它们不是这次正式实验主链路的直接依赖，因此没有算进这条数据处理链。"
        "各库的精确版本和模型配置见 docs/tx_fingerprint/环境与模型配置.md 及项目 environment.lock.yml。",
    )


def _add_results(doc, fused: dict) -> None:
    _add_heading(doc, "11 总体结果", 1, page_break_before=True)
    _add_text(
        doc,
        "表 15 给出融合输入在五种信道、六种指纹上的完整测试结果。每个单元格包含 AUC、检测率 PD 和"
        "测试虚警率 PFA；每种条件有 90 个正样本和 90 个负样本。先看 AUC 判断整体可分性，"
        "再看 PD 和 PFA 判断固定工作点下的实际表现。",
        keep=True,
    )
    rows = []
    for condition in CONDITIONS:
        row = [CONDITION_LABELS[condition]]
        for feature in FEATURES:
            item = fused["results"][condition][feature]
            row.append(
                f"{item['auc']:.3f} / {_pct(item['pd'])} / {_pct(item['pfa'])}"
            )
        rows.append(row)
    _add_table(
        doc,
        ["信道", "IQ 幅度", "IQ 相位", "DC 偏置", "CFO", "相位噪声", "功放非线性"],
        rows,
        [2.3, 2.45, 2.45, 2.45, 2.45, 2.45, 2.45],
        font_size=6.9,
        caption="表 15  AUC / PD / PFA（每种信道每项 90 正 + 90 负）",
        row_keep_together=True,
    )
    _add_picture(
        doc,
        FUSED_FIG_DIR / "results_heatmaps.png",
        16.8,
        "图 5  融合输入在各信道与指纹上的 AUC 与检测率热图",
    )
    _add_heading(doc, "11.1 结果怎么读", 2)
    _add_bullets(
        doc,
        [
            "功放非线性最稳定：五种信道 AUC 约 0.98，检测率从 AWGN 的 98.9% 降到瑞利的 85.6%。",
            "CFO 对信道最敏感：AWGN 下 AUC 为 1.000、PD 为 100%；瑞利下 AUC 降到 0.6525、PD 只剩 8.9%。PFA 同时很低，说明不是阈值保守造成的假象，而是分数排序真的变差。",
            "IQ 幅度平均 AUC 约 0.930，在 AWGN 下最高，进入衰落信道后仍保持较强可分性。",
            "IQ 相位和 DC 偏置在当前强度下接近随机。AWGN 下 DC 的 AUC 为 0.834，但衰落信道中降到约 0.52；仅靠更换视觉主干很难恢复已经被信道淹没的信息。",
            "相位噪声在 AWGN 下 AUC 为 0.876，但固定阈值下 PD 只有 33.3%。AUC 和 PD 的差异说明分数排序有一定信息，却不足以在 5% 目标 PFA 附近形成稳定高检测率。",
        ],
    )
    _add_picture(
        doc,
        FUSED_FIG_DIR / "results_trends.png",
        16.8,
        "图 6  六项指纹随信道条件变化的 AUC 与检测率趋势",
    )


def _add_ablation(doc, comparison: dict) -> None:
    _add_heading(doc, "12 输入表示消融", 1, page_break_before=True)
    _add_text(
        doc,
        "三种输入使用完全相同的数据、划分、主干和阈值协议。表 16 是五种信道平均 AUC。"
        "它的用途不是选出“万能输入”，而是判断时间波形与星座结构各自在哪类指纹上更有信息。",
        keep=True,
    )
    mean_rows = comparison["mean_auc"]
    rows = [
        [
            row["feature_label"],
            row["fused_mean_auc"],
            row["constellation_mean_auc"],
            row["iq_mean_auc"],
            row["best_label"],
        ]
        for row in mean_rows
    ]
    _add_table(
        doc,
        ["指纹", "融合", "仅星座图", "仅 I/Q", "最好"],
        rows,
        [3.4, 3.3, 3.3, 3.3, 3.4],
        font_size=8.5,
        caption="表 16  五种信道平均 AUC 的输入消融",
        first_col_bold=True,
        row_keep_together=True,
    )
    _add_picture(
        doc,
        COMPARISON_FIG_DIR / "results_ablation.png",
        16.8,
        "图 7  融合、仅星座图、仅 I/Q 在五种信道上的 AUC 对照",
    )
    _add_text(
        doc,
        "仅星座图在 30 个信道与指纹组合中取得 19.5 次最优，融合取得 5.5 次，仅 I/Q 取得 5.0 次"
        "（并列按均分计）。这说明星座密度对幅度、CFO 和功放非线性更敏感；仅 I/Q 在相位噪声上略强；"
        "融合的价值是让一个模型同时保留两类线索，而不是每一项都拿第一。",
    )


def _add_conclusion(doc) -> None:
    _add_heading(doc, "14 结论与后续工作", 1)
    _add_heading(doc, "14.1 可以确认的结论", 2)
    _add_bullets(
        doc,
        [
            "一张三通道融合图可以完成六项指纹的联合存在性判断，且只做一次冻结 DINOv3 前向。",
            "不同指纹的可检测性差异很大。功放非线性最稳，CFO 对信道最敏感，IQ 相位和 DC 在当前强度下不足。",
            "输入表示会改变结论。星座密度适合幅度、CFO 和功放；原始 I/Q 更适合相位噪声，但幅度和 CFO 的跨信道稳定性较差。",
            "仿真数据和冻结特征流程已经闭环，结果可以在同一测试划分上复现。",
        ],
    )
    _add_heading(doc, "14.2 主要局限", 2)
    _add_text(
        doc,
        "本实验没有真实空口采集，也没有接收机损伤模型。真实接收机即使固定，也会带来恒定的 IQ 不平衡、"
        "DC 和相位噪声；这些损伤会与发射机指纹混在一起。把模型迁移到真实数据前，需要接收机校准、"
        "域适应和独立采集验证。",
    )
    _add_text(
        doc,
        "同一场景的多种信道和指纹组合复用同一个噪声与衰落实现，适合配对机制分析，但不等价于多次独立发送。"
        "此外，每项测试只有 90 个正负样本，PD 与 PFA 的置信区间较宽；阈值从验证集迁移后，实际 PFA 也会有波动。"
        "16 位小样本结果的解释必须保留这一不确定性。",
        keep=True,
    )
    _add_heading(doc, "14.3 建议的下一步", 2)
    _add_bullets(
        doc,
        [
            "先做接收机校准：用固定接收机采同一参考波形，估计并扣除接收机自身的 IQ、DC 和相位噪声。",
            "在真实数据上分别验证 CFO、相位噪声和功放非线性，比较不同指纹在接收机损伤下的稳定性。",
            "若要扩展到多发射机和目标框检测，需要重新定义数据：一张图里放多个信号片段，并给出每个片段的类别、信道和位置；当前单目标配对数据不适合直接训练检测框。",
            "若关心空间定位，应改用 DINOv3 的 patch token 或轻量检测头，而不是把全局 CLS 特征硬接到框回归上。",
        ],
    )


def _add_appendix(doc, fused: dict) -> None:
    _add_heading(doc, "附录 A  结果文件、脚本地图与复现入口", 1, page_break_before=True)
    _add_text(
        doc,
        "本报告的数字来自已冻结的正式结果。完整逐项结果、CSV 表格和图表位于 "
        "results/tx_fingerprint/；主实验是 03_results_fused，两个消融分别是 "
        "03_results_constellation_only 和 03_results_iq_only。七步脚本的源码位于 "
        "scripts/tx_fingerprint/，公共实现位于 src/txfpdinov3/。",
        keep=True,
    )
    _add_table(
        doc,
        ["文件", "内容"],
        [
            ["datasets/tx_fingerprint/formal_2048_600scene.h5", "21,000 条正式复 IQ 记录"],
            ["datasets/tx_fingerprint/formal_2048_600scene.json", "数据、发射机、信道和表示参数"],
            ["scripts/tx_fingerprint/01_generate_dataset.py", "数据生成脚本"],
            ["scripts/tx_fingerprint/02_extract_features_and_detect.py", "特征提取、检测头训练与测试"],
            ["scripts/tx_fingerprint/03_split_results.py", "拆分三套输入结果并生成对比"],
            ["scripts/tx_fingerprint/04_export_tables.py", "导出汇总表"],
            ["scripts/tx_fingerprint/05_visualize_results.py", "绘制数据、样例与结果图"],
            ["scripts/tx_fingerprint/06_visualize_scene.py", "绘制单场景全部组合"],
            ["scripts/tx_fingerprint/07_build_report.py", "生成本 Word 技术报告"],
            ["results/tx_fingerprint/03_results_fused/results.json", "融合主实验完整指标"],
            ["results/tx_fingerprint/03_results_comparison/comparison.json", "三种输入消融对照"],
            ["results/tx_fingerprint/README.md", "结果目录阅读入口与重建命令"],
        ],
        [9.8, 7.0],
        font_size=7.8,
        caption="表 18  复现与阅读所需的主要文件",
        row_keep_together=True,
    )
    _add_text(
        doc,
        "数值口径：JSON 保存 0 到 1 的比例；本报告表格中的 PD、PFA 显示为百分比，AUC 保留三位小数。"
        "百分比四舍五入可能造成最后一位差异，引用时以 results.json 为准。",
        size=9,
    )
    _add_heading(doc, "附录 B  复现命令与指标口径", 1, page_break_before=True)
    _add_text(
        doc,
        "数据生成与模型训练使用项目内的 txfp_dinov3 环境。下面按完整顺序列出入口命令；"
        "命令中的工作目录都是项目根目录。第 2 步的 --reason all 会运行融合、仅星座图和仅 I/Q 三套输入，"
        "并复用已有特征缓存。若只需复核归档结果，从第 3 步开始即可。",
        size=9.5,
    )
    command_paragraph = doc.add_paragraph()
    command_paragraph.paragraph_format.left_indent = Cm(0.4)
    command_paragraph.paragraph_format.space_before = Pt(3)
    command_paragraph.paragraph_format.space_after = Pt(8)
    command_paragraph.paragraph_format.line_spacing = 1.15
    command_paragraph.paragraph_format.keep_together = True
    run = command_paragraph.add_run(
        "python scripts\\tx_fingerprint\\01_generate_dataset.py --scenes 600"
        "\n"
        "python scripts\\tx_fingerprint\\02_extract_features_and_detect.py --reason all"
        "\n"
        "python scripts\\tx_fingerprint\\03_split_results.py"
        "\n"
        "python scripts\\tx_fingerprint\\04_export_tables.py"
        "\n"
        "python scripts\\tx_fingerprint\\05_visualize_results.py"
        "\n"
        "python scripts\\tx_fingerprint\\06_visualize_scene.py --scene 0"
        "\n"
        "python scripts\\tx_fingerprint\\07_build_report.py"
    )
    _set_font(run, size=7.5, font="Consolas")
    _add_text(
        doc,
        "PD 等于测试集正样本中分数超过阈值的比例；PFA 等于测试集负样本中分数超过同一阈值的比例。"
        "AUC 只依赖分数排序，因此即使 PD 受阈值影响很大，AUC 仍可用于比较整体可分性。"
        "Wilson 区间用于描述 90 个样本下 PD、PFA 的抽样不确定性。",
        size=9.5,
    )


def _add_code_guide(doc) -> None:
    _add_heading(doc, "附录 C  脚本阅读顺序与函数索引", 1, page_break_before=True)
    _add_text(
        doc,
        "这一节面向不熟悉 Python、但需要核对实验实现的人。读脚本时先看文件名和文件开头说明，"
        "再看 main() 的函数调用顺序，最后按需进入具体函数。报告里的算法说明与代码函数一一对应，"
        "不必把 Python 语法全部学会才能读懂实验。",
        keep=True,
    )
    _add_table(
        doc,
        ["阅读顺序", "先看什么", "要回答的问题"],
        [
            ["第 1 遍", "01 的 transmitter_profile、build_detection_masks、main", "指纹参数、七种组合和五种信道怎样生成"],
            ["第 2 遍", "02 的 main、extract_features、evaluate_condition", "数据怎样变成图、特征怎样提取、六项指标怎样算"],
            ["第 3 遍", "03 与 04", "原始结果怎样拆成三套输入、表格怎样导出"],
            ["第 4 遍", "05 与 06", "每张图对应哪段数据和哪项统计"],
            ["第 5 遍", "07_build_report.py", "报告中的文字、表格和图片怎样自动拼装"],
        ],
        [2.1, 7.5, 7.4],
        font_size=7.9,
        caption="表 19  推荐的脚本阅读顺序",
        first_col_bold=True,
        row_keep_together=True,
    )
    _add_text(
        doc,
        "七个脚本的内部细节可以按任务分组看。01 的数据生成包含发射机参数、指纹开关、信道抽头、"
        "公共功率尺度和 HDF5 写出；02 的检测包含配对索引、图像生成、分片特征缓存、逻辑回归、"
        "验证集阈值和 Wilson 区间；03 和 04 是结果整理，只搬运和汇总数字；"
        "05 和 06 是可视化，不改结果；07 是排版，只读取冻结结果和图件。",
    )
    _add_table(
        doc,
        ["模块或脚本", "关键入口", "一句话说明"],
        [
            ["impairments.py", "apply_impairments", "施加六项发射机损伤"],
            ["channels.py", "_exponential_taps, _convolve_block", "生成多径抽头并做块状卷积"],
            ["tx_fp_images.py", "make_tx_fp_images", "复 IQ 转三通道输入"],
            ["dinov3.py", "DinoV3Embedder.embed", "冻结主干输出 768 维特征"],
            ["spectrogram.py", "to_backbone_input", "ImageNet 均值方差归一化"],
        ],
        [6.8, 4.6, 5.3],
        font_size=7.4,
        caption="表 20  底层模块入口速查",
        row_keep_together=True,
    )
    _add_text(
        doc,
        "逐文件中文导读位于 docs/tx_fingerprint/脚本导读.md，列出七个脚本和六个公共模块的用途、"
        "输入、输出、关键函数及对应报告章节；环境与模型配置见同目录的《环境与模型配置.md》。"
        "请不要从结果目录复制脚本；唯一可执行版本在 scripts/ 与 src/ 下。",
    )


def build_legacy(output: Path | None = None) -> Path:
    """Build the archived 600-scene / 21,000-capture report."""
    global OUTPUT
    if output is not None:
        OUTPUT = output
    fused = json.loads(RESULT.read_text(encoding="utf-8"))
    comparison = json.loads(COMPARISON.read_text(encoding="utf-8"))
    doc = Document()
    _set_doc_defaults(doc)
    _remove_title_border(doc)
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Cm(2.35)
    section.bottom_margin = Cm(2.25)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.4)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)
    _add_footer(section)

    _add_title_page(doc)
    _add_summary(doc, fused, comparison)
    _add_problem(doc)
    _add_terms(doc)
    _add_dataset(doc, fused)
    _add_transmitter(doc)
    _add_channel(doc)
    _add_representation(doc)
    _add_dinov3(doc)
    _add_head(doc, fused)
    _add_pipeline(doc)
    _add_software(doc)
    _add_results(doc, fused)
    _add_ablation(doc, comparison)
    _add_conclusion(doc)
    _add_appendix(doc, fused)
    _add_code_guide(doc)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(OUTPUT)
    return OUTPUT


def build(output: Path | None = None, *, legacy: bool = False) -> Path:
    """Build the current 3000-scene report unless ``legacy`` is requested."""
    if legacy:
        return build_legacy(output)
    path = Path(__file__).with_name("26_build_token_report.py")
    spec = importlib.util.spec_from_file_location("tx_token_report_builder", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.build(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the technical report from frozen experiment results."
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="build the archived 600-scene report instead of the current 3000-scene report",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    build(args.output, legacy=args.legacy)


if __name__ == "__main__":
    main()


