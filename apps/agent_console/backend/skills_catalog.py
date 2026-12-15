from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


CHANNELS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")
MODULATIONS = (
    "bpsk",
    "qpsk",
    "8psk",
    "16psk",
    "32psk",
    "64psk",
    "ook",
    "4ask",
    "8ask",
    "16ask",
    "32ask",
    "64ask",
    "16qam",
    "32qam",
    "32qam_cross",
    "64qam",
    "128qam_cross",
    "256qam",
    "512qam_cross",
    "1024qam",
    "16apsk",
    "32apsk",
)
MODULATION_LABELS = {
    "bpsk": "BPSK",
    "qpsk": "QPSK",
    "8psk": "8PSK",
    "16psk": "16PSK",
    "32psk": "32PSK",
    "64psk": "64PSK",
    "ook": "OOK",
    "4ask": "4ASK",
    "8ask": "8ASK",
    "16ask": "16ASK",
    "32ask": "32ASK",
    "64ask": "64ASK",
    "16qam": "16QAM",
    "32qam": "32QAM",
    "32qam_cross": "32QAM Cross",
    "64qam": "64QAM",
    "128qam_cross": "128QAM Cross",
    "256qam": "256QAM",
    "512qam_cross": "512QAM Cross",
    "1024qam": "1024QAM",
    "16apsk": "16APSK",
    "32apsk": "32APSK",
}
REPRESENTATIONS = ("constellation_iq", "constellation", "raw_iq", "i_only", "q_only")
REPORT_METRICS = ("auc", "pd", "pfa")

DEFAULT_IMPAIRMENTS: dict[str, float] = {
    "iq_amplitude_db": 0.9,
    "iq_phase_deg": 3.0,
    "dc_offset_db": -22.0,
    "dc_offset_phase_rad": 2.25,
    "phase_noise_deg": 6.0,
    "carrier_frequency_offset_hz": 63.0,
    "pa_backoff_db": 2.0,
    "am_pm_deg": 3.0,
}


@dataclass(frozen=True)
class ImpairmentSpec:
    key: str
    label: str
    default: float
    unit: str
    minimum: float | None = None
    maximum: float | None = None


IMPAIRMENT_SPECS = (
    ImpairmentSpec("iq_amplitude_db", "I/Q 增益比", 0.9, "dB", minimum=0.0),
    ImpairmentSpec("iq_phase_deg", "I/Q 正交误差", 3.0, "deg", minimum=0.0),
    ImpairmentSpec("dc_offset_db", "DC 偏置幅度", -22.0, "dB", maximum=0.0),
    ImpairmentSpec("dc_offset_phase_rad", "DC 偏置相位", 2.25, "rad"),
    ImpairmentSpec("phase_noise_deg", "相位噪声标准差", 6.0, "deg", minimum=0.0),
    ImpairmentSpec("carrier_frequency_offset_hz", "载波频偏", 63.0, "Hz", minimum=0.0),
    ImpairmentSpec("pa_backoff_db", "功放回退", 2.0, "dB", maximum=60.0),
    ImpairmentSpec("am_pm_deg", "AM/PM 相移", 3.0, "deg", minimum=0.0),
)


@dataclass(frozen=True)
class ParameterSpec:
    key: str
    label: str
    kind: str
    default: Any = None
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()
    unit: str = ""
    help: str = ""
    required: bool = False
    advanced: bool = False


@dataclass(frozen=True)
class SkillSpec:
    skill_id: str
    stage: str
    label: str
    summary: str
    parameters: tuple[ParameterSpec, ...]
    required: tuple[str, ...]
    fixed_rules: tuple[str, ...]

    def parameter(self, key: str) -> ParameterSpec | None:
        for parameter in self.parameters:
            if parameter.key == key:
                return parameter
        return None


SKILLS: dict[str, SkillSpec] = {
    "signal_synthesis": SkillSpec(
        skill_id="signal_synthesis",
        stage="signal_synthesis",
        label="信号生成",
        summary="按用户选择的调制方式生成源波形和带信道/发射机损伤的数据集。",
        parameters=(
            ParameterSpec(
                "scenes",
                "场景/源信号数",
                "int",
                default=20,
                minimum=1,
                maximum=10000,
                required=True,
                help="每个场景对应一个源波形；数据集会展开为 scenes × 5 信道 × 7 变体。",
            ),
            ParameterSpec(
                "modulation",
                "调制方式",
                "enum",
                default="qpsk",
                choices=MODULATIONS,
                required=True,
                help=(
                    "每次数据集只使用一种调制，全部源波形都按该星座独立生成。"
                    "默认 QPSK；其他调制沿用同一检测协议，但科学结果不能与 QPSK 主实验直接比较。"
                ),
            ),
            ParameterSpec("snr_db", "SNR", "float", default=10.0, minimum=-100.0, maximum=100.0, unit="dB"),
            ParameterSpec(
                "pool_mode",
                "源信号生成方式",
                "enum",
                default="fresh",
                choices=("fresh",),
                help="每次按指定数量独立合成新波形，固定使用独立生成，不读取或扩展旧波形池。",
            ),
            ParameterSpec("length", "IQ 长度", "int", default=2048, minimum=256, maximum=8192, advanced=True),
            ParameterSpec(
                "tau_rms_us",
                "RMS 时延扩展",
                "float",
                default=5.0,
                minimum=0.0,
                maximum=10000.0,
                unit="us",
                advanced=True,
            ),
            ParameterSpec("taps", "信道 taps", "int", default=20, minimum=1, maximum=256, advanced=True),
            ParameterSpec(
                "profile_mode",
                "指纹强度模式",
                "enum",
                choices=("nominal", "custom"),
                required=True,
                help="nominal 沿用 qpsk_nominal_v1；custom 会新建 profile，不改 nominal。",
            ),
            ParameterSpec(
                "impairments",
                "8 项指纹强度",
                "json",
                default=dict(DEFAULT_IMPAIRMENTS),
                help="仅 profile_mode=custom 时生效；未给出的字段沿用 nominal 默认值。",
            ),
            ParameterSpec("pool_seed", "源波形种子", "int", default=20261128, advanced=True),
            ParameterSpec("dataset_seed", "数据集种子", "int", default=20261122, advanced=True),
        ),
        required=("scenes", "modulation", "profile_mode"),
        fixed_rules=(
            "每次按请求数量独立合成新源波形，不继承或抽取旧波形池。",
            "每个数据集固定一种调制方式，不能把多种调制混在同一数据集；需要多种调制时分别运行。",
            "6 类损伤、7 种 variant、5 种信道条件固定，不能增删或改名。",
            "Rician K 只能是 0、6、12 dB。",
            "train/val/test 按 base waveform 划分，不能跨 split 泄漏。",
            "每个 scene × condition 必须包含全部 7 种 variant。",
            "不会自动覆盖已有 pool/dataset；需要新的 run root。",
        ),
    ),
    "iq_imaging": SkillSpec(
        skill_id="iq_imaging",
        stage="iq_imaging",
        label="IQ/星座图成像",
        summary="把复基带 IQ 渲染成星座密度图、原始 I/Q 图或单平面图。",
        parameters=(
            ParameterSpec(
                "data",
                "信号数据集地址",
                "path",
                default=None,
                required=True,
                help="先确认从哪个 dataset.h5 读取信号；该技能只成像，不会生成新信号。",
            ),
            ParameterSpec(
                "representation",
                "图像类型",
                "enum",
                choices=REPRESENTATIONS,
                required=True,
                help=("选择要查看的信号表示；图片颜色在下方单独选择，所有图像类型均支持灰度和彩色。"),
            ),
            ParameterSpec(
                "color_mode",
                "图片颜色",
                "enum",
                default="color",
                choices=("grayscale", "color"),
                help="灰度：黑白明暗；彩色：用蓝、绿、黄、红表示明暗强度（伪彩色）。仅影响导出预览，不改变信号或检测输入。",
            ),
            ParameterSpec(
                "condition",
                "要绘制的信道",
                "enum",
                choices=("all", *CHANNELS),
                required=True,
                help="从已有数据中读取信号，不会重新添加信道。选全部时，分别为数据集中的每个信道绘图。",
            ),
            ParameterSpec(
                "rows",
                "要生成的图",
                "list",
                default=[0, 1, 2],
                help="按源信号编号和指纹变体精确定位；程序自动换算内部数据行，无需手填行号。",
            ),
            ParameterSpec("prefix", "文件名前缀", "str", default="scene"),
            ParameterSpec("image_size", "图像尺寸", "int", default=448, minimum=64, maximum=1024, advanced=True),
            ParameterSpec("length", "IQ 长度", "int", default=2048, minimum=256, maximum=8192, advanced=True),
            ParameterSpec("out_dir", "输出目录", "path", default=None),
        ),
        required=("data", "representation", "condition"),
        fixed_rules=(
            "星座密度范围固定 [-1.5, 1.5]，128 bins。",
            "Gaussian smoothing、log1p、density scale 4.0 固定。",
            "raw I/Q 每格一个实测采样，固定 64×32 grid 后 resize。",
            "不做逐图对比度拉伸、min-max、直方图均衡或逐通道标准化。",
            "输出固定 RGB PNG，值夹紧到 [0, 1]。",
        ),
    ),
    "fingerprint_detect": SkillSpec(
        skill_id="fingerprint_detect",
        stage="fingerprint_detect",
        label="指纹检测",
        summary="用冻结 DINOv3 token 训练/评估 cross-attention 指纹检测头。",
        parameters=(
            ParameterSpec(
                "data",
                "输入信号数据集",
                "path",
                required=True,
                help="填写信号生成产出的 dataset.h5 路径。若已找到最近的数据集，路径会预填，可改为其他文件。",
            ),
            ParameterSpec(
                "conditions",
                "要检测的信道",
                "list",
                required=True,
                choices=CHANNELS,
                help="可选择一个或多个信道；勾选全部信道会检测五个信道，耗时和缓存空间随信道数增加。",
            ),
            ParameterSpec(
                "model_mode",
                "模型来源",
                "enum",
                default="train_new",
                choices=("train_new", "use_formal_3000"),
                required=True,
                help="新数据集重新训练：使用当前数据训练并保存新模型。正式 3000 模型：复用已有五信道检查点，只进行推理评估，不重新训练或覆盖正式模型。",
            ),
            ParameterSpec(
                "epochs",
                "训练轮数",
                "int",
                default=1,
                minimum=1,
                maximum=100,
                help="仅在“新数据集重新训练”模式下生效。",
            ),
            ParameterSpec("target_pfa", "目标 PFA", "float", default=0.05, minimum=0.0, maximum=1.0),
            ParameterSpec("batch_size", "特征提取 batch", "int", default=8, minimum=1, maximum=256, advanced=True),
            ParameterSpec(
                "train_batch_size",
                "训练 batch",
                "int",
                default=2,
                minimum=1,
                maximum=256,
                advanced=True,
            ),
            ParameterSpec("seed", "训练种子", "int", default=20261128, advanced=True),
            ParameterSpec("cache_dir", "token 缓存目录", "path", default=None),
            ParameterSpec(
                "checkpoint_dir",
                "新训练检查点目录",
                "path",
                default=None,
                help="仅在“新数据集重新训练”模式下写入；复用正式模型时不会写入或覆盖检查点。",
            ),
            ParameterSpec("out", "结果 JSON", "path", default=None),
        ),
        required=("data", "conditions", "model_mode"),
        fixed_rules=(
            "数据集字段、feature 名称、channel 名称、variant 名称由 contract 固定。",
            "两个分支固定，正式协议每分支保留 784 个 token。",
            "正样本是 all_on，负样本是同场景 without_X，不能把 without_X 当六个全负样本。",
            "阈值从验证负样本的目标 PFA 冻结，再只做一次 test pass。",
            "评分必须 model.eval()；正式结果不能使用 --allow-partial。",
            "复用正式 3000 样本模型时只做推理评估：新数据集仍需提取 token，不重新训练，也不等同于原正式测试集复现。",
        ),
    ),
    "report": SkillSpec(
        skill_id="report",
        stage="report",
        label="结果报告",
        summary="把 contract-valid 的检测结果汇总成报告、指标数据、热图和折线图。",
        parameters=(
            ParameterSpec(
                "metrics",
                "热图指标",
                "list",
                default=["auc", "pd"],
                choices=REPORT_METRICS,
                help="热图支持 auc、pd、pfa；另固定生成含 AUC、检测率及实测虚警率的折线图。",
            ),
            ParameterSpec("result", "结果 JSON", "path", default=None),
            ParameterSpec("out_dir", "输出目录", "path", default=None),
        ),
        required=(),
        fixed_rules=(
            "condition/feature 顺序由 contract 决定，不按 JSON 插入顺序。",
            "宏平均在 condition 内对 6 个指纹取均值。",
            "PD 必须同时报告实测 PFA。",
            "不同 protocol、profile_id 或 profile_sha256 的结果不能混合。",
            "combined.json 必须通过 contract，不能手改数字。",
        ),
    ),
}


def get_skill(skill_id: str) -> SkillSpec:
    try:
        return SKILLS[skill_id]
    except KeyError as error:
        raise KeyError(f"unknown skill: {skill_id}") from error


def default_params(skill_id: str) -> dict[str, Any]:
    spec = get_skill(skill_id)
    return {
        parameter.key: (
            dict(parameter.default)
            if isinstance(parameter.default, dict)
            else list(parameter.default)
            if isinstance(parameter.default, list)
            else parameter.default
        )
        for parameter in spec.parameters
    }


def skill_brief(skill_id: str) -> str:
    spec = get_skill(skill_id)
    lines = [f"我可以单独运行「{spec.label}」技能。", "", "可以改："]
    for parameter in spec.parameters:
        if parameter.advanced:
            continue
        lines.append(f"- {parameter.label}（{parameter.key}）：{_parameter_range(parameter)}")
    advanced = [parameter.key for parameter in spec.parameters if parameter.advanced]
    if advanced:
        lines.append(f"- 高级可选参数：{', '.join(advanced)}（可以指定，不指定就用默认值）")
    if skill_id == "signal_synthesis":
        lines.extend(["", "指纹强度 8 项（默认值 / 合法范围）："])
        for impairment in IMPAIRMENT_SPECS:
            bounds = []
            if impairment.minimum is not None:
                bounds.append(f">= {impairment.minimum:g}")
            if impairment.maximum is not None:
                bounds.append(f"<= {impairment.maximum:g}")
            scope = "，".join(bounds) if bounds else "无脚本硬限制"
            lines.append(f"- {impairment.key}：{impairment.default:g} {impairment.unit}，{scope}")
    lines.extend(["", "不能改："])
    lines.extend(f"- {rule}" for rule in spec.fixed_rules)
    return "\n".join(lines)


def pipeline_defaults(preset: str) -> dict[str, dict[str, Any]]:
    stages = {
        skill_id: {
            key: value
            for key, value in default_params(skill_id).items()
            if get_skill(skill_id).parameter(key).kind != "path"
        }
        for skill_id in SKILLS
    }
    stages["signal_synthesis"].update(
        scenes=3000 if preset == "formal" else 20,
        modulation="qpsk",
        profile_mode="nominal",
        pool_mode="fresh",
    )
    stages["iq_imaging"].update(representation="constellation_iq", condition="awgn")
    stages["fingerprint_detect"].update(
        conditions=list(CHANNELS) if preset == "formal" else ["awgn"],
        model_mode="train_new",
        epochs=3 if preset == "formal" else 1,
    )
    return stages


def catalog_payload(
    latest_data: Path | None = None,
    latest_result: Path | None = None,
) -> list[dict[str, Any]]:
    form_defaults: dict[str, dict[str, Any]] = {
        "signal_synthesis": {
            "scenes": 30,
            "modulation": "qpsk",
            "profile_mode": "nominal",
        },
        "iq_imaging": {
            "representation": "constellation",
            "condition": "awgn",
            "rows": [0],
        },
        "fingerprint_detect": {
            "conditions": ["awgn"],
            "model_mode": "train_new",
            "epochs": 1,
            "target_pfa": 0.05,
        },
        "report": {
            "metrics": ["auc", "pd"],
        },
    }
    payload: list[dict[str, Any]] = []
    for skill in SKILLS.values():
        defaults = form_defaults.get(skill.skill_id, {})
        parameters: list[dict[str, Any]] = []
        for parameter in skill.parameters:
            form_default = defaults.get(parameter.key, parameter.default)
            if parameter.key == "data" and latest_data is not None:
                form_default = str(latest_data)
            if parameter.key == "result" and skill.skill_id == "report" and latest_result is not None:
                form_default = str(latest_result)
            parameters.append(
                {
                    "key": parameter.key,
                    "label": parameter.label,
                    "kind": parameter.kind,
                    "default": parameter.default,
                    "form_default": form_default,
                    "minimum": parameter.minimum,
                    "maximum": parameter.maximum,
                    "choices": list(parameter.choices),
                    "unit": parameter.unit,
                    "help": parameter.help,
                    "required": parameter.required,
                    "advanced": parameter.advanced,
                }
            )
        payload.append(
            {
                "skill_id": skill.skill_id,
                "stage": skill.stage,
                "label": skill.label,
                "summary": skill.summary,
                "required": list(skill.required),
                "parameters": parameters,
                "impairments": (
                    [
                        {
                            "key": impairment.key,
                            "label": impairment.label,
                            "default": impairment.default,
                            "unit": impairment.unit,
                            "minimum": impairment.minimum,
                            "maximum": impairment.maximum,
                        }
                        for impairment in IMPAIRMENT_SPECS
                    ]
                    if skill.skill_id == "signal_synthesis"
                    else []
                ),
                "default_impairments": (dict(DEFAULT_IMPAIRMENTS) if skill.skill_id == "signal_synthesis" else {}),
                "fixed_rules": list(skill.fixed_rules),
            }
        )
    pipeline_stages = []
    for stage in payload:
        fields = [dict(parameter) for parameter in stage["parameters"] if parameter["kind"] != "path"]
        field_keys = {parameter["key"] for parameter in fields}
        for parameter in fields:
            if parameter["key"] == "length":
                parameter.update(
                    minimum=2048,
                    maximum=2048,
                    readonly=True,
                    help="完整流程的检测分支固定使用 64×32 个实测采样，因此 IQ 长度固定为 2048。",
                )
        pipeline_stages.append(
            {**stage, "parameters": fields, "required": [key for key in stage["required"] if key in field_keys]}
        )
    payload.append(
        {
            "skill_id": "pipeline",
            "stage": None,
            "label": "完整流程",
            "summary": "从信号生成、IQ 成像到指纹检测、报告汇总，依次完成全部阶段。",
            "required": [],
            "parameters": [],
            "impairments": [],
            "stages": pipeline_stages,
            "preset_defaults": {preset: pipeline_defaults(preset) for preset in ("smoke", "formal")},
            "fixed_rules": [
                "按固定顺序执行信号生成、数据校验、成像检查与导出、指纹检测、结果校验、报告及报告校验。",
                "smoke / formal 提供初始参数，可逐阶段调整；正式或高成本运行需要二次确认。",
                "信号数据集固定包含 5 个信道，成像及检测可各自选择信道。",
                "检测的双分支表示及 64×32 采样协议固定；成像选项只影响预览图。",
                "检测可选择新数据集重新训练，或复用正式 3000 样本检查点做推理评估；后者不重新训练。",
                "数据集、缓存、结果与报告自动串联，产物写入新的运行目录。",
                "任一步骤失败即停止，完成后在对话框返回文件名、路径与校验结果。",
            ],
        }
    )
    return payload


def _parameter_range(parameter: ParameterSpec) -> str:
    if parameter.choices:
        return " / ".join(parameter.choices)
    if parameter.default is not None:
        default = parameter.default
        if isinstance(default, list):
            default = ",".join(str(item) for item in default)
        unit = f" {parameter.unit}" if parameter.unit else ""
        return f"默认 {default}{unit}"
    return "由输入数据自动决定"


def validate_params(skill_id: str, params: dict[str, Any]) -> list[str]:
    spec = get_skill(skill_id)
    errors: list[str] = []
    for parameter in spec.parameters:
        if parameter.key not in params:
            continue
        value = params[parameter.key]
        if value is None:
            continue
        if parameter.kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                errors.append(f"{parameter.key} 必须是整数")
                continue
            if parameter.minimum is not None and value < parameter.minimum:
                errors.append(f"{parameter.key} 不能小于 {parameter.minimum:g}")
            if parameter.maximum is not None and value > parameter.maximum:
                errors.append(f"{parameter.key} 不能大于 {parameter.maximum:g}")
        elif parameter.kind == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(f"{parameter.key} 必须是数字")
                continue
            if parameter.minimum is not None and float(value) < parameter.minimum:
                errors.append(f"{parameter.key} 不能小于 {parameter.minimum:g}")
            if parameter.maximum is not None and float(value) > parameter.maximum:
                errors.append(f"{parameter.key} 不能大于 {parameter.maximum:g}")
        elif parameter.kind == "enum":
            if value not in parameter.choices:
                errors.append(f"{parameter.key} 只能是 {', '.join(parameter.choices)}")
        elif parameter.kind == "list":
            if not isinstance(value, list) or not value:
                errors.append(f"{parameter.key} 必须是非空列表")
            elif parameter.choices and any(item not in parameter.choices for item in value):
                errors.append(f"{parameter.key} 只能包含 {', '.join(parameter.choices)}")
    if skill_id == "signal_synthesis":
        errors.extend(validate_impairments(params.get("impairments")))
    return errors


def validate_impairments(values: Any) -> list[str]:
    if values is None:
        return []
    if not isinstance(values, dict):
        return ["impairments 必须是 JSON 对象"]
    errors: list[str] = []
    unknown = sorted(set(values) - set(DEFAULT_IMPAIRMENTS))
    if unknown:
        errors.append(f"未知指纹强度字段：{', '.join(unknown)}")
    for impairment in IMPAIRMENT_SPECS:
        if impairment.key not in values:
            continue
        value = values[impairment.key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{impairment.key} 必须是数字")
            continue
        numeric = float(value)
        if impairment.minimum is not None and numeric < impairment.minimum:
            errors.append(f"{impairment.key} 不能小于 {impairment.minimum:g}")
        if impairment.maximum is not None and numeric > impairment.maximum:
            errors.append(f"{impairment.key} 不能大于 {impairment.maximum:g}")
    return errors
