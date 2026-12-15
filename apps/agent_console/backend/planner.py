from __future__ import annotations

import re


STAGE_HINTS = {
    "signal_synthesis": ("signal", "synthesis", "合成", "信号生成"),
    "iq_imaging": (
        "imaging",
        "iq image",
        "iq 成像",
        "成像",
        "图片",
        "星座图",
        "星座",
        "iq图",
        "iq 图",
        "raw iq",
    ),
    "fingerprint_detect": ("detect", "detection", "检测", "训练"),
    "report": ("report", "报告"),
}

PIPELINE_HINTS = (
    "pipeline",
    "whole",
    "end to end",
    "end-to-end",
    "整条",
    "全流程",
    "完整实验",
    "完整",
    "smoke",
)

FORMAL_HINTS = ("formal", "正式", "全量")

SIGNAL_GENERATION_PATTERNS = (
    re.compile(r"生成\s*\d+\s*个?\s*(?:信号|波形|样本)"),
    re.compile(r"(?:做|造|产)\s*\d+\s*个?\s*(?:信号|波形|样本)"),
    re.compile(r"生成\s*(?:信号|波形|样本)"),
    re.compile(r"(?:generate|create|make)\s+\d*\s*(?:signals?|waveforms?)", re.IGNORECASE),
)

SCENE_COUNT_PATTERNS = (
    re.compile(r"生成\s*(\d+)\s*个?\s*(?:信号|波形|样本)"),
    re.compile(r"(?:做|造|产)\s*(\d+)\s*个?\s*(?:信号|波形|样本)"),
    re.compile(r"(\d+)\s*个\s*(?:信号|波形|样本)"),
    re.compile(r"(\d+)\s*(?:scenes?|signals?|waveforms?)", re.IGNORECASE),
)


def detect_preset(request: str) -> str:
    normalized = request.strip().lower()
    return "formal" if any(hint in normalized for hint in FORMAL_HINTS) else "smoke"


def classify_request(request: str) -> tuple[str, str | None]:
    normalized = request.strip().lower()
    if any(hint in normalized for hint in PIPELINE_HINTS):
        return "pipeline", None
    for stage, hints in STAGE_HINTS.items():
        if any(hint in normalized for hint in hints):
            return "stage", stage
    if any(pattern.search(request) for pattern in SIGNAL_GENERATION_PATTERNS):
        return "stage", "signal_synthesis"
    return "unresolved", None


def detect_scene_count(request: str) -> int | None:
    for pattern in SCENE_COUNT_PATTERNS:
        match = pattern.search(request)
        if match:
            return int(match.group(1))
    return None
