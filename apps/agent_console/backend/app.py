from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import re
import subprocess
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any, AsyncIterator, Literal, TypeVar
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints, field_validator

from txfpdinov3.channel_conditions import ordered_conditions

from .chat import (
    DETECTION_CHANNEL_LABELS, build_messages, failure_answer, failure_diagnostic, failure_explanation,
    failure_guidance, imaging_result_answer, plan_message, result_message, result_view,
)
from .execution import execute_plan, interrupt_running_runs
from .filesystem import checked_tree
from .llm_dialogue import (
    SKILL_IDS,
    DialogueError,
    answer_conversation,
    draft_for_skill,
    interpret_dialogue,
    merge_params,
)
from .model_client import ModelError, test_model, unload_local_models, warm_local_model
from .model_settings import ModelConfigError, ModelConfigStore
from .planning import (
    PlanningError,
    build_plan,
    dataset_conditions,
    error_plan,
    requests_all_sig53_modulations,
    requests_sig53,
    seal_plan,
    sig53_inventory,
    sig53_request_params,
    sig53_sampling_params,
    signal_pool_blockers,
)
from .pipeline_draft import build_pipeline_from_params, normalize_pipeline_params
from .settings import Settings
from .skills_catalog import catalog_payload, get_skill, validate_params
from .skill_draft import (
    CANCEL_WORDS,
    CONFIRM_WORDS,
    apply_message,
    build_plan_from_draft,
    detect_skill,
    draft_summary,
    is_generate_intent,
    latest_dataset,
    latest_result,
    new_draft,
    next_question,
    parse_detection_channels,
    parse_iq_channel_reply,
    parse_iq_representation,
    parse_scene_count_reply,
    parse_synthesis_channels,
)
from .state import PROJECT_ID_PATTERN, RUN_ID_PATTERN, THREAD_ID_PATTERN, RunStore, iq_image_artifacts
from .tools import ToolRegistry


class CreateRunRequest(BaseModel):
    request: str = Field(min_length=1, max_length=4000)


class ExecuteRunRequest(BaseModel):
    confirmation: bool = False
    high_cost_confirmation: bool = False
    plan_hash: str = Field(min_length=64, max_length=64)


class ChatRequest(BaseModel):
    thread_id: str = Field(default="main", pattern=THREAD_ID_PATTERN.pattern)
    message: str = Field(min_length=1, max_length=4000)
    mode: Literal["auto", "conversation"] = "auto"


class DeleteRunRequest(BaseModel):
    confirmation: bool = False
    run_id: str = Field(min_length=1, max_length=64)


class DeleteThreadRequest(BaseModel):
    confirmation: bool = False
    thread_id: str = Field(pattern=THREAD_ID_PATTERN.pattern)


class SkillPlanRequest(BaseModel):
    thread_id: str = Field(default="main", pattern=THREAD_ID_PATTERN.pattern)
    preset: str = Field(default="smoke", max_length=20)
    params: dict[str, Any] = Field(default_factory=dict)
    input_mode: Literal["auto", "manual"] | None = None
    output_parent: str | None = Field(default=None, max_length=4096)
    auto_execute: bool = False


class ModelSettingsRequest(BaseModel):
    provider: Literal["cloud", "local"] = "cloud"
    base_url: str = Field(default="", max_length=1000)
    model_name: str = Field(default="", max_length=300)
    api_key: str = Field(default="", max_length=2000)
    keep_key: bool = True


class ModelProviderRequest(BaseModel):
    provider: Literal["cloud", "local"] = "cloud"


WorkspaceLabel = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class ProjectRequest(BaseModel):
    model_config = {"extra": "forbid"}
    name: WorkspaceLabel


class CreateThreadRequest(BaseModel):
    model_config = {"extra": "forbid"}
    title: WorkspaceLabel = "新聊天"
    project_id: str | None = Field(default=None, pattern=PROJECT_ID_PATTERN.pattern)


class UpdateThreadRequest(BaseModel):
    model_config = {"extra": "forbid"}
    title: WorkspaceLabel | None = None
    project_id: str | None = Field(default=None, pattern=PROJECT_ID_PATTERN.pattern)

    @field_validator("title")
    @classmethod
    def require_title(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("会话标题不能为空。")
        return value


MODULATION_QUERY = re.compile(
    r"(?:多少|几种|哪[几些种]|所有|列出|列表|可选).{0,12}调制"
    r"|调制.{0,18}(?:多少|几种|哪[几些种]|列表|清单|可选)"
)
IMAGE_DELETE_REQUEST = re.compile(r"(?:删除|删掉|删了|移除|清理).{0,32}(?:图像|图片|星座图|i\s*/?\s*q\s*图)", re.IGNORECASE)
IMAGE_DELETE_CONFIRMATION = "确认删除图片"
IMAGE_DELETE_COUNT = re.compile(r"^找到这次绘图生成的 (\d+) 张图片。")
DISCUSSION_QUESTION = re.compile(
    r"为什么|为何|为啥|什么区别|什么意思|怎么|如何|能解释|解释一下|聊聊|讨论一下|理清|想清楚|"
    r"是什么|什么是|介绍一下|说说|谈谈|怎么看|"
    r"(?:^|[，,。.!！?？\s])(?:你|您).{0,4}觉得|"
    r"(?:给|提|有什么|有啥).{0,4}(?:建议|推荐)|建议(?:是什么|呢|吗|怎么样)|推荐(?:什么|哪(?:个|种))|"
    r"今天.{0,8}(?:星期|几号|日期|几月)|现在.{0,6}(?:几点|时间)|"
    r"^(?:你好|嗨|hi|hello|谢谢你?|辛苦了)[！!。.?？\s]*$|"
    r"^(?:你|这|这个|现在|是否|能否|能|可不可以|可以|能不能|有没有|要不要|请问).{0,60}"
    r"(?:吗|么)[？?。！!\s]*$",
    re.IGNORECASE,
)
JOINED_TASK_REQUEST = re.compile(r"(?:并|然后|同时|顺便|请|帮我|直接|再)\s*(?:生成|规划|绘制|画|导出|运行|执行|启动|开始|重跑)")
FAILURE_QUERY = re.compile(
    r"失败原因|报错原因|(?:排查|分析|解释).{0,8}(?:失败|报错|故障|错误日志)"
    r"|(?:为什么|为何|为啥|怎么|哪里).{0,14}(?:失败|报错|出错|没跑完|有问题|出了?问题)"
)
FAILURE_LOG_REQUEST = re.compile(
    r"失败日志|报错日志|错误日志|错误堆栈"
    r"|(?:查看|看一下|看看|显示|读取|读).{0,8}(?:运行日志|任务日志)|^(?:看|查)?日志[？?。！!\s]*$",
)
FAILURE_REPAIR = re.compile(r"(?:怎么|怎样|如何|要|该).{0,5}(?:修|改|处理|解决|调整|修改)|修复建议|具体步骤")
FAILURE_FOLLOWUP = re.compile(
    r"没(?:听懂|看懂|明白|说清)|不(?:懂|明白|清楚)|说(?:人话|清楚|简单)|再解释|举个例子|具体点"
    r"|^(?:所以)?(?:为什么|为啥|为何|什么意思)[呢啊呀？?。！!\s]*$"
    r"|这(?:是)?什么意思|哪个参数|哪份数据|怎么办|怎么选|需要重训|要重训"
    r"|(?:为什么|为啥|为何).{0,16}(?:验证集|测试集|检测阈值)",
)
FAILURE_TOPIC_QUESTION = re.compile(
    r"(?:验证集|测试集|阈值|负样本|检查点|PFA).{0,20}(?:什么|哪里|怎么|如何|吗|么|？|\?)"
    r"|(?:什么|哪里|怎么|如何|是不是|需要).{0,20}(?:验证集|测试集|阈值|负样本|检查点|PFA)",
    re.IGNORECASE,
)
FAILURE_REFERENCE = re.compile(r"失败|报错|修复|改用|按刚才|那就|换成|重新规划")
CHAT_RUN_MENTION = re.compile(r"(?<![a-zA-Z0-9_])run_\d{8}_\d{6}_[0-9a-f]{6}(?![a-zA-Z0-9_])")
EXPLICIT_PLAN_RUN = re.compile(r"(?:请|现在|那就)?\s*(?:执行|运行|启动)(?:这个|当前|刚才的)?(?:任务|计划)?(?:吧)?")
HOLD_PLAN = re.compile(r"(?:别|不要|不用|不必|无需|暂不|不想|不打算)\s*(?:(?:先|现在|直接|帮我|马上|立即)\s*)*(?:跑|执行|运行|开始|生成|启动)")
IQ_CHANNEL_EDIT = re.compile(r"(?:更改|更换|修改|切换|换(?:个|一个|一下)?|改(?:一下)?)\s*(?:绘图|成像)?信道|信道\s*(?:怎么|如何)?\s*(?:更改|更换|修改|切换|换|改)")
IQ_RICIAN_REPLY = re.compile(r"(?:改(?:成|为|用)|换(?:成|为|用)|用|选)?\s*(?:莱斯|rician)\s*(?:信道)?\s*[。！!？?]?", re.IGNORECASE)
ChatReply = TypeVar("ChatReply")
MODULATION_FOLLOWUP = re.compile(
    r"(?:(?:现在|那现在|那么|那)[呢啊]?[，, ]*)?(?:一共|总共|总计|到底|还有)?\s*"
    r"(?:有|是|支持|能选|可以选(?:择)?)?\s*"
    r"(?:多少种|几种|哪[几些]种?|(?:不是|应该是)?\s*\d+\s*种)"
    r"(?:可以选(?:择)?|能选)?[呢啊吗呀？?。!！\s]*"
)


def _requires_confirmation(plan: dict[str, Any]) -> bool:
    return bool(
        plan.get("preset") == "formal" or (plan.get("risk") or {}).get("high_cost") or plan.get("runtime_files")
        or ((plan.get("config") or {}).get("pool_mode") == "sig53" and plan.get("requires_approval"))
    )


def _with_messages(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    enriched = dict(record)
    enriched["requires_confirmation"] = _requires_confirmation(record.get("plan") or {})
    enriched["messages"] = build_messages(record)
    if record.get("status") in {"completed", "failed"}:
        enriched["result_view"] = result_view(record)
    if record.get("status") == "failed":
        enriched["result_view"]["failure_diagnostic"] = failure_diagnostic(record)
    return enriched


def _join_reply(reply: str, detail: str) -> str:
    reply = reply.strip()
    detail = detail.strip()
    if reply and detail:
        return f"{reply}\n\n{detail}"
    return reply or detail


def _sig53_inventory_requests_full_list(text: str) -> bool:
    if re.search(r"(?:列出|列表|完整清单|逐[个条]|逐一|分布|每个类别|每一种)", text):
        return True
    if re.search(r"(?:哪些|哪几种).{0,10}(?:调制|类别|模式)", text):
        return True
    if re.search(r"(?:所有|全部).{0,12}(?:调制|类别|模式)", text) and not re.search(r"[吗么？?]\s*$", text):
        return True
    return False


def _sig53_inventory_facts(inventory: dict[str, Any], *, include_classes: bool) -> dict[str, Any]:
    class_counts = inventory.get("class_counts") or {}
    facts: dict[str, Any] = {
        "source": "local Sig53 dataset inventory read directly by the application",
        "variant": inventory.get("variant"),
        "split": inventory.get("split"),
        "release": inventory.get("release"),
        "modulation_class_count": len(class_counts),
        "iq_sample_count": inventory.get("samples"),
        "iq_length_per_record": inventory.get("iq_length"),
        "sample_rate_hz": inventory.get("sample_rate_hz"),
        "normalized_iq": inventory.get("normalized_iq"),
    }
    if include_classes:
        facts["class_counts"] = class_counts
    return facts


def _sig53_inventory_fallback(inventory: dict[str, Any], *, include_classes: bool) -> str:
    class_counts = inventory.get("class_counts") or {}
    content = (
        f"本地 Sig53 {inventory.get('variant', '')} {inventory.get('split', '')} 有 "
        f"{len(class_counts)} 种调制、{inventory.get('samples', 0):,} 条 IQ。"
        "完整流程可选择任一类别，每次使用一种。"
    )
    content += f"\n版本为 {inventory.get('release', '未知')}。"
    if inventory.get("iq_length") is not None:
        content += f"原始记录每条 {inventory['iq_length']:,} 个复数 IQ 点。"
    if inventory.get("sample_rate_hz") is not None:
        content += f"记录采样率为 {inventory['sample_rate_hz']:,} Hz。"
    elif inventory.get("normalized_iq"):
        content += "源数据为归一化 IQ，未标注物理采样率。"
    if include_classes and class_counts:
        content += "\n\n" + "、".join(f"{name}（{count:,} 条）" for name, count in class_counts.items())
    return content


def _clean_skill_params(params: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        cleaned[key] = value.strip() if isinstance(value, str) else value
    return cleaned


def _autofill_skill_inputs(skill_id: str, params: dict[str, Any], project_root: Path) -> None:
    if skill_id == "iq_imaging" and not params.get("data"):
        latest = latest_dataset(project_root)
        if latest is not None:
            params["data"] = str(latest)
    if skill_id == "report" and not params.get("result"):
        latest = latest_result(project_root)
        if latest is not None:
            params["result"] = str(latest)


def create_app(settings: Settings | None = None, store: RunStore | None = None) -> FastAPI:
    resolved_settings = settings or Settings.from_env()
    resolved_store = store or RunStore(
        db_path=resolved_settings.output_root / "agent_console.sqlite3",
        runs_root=resolved_settings.output_root,
    )
    model_store = ModelConfigStore(resolved_settings.output_root.parent / "agent_console_model.json")
    tools = ToolRegistry()

    app = FastAPI(
        title="TxFingerprint Agent Console",
        version="0.1.0",
        description="Local web console for the TxFingerprint experiment agent.",
    )
    app.state.settings = resolved_settings
    app.state.store = resolved_store
    app.state.model_store = model_store
    app.state.tools = tools
    interrupt_running_runs(resolved_store)

    @app.middleware("http")
    async def fresh_console_assets(request: Request, call_next):
        response = await call_next(request)
        if request.url.path in {"/", "/api/skills"} or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.mount(
        "/static",
        StaticFiles(directory=resolved_settings.static_dir),
        name="static",
    )

    def ensure_thread_available(thread_id: str) -> None:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            raise HTTPException(status_code=422, detail="invalid thread id")
        if resolved_store.is_thread_deleted(thread_id):
            raise HTTPException(status_code=404, detail="聊天已删除，请选择其他聊天或新建聊天。")

    def chat_state(thread_id: str) -> dict[str, Any]:
        ensure_thread_available(thread_id)
        messages = resolved_store.list_chat_messages(thread_id)
        runs: dict[str, dict[str, Any]] = {}
        for message in messages:
            run_id = message.get("run_id")
            if run_id and run_id not in runs:
                record = resolved_store.get_run(run_id)
                if record is not None:
                    runs[run_id] = _with_messages(record)
        for message in messages:
            record = runs.get(str(message.get("run_id")))
            if (
                record is not None
                and message.get("kind") in {"complete", "error"}
                and record.get("status") in {"completed", "failed"}
            ):
                message["content"] = record["result_view"]["summary"]
        return {
            "thread_id": thread_id,
            "thread": resolved_store.get_thread(thread_id),
            "draft": resolved_store.get_thread_draft(thread_id),
            "messages": messages,
            "runs": runs,
        }

    def latest_chat_imaging_run(thread_id: str, *, completed_only: bool = False) -> dict[str, Any] | None:
        seen = set()
        for message in reversed(resolved_store.list_chat_messages(thread_id)):
            run_id = message.get("run_id")
            if not run_id or run_id in seen:
                continue
            seen.add(run_id)
            record = resolved_store.get_run(run_id)
            if record is None or (completed_only and record["status"] != "completed"):
                continue
            if any(step["step_id"] == "image_export" for step in record["plan"].get("steps", [])):
                return record
        return None

    def current_settings() -> Settings:
        return model_store.effective(resolved_settings)

    def previous_diagnostic_run(thread_id: str) -> str | None:
        for message in reversed(resolved_store.list_chat_messages(thread_id, limit=6)):
            if message["role"] == "assistant":
                return message["run_id"] if (
                    message["kind"] == "diagnostic" or message["kind"].startswith("failure_explanation")
                ) else None
        return None

    def diagnose_chat_failure(
        thread_id: str, text: str, reference: str | None, *, show_log: bool, repair: bool,
    ) -> dict[str, Any]:
        resolved_store.add_chat_message(thread_id, "user", "chat", text)
        record = resolved_store.find_failed_chat_run(thread_id, reference)
        if record is None:
            resolved_store.add_chat_message(
                thread_id, "assistant", "info",
                "这段聊天里没有找到该失败任务。请在任务所属的聊天中查看日志，或发该聊天中的失败任务编号。",
            )
        else:
            evidence = failure_diagnostic(record, inspect_input=True)
            if show_log:
                kind, content = "diagnostic", failure_answer(evidence)
            else:
                kind = "failure_explanation_evidence"
                guidance = chat_failure_guidance(thread_id, evidence)
                content = failure_explanation(evidence, guidance, repair=repair)
                settings = current_settings()
                if settings.model_configured:
                    history = resolved_store.list_chat_messages(thread_id, limit=20)
                    history = [*history, failure_context_message(evidence, guidance)]
                    try:
                        (reply, provider), notice = invoke_chat_model(
                            settings, lambda selected: (
                                answer_conversation(selected, history, text), selected.model_provider,
                            ),
                        )
                        content = _join_reply(reply, notice)
                        kind = f"failure_explanation_{provider}"
                    except ModelError:
                        content = _join_reply(content, "本轮模型暂未回复，以上是从任务证据得到的本地诊断。")
            resolved_store.add_chat_message(thread_id, "assistant", kind, content, record["id"])
        return chat_state(thread_id)

    def chat_failure_guidance(thread_id: str, evidence: dict[str, Any]) -> dict[str, str]:
        guidance = failure_guidance(evidence)
        if not guidance.get("repair"):
            return guidance
        pending = resolved_store.latest_pending_sig53_plan(thread_id)
        if not pending or (Path(pending["run_dir"]) / "dataset.h5").is_file():
            return guidance
        plan = pending["plan"]
        config = plan.get("config") or {}
        scenes = config.get("scenes")
        modulation = config.get("modulation")
        if type(scenes) is not int or not isinstance(modulation, str) or not re.fullmatch(r"[a-z0-9_-]{1,20}", modulation):
            return guidance
        next_step = "可以先到「输出结果」核对并执行这份计划。" if plan.get("executable") else "先到「输出结果」查看这份计划的预检提示。"
        guidance["repair"] += (
            f"当前聊天最近一份待处理的 Sig53 生成计划使用 {scenes} 个场景，调制方式为 {modulation.upper()}，"
            f"还没有产出 dataset.h5。{next_step}"
        )
        return guidance

    def failure_context_message(evidence: dict[str, Any], guidance: dict[str, str]) -> dict[str, Any]:
        facts = {key: evidence[key] for key in ("run_id", "step_id", "exit_code", "error_type", "location", "splits")}
        return {
            "role": "assistant", "kind": "failure_context",
            "content": json.dumps({**facts, **guidance}, ensure_ascii=False),
        }

    def with_failure_context(
        thread_id: str, history: list[dict[str, Any]], reference: str | None,
    ) -> list[dict[str, Any]]:
        record = resolved_store.find_failed_chat_run(thread_id, reference) if reference else None
        if record is None:
            return history
        evidence = failure_diagnostic(record, inspect_input=True)
        context = failure_context_message(evidence, chat_failure_guidance(thread_id, evidence))
        return [*history[:-1], context, *history[-1:]]

    def invoke_chat_model(settings: Settings, operation: Callable[[Settings], ChatReply]) -> tuple[ChatReply, str]:
        try:
            return operation(settings), ""
        except ModelError as error:
            if settings.model_provider != "cloud" or error.status_code not in {401, 403}:
                raise
            if not model_store.profiles().get("local"):
                raise
            local = model_store.effective(resolved_settings, "local")
            try:
                result = operation(local)
            except (ModelError, DialogueError) as local_error:
                raise ModelError("云端鉴权失败，已保存的本地模型也未能回复。", status_code=error.status_code) from local_error
            return result, f"云端鉴权失败，本轮由本地模型 {local.model_name} 回复。"

    def model_chat_issue(settings: Settings, error: Exception | None = None) -> str:
        if not settings.model_configured:
            return "还没有选好对话模型。可以在「模型设置」选择已经安装的本地模型，或配置云端模型。"
        if isinstance(error, ModelError) and error.status_code in {401, 403}:
            return "云端模型鉴权失败。可以在「模型设置」检查 API Key，或切换到已安装的本地模型。"
        if isinstance(error, ModelError) and "实验正在运行" in str(error):
            return str(error)
        return "模型暂时没有回复。可以在「模型设置」测试连接，再重试这条消息。"

    def respond_to_conversation(
        thread_id: str,
        text: str,
        failure_reference: str | None = None,
        *,
        verified_facts: dict[str, Any] | None = None,
        fallback_reply: str | None = None,
    ) -> dict[str, Any]:
        resolved_store.add_chat_message(thread_id, "user", "chat", text)
        settings = current_settings()
        history = with_failure_context(thread_id, resolved_store.list_chat_messages(thread_id, limit=20), failure_reference)
        if verified_facts is None:
            draft = resolved_store.get_thread_draft(thread_id)
            if draft:
                run_id = draft.get("run_id")
                record = resolved_store.get_run(str(run_id)) if run_id else None
                verified_facts = {
                    "current_web_agent_draft": {
                        "skill": draft.get("skill"),
                        "params": draft.get("params") or {},
                        "pending": draft.get("pending"),
                        "errors": draft.get("errors") or [],
                        "run_id": run_id,
                        "run_status": record.get("status") if record else None,
                    }
                }
        if verified_facts is not None:
            history.append({
                "role": "assistant",
                "kind": "verified_context",
                "content": json.dumps(verified_facts, ensure_ascii=False),
            })
        try:
            reply, notice = invoke_chat_model(settings, lambda selected: answer_conversation(selected, history, text))
            content = _join_reply(reply, notice)
        except ModelError as error:
            if fallback_reply:
                content = _join_reply(
                    fallback_reply,
                    model_chat_issue(settings, error) if settings.model_configured else "",
                )
            else:
                content = model_chat_issue(settings, error)
        resolved_store.add_chat_message(thread_id, "assistant", "info", content)
        return chat_state(thread_id)

    def launch_run(run_id: str, plan: dict[str, Any]) -> None:
        blockers = signal_pool_blockers(plan.get("steps") or [])
        if blockers:
            raise HTTPException(status_code=409, detail={"blocked": True, "blockers": blockers})
        record = resolved_store.get_run(run_id)
        if record and (plan.get("config") or {}).get("pool_mode") == "sig53":
            root = Path(record["run_dir"])
            try:
                if not root.is_dir() or root.is_symlink() or root.resolve() != root:
                    raise ValueError("Sig53 运行目录已变更，请生成新计划。")
                if any(entry.name not in {"logs", "artifacts"} or not entry.is_dir() or any(entry.iterdir())
                       for entry in root.iterdir()):
                    raise ValueError("Sig53 运行目录已有内容，请生成新计划。")
                checked_tree(root, root.parent)
            except (OSError, ValueError) as error:
                raise HTTPException(status_code=409, detail=str(error)) from error
        if record and record.get("output_parent"):
            parent = Path(record["output_parent"])
            run_dir = Path(record["run_dir"])
            try:
                if parent.resolve(strict=True) != parent or not run_dir.is_dir():
                    raise ValueError("自选保存位置已变更或任务目录已被移除。")
                checked_tree(run_dir, parent)
            except (OSError, ValueError) as error:
                raise HTTPException(status_code=409, detail=f"保存位置不可用：{error}") from error
        if not resolved_store.mark_running(run_id, plan_hash=plan.get("plan_hash")):
            raise HTTPException(status_code=409, detail="计划已有更新或正在执行。请刷新后核对当前计划。")
        thread_id = plan.get("chat_thread_id")
        if thread_id:
            resolved_store.add_chat_message(
                thread_id,
                "assistant",
                "progress",
                "开始执行。进度和日志会持续更新，完成后再给你结果。",
                run_id,
            )

        def background() -> None:
            try:
                unload_local_models(resolved_settings)
                execute_plan(run_id, plan, resolved_store, resolved_settings)
            except Exception as error:
                resolved_store.finish_run(
                    run_id,
                    "failed",
                    {"error": str(error), "scientific_status": "not_assessed"},
                )
                resolved_store.add_event(run_id, "error", f"RUN failed: {error}")
            record = resolved_store.get_run(run_id)
            if thread_id and record is not None:
                resolved_store.add_chat_message(
                    thread_id,
                    "assistant",
                    "complete" if record["status"] == "completed" else "error",
                    result_message(record),
                    run_id,
                )
                draft = resolved_store.get_thread_draft(thread_id)
                if draft and draft.get("run_id") == run_id:
                    resolved_store.clear_thread_draft(thread_id)

        threading.Thread(target=background, daemon=True).start()

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(resolved_settings.static_dir / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        active_settings = current_settings()
        return {
            "status": "ok",
            "version": "0.1.0",
            "execution_enabled": True,
            "intent_planner": "model+heuristic" if active_settings.model_configured else "heuristic",
            "model_configured": active_settings.model_configured,
            "model_name": active_settings.model_name or None,
            "runs_root": str(resolved_settings.output_root),
            "tool_count": len(tools.list()),
        }

    @app.get("/api/model")
    def get_model_settings(provider: Literal["cloud", "local"] | None = None) -> dict[str, Any]:
        return model_store.public(resolved_settings, provider)

    @app.post("/api/model/warmup")
    def warmup_active_model() -> dict[str, str]:
        try:
            return {"status": warm_local_model(current_settings())}
        except ModelError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/api/model/select")
    def select_model_provider(payload: ModelProviderRequest) -> dict[str, Any]:
        model_store.select(payload.provider)
        return model_store.public(resolved_settings)

    @app.post("/api/model")
    def save_model_settings(payload: ModelSettingsRequest) -> dict[str, Any]:
        try:
            model_store.save(
                base_url=payload.base_url,
                model_name=payload.model_name,
                api_key=payload.api_key,
                keep_key=payload.keep_key,
                provider=payload.provider,
            )
        except ModelConfigError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return model_store.public(resolved_settings)

    @app.post("/api/model/test")
    def test_model_settings(payload: ModelSettingsRequest) -> dict[str, Any]:
        active = model_store.effective(resolved_settings, payload.provider)
        base_url = payload.base_url.strip() or active.model_base_url
        model_name = payload.model_name.strip() or active.model_name
        if payload.provider == "local":
            if urlsplit(base_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
                raise HTTPException(status_code=400, detail="local model URL must use a loopback address")
            api_key = ""
        elif payload.api_key.strip():
            api_key = payload.api_key.strip()
        elif payload.keep_key:
            api_key = active.model_api_key
        else:
            api_key = ""
        candidate = dataclasses.replace(
            active,
            model_base_url=base_url.rstrip("/"),
            model_name=model_name,
            model_api_key=api_key,
        )
        if not candidate.model_configured:
            raise HTTPException(status_code=400, detail="base_url and model_name are required")
        try:
            message = test_model(candidate)
        except ModelError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"ok": True, "message": message, "model_name": candidate.model_name}

    @app.post("/api/model/clear")
    def clear_model_settings(payload: ModelProviderRequest = ModelProviderRequest()) -> dict[str, Any]:
        model_store.clear(payload.provider)
        return model_store.public(resolved_settings)

    @app.get("/api/tools")
    def list_tools() -> dict[str, Any]:
        return {"tools": tools.list()}

    @app.get("/api/workspace")
    def workspace() -> dict[str, Any]:
        return {"projects": resolved_store.list_projects(), "threads": resolved_store.list_threads()}

    @app.post("/api/projects", status_code=201)
    def create_project(payload: ProjectRequest) -> dict[str, Any]:
        return {"project": resolved_store.create_project(payload.name)}

    @app.patch("/api/projects/{project_id}")
    def rename_project(project_id: str, payload: ProjectRequest) -> dict[str, Any]:
        if not PROJECT_ID_PATTERN.fullmatch(project_id):
            raise HTTPException(status_code=422, detail="invalid project id")
        project = resolved_store.rename_project(project_id, payload.name)
        if project is None:
            raise HTTPException(status_code=404, detail="project not found")
        return {"project": project}

    @app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str) -> dict[str, Any]:
        if not PROJECT_ID_PATTERN.fullmatch(project_id):
            raise HTTPException(status_code=422, detail="invalid project id")
        try:
            receipt = resolved_store.delete_project(project_id)
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if receipt is None:
            raise HTTPException(status_code=404, detail="project not found")
        return receipt

    @app.post("/api/threads", status_code=201)
    def create_thread(payload: CreateThreadRequest) -> dict[str, Any]:
        if payload.project_id is not None and resolved_store.get_project(payload.project_id) is None:
            raise HTTPException(status_code=404, detail="project not found")
        thread = resolved_store.create_thread(
            payload.title, payload.project_id, manually_named="title" in payload.model_fields_set
        )
        return {"thread": thread}

    @app.patch("/api/threads/{thread_id}")
    def update_thread(thread_id: str, payload: UpdateThreadRequest) -> dict[str, Any]:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            raise HTTPException(status_code=422, detail="invalid thread id")
        if resolved_store.get_thread(thread_id) is None:
            raise HTTPException(status_code=404, detail="thread not found")
        changes = payload.model_dump(include=payload.model_fields_set)
        if not changes:
            raise HTTPException(status_code=400, detail="title or project_id is required")
        project_id = changes.get("project_id")
        if project_id is not None and resolved_store.get_project(project_id) is None:
            raise HTTPException(status_code=404, detail="project not found")
        return {"thread": resolved_store.update_thread(thread_id, changes)}

    @app.delete("/api/threads/{thread_id}")
    def delete_thread(thread_id: str, payload: DeleteThreadRequest) -> dict[str, Any]:
        if not THREAD_ID_PATTERN.fullmatch(thread_id):
            raise HTTPException(status_code=422, detail="invalid thread id")
        if not payload.confirmation or payload.thread_id != thread_id:
            raise HTTPException(status_code=400, detail="删除聊天需要明确确认，且聊天 ID 必须一致。")
        try:
            receipt = resolved_store.delete_thread(thread_id)
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if receipt is None:
            raise HTTPException(status_code=404, detail="thread not found")
        return receipt

    @app.get("/api/skills")
    def list_skills() -> dict[str, Any]:
        return {
            "skills": catalog_payload(
                latest_data=latest_dataset(resolved_settings.project_root),
                latest_result=latest_result(resolved_settings.project_root),
                sig53=sig53_inventory(resolved_settings.project_root),
            )
        }

    @app.get("/api/sig53")
    def sig53_catalog() -> dict[str, Any]:
        return sig53_inventory(resolved_settings.project_root)

    @app.get("/api/sig53/samples/{index}")
    def sig53_sample(index: int, include_iq: bool = False) -> dict[str, Any]:
        try:
            from txfpdinov3.data.sig53_source import read_sample

            sample, iq = read_sample(resolved_settings.project_root / "datasets" / "sig53", index)
        except IndexError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except (ImportError, OSError, ValueError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if include_iq:
            sample["i"] = iq.real.tolist()
            sample["q"] = iq.imag.tolist()
        return sample

    def submit_pipeline(
        payload: SkillPlanRequest,
        preset: str,
        output_parent: Path | None,
        request: str,
        *,
        record_user: bool = True,
    ) -> dict[str, Any]:
        thread_id = payload.thread_id
        try:
            stages = normalize_pipeline_params(payload.params, preset)
        except DialogueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        try:
            record = resolved_store.create_run(
                request, {"mode": "pending", "steps": [], "executable": False}, output_parent=output_parent,
            )
        except OSError as error:
            raise HTTPException(status_code=400, detail=f"无法创建任务目录：{error}") from error
        plan = build_pipeline_from_params(
            resolved_settings.project_root, Path(record["run_dir"]), preset, stages, thread_id,
        )
        if output_parent is not None and stages["signal_synthesis"]["pool_mode"] == "sig53":
            plan["requires_approval"] = True
            seal_plan(plan)
        updated = resolved_store.update_plan(record["id"], plan)
        assert updated is not None
        auto_execute = payload.auto_execute and plan.get("executable") and not _requires_confirmation(plan)
        resolved_store.name_thread_for_skill(thread_id, "完整流程")
        resolved_store.clear_thread_draft(thread_id)
        if record_user:
            resolved_store.add_chat_message(thread_id, "user", "chat", request, updated["id"])
        resolved_store.add_chat_message(
            thread_id, "assistant", "plan" if plan["executable"] else "error",
            plan_message(updated, execution_requested=auto_execute), updated["id"],
        )
        if auto_execute:
            launch_run(updated["id"], plan)
        return chat_state(thread_id)

    def submit_sig53_batch(thread_id: str, request: str) -> dict[str, Any]:
        resolved_store.add_chat_message(thread_id, "user", "chat", request)
        inventory = sig53_inventory(resolved_settings.project_root)
        counts = inventory["class_counts"]
        sampling = sig53_sampling_params(request)
        if not counts or "sig53_indices" in sampling:
            message = inventory.get("error", "本地 Sig53 没有可用调制。") if not counts else (
                "全调制计划按每类样本数选样。要指定原始索引，请按单一调制提交计划。"
            )
            resolved_store.add_chat_message(thread_id, "assistant", "error", message)
            return chat_state(thread_id)

        preset = "formal" if re.search(r"\bformal\b|正式", request, re.IGNORECASE) else "smoke"
        try:
            channels = parse_synthesis_channels(request, [])
            stages = normalize_pipeline_params({"signal_synthesis": {
                "pool_mode": "sig53", "modulation": next(iter(counts)), **sampling,
                **({"dataset_conditions": channels} if channels is not None else {}),
            }}, preset)
        except DialogueError as error:
            resolved_store.add_chat_message(thread_id, "assistant", "error", str(error))
            return chat_state(thread_id)
        scenes = stages["signal_synthesis"]["scenes"]
        resolved_store.name_thread_for_skill(thread_id, "Sig53 全调制计划")
        resolved_store.clear_thread_draft(thread_id)

        records = []
        allocation_errors = []
        for modulation in counts:
            try:
                record = resolved_store.create_run(
                    f"Sig53 {modulation} · {preset} · {scenes} 条基带",
                    {"mode": "pending", "steps": [], "executable": False},
                )
            except OSError as error:
                allocation_errors.append(f"{modulation}：{error}")
            else:
                records.append((modulation, record))

        def build_batch_plan(item: tuple[str, dict[str, Any]]) -> dict[str, Any]:
            modulation, record = item
            try:
                if scenes > counts[modulation]:
                    raise ValueError(f"{modulation} 有 {counts[modulation]:,} 条原始 IQ，少于请求的 {scenes:,} 条。")
                per_class = {**stages, "signal_synthesis": {**stages["signal_synthesis"], "modulation": modulation}}
                plan = build_pipeline_from_params(
                    resolved_settings.project_root, Path(record["run_dir"]), preset, per_class, thread_id,
                )
            except (ValueError, OSError, PlanningError, subprocess.SubprocessError) as error:
                plan = error_plan(str(error))
                plan["chat_thread_id"] = thread_id
            plan.update(sig53_batch=True, requires_approval=True)
            return seal_plan(plan)

        blocked = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for (modulation, record), plan in zip(records, pool.map(build_batch_plan, records), strict=True):
                updated = resolved_store.update_plan(record["id"], plan)
                assert updated is not None
                if not plan["executable"]:
                    blocked.append(modulation)
                resolved_store.add_chat_message(
                    thread_id, "assistant", "plan" if plan["executable"] else "error",
                    plan_message(updated), updated["id"],
                )

        content = (f"已按本地 Sig53 的实际调制清单逐类规划。共 {len(records)}/{len(counts)} 份计划，"
                   f"每类请求 {scenes} 条基带，运行档为 {preset}。本次只生成计划，未启动实验。")
        if blocked:
            content += "\n预检有阻塞的调制：" + "、".join(blocked) + "。"
        if allocation_errors:
            content += "\n任务目录创建失败：" + "；".join(allocation_errors)
        content += "\n请在「输出结果」按调制查看各自的配置、预检和执行确认。"
        resolved_store.add_chat_message(thread_id, "assistant", "info", content)
        return chat_state(thread_id)

    def resolve_panel_input(
        skill_id: str, thread_id: str, input_mode: str | None, params: dict[str, Any]
    ) -> None:
        input_spec = {
            "iq_imaging": ("data", Path("dataset.h5"), "信号数据集"),
            "fingerprint_detect": ("data", Path("dataset.h5"), "信号数据集"),
            "report": ("result", Path("result/all_channels.json"), "检测结果 JSON"),
        }.get(skill_id)
        if not input_spec or input_mode is None:
            return
        key, artifact_path, label = input_spec
        value = params.get(key)
        if input_mode == "auto":
            thread = resolved_store.get_thread(thread_id)
            project_id = thread.get("project_id") if thread is not None else None
            path = resolved_store.latest_completed_artifact(artifact_path, project_id=project_id)
            if path is None:
                scope = "当前项目中" if project_id is not None else ""
                raise HTTPException(
                    status_code=400, detail=f"{scope}找不到可用的历史{label}，请先运行上游技能或手动填写路径。"
                )
            if key == "data" and isinstance(value, str) and value != str(path):
                raise HTTPException(status_code=409, detail="自动匹配的数据集已变化，请重新核对信道后提交。")
            params[key] = str(path)
            return

        if not isinstance(value, str) or not (path_text := value.strip().strip('"').strip()):
            raise HTTPException(status_code=400, detail=f"请填写{label}的路径。")
        try:
            params[key] = str((resolved_settings.project_root / path_text).resolve())
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=400, detail=f"无效的{label}路径：{error}") from error

    @app.get("/api/skills/{skill_id}/conditions")
    def panel_dataset_conditions(
        skill_id: Literal["fingerprint_detect", "iq_imaging"],
        thread_id: str = "main",
        input_mode: Literal["auto", "manual"] = "auto",
        data: Annotated[str | None, Query(max_length=4096)] = None,
    ) -> dict[str, Any]:
        ensure_thread_available(thread_id)
        params = {"data": data if input_mode == "manual" else None}
        resolve_panel_input(skill_id, thread_id, input_mode, params)
        path = Path(params["data"])
        available = dataset_conditions(path)
        if not available:
            raise HTTPException(status_code=400, detail=f"无法从 {path} 读取信道，请选择信号生成产出的 dataset.h5。")
        try:
            conditions = ordered_conditions(available)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=f"数据集包含无效的信道标签：{error}") from error
        return {"data": str(path), "conditions": conditions}

    @app.post("/api/skills/{skill_id}/plan")
    def plan_skill(skill_id: str, payload: SkillPlanRequest) -> dict[str, Any]:
        if skill_id not in SKILL_IDS | {"pipeline"}:
            raise HTTPException(status_code=404, detail=f"unknown skill: {skill_id}")
        thread_id = payload.thread_id
        ensure_thread_available(thread_id)
        preset = payload.preset.strip().lower()
        if preset not in {"smoke", "formal"}:
            raise HTTPException(status_code=400, detail="preset must be smoke or formal")
        output_parent = None
        if payload.output_parent is not None:
            path = Path(payload.output_parent.strip().strip('"'))
            try:
                if not path.is_absolute() or not path.is_dir():
                    raise ValueError("请填写已存在的输出目录的绝对路径。")
                output_parent = path.resolve(strict=True)
                if any(RUN_ID_PATTERN.fullmatch(part) for part in output_parent.parts):
                    raise ValueError("请选择已有任务目录之外的保存位置。")
                test_root = (resolved_settings.project_root / "output" / "agent_console_test_tmp").resolve()
                if output_parent.is_relative_to(test_root) and not resolved_settings.output_root.is_relative_to(
                    test_root
                ):
                    raise ValueError("专用测试目录会被自动清理，请选择其他保存位置。")
            except (OSError, ValueError) as error:
                raise HTTPException(status_code=400, detail=f"无法使用自选输出目录：{error}") from error

        def create_panel_run(request: str) -> dict[str, Any]:
            try:
                return resolved_store.create_run(
                    request, {"mode": "pending", "steps": [], "executable": False}, output_parent=output_parent
                )
            except OSError as error:
                raise HTTPException(status_code=400, detail=f"无法创建任务目录：{error}") from error

        if skill_id == "pipeline":
            return submit_pipeline(payload, preset, output_parent, f"使用「完整流程」：{preset}")
        spec = get_skill(skill_id)
        draft = new_draft(skill_id, f"使用「{spec.label}」技能", resolved_settings.project_root)
        draft["preset"] = preset
        params = _clean_skill_params(payload.params)
        resolve_panel_input(skill_id, thread_id, payload.input_mode, params)
        if skill_id == "fingerprint_detect" and "data" not in params:
            raise HTTPException(
                status_code=400, detail="请填写输入信号数据集的 dataset.h5 路径，或先使用信号生成技能。"
            )
        try:
            draft = merge_params(draft, params)
        except DialogueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if payload.input_mode is None:
            _autofill_skill_inputs(skill_id, draft["params"], resolved_settings.project_root)
        draft["errors"] = validate_params(skill_id, draft["params"])
        if draft["errors"]:
            raise HTTPException(status_code=400, detail="；".join(draft["errors"]))

        if skill_id == "signal_synthesis" and draft["params"].get("sig53_indices"):
            draft["params"]["scenes"] = len(draft["params"]["sig53_indices"])
        missing = [key for key in spec.required if draft["params"].get(key) is None]
        if missing:
            raise HTTPException(status_code=400, detail=f"缺少必填参数：{', '.join(missing)}")
        if skill_id == "report" and not draft["params"].get("result"):
            raise HTTPException(status_code=400, detail="没有找到可用的检测结果 JSON，请先运行指纹检测。")

        existing_record = None
        existing_draft = resolved_store.get_thread_draft(thread_id)
        if existing_draft and existing_draft.get("skill") == skill_id and existing_draft.get("run_id"):
            candidate = resolved_store.get_run(str(existing_draft["run_id"]))
            if (
                candidate is not None
                and candidate.get("status") == "planned"
                and candidate.get("output_parent") == (str(output_parent) if output_parent is not None else None)
            ):
                existing_record = candidate

        resolved_store.add_chat_message(
            thread_id,
            "user",
            "chat",
            f"使用「{spec.label}」技能",
        )
        if existing_record is not None:
            record = existing_record
        else:
            record = create_panel_run(f"面板提交：{spec.label}")

        plan = build_plan_from_draft(
            draft,
            resolved_settings.project_root,
            Path(record["run_dir"]),
            thread_id,
        )
        updated = resolved_store.update_plan(record["id"], plan)
        assert updated is not None
        auto_execute = payload.auto_execute and plan.get("executable") and not _requires_confirmation(plan)
        resolved_store.name_thread_for_skill(thread_id, spec.label)
        draft["plan"] = plan
        draft["run_id"] = updated["id"]
        resolved_store.save_thread_draft(thread_id, draft)
        content = f"{draft_summary(draft)}\n\n{plan_message(updated, execution_requested=auto_execute)}"
        resolved_store.add_chat_message(
            thread_id,
            "assistant",
            "plan" if plan.get("executable") else "error",
            content,
            updated["id"],
        )
        if auto_execute:
            launch_run(updated["id"], plan)
        return chat_state(thread_id)

    @app.get("/api/chat/{thread_id}")
    def get_chat(thread_id: str) -> dict[str, Any]:
        return chat_state(thread_id)

    def execute_chat_plan(thread_id: str, record: dict[str, Any]) -> dict[str, Any]:
        plan = record.get("plan") or {}
        if not plan.get("executable"):
            resolved_store.add_chat_message(
                thread_id, "assistant", "question", "这份计划当前不可执行，请先处理计划中的阻止项。", record["id"],
            )
        elif _requires_confirmation(plan):
            resolved_store.add_chat_message(
                thread_id, "assistant", "question", "请在输出结果的计划卡片中核对配置并确认执行。", record["id"],
            )
        else:
            launch_run(record["id"], plan)
        return chat_state(thread_id)

    def edit_imaging_channel(thread_id: str, draft: dict[str, Any], text: str) -> dict[str, Any] | None:
        if draft.get("skill") != "iq_imaging" or not draft.get("run_id"):
            return None
        chosen = parse_iq_channel_reply(text)
        choosing = draft.get("pending") == "condition" and bool(draft.get("params", {}).get("condition"))
        rician_only = bool(IQ_RICIAN_REPLY.fullmatch(text))
        cancelled = choosing and text.rstrip("。！!").strip() in {"取消", "算了", "cancel"}
        asks_to_edit = IQ_CHANNEL_EDIT.search(text) and not re.search(r"(?:不|别|不用|不要)\s*(?:更改|更换|修改|切换|换|改)", text)
        if not (asks_to_edit or rician_only or cancelled or (chosen and (choosing or not text.endswith(("?", "？"))))):
            return None
        record = resolved_store.get_run(str(draft["run_id"]))
        if not record or record["status"] != "planned" or record["plan"].get("stage") != "iq_imaging":
            return None
        old_plan = record["plan"]
        config = old_plan.get("config") or {}
        condition = config.get("condition")
        label = DETECTION_CHANNEL_LABELS.get(condition, "全部信道" if condition == "all" else str(condition))
        resolved_store.add_chat_message(thread_id, "user", "chat", text)
        data = config.get("dataset") or draft.get("params", {}).get("data")
        available = dataset_conditions(Path(data)) if data else None
        if cancelled:
            draft["pending"] = None
            resolved_store.save_thread_draft(thread_id, draft)
            content = f"已结束信道选择。当前计划仍将绘制 {label}。"
        elif not available:
            content = "暂时无法读取该计划的数据集信道列表。请检查数据集是否仍在计划指定的位置。"
        elif not chosen or (chosen != "all" and chosen not in available):
            choices = [channel for channel in ordered_conditions(available) if not rician_only or channel.startswith("rician")]
            labels = [DETECTION_CHANNEL_LABELS.get(channel, channel) for channel in choices]
            if labels and not rician_only:
                labels.append("全部信道")
            if not labels:
                content = "这份数据集里没有可选的该类信道。"
            else:
                draft["pending"] = "condition"
                resolved_store.save_thread_draft(thread_id, draft)
                prefix = f"这份数据集没有 {DETECTION_CHANNEL_LABELS.get(chosen, chosen)}。" if chosen else ""
                content = f"{prefix}当前计划选的是 {label}。要换成哪个信道？可选：{'、'.join(labels)}。"
                resolved_store.add_chat_message(thread_id, "assistant", "question", content)
                return chat_state(thread_id)
        elif chosen == condition:
            draft["pending"] = None
            resolved_store.save_thread_draft(thread_id, draft)
            content = f"当前计划已经选的是 {label}。可以在「输出结果」确认执行。"
        else:
            revised = merge_params(draft, {"condition": chosen, "data": data})
            revised["pending"] = None
            plan = build_plan_from_draft(revised, resolved_settings.project_root, Path(record["run_dir"]), thread_id)
            if not plan.get("executable"):
                blockers = "\n".join(plan.get("blockers") or [])
                content = _join_reply("暂时无法更新成像计划。", blockers)
            else:
                summary = draft_summary(revised)
                updated = resolved_store.update_plan(
                    record["id"], plan, previous_plan_hash=old_plan["plan_hash"], request=summary,
                )
                if updated is None:
                    content = "这份计划刚刚被更新或已开始执行。请核对当前任务后再选择信道。"
                else:
                    revised.update(plan=plan, run_id=updated["id"])
                    resolved_store.save_thread_draft(thread_id, revised)
                    selected_label = DETECTION_CHANNEL_LABELS.get(chosen, "全部信道")
                    resolved_store.add_chat_message(thread_id, "assistant", "info", f"绘图信道已改为 {selected_label}。请核对更新后的计划。")
                    resolved_store.add_chat_message(thread_id, "assistant", "plan", f"{summary}\n\n{plan_message(updated)}", updated["id"])
                    return chat_state(thread_id)
        resolved_store.add_chat_message(thread_id, "assistant", "info", content, record["id"])
        return chat_state(thread_id)

    @app.post("/api/chat")
    def chat(payload: ChatRequest) -> dict[str, Any]:
        thread_id = payload.thread_id
        ensure_thread_available(thread_id)
        text = payload.message.strip()
        mention = CHAT_RUN_MENTION.search(text)
        repair = bool(FAILURE_REPAIR.search(text))
        followup = repair or bool(FAILURE_FOLLOWUP.search(text) or FAILURE_TOPIC_QUESTION.search(text))
        references_failure = bool(FAILURE_REFERENCE.search(text))
        previous_failure = previous_diagnostic_run(thread_id) if followup or references_failure else None
        reference = mention[0] if mention else previous_failure
        explain = bool(FAILURE_QUERY.search(text) or (reference and followup))
        show_log = bool(FAILURE_LOG_REQUEST.search(text))
        if (explain or show_log) and not JOINED_TASK_REQUEST.search(text):
            return diagnose_chat_failure(thread_id, text, reference, show_log=show_log and not explain, repair=repair)
        failure_reference = reference if references_failure else None
        if payload.mode == "conversation":
            return respond_to_conversation(thread_id, text, failure_reference)
        command = text.rstrip("。！!").strip()
        discussing = bool(DISCUSSION_QUESTION.search(text) and not JOINED_TASK_REQUEST.search(text))
        previous = resolved_store.list_chat_messages(thread_id, limit=1)
        pending = previous[0] if previous and previous[0]["kind"] == "image_delete_preview" else None
        if command == IMAGE_DELETE_CONFIRMATION or (pending and command in CANCEL_WORDS | CONFIRM_WORDS):
            resolved_store.add_chat_message(thread_id, "user", "chat", text)
            run_id = pending.get("run_id") if pending else None
            kind = "info"
            if not run_id:
                content = "请先指定要删除的图片。我会列出任务和文件范围供你确认。"
            elif command in CANCEL_WORDS:
                content = "已放弃这次删除图片的请求。"
            elif command != IMAGE_DELETE_CONFIRMATION:
                kind = "image_delete_preview"
                content = pending["content"]
            else:
                try:
                    count_match = IMAGE_DELETE_COUNT.match(pending["content"])
                    if not count_match:
                        raise ValueError("请重新发起删除图片请求以核对文件范围。")
                    receipt = resolved_store.delete_iq_images(run_id, int(count_match.group(1)))
                except (OSError, ValueError) as error:
                    content = f"未能删除图片。{error}"
                else:
                    count = receipt["deleted"]
                    content = f"已删除 {count} 张图片。" if count else "该任务目前没有可删除的图片。"
                    if receipt["blocked_file"]:
                        content = f"已删除 {count} 张图片，还有 {receipt['remaining']} 张。文件 {receipt['blocked_file']} 无法删除。"
            resolved_store.add_chat_message(thread_id, "assistant", kind, content, run_id)
            return chat_state(thread_id)
        deletion_requested = IMAGE_DELETE_REQUEST.search(text)
        if deletion_requested:
            resolved_store.add_chat_message(thread_id, "user", "chat", text)
            if re.search(r"(?:别|不要|不用|不想|不能|取消)\s*(?:删除|删掉|删了|移除|清理)", text):
                resolved_store.add_chat_message(thread_id, "assistant", "info", "已放弃这次删除图片的请求。")
                return chat_state(thread_id)
            if re.search(r"第\s*[0-9一二三四五六七八九十]+\s*张|(?:一|单)张|只(?:删除|删|清理)|\.png\b", text, re.IGNORECASE):
                resolved_store.add_chat_message(
                    thread_id, "assistant", "info", "你指定了部分图片。聊天目前支持按绘图任务删除该任务生成的全部图片。",
                )
                return chat_state(thread_id)
            record = latest_chat_imaging_run(thread_id, completed_only=True)
            run_id = record["id"] if record else None
            kind = "info"
            if record is None:
                content = "这段对话里没有已完成的绘图任务。请在生成图片的那段对话中提出删除请求。"
            else:
                root = Path(record["run_dir"]) / "iq_images"
                files = sorted(path for path in iq_image_artifacts(record) if path.is_file())
                if files:
                    kind = "image_delete_preview"
                    names = "\n".join(f"- {path.relative_to(root).as_posix()}" for path in files[:5])
                    rest = f"\n另有 {len(files) - 5} 张同一任务的图片。" if len(files) > 5 else ""
                    content = (
                        f"找到这次绘图生成的 {len(files)} 张图片。\n目录：{root}\n{names}{rest}\n"
                        f"此操作只永久删除上述任务的图片。确定后请回复「{IMAGE_DELETE_CONFIRMATION}」。"
                    )
                else:
                    content = "最近一次已完成的绘图任务没有可删除的已登记 PNG。"
            resolved_store.add_chat_message(thread_id, "assistant", kind, content, run_id)
            return chat_state(thread_id)
        if re.search(r"星座|i\s*/?\s*q\s*图|图像预览|输出结果预览|生成了什么图", text, re.IGNORECASE) and re.search(
            r"怎么只有|为什么|怎么没|没(?:有|看到|生成)|只看到|在哪|在哪里|有吗|生成了什么|生成了哪", text,
        ):
            record = latest_chat_imaging_run(thread_id)
            if record:
                resolved_store.add_chat_message(thread_id, "user", "chat", text)
                resolved_store.add_chat_message(thread_id, "assistant", "info", imaging_result_answer(record), record["id"])
                return chat_state(thread_id)
        draft = resolved_store.get_thread_draft(thread_id)
        if draft is not None:
            edited = edit_imaging_channel(thread_id, draft, text)
            if edited is not None:
                return edited
        if not discussing and requests_all_sig53_modulations(text):
            return submit_sig53_batch(thread_id, text)
        sig53_requested = requests_sig53(text)
        asks_modulations = bool(MODULATION_QUERY.search(text))
        if not asks_modulations and MODULATION_FOLLOWUP.fullmatch(text):
            recent = resolved_store.list_chat_messages(thread_id, limit=6)
            # A short count question can refer to the immediately preceding topic,
            # including a reply produced by an older version of the chat handler.
            for message in reversed(recent):
                previous = message["content"]
                if "调制" in previous or requests_sig53(previous):
                    asks_modulations = True
                    break
                if not MODULATION_FOLLOWUP.fullmatch(previous.strip()):
                    break
        asks_inventory = sig53_requested and bool(re.search(
            r"多少|有哪些|几种|几条|概况|库存|容量|分布|清单|采样率|哪一版|数据版本|原始划分|是不是|有没有"
            r"|(?:是否|能否|能不能|是不是|有没有).{0,16}(?:调制|类别|种)|支持.{0,16}调制.{0,8}[吗？?]", text
        ))
        if asks_modulations or asks_inventory:
            inventory = sig53_inventory(resolved_settings.project_root)
            if "error" in inventory:
                content = f"Sig53：{inventory['error']}"
                resolved_store.add_chat_message(thread_id, "user", "chat", text)
                resolved_store.add_chat_message(thread_id, "assistant", "info", content)
                return chat_state(thread_id)
            else:
                include_classes = _sig53_inventory_requests_full_list(text)
                fallback = _sig53_inventory_fallback(inventory, include_classes=include_classes)
                if current_settings().model_configured:
                    return respond_to_conversation(
                        thread_id,
                        text,
                        verified_facts={
                            "local_sig53_inventory": _sig53_inventory_facts(
                                inventory, include_classes=include_classes,
                            )
                        },
                        fallback_reply=fallback,
                    )
                content = fallback
            resolved_store.add_chat_message(thread_id, "user", "chat", text)
            resolved_store.add_chat_message(thread_id, "assistant", "info", content)
            return chat_state(thread_id)
        if discussing:
            return respond_to_conversation(thread_id, text, failure_reference)
        pipeline_request = re.search(r"(?:计划|规划|跑|运行|执行|发起).{0,12}完整(?:流程|实验)|完整(?:流程|实验).{0,12}计划", text)
        sig53_task = sig53_requested and re.search(r"(?:生成|制定|建立|创建|发起|做|给出|安排|运行|跑|执行).{0,10}(?:计划|全流程|完整|实验)", text)
        if pipeline_request or sig53_task:
            preset = "formal" if re.search(r"\bformal\b|正式", text, re.IGNORECASE) else "smoke"
            try:
                draft = apply_message(
                    new_draft("signal_synthesis", text, resolved_settings.project_root),
                    text,
                )
            except ValueError as error:
                resolved_store.add_chat_message(thread_id, "user", "chat", text)
                resolved_store.add_chat_message(thread_id, "assistant", "info", str(error))
                return chat_state(thread_id)
            draft.update(
                pipeline_requested=True,
                pipeline_preset=preset,
                request=text,
            )
            question = next_question(draft, resolved_settings.project_root)
            if question:
                resolved_store.save_thread_draft(thread_id, draft)
                resolved_store.add_chat_message(thread_id, "user", "chat", text)
                resolved_store.add_chat_message(thread_id, "assistant", "question", question)
                return chat_state(thread_id)
            resolved_store.clear_thread_draft(thread_id)
            return submit_pipeline(
                SkillPlanRequest(thread_id=thread_id, params={"signal_synthesis": draft["params"]}),
                preset, None, text,
            )
        resolved_store.add_chat_message(thread_id, "user", "chat", text)

        if draft is not None and text.lower() in CANCEL_WORDS:
            resolved_store.clear_thread_draft(thread_id)
            resolved_store.add_chat_message(thread_id, "assistant", "info", "已取消当前技能配置。")
            return chat_state(thread_id)

        explicit_plan_run = bool(EXPLICIT_PLAN_RUN.fullmatch(command))
        if draft is not None and draft.get("run_id") and (command.lower() in CONFIRM_WORDS or explicit_plan_run):
            run_id = str(draft["run_id"])
            last = previous[0] if previous else {}
            confirms_plan = last.get("run_id") == run_id and (
                last.get("kind") == "plan" or bool(re.search(r"回复[“「]?.*(?:确认|继续|是)", last.get("content", "")))
            )
            if explicit_plan_run or confirms_plan:
                record = resolved_store.get_run(run_id)
                if record is None or record.get("status") != "planned":
                    resolved_store.add_chat_message(
                        thread_id, "assistant", "info", "这条计划已经执行过或已失效。可以重新描述你想做的任务。",
                    )
                    resolved_store.clear_thread_draft(thread_id)
                    return chat_state(thread_id)
                return execute_chat_plan(thread_id, record)

        active_settings = current_settings()
        directive = None
        model_warning = None
        reply_prefix = ""
        is_new = False
        before_params = copy.deepcopy(draft.get("params") or {}) if draft else {}

        scene_count_reply = (
            draft is not None
            and draft.get("skill") == "signal_synthesis"
            and draft.get("pending") == "scenes"
            and parse_scene_count_reply(text) is not None
        )
        skill_hint = detect_skill(text)
        imaging_request = (
            skill_hint == "iq_imaging"
            and parse_iq_representation(text) is not None
            and bool(re.search(r"生成|绘制|画|导出", text))
            and not re.search(r"怎么|如何|为什么|什么意思|什么区别", text)
        )
        imaging_channel_reply = (
            draft is not None and draft.get("skill") == "iq_imaging" and draft.get("pending") == "condition"
            and parse_iq_channel_reply(text) is not None
        )
        synthesis_channel_reply = (
            (skill_hint == "signal_synthesis" or (draft and draft.get("skill") == "signal_synthesis" and not skill_hint))
            and parse_synthesis_channels(text, before_params.get("dataset_conditions") or []) is not None
        )
        if active_settings.model_configured and not (scene_count_reply or imaging_request or imaging_channel_reply or synthesis_channel_reply):
            run_status = None
            if draft and draft.get("run_id"):
                existing_record = resolved_store.get_run(str(draft["run_id"]))
                run_status = existing_record.get("status") if existing_record else None
            try:
                history = with_failure_context(thread_id, resolved_store.list_chat_messages(thread_id), failure_reference)
                directive, notice = invoke_chat_model(
                    active_settings, lambda selected: interpret_dialogue(selected, draft, history, text, run_status),
                )
                if notice:
                    resolved_store.add_chat_message(thread_id, "assistant", "info", notice)
            except (ModelError, DialogueError) as error:
                model_warning = model_chat_issue(active_settings, error)

        if directive is not None:
            action = directive["action"]
            selected_skill = directive["skill"]
            reply_prefix = directive.get("reply") or ""
            if action == "explain":
                resolved_store.add_chat_message(thread_id, "assistant", "info", reply_prefix or "你想具体聊哪一部分？")
                return chat_state(thread_id)
            if action == "cancel":
                resolved_store.clear_thread_draft(thread_id)
                resolved_store.add_chat_message(
                    thread_id,
                    "assistant",
                    "info",
                    reply_prefix or "已取消当前技能配置。",
                )
                return chat_state(thread_id)
            if selected_skill in SKILL_IDS and (draft is None or selected_skill != draft.get("skill")):
                draft = draft_for_skill(selected_skill, text, resolved_settings.project_root)
                is_new = True
                before_params = {}
                resolved_store.save_thread_draft(thread_id, draft)
            if draft is None:
                resolved_store.add_chat_message(
                    thread_id,
                    "assistant",
                    "info",
                    reply_prefix or "请告诉我想用哪个技能：信号生成、IQ/星座图成像、指纹检测或结果报告。",
                )
                return chat_state(thread_id)
            updates = directive["set_params"]
            if draft["skill"] == "signal_synthesis":
                channels = parse_synthesis_channels(
                    text, list(draft.get("params", {}).get("dataset_conditions") or [])
                )
                if channels is not None:
                    updates = {**updates, "dataset_conditions": channels}
            if draft["skill"] == "fingerprint_detect" and (channels := parse_detection_channels(text)):
                updates = {**updates, "conditions": channels}
            if updates:
                try:
                    draft = merge_params(draft, updates)
                except DialogueError as error:
                    resolved_store.save_thread_draft(thread_id, draft)
                    resolved_store.add_chat_message(
                        thread_id,
                        "assistant",
                        "error",
                        _join_reply(reply_prefix, str(error)),
                    )
                    return chat_state(thread_id)
            if action == "execute" and not (
                (is_generate_intent(text) or EXPLICIT_PLAN_RUN.fullmatch(command)) and not HOLD_PLAN.search(text)
            ):
                resolved_store.add_chat_message(
                    thread_id, "assistant", "info", "计划还在。要开始时，可以说「执行当前计划」或去输出结果里确认。",
                )
                return chat_state(thread_id)
        else:
            skill = skill_hint
            if draft is None or (skill is not None and skill != draft.get("skill")):
                if skill is None:
                    info = model_warning or model_chat_issue(active_settings)
                    resolved_store.add_chat_message(thread_id, "assistant", "info", info)
                    return chat_state(thread_id)
                draft = new_draft(skill, text, resolved_settings.project_root)
                is_new = True
                resolved_store.save_thread_draft(thread_id, draft)
            assert draft is not None
            if model_warning:
                resolved_store.add_chat_message(thread_id, "assistant", "info", model_warning)

            before_params = copy.deepcopy(draft.get("params") or {})
            draft = apply_message(draft, text)
            if draft.get("cancelled"):
                resolved_store.clear_thread_draft(thread_id)
                resolved_store.add_chat_message(thread_id, "assistant", "info", "已取消当前技能配置。")
                return chat_state(thread_id)
            if draft.get("notice") == "signal_channels_needed":
                resolved_store.save_thread_draft(thread_id, draft)
                resolved_store.add_chat_message(
                    thread_id,
                    "assistant",
                    "question",
                    "要用哪些信道生成数据？可以指定 AWGN、Rayleigh 或任意 Rician K（dB），例如「只用 Rician K=15 dB」。",
                    draft.get("run_id"),
                )
                return chat_state(thread_id)

        assert draft is not None
        question = next_question(draft, resolved_settings.project_root)
        resolved_store.save_thread_draft(thread_id, draft)
        if draft.get("errors"):
            resolved_store.add_chat_message(
                thread_id,
                "assistant",
                "error",
                _join_reply(reply_prefix, question or "参数不合法。"),
            )
            return chat_state(thread_id)
        if question:
            resolved_store.add_chat_message(
                thread_id,
                "assistant",
                "question",
                _join_reply(reply_prefix, question),
            )
            return chat_state(thread_id)

        if draft.get("pipeline_requested"):
            preset = str(draft.get("pipeline_preset") or "smoke")
            request = str(draft.get("request") or text)
            params = {"signal_synthesis": draft["params"]}
            resolved_store.clear_thread_draft(thread_id)
            return submit_pipeline(
                SkillPlanRequest(thread_id=thread_id, params=params),
                preset,
                None,
                request,
                record_user=False,
            )

        changed = is_new or draft.get("params") != before_params
        if not changed and draft.get("run_id") and draft.get("plan"):
            existing = resolved_store.get_run(str(draft["run_id"]))
            if existing is not None and existing.get("status") == "planned":
                wants_execute = (is_generate_intent(text) or EXPLICIT_PLAN_RUN.fullmatch(command)) and not HOLD_PLAN.search(text)
                if wants_execute:
                    return execute_chat_plan(thread_id, existing)
                resolved_store.add_chat_message(
                    thread_id,
                    "assistant",
                    "info",
                    _join_reply(
                        reply_prefix,
                        "\n".join(
                            [
                                "这条消息没有改变任何参数，所以我没有新建计划。",
                                f"当前计划仍然有效：{existing['id']}",
                                "要继续就回复“是”或点击计划卡片的确认按钮；",
                                "要切换技能请直接说“星座图”“指纹检测”或“生成报告”。",
                            ]
                        ),
                    ),
                    existing["id"],
                )
                return chat_state(thread_id)

        provisional = resolved_store.create_run(
            draft_summary(draft),
            {
                "mode": "pending",
                "steps": [],
                "executable": False,
                "notes": ["skill planning in progress"],
            },
        )
        plan = build_plan_from_draft(
            draft,
            resolved_settings.project_root,
            Path(provisional["run_dir"]),
            thread_id,
        )
        record = resolved_store.update_plan(provisional["id"], plan)
        assert record is not None
        resolved_store.name_thread_for_skill(thread_id, get_skill(draft["skill"]).label)
        draft["plan"] = plan
        draft["run_id"] = record["id"]
        resolved_store.save_thread_draft(thread_id, draft)
        plan_prefix = "" if directive is not None and directive.get("action") == "execute" else reply_prefix
        content = _join_reply(plan_prefix, f"{draft_summary(draft)}\n\n{plan_message(record)}")
        resolved_store.add_chat_message(
            thread_id,
            "assistant",
            "plan" if plan.get("executable") else "error",
            content,
            record["id"],
        )
        return chat_state(thread_id)

    @app.get("/api/runs")
    def list_runs(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        return {"runs": [_with_messages(run) for run in resolved_store.list_runs(limit=limit)]}

    @app.post("/api/runs", status_code=201)
    def create_run(payload: CreateRunRequest) -> dict[str, Any]:
        provisional = resolved_store.create_run(
            payload.request,
            {
                "mode": "pending",
                "steps": [],
                "executable": False,
                "notes": ["planning in progress"],
            },
        )
        plan = build_plan(
            payload.request,
            resolved_settings.project_root,
            Path(provisional["run_dir"]),
            settings=current_settings(),
        )
        return _with_messages(resolved_store.update_plan(provisional["id"], plan))

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        record = resolved_store.get_run(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        return _with_messages(record)

    @app.delete("/api/runs/{run_id}")
    def delete_run(run_id: str, payload: DeleteRunRequest) -> dict[str, Any]:
        if not payload.confirmation or payload.run_id != run_id:
            raise HTTPException(status_code=400, detail="删除需要明确确认，且任务 ID 必须一致。")
        try:
            receipt = resolved_store.delete_run(run_id)
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except OSError as error:
            raise HTTPException(
                status_code=409, detail="文件删除未完成，任务记录已保留；请检查文件是否被占用后重试。"
            ) from error
        if receipt is None:
            raise HTTPException(status_code=404, detail="run not found")
        return receipt

    @app.get("/api/runs/{run_id}/evidence")
    def get_evidence(run_id: str) -> dict[str, Any]:
        record = resolved_store.get_run(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        manifest_path = Path(record["run_dir"]) / "agent_manifest.json"
        if not manifest_path.is_file():
            return {"run_id": run_id, "manifest": None, "summary": None}
        summary_path = Path(record["run_dir"]) / "execution_summary.md"
        return {
            "run_id": run_id,
            "manifest": json.loads(manifest_path.read_text(encoding="utf-8")),
            "summary": summary_path.read_text(encoding="utf-8") if summary_path.is_file() else None,
        }

    @app.get("/api/runs/{run_id}/images/{image_path:path}")
    def get_run_image(run_id: str, image_path: str) -> FileResponse:
        record = resolved_store.get_run(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        normalized = image_path.replace("\\", "/")
        if not normalized.lower().endswith(".png"):
            raise HTTPException(status_code=404, detail="image not found")
        if not (normalized.startswith("iq_images/") or normalized.startswith("report/")):
            raise HTTPException(status_code=404, detail="image not found")
        root = Path(record["run_dir"]).resolve()
        candidate = (root / normalized).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file():
            raise HTTPException(status_code=404, detail="image not found")
        return FileResponse(
            candidate,
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.post("/api/runs/{run_id}/execute")
    def execute_run(run_id: str, payload: ExecuteRunRequest) -> dict[str, Any]:
        record = resolved_store.get_run(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        if not payload.confirmation:
            raise HTTPException(status_code=400, detail="explicit confirmation is required")
        if record["status"] != "planned":
            raise HTTPException(status_code=409, detail=f"run is not planned: {record['status']}")
        plan = record["plan"]
        if plan.get("plan_hash") != payload.plan_hash:
            raise HTTPException(status_code=409, detail="plan hash does not match")
        if not plan.get("executable"):
            raise HTTPException(
                status_code=409,
                detail={"blocked": True, "blockers": plan.get("blockers", [])},
            )
        risk = plan.get("risk", {})
        if risk.get("high_cost") and not payload.high_cost_confirmation:
            raise HTTPException(
                status_code=428,
                detail={
                    "requires_high_cost_confirmation": True,
                    "preset": plan.get("preset"),
                    "config": plan.get("config", {}),
                    "risk": risk,
                },
            )
        launch_run(run_id, plan)
        return {"run_id": run_id, "status": "running"}

    @app.get("/api/runs/{run_id}/events")
    async def stream_events(run_id: str, request: Request) -> StreamingResponse:
        if resolved_store.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail="run not found")

        async def event_stream() -> AsyncIterator[str]:
            last_event_id = 0
            while True:
                events = resolved_store.events_after(run_id, last_event_id)
                for event in events:
                    last_event_id = int(event["id"])
                    payload = json.dumps(event, ensure_ascii=False)
                    yield f"id: {last_event_id}\nevent: log\ndata: {payload}\n\n"
                if await request.is_disconnected():
                    break
                yield ": keep-alive\n\n"
                await asyncio.sleep(10)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app
