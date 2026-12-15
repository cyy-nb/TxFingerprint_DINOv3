from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chat import build_messages, plan_message, result_message, result_view
from .execution import execute_plan, interrupt_running_runs
from .filesystem import checked_tree
from .llm_dialogue import (
    SKILL_IDS,
    DialogueError,
    draft_for_skill,
    interpret_dialogue,
    merge_params,
)
from .model_client import ModelError, test_model
from .model_settings import ModelConfigError, ModelConfigStore
from .planning import build_plan, signal_pool_blockers
from .pipeline_draft import build_pipeline_from_params, normalize_pipeline_params
from .settings import Settings
from .skills_catalog import catalog_payload, get_skill, skill_brief, validate_params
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
)
from .state import RUN_ID_PATTERN, RunStore
from .tools import ToolRegistry


class CreateRunRequest(BaseModel):
    request: str = Field(min_length=1, max_length=4000)


class ExecuteRunRequest(BaseModel):
    confirmation: bool = False
    high_cost_confirmation: bool = False
    plan_hash: str = Field(min_length=64, max_length=64)


class ChatRequest(BaseModel):
    thread_id: str = Field(default="main", min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=4000)


class DeleteRunRequest(BaseModel):
    confirmation: bool = False
    run_id: str = Field(min_length=1, max_length=64)


class SkillPlanRequest(BaseModel):
    thread_id: str = Field(default="main", min_length=1, max_length=64)
    preset: str = Field(default="smoke", max_length=20)
    params: dict[str, Any] = Field(default_factory=dict)
    input_mode: Literal["auto", "manual"] | None = None
    output_parent: str | None = Field(default=None, max_length=4096)


class ModelSettingsRequest(BaseModel):
    base_url: str = Field(default="", max_length=1000)
    model_name: str = Field(default="", max_length=300)
    api_key: str = Field(default="", max_length=2000)
    keep_key: bool = True


def _with_messages(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    enriched = dict(record)
    enriched["messages"] = build_messages(record)
    if record.get("status") in {"completed", "failed"}:
        enriched["result_view"] = result_view(record)
    return enriched


def _signal_channel_notice() -> str:
    return "\n".join(
        [
            "信号生成技能固定同时生成 5 个信道：",
            "awgn、rayleigh、rician_k0、rician_k6、rician_k12。",
            "这是数据 contract 的一部分，不能只保留莱斯信道。",
            "",
            "如果你只想选择莱斯信道，请改用：",
            "- 回复“星座图”：我继续确认 rician_k0 / k6 / k12，并只导出该信道图像。",
            "- 回复“指纹检测”：我继续确认具体 K，并只训练/检测该信道。",
            "",
            "当前信号计划参数没有改动。要沿用当前计划，回复“是”或点击计划卡片执行。",
        ]
    )


def _join_reply(reply: str, detail: str) -> str:
    reply = reply.strip()
    detail = detail.strip()
    if reply and detail:
        return f"{reply}\n\n{detail}"
    return reply or detail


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

    def chat_state(thread_id: str) -> dict[str, Any]:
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
                message["content"] = result_message(record)
        return {
            "thread_id": thread_id,
            "draft": resolved_store.get_thread_draft(thread_id),
            "messages": messages,
            "runs": runs,
        }

    def current_settings() -> Settings:
        return model_store.effective(resolved_settings)

    def launch_run(run_id: str, plan: dict[str, Any]) -> None:
        blockers = signal_pool_blockers(plan.get("steps") or [])
        if blockers:
            raise HTTPException(status_code=409, detail={"blocked": True, "blockers": blockers})
        record = resolved_store.get_run(run_id)
        if record and record.get("output_parent"):
            parent = Path(record["output_parent"])
            run_dir = Path(record["run_dir"])
            try:
                if parent.resolve(strict=True) != parent or not run_dir.is_dir():
                    raise ValueError("自选保存位置已变更或任务目录已被移除。")
                checked_tree(run_dir, parent)
            except (OSError, ValueError) as error:
                raise HTTPException(status_code=409, detail=f"保存位置不可用：{error}") from error
        if not resolved_store.mark_running(run_id):
            raise HTTPException(status_code=409, detail="run could not enter running state")
        thread_id = plan.get("chat_thread_id")
        if thread_id:
            resolved_store.add_chat_message(
                thread_id,
                "assistant",
                "progress",
                "已确认，开始执行。进度和日志会持续更新，完成后再给你结果。",
                run_id,
            )

        def background() -> None:
            try:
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
    def get_model_settings() -> dict[str, Any]:
        return model_store.public(resolved_settings)

    @app.post("/api/model")
    def save_model_settings(payload: ModelSettingsRequest) -> dict[str, Any]:
        try:
            model_store.save(
                base_url=payload.base_url,
                model_name=payload.model_name,
                api_key=payload.api_key,
                keep_key=payload.keep_key,
            )
        except ModelConfigError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return model_store.public(resolved_settings)

    @app.post("/api/model/test")
    def test_model_settings(payload: ModelSettingsRequest) -> dict[str, Any]:
        active = current_settings()
        base_url = payload.base_url.strip() or active.model_base_url
        model_name = payload.model_name.strip() or active.model_name
        if payload.api_key.strip():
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
    def clear_model_settings() -> dict[str, Any]:
        model_store.clear()
        return model_store.public(resolved_settings)

    @app.get("/api/tools")
    def list_tools() -> dict[str, Any]:
        return {"tools": tools.list()}

    @app.get("/api/skills")
    def list_skills() -> dict[str, Any]:
        return {
            "skills": catalog_payload(
                latest_data=latest_dataset(resolved_settings.project_root),
                latest_result=latest_result(resolved_settings.project_root),
            )
        }

    @app.post("/api/skills/{skill_id}/plan")
    def plan_skill(skill_id: str, payload: SkillPlanRequest) -> dict[str, Any]:
        if skill_id not in SKILL_IDS | {"pipeline"}:
            raise HTTPException(status_code=404, detail=f"unknown skill: {skill_id}")
        thread_id = payload.thread_id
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
            try:
                stages = normalize_pipeline_params(payload.params, preset)
            except DialogueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
            record = create_panel_run(f"完整流程：{preset}")
            plan = build_pipeline_from_params(
                resolved_settings.project_root, Path(record["run_dir"]), preset, stages, thread_id
            )
            updated = resolved_store.update_plan(record["id"], plan)
            assert updated is not None
            resolved_store.clear_thread_draft(thread_id)
            resolved_store.add_chat_message(thread_id, "user", "chat", f"使用「完整流程」：{preset}", updated["id"])
            resolved_store.add_chat_message(
                thread_id,
                "assistant",
                "plan" if plan["executable"] else "error",
                plan_message(updated),
                updated["id"],
            )
            return chat_state(thread_id)
        spec = get_skill(skill_id)
        draft = new_draft(skill_id, f"使用「{spec.label}」技能", resolved_settings.project_root)
        draft["preset"] = preset
        params = _clean_skill_params(payload.params)
        input_spec = {
            "iq_imaging": ("data", Path("dataset.h5"), "信号数据集"),
            "fingerprint_detect": ("data", Path("dataset.h5"), "信号数据集"),
            "report": ("result", Path("result/all_channels.json"), "检测结果 JSON"),
        }.get(skill_id)
        if input_spec and payload.input_mode == "auto":
            key, artifact_path, label = input_spec
            path = resolved_store.latest_completed_artifact(artifact_path)
            if path is None:
                raise HTTPException(
                    status_code=400, detail=f"找不到可用的历史{label}，请先运行上游技能或手动填写路径。"
                )
            params[key] = str(path)
        elif input_spec and payload.input_mode == "manual":
            key, _, label = input_spec
            value = params.get(key)
            if not isinstance(value, str) or not (path_text := value.strip('"').strip()):
                raise HTTPException(status_code=400, detail=f"请填写{label}的路径。")
            try:
                params[key] = str((resolved_settings.project_root / path_text).resolve())
            except (OSError, ValueError) as error:
                raise HTTPException(status_code=400, detail=f"无效的{label}路径：{error}") from error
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
        draft["plan"] = plan
        draft["run_id"] = updated["id"]
        resolved_store.save_thread_draft(thread_id, draft)
        content = f"{draft_summary(draft)}\n\n{plan_message(updated)}"
        resolved_store.add_chat_message(
            thread_id,
            "assistant",
            "plan" if plan.get("executable") else "error",
            content,
            updated["id"],
        )
        return chat_state(thread_id)

    @app.get("/api/chat/{thread_id}")
    def get_chat(thread_id: str) -> dict[str, Any]:
        return chat_state(thread_id)

    @app.post("/api/chat")
    def chat(payload: ChatRequest) -> dict[str, Any]:
        thread_id = payload.thread_id
        text = payload.message.strip()
        resolved_store.add_chat_message(thread_id, "user", "chat", text)
        draft = resolved_store.get_thread_draft(thread_id)

        if draft is not None and text.lower() in CANCEL_WORDS:
            resolved_store.clear_thread_draft(thread_id)
            resolved_store.add_chat_message(thread_id, "assistant", "info", "已取消当前技能配置。")
            return chat_state(thread_id)

        if draft is not None and draft.get("run_id") and text.lower() in CONFIRM_WORDS:
            record = resolved_store.get_run(str(draft["run_id"]))
            if record is None or record.get("status") != "planned":
                resolved_store.add_chat_message(
                    thread_id,
                    "assistant",
                    "error",
                    "这条计划已经执行过或已失效。请重新描述需求，我会再生成一份新计划。",
                )
                resolved_store.clear_thread_draft(thread_id)
                return chat_state(thread_id)
            plan = record.get("plan") or {}
            if not plan.get("executable"):
                resolved_store.add_chat_message(
                    thread_id,
                    "assistant",
                    "error",
                    "这份计划当前不可执行，请先处理计划中的阻止项。",
                    record["id"],
                )
                return chat_state(thread_id)
            if (plan.get("risk") or {}).get("high_cost"):
                resolved_store.add_chat_message(
                    thread_id,
                    "assistant",
                    "question",
                    "这是高成本运行。请在计划卡片里勾选高成本确认，再点击执行按钮。",
                    record["id"],
                )
                return chat_state(thread_id)
            launch_run(record["id"], plan)
            return chat_state(thread_id)

        active_settings = current_settings()
        directive = None
        model_warning = None
        reply_prefix = ""
        force_execute = False
        is_new = False
        before_params = copy.deepcopy(draft.get("params") or {}) if draft else {}

        if active_settings.model_configured:
            run_status = None
            if draft and draft.get("run_id"):
                existing_record = resolved_store.get_run(str(draft["run_id"]))
                run_status = existing_record.get("status") if existing_record else None
            try:
                directive = interpret_dialogue(
                    active_settings,
                    draft,
                    resolved_store.list_chat_messages(thread_id),
                    text,
                    run_status,
                )
            except (ModelError, DialogueError) as error:
                model_warning = f"模型调用失败，已回退到本地规则：{error}"

        if directive is not None:
            action = directive["action"]
            selected_skill = directive["skill"]
            reply_prefix = directive.get("reply") or ""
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
                resolved_store.add_chat_message(thread_id, "assistant", "brief", skill_brief(selected_skill))
            if draft is None:
                resolved_store.add_chat_message(
                    thread_id,
                    "assistant",
                    "info",
                    reply_prefix or "请告诉我想用哪个技能：信号生成、IQ/星座图成像、指纹检测或结果报告。",
                )
                return chat_state(thread_id)
            if action == "explain":
                resolved_store.save_thread_draft(thread_id, draft)
                resolved_store.add_chat_message(
                    thread_id,
                    "assistant",
                    "info",
                    reply_prefix or "请继续说明你的需求。",
                )
                return chat_state(thread_id)
            if directive["set_params"]:
                try:
                    draft = merge_params(draft, directive["set_params"])
                except DialogueError as error:
                    resolved_store.save_thread_draft(thread_id, draft)
                    resolved_store.add_chat_message(
                        thread_id,
                        "assistant",
                        "error",
                        _join_reply(reply_prefix, str(error)),
                    )
                    return chat_state(thread_id)
            force_execute = action == "execute"
        else:
            if model_warning:
                resolved_store.add_chat_message(thread_id, "assistant", "info", model_warning)
            skill = detect_skill(text)
            if draft is None or (skill is not None and skill != draft.get("skill")):
                if skill is None:
                    resolved_store.add_chat_message(
                        thread_id,
                        "assistant",
                        "error",
                        "\n".join(
                            [
                                "我可以单独运行这四个技能：信号生成、IQ/星座图成像、指纹检测、结果报告。",
                                "例如直接说：生成 500 个信号；生成星座图；用莱斯信道做检测；生成报告。",
                            ]
                        ),
                    )
                    return chat_state(thread_id)
                draft = new_draft(skill, text, resolved_settings.project_root)
                is_new = True
                resolved_store.save_thread_draft(thread_id, draft)
                resolved_store.add_chat_message(
                    thread_id,
                    "assistant",
                    "brief",
                    skill_brief(skill),
                )
            assert draft is not None

            before_params = copy.deepcopy(draft.get("params") or {})
            draft = apply_message(draft, text)
            if draft.get("cancelled"):
                resolved_store.clear_thread_draft(thread_id)
                resolved_store.add_chat_message(thread_id, "assistant", "info", "已取消当前技能配置。")
                return chat_state(thread_id)
            if draft.get("notice") == "signal_channels_fixed":
                resolved_store.save_thread_draft(thread_id, draft)
                resolved_store.add_chat_message(
                    thread_id,
                    "assistant",
                    "question",
                    _signal_channel_notice(),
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

        changed = is_new or draft.get("params") != before_params
        if not changed and draft.get("run_id") and draft.get("plan"):
            existing = resolved_store.get_run(str(draft["run_id"]))
            if existing is not None and existing.get("status") == "planned":
                wants_execute = force_execute or is_generate_intent(text)
                if wants_execute:
                    plan = existing.get("plan") or {}
                    if not plan.get("executable"):
                        resolved_store.add_chat_message(
                            thread_id,
                            "assistant",
                            "error",
                            "这份计划当前不可执行，请先处理计划中的阻止项。",
                            existing["id"],
                        )
                        return chat_state(thread_id)
                    if (plan.get("risk") or {}).get("high_cost"):
                        resolved_store.add_chat_message(
                            thread_id,
                            "assistant",
                            "question",
                            "这是高成本运行。请在计划卡片里勾选高成本确认，再点击执行按钮。",
                            existing["id"],
                        )
                        return chat_state(thread_id)
                    launch_run(existing["id"], plan)
                    return chat_state(thread_id)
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
