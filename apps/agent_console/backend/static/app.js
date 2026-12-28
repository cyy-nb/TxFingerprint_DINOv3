const WORKSPACE_SELECTION_KEY = "txfp-workspace-selection";
const DRAFT_KEY_PREFIX = "txfp-thread-draft:";
const DEFAULT_CHAT_HINT = "聊聊你的问题，或描述你想做的实验…";
const CHAT_EXAMPLE_PREFIX = "例如：";
const CHAT_REPLY_HINTS = {
  scenes: "例如：30 个",
  profile_mode: "例如：沿用默认指纹强度",
  impairments: "例如：phase_noise_deg=3",
  representation: "例如：星座图",
  condition: "例如：AWGN",
  conditions: "例如：AWGN 和 Rayleigh",
  data: "粘贴 dataset.h5 的完整路径",
  report_confirm: "回复「是」，或粘贴其他结果文件路径",
};
const CHAT_SKILL_HINTS = {
  signal_synthesis: "例如：生成 30 个 QPSK 信号",
  iq_imaging: "例如：用最近的数据画 AWGN 星座图",
  fingerprint_detect: "例如：用已有数据做 AWGN 指纹检测",
  report: "例如：用最近的检测结果生成报告",
};

const state = {
  messages: [],
  runsById: {},
  pollTimer: null,
  sending: false,
  sendingThreads: new Set(),
  pendingChatMessages: new Map(),
  skillsById: {},
  selectedSkillId: null,
  selectedRunId: null,
  chatSignature: null,
  chatReadVersion: 0,
  chatHint: DEFAULT_CHAT_HINT,
  outputRenderVersion: 0,
  deleteTargetId: null,
  deletingRunId: null,
  pipelinePreset: "smoke",
  defaultOutputRoot: "",
  threadId: null,
  threads: [],
  projects: [],
  selectedProjectId: null,
  expandedProjectIds: new Set(),
  workspaceBusy: false,
  workspaceRequestVersion: 0,
  viewVersion: 0,
  draftsByThread: {},
  restoringDraft: false,
  workspaceDialogAction: null,
  moveThreadId: null,
};

const elements = {
  healthBadge: document.querySelector("#health-badge"),
  modelBadge: document.querySelector("#model-badge"),
  modelButton: document.querySelector("#model-button"),
  modelDialog: document.querySelector("#model-dialog"),
  modelForm: document.querySelector("#model-form"),
  modelBaseUrl: document.querySelector("#model-base-url"),
  modelProvider: document.querySelector("#model-provider"),
  modelProviderHelp: document.querySelector("#model-provider-help"),
  modelSelect: document.querySelector("#model-select"),
  modelName: document.querySelector("#model-name"),
  modelApiKey: document.querySelector("#model-api-key"),
  modelKeepKey: document.querySelector("#model-keep-key"),
  modelStatus: document.querySelector("#model-status"),
  modelTest: document.querySelector("#model-test"),
  modelSave: document.querySelector("#model-save"),
  modelClear: document.querySelector("#model-clear"),
  modelClose: document.querySelector("#model-close"),
  toolCount: document.querySelector("#tool-count"),
  refreshButton: document.querySelector("#refresh-button"),
  newTaskButton: document.querySelector("#new-task-button"),
  manualControls: document.querySelector("#manual-controls"),
  dialogueLog: document.querySelector("#dialogue-log"),
  chatModelLabel: document.querySelector("#chat-model-label"),
  modelWarmupStatus: document.querySelector("#model-warmup-status"),
  chatForm: document.querySelector("#chat-form"),
  chatMode: document.querySelector("#chat-mode"),
  chatMessage: document.querySelector("#chat-message"),
  chatHintFill: document.querySelector("#chat-hint-fill"),
  chatSend: document.querySelector("#chat-send"),
  chatFeedback: document.querySelector("#chat-feedback"),
  chatExamples: document.querySelector("#chat-examples"),
  newChatButton: document.querySelector("#new-chat-button"),
  newProjectButton: document.querySelector("#new-project-button"),
  workspaceSearch: document.querySelector("#workspace-search"),
  projectList: document.querySelector("#project-list"),
  threadList: document.querySelector("#thread-list"),
  projectContext: document.querySelector("#project-context"),
  currentProjectLabel: document.querySelector("#current-project-label"),
  currentThreadTitle: document.querySelector("#current-thread-title"),
  threadSummary: document.querySelector("#thread-summary"),
  workspaceNotice: document.querySelector("#workspace-notice"),
  connectionNotice: document.querySelector("#connection-notice"),
  workspaceDialog: document.querySelector("#workspace-dialog"),
  workspaceForm: document.querySelector("#workspace-form"),
  workspaceDialogTitle: document.querySelector("#workspace-dialog-title"),
  workspaceDialogDescription: document.querySelector("#workspace-dialog-description"),
  workspaceNameLabel: document.querySelector("#workspace-name-label"),
  workspaceName: document.querySelector("#workspace-name"),
  workspaceFormError: document.querySelector("#workspace-form-error"),
  workspaceFormCancel: document.querySelector("#workspace-form-cancel"),
  workspaceFormSubmit: document.querySelector("#workspace-form-submit"),
  moveThreadDialog: document.querySelector("#move-thread-dialog"),
  moveThreadForm: document.querySelector("#move-thread-form"),
  moveThreadDescription: document.querySelector("#move-thread-description"),
  moveThreadProject: document.querySelector("#move-thread-project"),
  moveThreadError: document.querySelector("#move-thread-error"),
  moveThreadCancel: document.querySelector("#move-thread-cancel"),
  moveThreadSubmit: document.querySelector("#move-thread-submit"),
  historyNotice: document.querySelector("#history-notice"),
  deleteDialog: document.querySelector("#delete-dialog"),
  deleteForm: document.querySelector("#delete-form"),
  deleteTaskName: document.querySelector("#delete-task-name"),
  deleteTaskPath: document.querySelector("#delete-task-path"),
  deleteError: document.querySelector("#delete-error"),
  deleteCancel: document.querySelector("#delete-cancel"),
  deleteSubmit: document.querySelector("#delete-submit"),
  outputSubtitle: document.querySelector("#output-subtitle"),
  outputStatus: document.querySelector("#output-status"),
  chatLog: document.querySelector("#chat-log"),
  skillSelector: document.querySelector("#skill-selector"),
  skillEmpty: document.querySelector("#skill-empty"),
  agentControls: document.querySelector("#agent-controls"),
  paramPanel: document.querySelector("#param-panel"),
  paramTitle: document.querySelector("#param-title"),
  paramSummary: document.querySelector("#param-summary"),
  skillForm: document.querySelector("#skill-form"),
  skillPreset: document.querySelector("#skill-preset"),
  outputMode: document.querySelector("#output-mode"),
  outputPath: document.querySelector("#output-path"),
  outputPathField: document.querySelector("#output-path-field"),
  outputModeHelp: document.querySelector("#output-mode-help"),
  outputFileHelp: document.querySelector("#output-file-help"),
  paramFields: document.querySelector("#param-fields"),
  paramErrors: document.querySelector("#param-errors"),
  skillSubmit: document.querySelector("#skill-submit"),
  skillReset: document.querySelector("#skill-reset"),
  fixedRulesList: document.querySelector("#fixed-rules-list"),
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = body.detail;
    const message =
      typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : `request failed: ${response.status}`;
    const error = new Error(message);
    error.status = response.status;
    error.detail = detail;
    throw error;
  }
  return response.json();
}

function setBadge(element, text, kind) {
  element.textContent = text;
  element.className = `badge ${kind}`;
}

function statusKind(status) {
  if (status === "completed") return "good";
  if (status === "failed" || status === "error") return "error";
  if (status === "planned" || status === "running") return "warning";
  return "neutral";
}

function formatTime(value) {
  if (!value) return "-";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function formatChatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function formatBytes(value) {
  if (typeof value !== "number") return "-";
  if (value < 1024) return `${value} B`;
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KiB`;
  if (value < 1024 ** 3) return `${(value / 1024 ** 2).toFixed(1)} MiB`;
  return `${(value / 1024 ** 3).toFixed(2)} GiB`;
}

function metaItem(term, value, title = "") {
  const wrapper = document.createElement("div");
  const dt = document.createElement("dt");
  dt.textContent = term;
  const dd = document.createElement("dd");
  dd.textContent = value || "-";
  if (title) dd.title = title;
  wrapper.append(dt, dd);
  return wrapper;
}

function buildNotice(kind, title, lines) {
  const box = document.createElement("div");
  box.className = `notice ${kind}`;
  const heading = document.createElement("strong");
  heading.textContent = title;
  box.append(heading);
  if (lines.length) {
    const list = document.createElement("ul");
    for (const line of lines) {
      const item = document.createElement("li");
      item.textContent = line;
      list.append(item);
    }
    box.append(list);
  }
  return box;
}

function buildTable(headers, rows) {
  const table = document.createElement("table");
  table.className = "evidence-table";
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const header of headers) {
    const th = document.createElement("th");
    th.textContent = header;
    headRow.append(th);
  }
  thead.append(headRow);
  const tbody = document.createElement("tbody");
  for (const row of rows) {
    const tr = document.createElement("tr");
    if (row.className) tr.className = row.className;
    for (const cell of row.cells) {
      const td = document.createElement("td");
      td.textContent = cell;
      tr.append(td);
    }
    tbody.append(tr);
  }
  table.append(thead, tbody);
  return table;
}

function chatTag(message, run) {
  if (message.role !== "assistant") return null;
  const tag = document.createElement("span");
  tag.className = `chat-tag ${message.kind || "info"}`;
  if (message.kind === "plan") {
    const status = run?.status;
    tag.textContent =
      status === "planned" ? (run?.plan?.executable ? "计划待确认" : "计划被阻止") : "执行计划";
  } else if (message.kind === "progress") {
    tag.textContent = "执行中";
  } else if (message.kind === "complete") {
    tag.textContent = "工程完成";
  } else if (message.kind === "question") {
    tag.textContent = "待确认";
  } else if (message.kind === "image_delete_preview") {
    tag.textContent = "确认删除图片";
  } else if (message.kind === "brief") {
    tag.textContent = "技能说明";
  } else if (message.kind === "failure_notice") {
    tag.textContent = "任务失败";
  } else if (message.kind === "diagnostic") {
    tag.textContent = "失败诊断";
  } else if (message.kind === "failure_explanation_cloud") {
    tag.textContent = "云端模型分析";
  } else if (message.kind === "failure_explanation_local") {
    tag.textContent = "本地模型分析";
  } else if (message.kind === "failure_explanation_evidence") {
    tag.textContent = "本地证据说明";
  } else if (message.kind === "failure_explanation") {
    tag.textContent = "失败分析";
  } else if (message.kind === "info") {
    tag.textContent = "提示";
  } else {
    tag.textContent = "需要处理";
  }
  return tag;
}

function copyPathButton(path, label) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "ghost result-copy";
  button.textContent = label;
  button.title = path;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(path);
      button.textContent = "已复制";
    } catch {
      window.prompt("请复制此路径：", path);
    }
  });
  return button;
}

function appendResultImages(bubble, result) {
  if (!result.images?.length) return;
  const section = document.createElement("section");
  section.className = "result-preview-section";
  const heading = document.createElement("h4");
  heading.textContent = "图像预览";
  section.append(heading);

  const grid = document.createElement("div");
  grid.className = "result-preview-grid";
  for (const image of result.images) {
    const figure = document.createElement("figure");
    figure.className = "result-preview";
    const link = document.createElement("a");
    link.href = image.url;
    link.target = "_blank";
    link.rel = "noopener";
    const preview = document.createElement("img");
    preview.src = image.url;
    preview.alt = image.label || image.relative_path;
    preview.loading = "lazy";
    link.append(preview);
    const caption = document.createElement("figcaption");
    const filename = image.relative_path.split("/").pop();
    caption.textContent = image.label ? `${image.label} · ${filename}` : filename;
    figure.append(link, caption);
    grid.append(figure);
  }
  section.append(grid);

  if (result.image_total > result.images.length) {
    const note = document.createElement("p");
    note.className = "result-preview-note";
    note.textContent =
      `共 ${result.image_total} 张图，当前预览 ${result.images.length} 张。展开详情可查看全部文件。`;
    section.append(note);
  }
  bubble.append(section);
}

function appendDetectionMetrics(container, detection) {
  if (!detection?.rows?.length || !detection?.columns?.length) return;

  const section = document.createElement("section");
  section.className = "detection-metrics";

  const legend = document.createElement("p");
  legend.className = "detection-legend";
  legend.textContent = "每个单元格自上而下：AUC / 检测率 / 虚警率";
  section.append(legend);

  const scroller = document.createElement("div");
  scroller.className = "detection-table-wrap";
  const table = document.createElement("table");
  table.className = "detection-table";

  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  const channelHead = document.createElement("th");
  channelHead.textContent = "信道";
  headRow.append(channelHead);
  for (const column of detection.columns) {
    const th = document.createElement("th");
    th.textContent = column.label;
    headRow.append(th);
  }
  thead.append(headRow);

  const tbody = document.createElement("tbody");
  for (const row of detection.rows) {
    const tr = document.createElement("tr");
    const channel = document.createElement("th");
    channel.scope = "row";
    channel.textContent = row.label;
    tr.append(channel);
    for (const cell of row.cells) {
      const td = document.createElement("td");
      td.title =
        `AUC ${cell.auc.toFixed(3)} · 检测率 ${(cell.pd * 100).toFixed(1)}% · ` +
        `虚警率 ${(cell.pfa * 100).toFixed(1)}%`;
      for (const value of [
        `${cell.auc.toFixed(3)} /`,
        `${(cell.pd * 100).toFixed(1)}% /`,
        `${(cell.pfa * 100).toFixed(1)}%`,
      ]) {
        const line = document.createElement("span");
        line.textContent = value;
        td.append(line);
      }
      tr.append(td);
    }
    tbody.append(tr);
  }

  table.append(thead, tbody);
  scroller.append(table);
  section.append(scroller);
  container.append(section);
}

function appendResultDetails(bubble, result) {
  const actions = document.createElement("div");
  actions.className = "result-actions";
  actions.append(copyPathButton(result.run_dir, "复制保存目录"));
  bubble.append(actions);

  const details = document.createElement("details");
  details.className = "result-details";
  const summary = document.createElement("summary");
  summary.textContent = `查看文件与运行详情（${result.artifacts.length} 个文件）`;
  details.append(summary);
  const files = document.createElement("ul");
  files.className = "result-files";
  for (const artifact of result.artifacts) {
    const item = document.createElement("li");
    const path = document.createElement("code");
    path.textContent = artifact.relative_path;
    path.title = artifact.path;
    const size = document.createElement("span");
    size.className = "muted small";
    size.textContent = artifact.exists ? artifact.size : "文件缺失";
    item.append(path, size, copyPathButton(artifact.path, "复制完整路径"));
    files.append(item);
  }
  details.append(files);
  for (const check of result.contracts || []) {
    const line = document.createElement("p");
    line.className = "result-check";
    line.textContent = `${check.label}：${check.passed ? "通过" : "失败"}`;
    details.append(line);
  }
  const failureReason = result.failure_diagnostic?.reason || result.failure?.message;
  if (failureReason) {
    const reason = document.createElement("p");
    reason.className = "result-failure";
    reason.textContent = `关键报错：${failureReason}`;
    details.append(reason);
  }
  for (const [label, path] of [
    ["证据清单", result.manifest_path],
    ["执行摘要", result.summary_path],
    ["失败日志", result.failure?.log],
  ]) {
    if (!path) continue;
    const line = document.createElement("div");
    line.className = "result-evidence";
    const text = document.createElement("span");
    text.textContent = `${label}：${path}`;
    line.append(text, copyPathButton(path, "复制路径"));
    details.append(line);
  }
  const note = document.createElement("p");
  note.className = "muted small";
  note.textContent = `工程状态：${result.status}；科学结论：${result.scientific_status || "not_assessed"}`;
  details.append(note);
  bubble.append(details);
}

function appendFailureEvidence(bubble, evidence) {
  const actions = document.createElement("div");
  actions.className = "result-actions";
  const task = document.createElement("button");
  task.type = "button";
  task.className = "ghost result-copy";
  task.textContent = "查看失败任务";
  task.addEventListener("click", () => selectRun(evidence.run_id));
  actions.append(task);
  if (evidence.log_path) actions.append(copyPathButton(evidence.log_path, "复制日志路径"));
  bubble.append(actions);
  if (evidence.excerpt) {
    const details = document.createElement("details");
    details.className = "result-details";
    const summary = document.createElement("summary");
    summary.textContent = "查看关键日志";
    const log = document.createElement("pre");
    log.className = "code-block failure-log";
    log.textContent = evidence.excerpt;
    details.append(summary, log);
    bubble.append(details);
  }
}

function createChatMessage(message, run) {
  const hasResult =
    message.role === "assistant" && ["complete", "error"].includes(message.kind) && Boolean(run?.result_view);
  const row = document.createElement("div");
  row.className = `chat-row ${message.role}`;

  const avatar = document.createElement("div");
  avatar.className = `chat-avatar ${message.role}`;
  avatar.textContent = message.role === "user" ? "你" : "A";

  const wrap = document.createElement("div");
  wrap.className = "chat-bubble-wrap";
  if (hasResult) wrap.classList.add("result");

  const bubble = document.createElement("div");
  bubble.className = `bubble ${message.role} ${message.kind || "info"}`;
  const tag = chatTag(message, run);
  if (tag) bubble.append(tag);
  const text = document.createElement("div");
  text.className = "bubble-text";
  text.textContent = message.content;
  if (message.role === "assistant" && ["plan", "question"].includes(message.kind)) {
    const profile = state.skillsById.signal_synthesis?.parameters?.find(({ key }) => key === "profile_mode");
    const label = profile?.choice_labels?.nominal;
    if (label) {
      text.textContent = message.content
        .replaceAll("沿用 qpsk_nominal_v1", label)
        .replaceAll("指纹强度模式（profile_mode）：nominal", `指纹强度模式（profile_mode）：${label}`);
    }
  }
  if (hasResult && run?.result_view) {
    text.classList.add("result-summary");
    text.replaceChildren();
    const lines = message.content.split("\n");
    let skipDetectionFallback = false;
    for (const [index, line] of lines.entries()) {
      if (!line) continue;
      if (line === "检测指标（AUC / 检测率 / 虚警率）" || line === "检测指标（按信道宏平均）") {
        const heading = document.createElement("h4");
        heading.textContent = line;
        text.append(heading);
        appendDetectionMetrics(text, run.result_view.detection_metrics);
        skipDetectionFallback = Boolean(run.result_view.detection_metrics);
        continue;
      }
      if (skipDetectionFallback) {
        if (line !== "主要产物" && line !== "保存位置") continue;
        skipDetectionFallback = false;
      }
      const heading = ["主要产物", "保存位置"].includes(line);
      const element = document.createElement(index === 0 ? "h3" : heading ? "h4" : "p");
      element.textContent = line;
      if (index === 1) element.className = "result-overview";
      if (line === run.result_view.run_dir) element.className = "result-location";
      text.append(element);
    }
  }
  bubble.append(text);
  if (hasResult && run?.result_view) {
    appendResultImages(bubble, run.result_view);
    appendResultDetails(bubble, run.result_view);
  }
  if (message.failureEvidence) appendFailureEvidence(bubble, message.failureEvidence);

  const meta = document.createElement("div");
  meta.className = "chat-meta";
  meta.textContent = formatChatTime(message.created_at);
  wrap.append(bubble, meta);

  if (message.role === "user") {
    row.append(wrap, avatar);
  } else {
    row.append(avatar, wrap);
  }
  return { row, bubble };
}

function appendApprovalControls(bubble, run) {
  if (!run) return;
  const plan = run.plan || {};
  if (run.status !== "planned" || !plan.executable) return;

  const highCost = plan.preset === "formal" || Boolean(plan.risk?.high_cost);
  const requiresConfirmation = runRequiresConfirmation(run);
  const box = document.createElement("div");
  box.className = "chat-approval";
  box.addEventListener("click", (event) => event.stopPropagation());

  let highCostInput = null;
  if (highCost) {
    const risk = plan.risk || {};
    const highLabel = document.createElement("label");
    highLabel.className = "checkbox-row";
    highCostInput = document.createElement("input");
    highCostInput.type = "checkbox";
    const highText = document.createElement("span");
    const workload = [];
    if (risk.scenes != null) workload.push(`${risk.scenes} 个场景`);
    if (risk.conditions?.length) workload.push(`${risk.conditions.length} 个信道`);
    if (risk.training_reused) {
      workload.push("复用正式 3000 样本模型");
    } else if (risk.epochs != null) {
      workload.push(`${risk.epochs} 轮训练`);
    }
    highText.textContent = workload.length
      ? `我确认这是高成本运行（${workload.join(" / ")}）`
      : "我确认这是高成本运行";
    highLabel.append(highCostInput, highText);
    box.append(highLabel);
  }

  let confirmInput = null;
  if (requiresConfirmation) {
    const confirmLabel = document.createElement("label");
    confirmLabel.className = "checkbox-row";
    confirmInput = document.createElement("input");
    confirmInput.type = "checkbox";
    const confirmText = document.createElement("span");
    confirmText.textContent = "我已核对参数、命令和运行目录";
    confirmLabel.append(confirmInput, confirmText);
    box.append(confirmLabel);
  }

  const button = document.createElement("button");
  button.type = "button";
  button.textContent = highCost ? "二次确认并执行" : requiresConfirmation ? "确认并执行" : "执行";

  const refreshButton = () => {
    button.disabled = Boolean(confirmInput && !confirmInput.checked) || Boolean(highCost && !highCostInput?.checked);
  };
  if (confirmInput) confirmInput.addEventListener("change", refreshButton);
  if (highCostInput) highCostInput.addEventListener("change", refreshButton);
  refreshButton();
  button.addEventListener("click", () => executeRun(run, Boolean(highCostInput?.checked)));

  const note = document.createElement("p");
  note.className = "muted small";
  note.textContent = `将真实执行 ${plan.steps?.length || 0} 条命令；日志写入 ${run.run_dir}`;

  box.append(button, note);
  bubble.append(box);
}

const RUN_STAGE_LABELS = {
  pipeline: "完整流程",
  signal_synthesis: "信号生成",
  iq_imaging: "IQ/星座图成像",
  fingerprint_detect: "指纹检测",
  report: "结果报告",
};

function runLabel(run) {
  if (!run) return "未选择任务";
  if (run.plan?.sig53_batch) return run.request;
  if (run.plan?.mode === "pipeline") return RUN_STAGE_LABELS.pipeline;
  const stage = run.plan?.stage;
  if (stage && RUN_STAGE_LABELS[stage]) return RUN_STAGE_LABELS[stage];
  return String(run.request || "实验任务").split("\n")[0] || "实验任务";
}

function runStatusLabel(status) {
  if (status === "planned") return "待确认";
  if (status === "running") return "执行中";
  if (status === "completed") return "已完成";
  if (status === "failed" || status === "error") return "失败";
  return status || "未知";
}

function formatHistoryTime(value) {
  if (!value) return "-";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString([], {
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
      });
}

function sortedRuns(runs = state.runsById) {
  return Object.values(runs).sort((left, right) => {
    return String(left.created_at || "").localeCompare(String(right.created_at || "")) ||
      left.id.localeCompare(right.id);
  });
}

function ensureSelectedRun(runs = state.runsById) {
  if (state.selectedRunId && runs[state.selectedRunId]) return;
  state.selectedRunId = sortedRuns(runs).at(-1)?.id || null;
}

function latestRunIdFromMessages(messages = []) {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index]?.run_id) return messages[index].run_id;
  }
  return null;
}

function emptyOutput(title, detail, container = elements.chatLog) {
  const empty = document.createElement("div");
  empty.className = "chat-empty output-empty";
  const mark = document.createElement("span");
  mark.className = "output-empty-mark";
  mark.setAttribute("aria-hidden", "true");
  mark.textContent = "TX";
  const heading = document.createElement("p");
  heading.textContent = title;
  const note = document.createElement("p");
  note.className = "muted";
  note.textContent = detail;
  empty.append(mark, heading, note);
  container.append(empty);
}

function updateTaskDeletionControls() {
  const busy = Object.values(state.runsById).some((run) => ["running", "draft"].includes(run.status));
  for (const button of elements.chatLog.querySelectorAll(".conversation-task-delete")) {
    button.disabled = busy || Boolean(state.deletingRunId);
    button.title = busy ? "有任务正在规划或执行，请结束后再删除" : "永久删除任务记录和该任务全部数据";
  }
}

function openDeleteDialog(run) {
  if (state.deletingRunId) return;
  state.deleteTargetId = run.id;
  elements.deleteTaskName.textContent = `${runLabel(run)} · ${run.id}`;
  elements.deleteTaskPath.textContent = run.run_dir;
  elements.deleteError.hidden = true;
  elements.deleteDialog.showModal();
}

async function deleteTask(event) {
  event.preventDefault();
  const runId = state.deleteTargetId;
  if (!runId || state.deletingRunId || !elements.deleteDialog.open) return;
  state.deletingRunId = runId;
  elements.deleteSubmit.disabled = true;
  elements.deleteSubmit.textContent = "正在删除…";
  elements.deleteCancel.disabled = true;
  elements.deleteError.hidden = true;
  updateTaskDeletionControls();
  try {
    const receipt = await api(`/api/runs/${encodeURIComponent(runId)}`, {
      method: "DELETE",
      body: JSON.stringify({ confirmation: true, run_id: runId }),
    });
    delete state.runsById[runId];
    state.messages = state.messages.filter((message) => message.run_id !== runId);
    state.chatHint = DEFAULT_CHAT_HINT;
    elements.deleteDialog.close();
    elements.historyNotice.textContent = `已删除该任务及 ${receipt.deleted_files} 个文件（${formatBytes(receipt.deleted_bytes)}）。`;
    elements.historyNotice.hidden = false;
    renderThread();
    await loadChat().catch((error) => localEvent("warning", `删除已完成，刷新失败：${error.message}`));
  } catch (error) {
    elements.deleteError.textContent = `未完成删除：${error.message}`;
    elements.deleteError.hidden = false;
  } finally {
    state.deletingRunId = null;
    elements.deleteSubmit.textContent = "确认删除";
    elements.deleteCancel.disabled = false;
    elements.deleteSubmit.disabled = false;
    updateTaskDeletionControls();
  }
}

function renderOutput(focusRunId = null) {
  const ordered = sortedRuns();
  const threadId = state.threadId || "";
  const version = state.viewVersion;
  const renderVersion = ++state.outputRenderVersion;
  const sameThread = Boolean(threadId && elements.chatLog.dataset.threadId === threadId);
  const previousScrollTop = elements.chatLog.scrollTop;
  const previousScrollHeight = elements.chatLog.scrollHeight;
  const previousClientHeight = elements.chatLog.clientHeight;
  const wasAtBottom =
    previousScrollHeight - previousClientHeight - previousScrollTop <= 24;
  elements.chatLog.replaceChildren();
  if (!ordered.length) {
    elements.chatLog.dataset.threadId = "";
    elements.chatLog.scrollTop = 0;
    setBadge(elements.outputStatus, "暂无任务", "neutral");
    elements.outputSubtitle.textContent = "本聊天的计划、进度和结果按时间显示在这里。";
    elements.outputSubtitle.title = "";
    emptyOutput("本聊天还没有任务", "描述要做的实验，Agent 准备好计划后会显示在这里。");
    return;
  }

  const activeRun = ordered.find((run) => ["running", "draft"].includes(run.status)) || ordered.at(-1);
  setBadge(elements.outputStatus, runStatusLabel(activeRun.status), statusKind(activeRun.status));
  elements.outputSubtitle.textContent = `本聊天共 ${ordered.length} 个任务，计划和结果按时间保留；向上滚动查看之前的结果。`;
  elements.outputSubtitle.title = "";

  let focusSection = null;
  for (const run of ordered) {
    const section = document.createElement("section");
    section.className = "conversation-task";
    section.dataset.runId = run.id;
    section.setAttribute("aria-label", `${runLabel(run)} ${run.id}`);
    const header = document.createElement("header");
    header.className = "conversation-task-header";
    const heading = document.createElement("div");
    heading.className = "conversation-task-heading";
    const title = document.createElement("h3");
    title.textContent = runLabel(run);
    const meta = document.createElement("span");
    meta.className = "conversation-task-meta";
    meta.textContent = `${formatHistoryTime(run.created_at)} · ${run.id}`;
    meta.title = run.run_dir || "";
    heading.append(title, meta);
    const status = document.createElement("span");
    status.className = `history-status ${statusKind(run.status)}`;
    status.textContent = runStatusLabel(run.status);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "ghost conversation-task-delete";
    remove.textContent = "删除任务";
    remove.setAttribute("aria-label", `删除任务 ${runLabel(run)} ${run.id}`);
    remove.addEventListener("click", () => openDeleteDialog(run));
    header.append(heading, status, remove);
    section.append(header);
    const savedPlan = run.status === "planned"
      ? state.messages.findLast((message) => message.run_id === run.id && message.kind === "plan") : null;
    const messages = Array.isArray(run.messages)
      ? run.messages
      : state.messages.filter((message) => message.run_id === run.id);
    const planDetails = run.plan?.sig53_batch && run.status === "planned" ? document.createElement("details") : null;
    if (planDetails) {
      const summary = document.createElement("summary");
      summary.textContent = run.plan.executable ? "查看配置与执行确认" : "查看预检阻塞原因";
      planDetails.append(summary);
      section.append(planDetails);
    }
    for (const message of messages) {
      const { row, bubble } = createChatMessage(message.kind === "plan" && savedPlan ? savedPlan : message, run);
      if (message.role === "assistant" && message.kind === "plan") {
        appendApprovalControls(bubble, run);
      }
      (planDetails || section).append(row);
    }
    if (!messages.length) emptyOutput("这个任务还没有输出", "计划生成或执行完成后，内容会显示在这里。", section);
    elements.chatLog.append(section);
    if (run.id === focusRunId) focusSection = section;
  }
  updateTaskDeletionControls();
  elements.chatLog.dataset.threadId = threadId;
  window.requestAnimationFrame(() => {
    if (state.viewVersion !== version || state.outputRenderVersion !== renderVersion || state.threadId !== threadId) return;
    if (focusSection) {
      elements.chatLog.scrollTop = focusSection.getBoundingClientRect().top -
        elements.chatLog.getBoundingClientRect().top + elements.chatLog.scrollTop;
    } else if (!sameThread || wasAtBottom) {
      elements.chatLog.scrollTop = elements.chatLog.scrollHeight;
    } else {
      elements.chatLog.scrollTop = Math.min(previousScrollTop,
        Math.max(0, elements.chatLog.scrollHeight - elements.chatLog.clientHeight));
    }
  });
}

function renderThread(focusRunId = null) {
  ensureSelectedRun();
  renderDialogue();
  renderOutput(focusRunId);
}

function renderDialogue(follow = false) {
  syncChatComposer();
  const log = elements.dialogueLog;
  const messages = state.messages.flatMap((message) => {
    const run = state.runsById[message.run_id];
    const evidence = run?.result_view?.failure_diagnostic;
    if (message.kind === "diagnostic") return [{ ...message, failureEvidence: evidence }];
    if (message.kind === "error" && evidence) {
      const exit = evidence.exit_code == null ? "" : `（退出码 ${evidence.exit_code}）`;
      return [{
        ...message, kind: "failure_notice", failureEvidence: evidence,
        content: `${evidence.stage}失败${exit}。\n${evidence.reason}`,
      }];
    }
    if (message.role === "user" || !message.run_id || message.kind?.startsWith("failure_explanation") ||
        ["question", "info", "image_delete_preview"].includes(message.kind)) return [message];
    if (message.kind === "plan") {
      if (state.runsById[message.run_id]?.plan?.sig53_batch) return [];
      return [{ ...message, kind: "info", content: "计划已生成，可以在「输出结果」查看。" }];
    }
    return [];
  });
  const pending = state.pendingChatMessages.get(state.threadId);
  if (pending && !state.messages.some((message) =>
    message.id > pending.afterMessageId && message.role === "user" && message.content === pending.content
  )) {
    messages.push({ role: "user", kind: "chat", content: pending.content });
  }
  const signature = JSON.stringify([state.threadId, messages]);
  if (signature !== state.dialogueSignature) {
    const followLatest = follow || log.dataset.threadId !== state.threadId ||
      log.scrollHeight - log.clientHeight - log.scrollTop <= 24;
    const scrollTop = log.scrollTop;
    log.replaceChildren();
    log.dataset.threadId = state.threadId || "";
    state.dialogueSignature = signature;
    if (!messages.length) {
      emptyOutput("想聊什么？", "可以讨论问题、解读结果，或描述你想做的实验。", log);
    } else {
      for (const message of messages) log.append(createChatMessage(message).row);
    }
    log.scrollTop = followLatest ? log.scrollHeight : scrollTop;
  } else if (follow) {
    log.scrollTop = log.scrollHeight;
  }
}

function renderPlan(run) {
  const plan = run.plan || {};
  const risk = plan.risk || {};
  const executable = Boolean(plan.executable);

  setBadge(elements.planExecutable, executable ? "executable" : "blocked", executable ? "good" : "error");
  const intent = plan.intent || {};
  const intentLabel = intent.skill
    ? `skill: ${intent.skill}`
    : `${intent.planner || "-"} · ${Math.round((intent.confidence ?? 0) * 100)}%`;
  elements.planMeta.replaceChildren(
    metaItem("模式", plan.mode || "-"),
    metaItem("阶段", plan.stage || "pipeline"),
    metaItem("preset", plan.preset || "-"),
    metaItem("scenes", plan.config?.scenes ?? "-"),
    metaItem("planner", intentLabel, intent.reason || ""),
    metaItem(
      "计划哈希",
      plan.plan_hash ? `${plan.plan_hash.slice(0, 20)}…` : "-",
      plan.plan_hash || "",
    ),
    metaItem("运行目录", plan.run_root || run.run_dir || "-"),
    metaItem("高成本", risk.high_cost ? "是" : "否", risk.level || ""),
  );

  elements.blockerList.replaceChildren();
  if (plan.blockers?.length) {
    elements.blockerList.append(buildNotice("error", "计划被阻止", plan.blockers));
  }

  elements.riskBox.replaceChildren();
  if (risk.high_cost) {
    const lines = [
      `scenes: ${risk.scenes ?? "-"}`,
      `conditions: ${(risk.conditions || []).join(", ") || "-"}`,
      risk.training_reused ? "model: 复用正式 3000 样本模型（仅评估）" : `epochs: ${risk.epochs ?? "-"}`,
      `token cache: 约 ${risk.token_cache_estimate_gib ?? "-"} GiB`,
    ];
    elements.riskBox.append(buildNotice("warning", "高成本配置", lines));
  }

  if (plan.profile) {
    elements.riskBox.append(
      buildNotice("neutral", "自定义指纹 profile", [
        `profile_id: ${plan.profile.profile_id}`,
        `sha256: ${plan.profile.profile_sha256}`,
        `执行确认后才写入: ${plan.profile.path}`,
      ]),
    );
  }

  elements.stepList.replaceChildren();
  if (!plan.steps?.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "没有可执行步骤。";
    elements.stepList.append(empty);
  } else {
    for (const [index, step] of plan.steps.entries()) {
      const card = document.createElement("article");
      card.className = "step-card";

      const head = document.createElement("div");
      head.className = "step-head";

      const number = document.createElement("span");
      number.className = "step-index";
      number.textContent = String(step.order ?? index + 1).padStart(2, "0");

      const titleWrap = document.createElement("div");
      titleWrap.className = "step-title";
      const title = document.createElement("strong");
      title.textContent = step.step_id;
      const skill = document.createElement("span");
      skill.className = "badge neutral";
      skill.textContent = step.skill || "-";
      titleWrap.append(title, skill);

      const reason = document.createElement("span");
      reason.className = "badge neutral";
      reason.textContent = step.reason || "step";
      head.append(number, titleWrap, reason);

      const command = document.createElement("code");
      command.className = "command";
      command.textContent = Array.isArray(step.command) ? step.command.join(" ") : String(step.command || "");
      card.append(head, command);
      elements.stepList.append(card);
    }
  }

  elements.skippedList.replaceChildren();
  if (plan.skipped?.length) {
    const lines = plan.skipped.map((item) => `${item.step_id}: ${item.reason}`);
    elements.skippedList.append(buildNotice("neutral", "自动跳过（契约已验证）", lines));
  }
}

function renderDetails(run, preserveEvents = false) {
  if (!run) {
    elements.detailTitle.textContent = "未选择运行";
    setBadge(elements.detailStatus, "idle", "neutral");
    elements.metaMode.textContent = "-";
    elements.metaCreated.textContent = "-";
    elements.metaDir.textContent = "-";
    elements.planMeta.replaceChildren();
    elements.blockerList.replaceChildren();
    elements.riskBox.replaceChildren();
    elements.skippedList.replaceChildren();
    elements.stepList.replaceChildren();
    elements.evidenceView.replaceChildren();
    if (!preserveEvents) elements.eventLog.replaceChildren();
    return;
  }
  elements.detailTitle.textContent = run.id;
  setBadge(elements.detailStatus, run.status, statusKind(run.status));
  elements.metaMode.textContent = `${run.mode}${run.plan?.stage ? ` / ${run.plan.stage}` : ""}`;
  elements.metaCreated.textContent = formatTime(run.created_at);
  elements.metaDir.textContent = run.run_dir;
  renderPlan(run);
  if (!preserveEvents) elements.eventLog.replaceChildren();
}

function appendEvent(event) {
  const row = document.createElement("div");
  row.className = `event event-${event.level || "info"}`;

  const time = document.createElement("span");
  time.className = "event-time";
  time.textContent = formatTime(event.created_at);

  const message = document.createElement("span");
  message.textContent = event.message;

  row.append(time, message);
  elements.eventLog.append(row);
  elements.eventLog.scrollTop = elements.eventLog.scrollHeight;
}

function localEvent(level, message) {
  const logger = level === "error" ? console.error : level === "warning" ? console.warn : console.info;
  logger(`[agent-console] ${message}`);
}

function renderEvidence(data) {
  const manifest = data.manifest;
  elements.evidenceView.replaceChildren();
  if (!manifest) {
    setBadge(elements.scientificBadge, "not assessed", "neutral");
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "尚无 agent_manifest.json；执行完成后自动出现。";
    elements.evidenceView.append(empty);
    return;
  }

  setBadge(
    elements.scientificBadge,
    String(manifest.scientific_status || "not_assessed").replaceAll("_", " "),
    "neutral",
  );

  const head = document.createElement("div");
  head.className = "evidence-head";
  const status = document.createElement("span");
  setBadge(status, manifest.status, statusKind(manifest.status));
  const scientific = document.createElement("span");
  scientific.className = "badge neutral";
  scientific.textContent = `scientific: ${manifest.scientific_status || "not_assessed"}`;
  head.append(status, scientific);
  elements.evidenceView.append(head);

  const meta = document.createElement("dl");
  meta.className = "meta-grid plan-meta";
  meta.append(
    metaItem("开始", formatTime(manifest.started_at)),
    metaItem("结束", formatTime(manifest.finished_at)),
    metaItem("plan hash", manifest.plan_hash ? `${manifest.plan_hash.slice(0, 20)}…` : "-", manifest.plan_hash || ""),
    metaItem("manifest", manifest.manifest_path || "-"),
    metaItem("summary", manifest.summary_path || "-"),
  );
  elements.evidenceView.append(meta);

  if (manifest.failure) {
    const failure = manifest.failure;
    elements.evidenceView.append(
      buildNotice("error", "执行失败", [
        `step: ${failure.step_id}`,
        `exit: ${failure.exit_code}`,
        `message: ${failure.message}`,
        `log: ${failure.log}`,
      ]),
    );
  }

  const stepRows = (manifest.steps || []).map((step) => ({
    className: step.exit_code === 0 ? "" : "row-error",
    cells: [
      String(step.order),
      step.step_id,
      step.skill,
      String(step.exit_code),
      String(step.duration_seconds),
      step.log,
    ],
  }));
  if (stepRows.length) {
    elements.evidenceView.append(buildTable(["#", "step", "skill", "exit", "秒", "日志"], stepRows));
  }

  const contractRows = Object.entries(manifest.contract_checks || {}).map(([step, passed]) => ({
    className: passed ? "" : "row-error",
    cells: [step, passed ? "passed" : "failed"],
  }));
  if (contractRows.length) {
    const heading = document.createElement("h4");
    heading.textContent = "Contract 结果";
    elements.evidenceView.append(heading, buildTable(["check", "结果"], contractRows));
  }

  const artifactRows = Object.values(manifest.artifacts || {})
    .sort((left, right) => String(left.path).localeCompare(String(right.path)))
    .map((artifact) => ({
      className: artifact.exists ? "" : "row-error",
      cells: [
        artifact.path,
        artifact.exists ? "yes" : "no",
        formatBytes(artifact.size_bytes),
        artifact.sha256 ? `${artifact.sha256.slice(0, 16)}…` : "-",
      ],
    }));
  if (artifactRows.length) {
    const heading = document.createElement("h4");
    heading.textContent = "产物";
    elements.evidenceView.append(heading, buildTable(["path", "存在", "大小", "sha256"], artifactRows));
  }

  if (data.summary) {
    const details = document.createElement("details");
    details.className = "summary-block";
    const summary = document.createElement("summary");
    summary.textContent = "execution_summary.md";
    const pre = document.createElement("pre");
    pre.className = "code-block";
    pre.textContent = data.summary;
    details.append(summary, pre);
    elements.evidenceView.append(details);
  }
}

async function loadEvidence(runId) {
  if (!runId) return;
  try {
    const data = await api(`/api/runs/${encodeURIComponent(runId)}/evidence`);
    renderEvidence(data);
  } catch (error) {
    localEvent("error", `读取证据失败: ${error.message}`);
  }
}

function stopPolling() {
  if (state.pollTimer) {
    window.clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function startPolling() {
  if (state.pollTimer) return;
  state.pollTimer = window.setInterval(async () => {
    if (state.polling || workspaceLocked()) return;
    state.polling = true;
    try {
      await Promise.all([loadWorkspace(), loadChat()]);
    } catch (error) {
      elements.connectionNotice.textContent = `连接暂时中断，将自动重试：${error.message}`;
      elements.connectionNotice.hidden = false;
    } finally {
      state.polling = false;
    }
  }, 4000);
}

function closeEvents() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
}

function connectEvents(run) {
  if (!run || run.status !== "running") {
    closeEvents();
    return;
  }
  if (state.eventSource?.runId === run.id) return;
  closeEvents();
  const source = new EventSource(`/api/runs/${encodeURIComponent(run.id)}/events`);
  source.runId = run.id;
  state.eventSource = source;
  source.addEventListener("log", (event) => {
    let parsed;
    try {
      parsed = JSON.parse(event.data);
    } catch {
      return;
    }
    localEvent(parsed.level || "info", parsed.message);
    if (String(parsed.message || "").startsWith("RUN ")) {
      window.setTimeout(() => loadChat(), 300);
    }
  });
  source.onerror = () => {
    localEvent("warning", "事件流断开；后端可能已停止，浏览器会自动重连。");
  };
}

function latestRun(runs) {
  return Object.values(runs).sort(
    (left, right) =>
      String(left.created_at).localeCompare(String(right.created_at)) || left.id.localeCompare(right.id),
  ).at(-1);
}

async function selectRun(runId, scrollIntoView = true) {
  if (!state.runsById[runId] || workspaceLocked()) return;
  state.selectedRunId = runId;
  renderThread(scrollIntoView ? runId : null);
  saveThreadDraft();
  connectEvents(state.runsById[runId]);
}

function applyChatState(data, preferredRunId = null) {
  if (data.thread_id !== state.threadId) return;
  const messages = data.messages || [];
  const runsById = data.runs || {};
  const chatHint = getChatHint(data.draft, messages, runsById);
  const focusRunId = preferredRunId && !state.runsById[preferredRunId] && runsById[preferredRunId]?.status === "planned"
    ? preferredRunId : null;
  if (preferredRunId && runsById[preferredRunId]) {
    state.selectedRunId = preferredRunId;
  }
  const signature = JSON.stringify({
    messages,
    runs: runsById,
    selectedRunId: state.selectedRunId,
    chatHint,
  });
  state.messages = messages;
  state.runsById = runsById;
  state.chatHint = chatHint;
  if (signature === state.chatSignature) return;
  state.chatSignature = signature;
  renderThread(focusRunId);
  connectEvents(state.runsById[state.selectedRunId]);
}

async function loadChat(preferredRunId = null) {
  const threadId = state.threadId;
  const version = state.viewVersion;
  const readVersion = ++state.chatReadVersion;
  if (!threadId) return;
  const data = await api(`/api/chat/${encodeURIComponent(threadId)}`);
  if (threadId !== state.threadId || version !== state.viewVersion || readVersion !== state.chatReadVersion) return;
  applyChatState(data, preferredRunId);
  elements.connectionNotice.hidden = true;
}

async function executeRun(run, highCostConfirmed) {
  const threadId = state.threadId;
  if (workspaceLocked() || !threadId || sendingInThread(threadId) || run.status !== "planned") return;
  const plan = run.plan || {};
  if (!plan.executable) return;
  if (plan.risk?.high_cost && !highCostConfirmed) return;

  const requiresConfirmation = runRequiresConfirmation(run);
  const confirmed = !requiresConfirmation || window.confirm(
    `将真实执行 ${plan.steps?.length || 0} 条命令。\n\n` +
      `preset: ${plan.preset}\n` +
      `run root: ${plan.run_root}\n` +
      `plan hash: ${plan.plan_hash}\n\n确认执行？`,
  );
  if (!confirmed) return;

  setSkillSending(true, threadId);
  try {
    await api(`/api/runs/${encodeURIComponent(run.id)}/execute`, {
      method: "POST",
      body: JSON.stringify({
        confirmation: true,
        high_cost_confirmation: Boolean(highCostConfirmed),
        plan_hash: plan.plan_hash,
      }),
    });
    if (threadId === state.threadId) {
      localEvent("info", "执行请求已接受，后台开始运行。");
      await loadChat();
    }
  } catch (error) {
    if (threadId === state.threadId) localEvent("error", `执行被拒绝或启动失败: ${error.message}`);
    window.alert(`执行未启动：${error.message}`);
  } finally {
    setSkillSending(false, threadId);
  }
}

function setModelStatus(message, kind = "") {
  elements.modelStatus.textContent = message;
  elements.modelStatus.className = `model-status ${kind}`.trim();
}

function setModelBusy(busy) {
  [elements.modelProvider, elements.modelSelect, elements.modelSave, elements.modelTest, elements.modelClear,
    elements.modelBaseUrl, elements.modelName].forEach(element => { element.disabled = busy; });
  const local = elements.modelProvider.value === "local";
  elements.modelApiKey.disabled = busy || local;
  elements.modelKeepKey.disabled = busy || local;
}

function updateModelBadge(data) {
  const modelKey = data?.configured ? JSON.stringify([data.provider, data.base_url, data.model_name]) : null;
  if (state.activeModelKey !== modelKey) {
    state.activeModelKey = modelKey;
    state.modelWarmupRequest = null;
    elements.modelWarmupStatus.hidden = true;
  }
  if (data?.configured) {
    const label = `${data.provider === "local" ? "本地模型" : "云端模型"} · ${data.model_name}`;
    setBadge(elements.modelBadge, label, "good");
    elements.chatModelLabel.textContent = label;
  } else {
    setBadge(elements.modelBadge, "model off", "neutral");
    elements.chatModelLabel.textContent = "当前使用规则解析，可在模型设置中切换模型。";
  }
}

async function preloadLocalModel(model) {
  if (model.provider !== "local" || !model.configured || state.modelWarmupRequest) return;
  const status = elements.modelWarmupStatus;
  status.textContent = "正在后台预加载本地模型…";
  status.hidden = false;
  const request = api("/api/model/warmup", { method: "POST" });
  state.modelWarmupRequest = request;
  try {
    await request;
    if (state.modelWarmupRequest === request) status.hidden = true;
  } catch {
    if (state.modelWarmupRequest === request) status.textContent = "本地模型预加载未完成，发送消息时会重试。";
  } finally {
    if (state.modelWarmupRequest === request) state.modelWarmupRequest = null;
  }
}

function modelPayload() {
  return {
    provider: elements.modelProvider.value,
    base_url: elements.modelBaseUrl.value.trim(),
    model_name: elements.modelName.value.trim(),
    api_key: elements.modelApiKey.value.trim(),
    keep_key: elements.modelKeepKey.checked,
  };
}

async function loadModelSettings(showStatus = true, provider = null) {
  const data = await api(`/api/model${provider ? `?provider=${provider}` : ""}`);
  elements.modelProvider.value = data.provider;
  const local = data.provider === "local";
  elements.modelApiKey.disabled = local;
  elements.modelKeepKey.disabled = local;
  elements.modelProviderHelp.textContent = local
    ? "本地 Ollama 无需 Key。打开页面时会后台预加载，空闲 10 分钟后释放。实验开始前也会自动释放显存。"
    : "云端地址、模型名和 Key 独立保留；不会发送给本地 Ollama。";
  elements.modelBaseUrl.value = data.base_url || "";
  elements.modelName.value = data.model_name || "";
  elements.modelApiKey.value = "";
  elements.modelApiKey.placeholder = data.api_key_configured
    ? "已保存，留空保持不变"
    : "本地模型可留空";
  elements.modelKeepKey.checked = true;
  if (data.provider === data.active_provider) updateModelBadge(data);
  if (showStatus) {
    setModelStatus(
      data.configured ? `${data.provider === data.active_provider ? "正在使用" : "待切换"}：${data.model_name}` : "尚未配置模型，技能对话会使用本地规则。",
      data.configured ? "good" : "",
    );
  }
  return data;
}

async function refreshHealth() {
  const health = await api("/api/health");
  state.defaultOutputRoot = health.runs_root;
  const execution = health.execution_enabled ? "execution enabled" : "execution disabled";
  setBadge(
    elements.healthBadge,
    `${execution} · planner ${health.intent_planner}`,
    health.execution_enabled ? "good" : "warning",
  );
  const model = health.model_configured ? `model: ${health.model_name}` : "model: off";
  elements.toolCount.textContent = `${health.tool_count} tools · ${execution} · ${model}`;
  return health;
}

async function openModelDialog() {
  try {
    await loadModelSettings(true);
  } catch (error) {
    setModelStatus(`读取配置失败：${error.message}`, "error");
  }
  if (!elements.modelDialog.open) elements.modelDialog.showModal();
  elements.modelBaseUrl.focus();
}

async function saveModelSettings(event) {
  event.preventDefault();
  setModelBusy(true);
  setModelStatus("保存中…");
  try {
    const data = await api("/api/model", {
      method: "POST",
      body: JSON.stringify(modelPayload()),
    });
    updateModelBadge(data);
    void preloadLocalModel(data);
    elements.modelApiKey.value = "";
    elements.modelApiKey.placeholder = data.api_key_configured
      ? "已保存，留空保持不变"
      : "本地模型可留空";
    setModelStatus("配置已保存。建议点击“测试连接”确认模型可用。", "good");
    await refreshHealth();
  } catch (error) {
    setModelStatus(`保存失败：${error.message}`, "error");
  } finally {
    setModelBusy(false);
  }
}

async function testModelConnection() {
  setModelBusy(true);
  setModelStatus(elements.modelProvider.value === "local"
    ? "正在测试本地连接（首次或缓存过期后需加载；连续调用会复用缓存）…"
    : "正在测试模型连接…");
  try {
    const data = await api("/api/model/test", {
      method: "POST",
      body: JSON.stringify(modelPayload()),
    });
    setModelStatus(`连接成功：${data.message}（${data.model_name}）`, "good");
    await refreshHealth();
  } catch (error) {
    setModelStatus(`连接失败：${error.message}`, "error");
  } finally {
    setModelBusy(false);
  }
}

async function clearModelSettings() {
  if (!window.confirm("只清除当前选择来源的模型配置？另一份配置会保留。")) return;
  setModelBusy(true);
  try {
    await api("/api/model/clear", { method: "POST", body: JSON.stringify({ provider: elements.modelProvider.value }) });
    await loadModelSettings(true);
    await refreshHealth();
  } catch (error) {
    setModelStatus(`清除失败：${error.message}`, "error");
  } finally {
    setModelBusy(false);
  }
}

const OPTION_LABELS = {
  sig53: "本地 Sig53 IQ",
  train_new: "新数据集重新训练",
  use_formal_3000: "使用正式 3000 样本模型（仅评估）",
  all: "全部信道",
  fresh: "独立生成新波形池（可生成少量信号）",
  bpsk: "BPSK",
  qpsk: "QPSK",
  "8psk": "8PSK",
  "16psk": "16PSK",
  "32psk": "32PSK",
  "64psk": "64PSK",
  ook: "OOK",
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
  constellation: "星座密度图",
  constellation_iq: "星座 + IQ 融合图",
  constellation_and_iq: "星座图和原始 I/Q 图（分别导出）",
  raw_iq: "原始 I/Q 图",
  i_only: "只看 I 路",
  q_only: "只看 Q 路",
  grayscale: "灰度（黑白）",
  color: "彩色（伪彩色）",
  awgn: "AWGN",
  rayleigh: "Rayleigh",
  rician_k0: "Rician K=0 dB",
  rician_k6: "Rician K=6 dB",
  rician_k12: "Rician K=12 dB",
  auc: "AUC",
  pd: "PD",
  pfa: "PFA",
};

function choiceLabel(value) {
  if (value.startsWith("rician_k")) {
    return `Rician K=${value.slice("rician_k".length).replace("p", ".")} dB`;
  }
  return OPTION_LABELS[value] || value;
}

function ricianName(raw) {
  if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(raw)) return null;
  const value = Number(raw);
  const ratio = 10 ** (value / 10);
  if (!Number.isFinite(ratio) || ratio <= 0) return null;
  const abs = Math.abs(value);
  const encoded = abs && (abs < 1e-4 || abs >= 1e16)
    ? value.toExponential().replace(/e([+-])(\d+)$/, (_, sign, digits) =>
      `e${sign === "-" ? "-" : ""}${digits.padStart(2, "0")}`)
    : String(value);
  return `rician_k${encoded.replace(".", "p")}`;
}

function channelEditor(wrapper, defaults) {
  const setting = document.createElement("input");
  setting.type = "hidden";
  setting.dataset.input = "value";
  setting.dataset.generatedChannels = "";
  setting.value = defaults.join(",");
  const choices = document.createElement("div");
  choices.className = "choice-grid";
  const references = ["awgn", "rayleigh"].map((name) => {
    const label = document.createElement("label");
    label.className = "choice-item";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.dataset.transient = "";
    checkbox.value = name;
    label.append(checkbox, choiceLabel(name));
    choices.append(label);
    return checkbox;
  });
  const label = document.createElement("label");
  label.className = "param-field";
  const caption = document.createElement("span");
  caption.textContent = "Rician K（dB，可填多个）";
  const values = document.createElement("input");
  values.type = "text";
  values.placeholder = "例如 -3.5, 15；留空表示不生成 Rician";
  values.dataset.transient = "";
  label.append(caption, values);
  const syncEditor = () => {
    const selected = setting.value.split(",");
    for (const checkbox of references) checkbox.checked = selected.includes(checkbox.value);
    values.value = selected.filter((name) => name.startsWith("rician_k"))
      .map((name) => name.slice("rician_k".length).replace("p", ".")).join(", ");
    values.setCustomValidity("");
  };
  const syncSetting = () => {
    const entered = values.value.trim();
    const rician = entered ? entered.split(/[,，、]/).map((value) => ricianName(value.trim())) : [];
    const names = [...references.filter((checkbox) => checkbox.checked).map((checkbox) => checkbox.value), ...rician];
    const valid = names.length && names.every(Boolean) && new Set(names).size === names.length;
    values.setCustomValidity(valid ? "" : "请至少选一个信道，Rician K 须为有效且互不重复的数值。");
    setting.value = valid ? names.join(",") : "";
    setting.dispatchEvent(new Event("change", { bubbles: true }));
  };
  setting.addEventListener("restore-channels", syncEditor);
  for (const checkbox of references) checkbox.addEventListener("change", syncSetting);
  values.addEventListener("input", syncSetting);
  syncEditor();
  wrapper.append(choices, label, setting);
}

const IQ_VARIANTS = [
  ["all_on", "全部指纹损伤开启（all_on）"],
  ["without_iq_amplitude", "关闭 I/Q 增益误差"],
  ["without_iq_phase", "关闭 I/Q 相位误差"],
  ["without_dc_offset", "关闭 DC 偏置"],
  ["without_cfo", "关闭载波频偏（CFO）"],
  ["without_phase_noise", "关闭相位噪声"],
  ["without_nonlinear_amplifier", "关闭功放非线性"],
];

function clearParamErrors() {
  elements.paramErrors.hidden = true;
  elements.paramErrors.replaceChildren();
}

function showParamErrors(messages) {
  elements.paramErrors.replaceChildren();
  const items = Array.isArray(messages) ? messages : [messages];
  for (const message of items) {
    const item = document.createElement("div");
    item.textContent = message;
    elements.paramErrors.append(item);
  }
  elements.paramErrors.hidden = false;
}

function setSkillSending(sending, threadId = state.threadId) {
  if (!threadId) return;
  if (sending) state.sendingThreads.add(threadId);
  else state.sendingThreads.delete(threadId);
  if (threadId === state.threadId) state.sending = sendingInThread(threadId);
  renderWorkspaceContext();
}

function sendingInThread(threadId = state.threadId) {
  return Boolean(threadId) && state.sendingThreads.has(threadId);
}

function renderSkillButtons() {
  elements.skillSelector.replaceChildren();
  for (const skill of Object.values(state.skillsById)) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "skill-choice";
    button.dataset.skillId = skill.skill_id;
    button.textContent = skill.label;
    button.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-controls", "param-panel");
    button.addEventListener("click", () => selectSkill(skill.skill_id));
    elements.skillSelector.append(button);
  }
}

function updateSkillSelection(skillId) {
  state.selectedSkillId = skillId;
  for (const button of elements.skillSelector.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.skillId === skillId));
  }
  elements.skillEmpty.hidden = skillId !== null;
  elements.paramPanel.hidden = skillId === null;
  elements.agentControls.scrollTop = 0;
}

const SKILL_OUTPUTS = {
  signal_synthesis: "源波形 source_pool.h5 和信号数据 dataset.h5",
  iq_imaging: "图像目录 iq_images/",
  fingerprint_detect:
    "特征缓存 token_cache/ 和检测指标 result/all_channels.json；重新训练模式另含 checkpoints/",
  report: "报告、指标汇总、热图和折线图 report/",
  pipeline: "源波形、信号数据、图像、检测缓存与权重、检测结果及报告",
};

function syncOutputMode() {
  const manual = elements.outputMode.value === "manual";
  elements.outputPathField.hidden = !manual;
  elements.outputPath.disabled = !manual;
  elements.outputPath.required = manual;
  elements.outputModeHelp.textContent = manual
    ? "填写一个已存在的目录。Agent 会在其中新建专用任务文件夹，右侧计划会显示完整路径。"
    : `Agent 会在 ${state.defaultOutputRoot || "默认任务目录"} 下新建任务文件夹，右侧计划会显示完整路径。`;
}

function inputPathField(parameter, wrapper) {
  wrapper.classList.add("skill-path");
  const inputLabel = document.createElement("label");
  inputLabel.className = "param-label";
  inputLabel.htmlFor = `input-mode-${parameter.key}`;
  const isDataset = parameter.key === "data";
  inputLabel.textContent = isDataset ? "输入信号数据集" : "输入检测结果";
  const mode = document.createElement("select");
  mode.id = inputLabel.htmlFor;
  mode.dataset.inputMode = "";
  const automatic = document.createElement("option");
  automatic.value = "auto";
  automatic.textContent = isDataset ? "自动匹配历史信号数据集" : "自动匹配历史检测结果";
  const manual = document.createElement("option");
  manual.value = "manual";
  manual.textContent = "手动填写文件路径";
  mode.append(automatic, manual);

  const pathField = document.createElement("label");
  pathField.className = "param-field";
  const pathLabel = document.createElement("span");
  pathLabel.className = "param-label";
  pathLabel.textContent = isDataset ? "输入数据集文件路径 *" : "输入结果 JSON 文件路径 *";
  const path = document.createElement("input");
  path.type = "text";
  path.dataset.input = "value";
  path.placeholder = isDataset ? "例如 D:\\实验结果\\dataset.h5" : "例如 D:\\实验结果\\all_channels.json";
  pathField.append(pathLabel, path);
  const help = document.createElement("p");
  help.className = "param-help";
  const sync = () => {
    const manualMode = mode.value === "manual";
    pathField.hidden = !manualMode;
    path.disabled = !manualMode;
    path.required = manualMode;
    help.textContent = manualMode
      ? "填写本机文件路径，右侧计划会显示实际读取的文件。"
      : "提交时查找最近完成任务的可用产物，并在右侧计划显示匹配到的路径。";
  };
  mode.addEventListener("change", sync);
  mode.value = "auto";
  sync();
  wrapper.append(inputLabel, mode, pathField, help);
  return wrapper;
}

function parameterField(parameter, scope = "single") {
  const wrapper = document.createElement("div");
  wrapper.className = "param-field";
  wrapper.dataset.paramKey = parameter.key;
  wrapper.dataset.kind = parameter.kind;
  if (parameter.kind === "path" && ["data", "result"].includes(parameter.key)) {
    return inputPathField(parameter, wrapper);
  }

  if (parameter.key === "rows") {
    wrapper.classList.add("iq-locator-field");
    const title = document.createElement("div");
    title.className = "param-label";
    title.textContent = "精确定位要生成的图";
    const help = document.createElement("p");
    help.className = "param-help";
    help.textContent = "源信号 × 信道 × 指纹变体共同确定一条信号，程序会自动换算数据行。";

    const grid = document.createElement("div");
    grid.className = "iq-locator-grid";

    const sceneField = document.createElement("label");
    sceneField.className = "iq-locator-control";
    const sceneTitle = document.createElement("span");
    sceneTitle.textContent = "源信号 / 场景编号（从 0 开始）";
    const sceneInput = document.createElement("input");
    sceneInput.type = "number";
    sceneInput.min = "0";
    sceneInput.step = "1";
    sceneField.append(sceneTitle, sceneInput);

    const variantField = document.createElement("label");
    variantField.className = "iq-locator-control";
    const variantTitle = document.createElement("span");
    variantTitle.textContent = "指纹变体";
    const variantSelect = document.createElement("select");
    for (const [value, label] of IQ_VARIANTS) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      variantSelect.append(option);
    }
    const allOption = document.createElement("option");
    allOption.value = "__all_variants__";
    allOption.textContent = "全部 7 个变体（每个信道生成 7 张）";
    variantSelect.append(allOption);
    variantField.append(variantTitle, variantSelect);

    const hidden = document.createElement("input");
    hidden.type = "hidden";
    hidden.dataset.input = "value";

    const initialRows = Array.isArray(parameter.form_default) ? parameter.form_default : [0];
    hidden.value = initialRows.join(",");
    const firstRow = Number(initialRows[0] ?? 0);
    sceneInput.value = String(Number.isFinite(firstRow) ? Math.floor(firstRow / IQ_VARIANTS.length) : 0);
    const firstVariant = Number.isFinite(firstRow) ? firstRow % IQ_VARIANTS.length : 0;
    variantSelect.value = IQ_VARIANTS[firstVariant]?.[0] || "all_on";

    const syncRows = () => {
      const numericScene = Number(sceneInput.value);
      const scene = Number.isFinite(numericScene) ? Math.max(0, Math.trunc(numericScene)) : 0;
      const start = scene * IQ_VARIANTS.length;
      const variant = variantSelect.value;
      const rows = variant === "__all_variants__"
        ? IQ_VARIANTS.map((_, index) => start + index)
        : [start + IQ_VARIANTS.findIndex(([value]) => value === variant)];
      hidden.value = rows.join(",");
    };
    sceneInput.addEventListener("input", syncRows);
    variantSelect.addEventListener("change", syncRows);
    syncRows();

    grid.append(sceneField, variantField);
    wrapper.append(title, help, grid, hidden);
    return wrapper;
  }

  if (parameter.key === "pool_mode") {
    const title = document.createElement("div");
    title.className = "param-label";
    title.textContent = "基带来源 · 本地 Sig53 IQ";
    const help = document.createElement("p");
    help.className = "param-help";
    help.textContent = parameter.help;
    const input = document.createElement("input");
    input.type = "hidden";
    input.dataset.input = "value";
    input.value = "sig53";
    wrapper.append(title, help, input);
    return wrapper;
  }

  const label = document.createElement("label");
  label.className = "param-label";
  const units = parameter.unit ? `（${parameter.unit}）` : "";
  label.textContent = `${parameter.label}${units}${parameter.required ? " *" : ""}`;
  label.htmlFor = `${scope}-${parameter.key}`;
  wrapper.append(label);

  if (parameter.help) {
    const help = document.createElement("p");
    help.className = "param-help";
    help.textContent = parameter.help;
    wrapper.append(help);
  }

  if (parameter.key === "dataset_conditions") {
    channelEditor(wrapper, parameter.form_default || []);
  } else if (parameter.key === "condition" && scope === "iq_imaging") {
    const select = document.createElement("select");
    select.id = label.htmlFor;
    select.dataset.imageChannels = "";
    select.dataset.transient = "";
    const selected = document.createElement("input");
    selected.type = "hidden";
    selected.dataset.input = "value";
    selected.dataset.imageSelection = "";
    selected.value = parameter.form_default || "all";
    select.addEventListener("change", () => { selected.value = select.value; });
    wrapper.append(select, selected);
  } else if (parameter.kind === "enum") {
    const select = document.createElement("select");
    select.id = label.htmlFor;
    select.dataset.input = "value";
    if (!parameter.form_default) {
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = "请选择";
      select.append(placeholder);
    }
    for (const choice of parameter.choices) {
      const option = document.createElement("option");
      option.value = choice;
      option.textContent = parameter.choice_labels?.[choice] ?? choiceLabel(choice);
      select.append(option);
    }
    select.value = parameter.form_default ?? "";
    wrapper.append(select);
  } else if (parameter.kind === "list" && (parameter.choices.length || parameter.key === "conditions")) {
    wrapper.classList.add("choice-group");
    const choices = document.createElement("div");
    choices.className = "choice-grid";
    fillChoices(choices, parameter.choices, parameter.form_default || [], parameter.key === "conditions");
    wrapper.append(choices);
    if (parameter.key === "conditions") {
      const selection = document.createElement("input");
      selection.type = "hidden";
      selection.dataset.channelSelection = "";
      selection.value = (parameter.form_default || []).join(",");
      wrapper.append(selection);
    }
  } else {
    const input = document.createElement("input");
    input.id = label.htmlFor;
    input.dataset.input = "value";
    input.readOnly = Boolean(parameter.readonly);
    if (parameter.kind === "int" || parameter.kind === "float") {
      input.type = "number";
      input.step = parameter.kind === "int" ? "1" : "any";
      if (parameter.minimum !== null && parameter.minimum !== undefined) input.min = parameter.minimum;
      if (parameter.maximum !== null && parameter.maximum !== undefined) input.max = parameter.maximum;
    } else if (parameter.kind === "list") {
      input.type = "text";
      input.placeholder = "用英文逗号分隔，例如 0,1,2";
      input.value = (parameter.form_default || []).join(",");
    } else {
      input.type = "text";
    }
    if (parameter.kind !== "list") {
      input.value = parameter.form_default ?? "";
    }
    wrapper.append(input);
  }
  return wrapper;
}

function fillChoices(container, values, selection, showAll, saveSelection) {
  container.replaceChildren();
  if (!values.length) return;
  const selected = new Set(selection);
  const checkboxes = values.map((value) => {
    const label = document.createElement("label");
    label.className = "choice-item";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.dataset.choice = "";
    if (saveSelection) checkbox.dataset.transient = "";
    checkbox.value = value;
    checkbox.checked = selected.has(value);
    const name = document.createElement("span");
    name.textContent = choiceLabel(value);
    label.append(checkbox, name);
    container.append(label);
    return checkbox;
  });
  if (!showAll) return;
  const label = document.createElement("label");
  label.className = "choice-item";
  const all = document.createElement("input");
  all.type = "checkbox";
  if (saveSelection) all.dataset.transient = "";
  const syncAll = () => {
    const checked = checkboxes.filter((checkbox) => checkbox.checked);
    all.checked = checked.length === checkboxes.length;
    all.indeterminate = checked.length > 0 && !all.checked;
    saveSelection?.(checked.map((checkbox) => checkbox.value));
  };
  for (const checkbox of checkboxes) checkbox.addEventListener("change", syncAll);
  all.addEventListener("change", () => {
    for (const checkbox of checkboxes) checkbox.checked = all.checked;
    syncAll();
  });
  syncAll();
  label.append(all, "全部信道");
  container.prepend(label);
}

function setImageChannels(select, selection, channels) {
  const options = ["all", ...channels].map((name) => {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = choiceLabel(name);
    return option;
  });
  select.replaceChildren(...options);
  if (!channels.includes(selection.value)) selection.value = "all";
  select.value = selection.value;
}

function bindDatasetChannels(container, selection, skillId) {
  const input = container.querySelector('[data-param-key="data"]');
  const mode = input.querySelector("[data-input-mode]");
  const path = input.querySelector("[data-input]");
  const imaging = skillId === "iq_imaging";
  const field = container.querySelector(imaging ? '[data-param-key="condition"]' : '[data-param-key="conditions"]');
  const choices = field.querySelector(imaging ? "select" : ".choice-grid");
  const status = document.createElement("p");
  status.className = "param-help";
  status.setAttribute("role", "status");
  const reload = document.createElement("button");
  reload.type = "button";
  reload.className = "ghost";
  reload.dataset.reloadChannels = "";
  reload.textContent = "刷新信道";
  field.append(status, reload);

  let timer;
  let revision = 0;
  function refresh() {
    const current = ++revision;
    const thread = state.threadId;
    clearTimeout(timer);
    choices.replaceChildren();
    delete field.dataset.resolvedDataset;
    if (!thread || (mode.value === "manual" && !path.value.trim())) {
      status.textContent = "请选择输入数据集。";
      return;
    }
    status.textContent = "正在读取数据集信道…";
    const query = new URLSearchParams({ thread_id: thread, input_mode: mode.value });
    if (mode.value === "manual") query.set("data", path.value.trim());
    const isCurrent = () => current === revision && field.isConnected && thread === state.threadId;
    timer = setTimeout(async () => {
      if (!isCurrent()) return;
      try {
        const data = await api(`/api/skills/${skillId}/conditions?${query}`);
        if (!isCurrent()) return;
        field.dataset.resolvedDataset = data.data;
        if (imaging) setImageChannels(choices, selection, data.conditions);
        else fillChoices(choices, data.conditions, selection.value.split(","), true, (checked) => {
          selection.value = checked.join(",");
        });
        status.textContent = `找到 ${data.conditions.length} 种信道 · ${data.data}`;
        saveThreadDraft();
      } catch (error) {
        if (isCurrent()) status.textContent = error.message;
      }
    }, 250);
  }
  mode.addEventListener("change", refresh);
  path.addEventListener("input", refresh);
  reload.addEventListener("click", refresh);
  refresh();
}

function bindPipelineChannels(container) {
  const generated = container.querySelector("[data-generated-channels]");
  const detection = container.querySelector('[data-stage="fingerprint_detect"] [data-param-key="conditions"]');
  const selected = detection.querySelector("[data-channel-selection]");
  const image = container.querySelector("[data-image-channels]");
  const imageSelection = container.querySelector("[data-image-selection]");
  let previous = generated.value;
  const sync = () => {
    const available = generated.value.split(",").filter(Boolean);
    const keep = selected.value.split(",").filter((name) => available.includes(name));
    const initial = previous === generated.value || state.restoringDraft;
    const selection = initial ? keep : available;
    setImageChannels(image, imageSelection, available);
    fillChoices(detection.querySelector(".choice-grid"), available, selection, true, (checked) => {
      selected.value = checked.join(",");
    });
    previous = generated.value;
  };
  generated.addEventListener("change", sync);
  sync();
}

function renderImpairmentFields(skill) {
  const wrapper = document.createElement("div");
  wrapper.className = "param-field impairment-field";

  const title = document.createElement("div");
  title.className = "param-label";
  title.textContent = "8 项指纹强度";
  wrapper.append(title);

  const help = document.createElement("p");
  help.className = "param-help";
  help.textContent = "选择“自定义 8 项指纹强度”后可调整这些参数。";
  wrapper.append(help);

  const grid = document.createElement("div");
  grid.className = "impairment-grid";
  for (const impairment of skill.impairments) {
    const label = document.createElement("label");
    label.className = "impairment-item";
    const caption = document.createElement("span");
    caption.textContent = `${impairment.label} / ${impairment.key}${impairment.unit ? ` (${impairment.unit})` : ""}`;
    const input = document.createElement("input");
    input.type = "number";
    input.step = "any";
    input.dataset.impairment = impairment.key;
    input.value = impairment.default;
    if (impairment.minimum !== null && impairment.minimum !== undefined) input.min = impairment.minimum;
    if (impairment.maximum !== null && impairment.maximum !== undefined) input.max = impairment.maximum;
    label.append(caption, input);
    grid.append(label);
  }
  wrapper.append(grid);
  return wrapper;
}

function syncImpairmentState(container = elements.paramFields) {
  const profile = container.querySelector('[data-param-key="profile_mode"] select');
  const field = container.querySelector(".impairment-field");
  if (!field) return;
  const custom = profile?.value === "custom";
  field.classList.toggle("inactive", !custom);
  for (const input of field.querySelectorAll("input[data-impairment]")) {
    input.disabled = !custom;
  }
}

function syncDetectModelModeState(container = elements.paramFields) {
  const modelMode = container.querySelector('[data-param-key="model_mode"] select');
  const epochs = container.querySelector('[data-param-key="epochs"]');
  if (!modelMode || !epochs) return;
  const reused = modelMode.value === "use_formal_3000";
  const input = epochs.querySelector("[data-input]");
  epochs.classList.toggle("inactive", reused);
  if (input) input.disabled = reused;
}

function renderParamFields(skill, overrides = {}) {
  elements.paramFields.replaceChildren();
  if (skill.skill_id === "pipeline") {
    const formal = elements.skillPreset.value === "formal";
    const preview = document.createElement("div");
    preview.className = "pipeline-preview";
    const title = document.createElement("strong");
    title.textContent = formal ? "formal 正式运行" : "smoke 快速验证";
    const config = document.createElement("p");
    config.textContent = "运行规模提供初始值；可在下方逐阶段调整。切换规模时会保留手动修改的值。";
    const flow = document.createElement("p");
    flow.textContent = "信号生成 → 数据校验 → 成像检查与导出 → 指纹检测 → 结果校验 → 报告生成与校验";
    const note = document.createElement("p");
    note.className = "muted small";
    note.textContent = "提交后先预检。默认小样本任务可直接执行，正式、高成本和自定义 Sig53 任务需确认。";
    preview.append(title, config, flow, note);
    elements.paramFields.append(preview);
    skill.stages.forEach((stage, index) => {
      const section = document.createElement("details");
      section.className = "pipeline-stage";
      section.open = true;
      const heading = document.createElement("summary");
      heading.textContent = `${index + 1}. ${stage.label}`;
      const container = document.createElement("div");
      container.className = "pipeline-stage-fields";
      container.dataset.stage = stage.skill_id;
      const defaults = {
        ...skill.preset_defaults[elements.skillPreset.value][stage.skill_id],
        ...(overrides[stage.skill_id] || {}),
      };
      renderStageFields(stage, container, defaults, stage.skill_id === "signal_synthesis" ? skill.sig53 : null);
      const rules = document.createElement("details");
      rules.className = "fixed-rules";
      const rulesHeading = document.createElement("summary");
      rulesHeading.textContent = `${stage.label}固定约束`;
      const ruleList = document.createElement("ul");
      for (const rule of stage.fixed_rules) {
        const item = document.createElement("li");
        item.textContent = rule;
        ruleList.append(item);
      }
      rules.append(rulesHeading, ruleList);
      section.append(heading, container, rules);
      elements.paramFields.append(section);
    });
    bindPipelineChannels(elements.paramFields);
    state.pipelinePreset = elements.skillPreset.value;
    return;
  }
  renderStageFields(skill, elements.paramFields, {}, skill.sig53);
}

function renderStageFields(skill, container, defaults = {}, sig53 = null) {
  const inputKeys = skill.skill_id === "report" ? ["result"] : ["data"];
  const parameters = skill.parameters.filter(
    (parameter) => parameter.kind !== "path" || inputKeys.includes(parameter.key),
  ).map(parameter => ({
    ...parameter,
    form_default: Object.hasOwn(defaults, parameter.key) ? defaults[parameter.key] : parameter.form_default,
  }));
  const basic = parameters.filter((parameter) => !parameter.advanced && parameter.key !== "impairments");
  const advanced = parameters.filter((parameter) => parameter.advanced);
  for (const parameter of basic) {
    container.append(parameterField(parameter, skill.skill_id));
  }
  const channelSelection = container.querySelector("[data-channel-selection], [data-image-selection]");
  if (channelSelection && inputKeys.some((key) => container.querySelector(`[data-param-key="${key}"]`))) {
    bindDatasetChannels(container, channelSelection, skill.skill_id);
  }
  if (skill.impairments?.length) {
    const impairmentField = renderImpairmentFields(skill);
    if (defaults.impairments) {
      for (const input of impairmentField.querySelectorAll("input[data-impairment]")) {
        input.value = defaults.impairments[input.dataset.impairment] ?? input.value;
      }
    }
    container.append(impairmentField);
  }
  if (advanced.length) {
    const details = document.createElement("details");
    details.className = "advanced-params";
    const summary = document.createElement("summary");
    summary.textContent = "高级参数（不填则使用默认值）";
    details.append(summary);
    const grid = document.createElement("div");
    grid.className = "advanced-grid";
    for (const parameter of advanced) {
      grid.append(parameterField(parameter, skill.skill_id));
    }
    details.append(grid);
    container.append(details);
  }

  const profile = container.querySelector('[data-param-key="profile_mode"] select');
  if (profile) {
    profile.addEventListener("change", () => syncImpairmentState(container));
    syncImpairmentState(container);
  }
  const modelMode = container.querySelector('[data-param-key="model_mode"] select');
  if (modelMode) {
    modelMode.addEventListener("change", () => syncDetectModelModeState(container));
    syncDetectModelModeState(container);
  }
  if (sig53) syncSig53Fields(container, sig53, defaults);
}

function syncSig53Fields(container, inventory, defaults) {
  const modulation = container.querySelector('[data-param-key="modulation"] select');
  const sceneCount = container.querySelector('[data-param-key="scenes"] input');
  const indexField = container.querySelector('[data-param-key="sig53_indices"]');
  const indexInput = indexField.querySelector('[data-input]');
  const note = document.createElement("p");
  note.className = "param-help";
  modulation.after(note);
  const counts = inventory.class_counts;
  const sig53Choices = Object.keys(counts);

  function syncCount() {
    sceneCount.disabled = indexInput.value.trim() !== "";
    sceneCount.max = counts[modulation.value] ?? "";
  }

  for (const option of modulation.options) {
    if (option.value in counts) {
      option.textContent = `${choiceLabel(option.value)} · ${counts[option.value].toLocaleString()} 条`;
    }
  }
  const preferred = defaults.modulation || modulation.value || "qpsk";
  modulation.value = sig53Choices.includes(preferred) ? preferred : (sig53Choices[0] ?? "");
  note.textContent = inventory.error || (inventory.samples !== undefined
    ? `${inventory.release} · ${inventory.variant} ${inventory.split} · ${sig53Choices.length} 类 / ${inventory.samples.toLocaleString()} 条`
    : "尚未取得 Sig53 数据清单。");
  modulation.addEventListener("change", syncCount);
  indexInput.addEventListener("input", syncCount);
  syncCount();
}

function selectSkill(skillId) {
  const skill = state.skillsById[skillId];
  if (!skill || state.sending || state.selectedSkillId === skillId) return;
  if (skillId === "pipeline") elements.skillPreset.value = "smoke";
  elements.outputMode.value = "auto";
  elements.outputPath.value = "";
  syncOutputMode();
  elements.outputFileHelp.textContent = `任务文件夹内保存：${SKILL_OUTPUTS[skillId]}。`;
  elements.paramTitle.textContent = `${skill.label}参数`;
  elements.paramSummary.textContent = skill.summary;
  elements.fixedRulesList.replaceChildren();
  for (const rule of skill.fixed_rules) {
    const item = document.createElement("li");
    item.textContent = rule;
    elements.fixedRulesList.append(item);
  }
  renderParamFields(skill);
  clearParamErrors();
  updateSkillSelection(skillId);
  saveThreadDraft();
}

function resetSkillSelection() {
  if (state.sending) return;
  updateSkillSelection(null);
  elements.paramFields.replaceChildren();
  clearParamErrors();
  saveThreadDraft();
  elements.skillSelector.scrollLeft = 0;
  elements.skillSelector.scrollIntoView({ block: "nearest" });
  elements.skillSelector.querySelector("button")?.focus({ preventScroll: true });
}

function collectStageParams(skill, container) {
  const params = {};
  const errors = [];
  for (const field of container.querySelectorAll("[data-param-key]")) {
    const key = field.dataset.paramKey;
    const kind = field.dataset.kind;
    if (key === "impairments") continue;
    if (field.classList.contains("choice-group")) {
      params[key] = Array.from(field.querySelectorAll('input[data-choice]:checked')).map(
        (input) => input.value,
      );
      if (skill.required.includes(key) && params[key].length === 0) {
        errors.push(key === "conditions" ? "请从数据集的信道列表中至少选择一项。" : `请至少选择一个 ${key}`);
      }
      if (field.dataset.resolvedDataset) params.data = field.dataset.resolvedDataset;
      continue;
    }
    const input = field.querySelector("[data-input]");
    if (!input || input.disabled) continue;
    const raw = input.value.trim();
    if (key === "condition" && container.querySelector("[data-input-mode]")) {
      if (!field.dataset.resolvedDataset) {
        errors.push("请先读取所选数据集的信道。");
        continue;
      }
      params.data = field.dataset.resolvedDataset;
    }
    if (raw === "") {
      if (key === "dataset_conditions") errors.push("请至少选择一个有效信道。");
      else if (input.required) errors.push("请填写所选输入文件的路径。");
      continue;
    }
    if (kind === "int" || kind === "float") {
      const numeric = Number(raw);
      if (!Number.isFinite(numeric)) {
        errors.push(`${key} 必须是数字`);
        continue;
      }
      if (kind === "int" && !Number.isInteger(numeric)) {
        errors.push(`${key} 必须是整数`);
        continue;
      }
      if (input.min !== "" && numeric < Number(input.min)) {
        errors.push(`${key} 不能小于 ${input.min}`);
        continue;
      }
      if (input.max !== "" && numeric > Number(input.max)) {
        errors.push(`${key} 不能大于 ${input.max}`);
        continue;
      }
      params[key] = numeric;
    } else if (kind === "list") {
      params[key] = raw
        .split(key === "sig53_indices" ? /[,，、]/ : ",")
        .map((item) => item.trim())
        .filter(Boolean)
        .map((item) => (/^-?\d+$/.test(item) ? Number(item) : item));
    } else {
      params[key] = raw;
    }
  }

  const profile = params.profile_mode;
  if (skill.skill_id === "signal_synthesis" && profile === "custom") {
    const impairments = {};
    for (const input of container.querySelectorAll("input[data-impairment]")) {
      const raw = input.value.trim();
      const numeric = Number(raw);
      if (raw === "" || !Number.isFinite(numeric)) {
        errors.push(`${input.dataset.impairment} 必须是数字`);
        continue;
      }
      impairments[input.dataset.impairment] = numeric;
    }
    params.impairments = impairments;
  }
  return { params, errors };
}

function collectParams(skill) {
  if (skill.skill_id !== "pipeline") return collectStageParams(skill, elements.paramFields);
  const params = {};
  const errors = [];
  for (const stage of skill.stages) {
    const container = elements.paramFields.querySelector(`[data-stage="${stage.skill_id}"]`);
    const collected = collectStageParams(stage, container);
    params[stage.skill_id] = collected.params;
    errors.push(...collected.errors.map(message => `${stage.label}：${message}`));
  }
  return { params, errors };
}

async function submitSkillPlan(event) {
  event.preventDefault();
  const threadId = state.threadId;
  if (workspaceLocked() || !threadId || sendingInThread(threadId)) return;
  const version = state.viewVersion;
  const skill = state.skillsById[state.selectedSkillId];
  if (!skill) {
    showParamErrors("请先选择一个技能。");
    return;
  }
  const { params, errors } = collectParams(skill);
  const inputMode = elements.paramFields.querySelector("[data-input-mode]")?.value;
  const outputParent = elements.outputMode.value === "manual" ? elements.outputPath.value.trim() : undefined;
  if (outputParent === "") errors.push("请填写自选保存目录的路径。");
  if (errors.length) {
    showParamErrors(errors);
    return;
  }
  clearParamErrors();
  setSkillSending(true, threadId);
  try {
    const data = await api(`/api/skills/${encodeURIComponent(skill.skill_id)}/plan`, {
      method: "POST",
      body: JSON.stringify({
        thread_id: threadId,
        preset: elements.skillPreset.value,
        params,
        input_mode: inputMode,
        output_parent: outputParent,
        auto_execute: true,
      }),
    });
    if (threadId === state.threadId && version === state.viewVersion) {
      applyChatState(data, latestRunIdFromMessages(data.messages));
      saveThreadDraft();
    }
    await loadWorkspace();
  } catch (error) {
    if (threadId === state.threadId && version === state.viewVersion) {
      showParamErrors(error.message);
      localEvent("error", error.message);
      if (error.status === 409 && ["fingerprint_detect", "iq_imaging"].includes(skill.skill_id)) {
        elements.paramFields.querySelector("[data-reload-channels]")?.click();
      }
    }
  } finally {
    setSkillSending(false, threadId);
  }
}

function setChatFeedback(message, error = false) {
  elements.chatFeedback.textContent = message;
  elements.chatFeedback.classList.toggle("chat-error", error);
}

function runRequiresConfirmation(run) {
  const plan = run.plan || {};
  return Boolean(run.requires_confirmation || plan.preset === "formal" || plan.risk?.high_cost ||
    Object.keys(plan.runtime_files || {}).length);
}

function getRunChatHint(run, draft) {
  if (run.status === "planned") {
    if (!run.plan?.executable) return "查看右侧阻止原因，再修改参数";
    if (runRequiresConfirmation(run)) return "在右侧核对计划并确认执行";
    return draft?.run_id === run.id ? "回复「是」执行，或继续修改参数" : "在右侧执行计划，或描述新任务";
  }
  if (run.status === "running") return "任务执行中，进度在右侧更新";
  if (run.status === "failed") return "例如：为什么失败了？";
  if (run.status === "completed") {
    const plan = run.plan || {};
    if (plan.stage === "signal_synthesis") return "例如：用刚生成的数据画星座图";
    if (plan.stage === "iq_imaging") {
      const channel = plan.config?.condition === "awgn" ? "Rayleigh" : "AWGN";
      return `例如：改画 ${channel} 星座图`;
    }
    if (plan.stage === "fingerprint_detect") return "例如：用这次检测结果生成报告";
    if (plan.stage === "report" || plan.mode === "pipeline") return "例如：报告里有哪些检测指标？";
  }
  return DEFAULT_CHAT_HINT;
}

function getChatHint(draft, messages, runs) {
  const last = messages.findLast((message) => !["progress", "complete"].includes(message.kind));
  if (messages.at(-1)?.kind === "image_delete_preview") return "例如：确认删除图片";
  if (last?.kind === "diagnostic" || last?.kind?.startsWith("failure_explanation")) return "例如：怎么改？";
  if (last?.role === "assistant" && last.kind === "question" && !last.run_id) {
    const pending = draft?.pending;
    if (draft?.rician_ambiguous && (pending === "condition" || pending === "conditions")) return "例如：rician_k6";
    if (Object.hasOwn(CHAT_REPLY_HINTS, pending)) return CHAT_REPLY_HINTS[pending];
  }
  if (last?.kind === "error" && !last.run_id && draft) return "按上面的提示修正参数";
  const currentRun = runs[last?.run_id] || runs[draft?.run_id];
  if (currentRun) return getRunChatHint(currentRun, draft);
  if (Object.hasOwn(CHAT_SKILL_HINTS, draft?.skill)) return CHAT_SKILL_HINTS[draft.skill];
  const recent = latestRun(runs);
  return recent && recent.status !== "planned" ? getRunChatHint(recent, draft) : DEFAULT_CHAT_HINT;
}

function syncChatComposer() {
  const locked = !state.threadId || workspaceLocked();
  const hasMessage = Boolean(elements.chatMessage.value.trim());
  const conversationOnly = elements.chatMode.value === "conversation";
  const hint = conversationOnly ? "随便聊聊，或问我一个问题…" : state.chatHint;
  const fillableHint = !locked && !elements.chatMessage.value && hint.startsWith(CHAT_EXAMPLE_PREFIX);
  elements.chatMode.disabled = locked;
  elements.chatMessage.disabled = locked;
  const pending = state.pendingChatMessages.has(state.threadId);
  elements.chatMessage.placeholder = pending ? "" : hint;
  elements.chatMessage.classList.toggle("has-fillable-hint", fillableHint);
  elements.chatHintFill.hidden = !fillableHint;
  elements.chatHintFill.textContent = fillableHint ? hint : "";
  elements.chatSend.disabled = locked || !hasMessage;
  elements.chatSend.setAttribute("aria-busy", String(pending));
  elements.chatExamples.hidden = conversationOnly || locked || hasMessage || state.messages.length > 0;
}

function resizeChatMessage() {
  const input = elements.chatMessage;
  const scrollTop = input.scrollTop;
  input.style.height = "";
  if (input.value) input.style.height = `${input.scrollHeight}px`;
  input.scrollTop = scrollTop;
}

function updateChatDraft() {
  resizeChatMessage();
  syncChatComposer();
  setChatFeedback("");
  saveThreadDraft();
}

function fillChatDraft(prompt) {
  if (!prompt || elements.chatMessage.disabled || elements.chatMessage.value) return false;
  elements.chatMessage.value = prompt;
  updateChatDraft();
  elements.chatMessage.focus();
  return true;
}

function fillChatHint() {
  return !elements.chatHintFill.hidden && fillChatDraft(state.chatHint.slice(CHAT_EXAMPLE_PREFIX.length));
}

async function submitChat(event) {
  event.preventDefault();
  const draftMessage = elements.chatMessage.value;
  const message = draftMessage.trim();
  const threadId = state.threadId;
  if (!message || !threadId || workspaceLocked() || sendingInThread(threadId)) return;
  const version = state.viewVersion;
  const request = { thread_id: threadId, message };
  if (elements.chatMode.value === "conversation") request.mode = "conversation";
  state.pendingChatMessages.set(threadId, {
    content: message,
    afterMessageId: state.messages.at(-1)?.id ?? 0,
  });
  ++state.chatReadVersion;
  elements.chatMessage.value = "";
  resizeChatMessage();
  saveThreadDraft();
  setSkillSending(true, threadId);
  setChatFeedback("Agent 正在处理消息…");
  renderDialogue(true);
  try {
    const data = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify(request),
    });
    state.pendingChatMessages.delete(threadId);
    if (threadId === state.threadId) {
      ++state.chatReadVersion;
      const lastMessage = data.messages?.at(-1);
      const sameView = version === state.viewVersion;
      if ((lastMessage?.id ?? 0) >= (state.messages.at(-1)?.id ?? 0)) {
        applyChatState(data, sameView ? lastMessage?.run_id : null);
      }
      renderDialogue(sameView);
      if (sameView) setChatFeedback("");
    }
    loadWorkspace().catch((error) => workspaceNotice(error.message, true));
  } catch (error) {
    if (threadId === state.threadId && version === state.viewVersion) {
      elements.chatMessage.value = draftMessage;
      resizeChatMessage();
      saveThreadDraft();
      setChatFeedback(`发送失败：${error.message}`, true);
    }
  } finally {
    state.pendingChatMessages.delete(threadId);
    setSkillSending(false, threadId);
    if (threadId === state.threadId) {
      renderDialogue();
      if (version === state.viewVersion) elements.chatMessage.focus();
    }
  }
}

async function loadSkills() {
  const data = await api("/api/skills");
  state.skillsById = Object.fromEntries(data.skills.map((skill) => [skill.skill_id, skill]));
  renderSkillButtons();
}

async function bootstrap() {
  try {
    const model = await loadModelSettings(false);
    void preloadLocalModel(model);
    await refreshHealth();
    await loadSkills();
    await initializeWorkspace();
  } catch (error) {
    setBadge(elements.healthBadge, "backend unavailable", "error");
    elements.toolCount.textContent = error.message;
  }
}

elements.skillForm.addEventListener("submit", submitSkillPlan);
elements.chatForm.addEventListener("submit", submitChat);
elements.chatMode.addEventListener("change", syncChatComposer);
elements.chatMessage.addEventListener("input", updateChatDraft);
elements.chatMessage.addEventListener("keydown", (event) => {
  if (event.shiftKey || event.isComposing || event.keyCode === 229) return;
  if (event.key === "Tab" && !event.altKey && !event.ctrlKey && !event.metaKey && fillChatHint()) {
    event.preventDefault();
    return;
  }
  if (event.key !== "Enter") return;
  if (window.matchMedia?.("(pointer: coarse)").matches) return;
  event.preventDefault();
  if (!elements.chatSend.disabled) elements.chatForm.requestSubmit();
});
elements.chatExamples.addEventListener("click", (event) => {
  const prompt = event.target.closest("button[data-chat-prompt]")?.dataset.chatPrompt;
  fillChatDraft(prompt);
});
elements.chatHintFill.addEventListener("click", fillChatHint);
window.addEventListener("resize", resizeChatMessage);
elements.outputMode.addEventListener("change", syncOutputMode);
elements.deleteForm.addEventListener("submit", deleteTask);
elements.deleteCancel.addEventListener("click", () => elements.deleteDialog.close());
elements.deleteDialog.addEventListener("cancel", (event) => {
  if (state.deletingRunId) event.preventDefault();
});
elements.skillPreset.addEventListener("change", () => {
  if (state.selectedSkillId !== "pipeline") return;
  const skill = state.skillsById.pipeline;
  const { params } = collectParams(skill);
  const previousDefaults = skill.preset_defaults[state.pipelinePreset];
  const overrides = {};
  for (const [stageId, values] of Object.entries(params)) {
    overrides[stageId] = Object.fromEntries(Object.entries(values).filter(
      ([key, value]) => JSON.stringify(value) !== JSON.stringify(previousDefaults[stageId][key]),
    ));
  }
  renderParamFields(skill, overrides);
});
elements.skillReset.addEventListener("click", resetSkillSelection);
elements.newTaskButton.addEventListener("click", () => {
  elements.manualControls.open = false;
  elements.chatMessage.focus();
});
elements.refreshButton.addEventListener("click", () => Promise.all([loadWorkspace(), loadChat()]).catch(
  (error) => workspaceNotice(`刷新失败：${error.message}`, true),
));
elements.modelButton.addEventListener("click", openModelDialog);
elements.modelForm.addEventListener("submit", saveModelSettings);
elements.modelProvider.addEventListener("change", async () => {
  setModelBusy(true);
  try {
    await loadModelSettings(true, elements.modelProvider.value);
  } catch (error) {
    setModelStatus(error.message, "error");
  } finally {
    setModelBusy(false);
  }
});
elements.modelSelect.addEventListener("click", async () => {
  setModelBusy(true);
  try {
    const data = await api("/api/model/select", { method: "POST", body: JSON.stringify({ provider: elements.modelProvider.value }) });
    updateModelBadge(data);
    void preloadLocalModel(data);
    await loadModelSettings(true);
    await refreshHealth();
  } catch (error) {
    setModelStatus(`切换失败：${error.message}`, "error");
  } finally {
    setModelBusy(false);
  }
});
elements.modelTest.addEventListener("click", testModelConnection);
elements.modelClear.addEventListener("click", clearModelSettings);
elements.modelClose.addEventListener("click", () => elements.modelDialog.close());
elements.modelDialog.addEventListener("click", (event) => {
  if (event.target === elements.modelDialog) elements.modelDialog.close();
});

bindWorkspaceEvents();
bootstrap();
