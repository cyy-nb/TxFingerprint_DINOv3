const THREAD_ID = "main";

const state = {
  messages: [],
  runsById: {},
  pollTimer: null,
  sending: false,
  skillsById: {},
  selectedSkillId: null,
  selectedRunId: null,
  chatSignature: null,
  deleteTargetId: null,
  deletingRunId: null,
  pipelinePreset: "smoke",
  defaultOutputRoot: "",
};

const elements = {
  healthBadge: document.querySelector("#health-badge"),
  modelBadge: document.querySelector("#model-badge"),
  modelButton: document.querySelector("#model-button"),
  modelDialog: document.querySelector("#model-dialog"),
  modelForm: document.querySelector("#model-form"),
  modelBaseUrl: document.querySelector("#model-base-url"),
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
  historyList: document.querySelector("#history-list"),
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
  runCount: document.querySelector("#run-count"),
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
  } else if (message.kind === "brief") {
    tag.textContent = "技能说明";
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
    preview.alt = image.relative_path;
    preview.loading = "lazy";
    link.append(preview);
    const caption = document.createElement("figcaption");
    caption.textContent = image.relative_path.split("/").pop();
    figure.append(link, caption);
    grid.append(figure);
  }
  section.append(grid);

  if (result.image_total > result.images.length) {
    const note = document.createElement("p");
    note.className = "result-preview-note";
    note.textContent =
      `共 ${result.image_total} 张图；对话中只展示前 ${result.images.length} 张，全部文件见下方详情。`;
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
  if (result.failure?.message) {
    const reason = document.createElement("p");
    reason.className = "result-failure";
    reason.textContent = `原因：${result.failure.message}`;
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

  const highCost = Boolean(plan.risk?.high_cost);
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

  const confirmLabel = document.createElement("label");
  confirmLabel.className = "checkbox-row";
  const confirmInput = document.createElement("input");
  confirmInput.type = "checkbox";
  const confirmText = document.createElement("span");
  confirmText.textContent = "我已核对参数、命令和运行目录";
  confirmLabel.append(confirmInput, confirmText);

  const button = document.createElement("button");
  button.type = "button";
  button.textContent = highCost ? "二次确认并执行" : "确认并执行";
  button.disabled = true;

  const refreshButton = () => {
    button.disabled = !(confirmInput.checked && (!highCost || highCostInput?.checked));
  };
  confirmInput.addEventListener("change", refreshButton);
  if (highCostInput) highCostInput.addEventListener("change", refreshButton);
  button.addEventListener("click", () => executeRun(run, Boolean(highCostInput?.checked)));

  const note = document.createElement("p");
  note.className = "muted small";
  note.textContent = `将真实执行 ${plan.steps?.length || 0} 条命令；日志写入 ${run.run_dir}`;

  box.append(confirmLabel, button, note);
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
    const leftTime = new Date(left.updated_at || left.created_at || 0).getTime();
    const rightTime = new Date(right.updated_at || right.created_at || 0).getTime();
    return rightTime - leftTime;
  });
}

function ensureSelectedRun(runs = state.runsById) {
  if (state.selectedRunId && runs[state.selectedRunId]) return;
  state.selectedRunId = sortedRuns(runs)[0]?.id || null;
}

function latestRunIdFromMessages(messages = []) {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index]?.run_id) return messages[index].run_id;
  }
  return null;
}

function emptyOutput(title, detail) {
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
  elements.chatLog.append(empty);
}

function renderHistory(runs = state.runsById) {
  const ordered = sortedRuns(runs);
  const busy = ordered.some((run) => ["running", "draft"].includes(run.status));
  elements.historyList.replaceChildren();
  if (!ordered.length) {
    const empty = document.createElement("div");
    empty.className = "history-empty muted small";
    empty.textContent = "还没有运行记录。先在中间选择技能并生成计划。";
    elements.historyList.append(empty);
    return;
  }

  for (const run of ordered) {
    const item = document.createElement("div");
    item.className = "history-entry";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "history-item";
    button.classList.toggle("selected", run.id === state.selectedRunId);
    const head = document.createElement("span");
    head.className = "history-item-head";
    const title = document.createElement("strong");
    title.textContent = runLabel(run);
    const status = document.createElement("span");
    status.className = `history-status ${statusKind(run.status)}`;
    status.textContent = runStatusLabel(run.status);
    head.append(title, status);

    const request = document.createElement("span");
    request.className = "history-item-request";
    request.textContent = String(run.request || "实验任务").split("\n")[0];

    const meta = document.createElement("span");
    meta.className = "history-item-meta";
    meta.textContent = `${formatHistoryTime(run.created_at)} · ${run.id.slice(-8)}`;
    button.title = [String(run.request || "").trim(), run.id].filter(Boolean).join("\n");

    button.append(head, request, meta);
    button.addEventListener("click", () => {
      state.selectedRunId = run.id;
      renderThread({ messages: state.messages, runs: state.runsById });
    });
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "history-delete";
    remove.textContent = "删除";
    remove.setAttribute("aria-label", `删除任务 ${runLabel(run)} ${run.id}`);
    remove.disabled = busy || Boolean(state.deletingRunId);
    remove.title = busy ? "有任务正在规划或执行，请结束后再删除" : "永久删除任务记录和该任务全部数据";
    remove.addEventListener("click", () => openDeleteDialog(run));
    item.append(button, remove);
    elements.historyList.append(item);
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
  renderHistory();
  try {
    const receipt = await api(`/api/runs/${encodeURIComponent(runId)}`, {
      method: "DELETE",
      body: JSON.stringify({ confirmation: true, run_id: runId }),
    });
    delete state.runsById[runId];
    state.messages = state.messages.filter((message) => message.run_id !== runId);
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
    renderHistory();
  }
}

function renderOutput(run = state.runsById[state.selectedRunId]) {
  const previousRunId = elements.chatLog.dataset.runId || null;
  const previousScrollTop = elements.chatLog.scrollTop;
  const previousScrollHeight = elements.chatLog.scrollHeight;
  const previousClientHeight = elements.chatLog.clientHeight;
  const wasAtBottom =
    previousScrollHeight - previousClientHeight - previousScrollTop <= 24;
  const sameRun = Boolean(run && previousRunId === run.id);
  elements.chatLog.replaceChildren();
  if (!run) {
    elements.chatLog.dataset.runId = "";
    elements.chatLog.scrollTop = 0;
    setBadge(elements.outputStatus, "未选择", "neutral");
    elements.outputSubtitle.textContent = "从左侧选择历史任务，或在中间发送新的指令。";
    elements.outputSubtitle.title = "";
    emptyOutput("还没有选择任务", "从中间选择技能发送指令，或从左侧打开一条历史任务。");
    return;
  }

  setBadge(elements.outputStatus, runStatusLabel(run.status), statusKind(run.status));
  elements.outputSubtitle.textContent =
    `${runLabel(run)} · ${formatHistoryTime(run.created_at)} · ${run.id}`;
  elements.outputSubtitle.title = run.run_dir || "";

  const messages = Array.isArray(run.messages)
    ? run.messages
    : state.messages.filter((message) => message.run_id === run.id);
  if (!messages.length) {
    emptyOutput("这个任务还没有输出", "计划生成或执行完成后，内容会显示在这里。");
    return;
  }

  for (const message of messages) {
    const { row, bubble } = createChatMessage(message, run);
    if (message.role === "assistant" && message.kind === "plan") {
      appendApprovalControls(bubble, run);
    }
    elements.chatLog.append(row);
  }
  elements.chatLog.dataset.runId = run.id;
  const showLatest = ["running", "completed", "failed"].includes(run.status);
  const nextScrollTop = sameRun
    ? wasAtBottom
      ? elements.chatLog.scrollHeight
      : Math.min(
          previousScrollTop,
          Math.max(0, elements.chatLog.scrollHeight - elements.chatLog.clientHeight),
        )
    : showLatest
      ? elements.chatLog.scrollHeight
      : 0;
  window.requestAnimationFrame(() => {
    elements.chatLog.scrollTop = nextScrollTop;
  });
}

function renderThread() {
  const runCount = Object.keys(state.runsById || {}).length;
  elements.runCount.textContent = `${runCount} run${runCount === 1 ? "" : "s"}`;
  ensureSelectedRun();
  renderHistory();
  renderOutput();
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
  state.pollTimer = window.setInterval(() => {
    loadChat().catch((error) => localEvent("error", `刷新对话失败: ${error.message}`));
  }, 2500);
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
    appendEvent(parsed);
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
  state.selectedRunId = runId;
  let run = state.runsById[runId];
  if (!run) {
    run = await api(`/api/runs/${encodeURIComponent(runId)}`);
    state.runsById[runId] = run;
  }
  renderThread({ messages: state.messages, runs: state.runsById });
  renderDetails(run, false);
  localEvent("info", `已载入运行：${run.request.split("\n")[0]}`);
  await loadEvidence(runId);
  connectEvents(run);
  if (scrollIntoView) {
    const target = [...document.querySelectorAll(".chat-row.selected")].at(-1);
    target?.scrollIntoView({ block: "center", behavior: "smooth" });
  }
}

function applyChatState(data, preferredRunId = null) {
  const messages = data.messages || [];
  const runsById = data.runs || {};
  if (preferredRunId && runsById[preferredRunId]) {
    state.selectedRunId = preferredRunId;
  }
  const signature = JSON.stringify({
    messages,
    runs: runsById,
    selectedRunId: state.selectedRunId,
  });
  state.messages = messages;
  state.runsById = runsById;
  const runs = Object.values(runsById);

  if (runs.some((run) => run.status === "running")) {
    startPolling();
  } else {
    stopPolling();
  }
  if (signature === state.chatSignature) return;
  state.chatSignature = signature;
  renderThread();
}

async function loadChat() {
  const data = await api(`/api/chat/${THREAD_ID}`);
  applyChatState(data);
}

async function executeRun(run, highCostConfirmed) {
  const plan = run.plan || {};
  if (!plan.executable) return;
  if (plan.risk?.high_cost && !highCostConfirmed) return;

  const confirmed = window.confirm(
    `将真实执行 ${plan.steps?.length || 0} 条命令。\n\n` +
      `preset: ${plan.preset}\n` +
      `run root: ${plan.run_root}\n` +
      `plan hash: ${plan.plan_hash}\n\n确认执行？`,
  );
  if (!confirmed) return;

  try {
    await api(`/api/runs/${encodeURIComponent(run.id)}/execute`, {
      method: "POST",
      body: JSON.stringify({
        confirmation: true,
        high_cost_confirmation: Boolean(highCostConfirmed),
        plan_hash: plan.plan_hash,
      }),
    });
    localEvent("info", "执行请求已接受，后台开始运行。");
    await loadChat();
  } catch (error) {
    localEvent("error", `执行被拒绝或启动失败: ${error.message}`);
    window.alert(`执行未启动：${error.message}`);
  }
}

function setModelStatus(message, kind = "") {
  elements.modelStatus.textContent = message;
  elements.modelStatus.className = `model-status ${kind}`.trim();
}

function updateModelBadge(data) {
  if (data?.configured) {
    setBadge(elements.modelBadge, `model: ${data.model_name || "configured"}`, "good");
  } else {
    setBadge(elements.modelBadge, "model off", "neutral");
  }
}

function modelPayload() {
  return {
    base_url: elements.modelBaseUrl.value.trim(),
    model_name: elements.modelName.value.trim(),
    api_key: elements.modelApiKey.value.trim(),
    keep_key: elements.modelKeepKey.checked,
  };
}

async function loadModelSettings(showStatus = true) {
  const data = await api("/api/model");
  elements.modelBaseUrl.value = data.base_url || "";
  elements.modelName.value = data.model_name || "";
  elements.modelApiKey.value = "";
  elements.modelApiKey.placeholder = data.api_key_configured
    ? "已保存，留空保持不变"
    : "本地模型可留空";
  elements.modelKeepKey.checked = true;
  updateModelBadge(data);
  if (showStatus) {
    setModelStatus(
      data.configured ? `当前模型：${data.model_name}` : "尚未配置模型，技能对话会使用本地规则。",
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
  elements.modelSave.disabled = true;
  elements.modelTest.disabled = true;
  setModelStatus("保存中…");
  try {
    const data = await api("/api/model", {
      method: "POST",
      body: JSON.stringify(modelPayload()),
    });
    updateModelBadge(data);
    elements.modelApiKey.value = "";
    elements.modelApiKey.placeholder = data.api_key_configured
      ? "已保存，留空保持不变"
      : "本地模型可留空";
    setModelStatus("配置已保存。建议点击“测试连接”确认模型可用。", "good");
    await refreshHealth();
  } catch (error) {
    setModelStatus(`保存失败：${error.message}`, "error");
  } finally {
    elements.modelSave.disabled = false;
    elements.modelTest.disabled = false;
  }
}

async function testModelConnection() {
  elements.modelTest.disabled = true;
  elements.modelSave.disabled = true;
  setModelStatus("正在测试模型连接…");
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
    elements.modelTest.disabled = false;
    elements.modelSave.disabled = false;
  }
}

async function clearModelSettings() {
  if (!window.confirm("清除本机保存的模型地址、模型名和 API Key？")) return;
  elements.modelClear.disabled = true;
  try {
    await api("/api/model/clear", { method: "POST" });
    await loadModelSettings(true);
    await refreshHealth();
  } catch (error) {
    setModelStatus(`清除失败：${error.message}`, "error");
  } finally {
    elements.modelClear.disabled = false;
  }
}

const OPTION_LABELS = {
  train_new: "新数据集重新训练",
  use_formal_3000: "使用正式 3000 样本模型（仅评估）",
  all: "全部信道",
  fresh: "独立生成新波形池（可生成少量信号）",
  nominal: "沿用 nominal 指纹强度（qpsk_nominal_v1）",
  custom: "自定义 8 项指纹强度",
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
  return OPTION_LABELS[value] || value;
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

function setSkillSending(sending) {
  state.sending = sending;
  elements.skillSubmit.disabled = sending;
  elements.skillReset.disabled = sending;
  for (const button of elements.skillSelector.querySelectorAll("button")) {
    button.disabled = sending;
  }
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
    title.textContent = "源信号：每次独立生成";
    const help = document.createElement("p");
    help.className = "param-help";
    help.textContent = "按本次设置的数量重新合成，不读取或扩展旧波形池。相同种子与参数可复现相同信号。";
    const input = document.createElement("input");
    input.type = "hidden";
    input.dataset.input = "value";
    input.value = "fresh";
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

  if (parameter.kind === "enum") {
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
      option.textContent = choiceLabel(choice);
      select.append(option);
    }
    select.value = parameter.form_default ?? "";
    wrapper.append(select);
  } else if (parameter.kind === "list" && parameter.choices.length) {
    wrapper.classList.add("choice-group");
    const choices = document.createElement("div");
    choices.className = "choice-grid";
    const selected = new Set(parameter.form_default || []);
    const checkboxes = [];
    for (const choice of parameter.choices) {
      const choiceLabelElement = document.createElement("label");
      choiceLabelElement.className = "choice-item";
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.dataset.choice = "";
      checkbox.value = choice;
      checkbox.checked = selected.has(choice);
      const text = document.createElement("span");
      text.textContent = choiceLabel(choice);
      choiceLabelElement.append(checkbox, text);
      choices.append(choiceLabelElement);
      checkboxes.push(checkbox);
    }
    if (scope === "fingerprint_detect" && parameter.key === "conditions") {
      const allLabel = document.createElement("label");
      allLabel.className = "choice-item";
      const all = document.createElement("input");
      all.type = "checkbox";
      const syncAll = () => {
        all.checked = checkboxes.every((checkbox) => checkbox.checked);
        all.indeterminate = !all.checked && checkboxes.some((checkbox) => checkbox.checked);
      };
      all.addEventListener("change", () => {
        for (const checkbox of checkboxes) checkbox.checked = all.checked;
        syncAll();
      });
      for (const checkbox of checkboxes) checkbox.addEventListener("change", syncAll);
      syncAll();
      allLabel.append(all, "全部信道");
      choices.prepend(allLabel);
    }
    wrapper.append(choices);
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

function renderImpairmentFields(skill) {
  const wrapper = document.createElement("div");
  wrapper.className = "param-field impairment-field";

  const title = document.createElement("div");
  title.className = "param-label";
  title.textContent = "8 项指纹强度（profile_mode=custom 时生效）";
  wrapper.append(title);

  const help = document.createElement("p");
  help.className = "param-help";
  help.textContent = "选择“自定义 8 项指纹强度”后可调整；沿用 nominal 时这些值不会写入计划。";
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
    note.textContent = "数据集、检测结果和输出目录自动串联，全部产物保存在新的运行目录；提交后先确认计划。";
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
      renderStageFields(stage, container, defaults);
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
    state.pipelinePreset = elements.skillPreset.value;
    return;
  }
  renderStageFields(skill, elements.paramFields);
}

function renderStageFields(skill, container, defaults = {}) {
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
}

function resetSkillSelection() {
  if (state.sending) return;
  updateSkillSelection(null);
  elements.paramFields.replaceChildren();
  clearParamErrors();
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
        errors.push(`请至少选择一个 ${key}`);
      }
      continue;
    }
    const input = field.querySelector("[data-input]");
    if (!input || input.disabled) continue;
    const raw = input.value.trim();
    if (raw === "") {
      if (input.required) errors.push("请填写所选输入文件的路径。");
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
        .split(",")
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
  if (state.sending) return;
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
  setSkillSending(true);
  try {
    const data = await api(`/api/skills/${encodeURIComponent(skill.skill_id)}/plan`, {
      method: "POST",
      body: JSON.stringify({
        thread_id: THREAD_ID,
        preset: elements.skillPreset.value,
        params,
        input_mode: inputMode,
        output_parent: outputParent,
      }),
    });
    applyChatState(data, latestRunIdFromMessages(data.messages));
  } catch (error) {
    showParamErrors(error.message);
    localEvent("error", error.message);
  } finally {
    setSkillSending(false);
  }
}

async function loadSkills() {
  const data = await api("/api/skills");
  state.skillsById = Object.fromEntries(data.skills.map((skill) => [skill.skill_id, skill]));
  renderSkillButtons();
}

async function bootstrap() {
  try {
    await refreshHealth();
    await loadModelSettings(false);
    await loadSkills();
    await loadChat();
  } catch (error) {
    setBadge(elements.healthBadge, "backend unavailable", "error");
    elements.toolCount.textContent = error.message;
  }
}

elements.skillForm.addEventListener("submit", submitSkillPlan);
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
elements.newTaskButton.addEventListener("click", resetSkillSelection);
elements.refreshButton.addEventListener("click", () => loadChat());
elements.modelButton.addEventListener("click", openModelDialog);
elements.modelForm.addEventListener("submit", saveModelSettings);
elements.modelTest.addEventListener("click", testModelConnection);
elements.modelClear.addEventListener("click", clearModelSettings);
elements.modelClose.addEventListener("click", () => elements.modelDialog.close());
elements.modelDialog.addEventListener("click", (event) => {
  if (event.target === elements.modelDialog) elements.modelDialog.close();
});

bootstrap();
