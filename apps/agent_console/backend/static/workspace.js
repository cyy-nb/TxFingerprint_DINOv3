function workspaceStorage(key, fallback = null) {
  try {
    return JSON.parse(localStorage.getItem(key)) ?? fallback;
  } catch {
    return fallback;
  }
}

function saveWorkspaceStorage(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    workspaceNotice("浏览器无法保存本地草稿；项目和运行记录仍保存在服务端。");
  }
}

function workspaceNotice(message, error = false) {
  elements.workspaceNotice.textContent = message;
  elements.workspaceNotice.hidden = !message;
  elements.workspaceNotice.classList.toggle("error", error);
}

function workspaceLocked() {
  return state.workspaceBusy || Boolean(state.deletingRunId);
}

function rememberWorkspace() {
  saveWorkspaceStorage(WORKSPACE_SELECTION_KEY, {
    threadId: state.threadId,
    projectId: state.selectedProjectId,
    expanded: [...state.expandedProjectIds],
  });
}

function draftControls() {
  return [...elements.skillForm.querySelectorAll("input,select,textarea")].filter(
    (control) => control.dataset?.transient === undefined,
  );
}

function saveThreadDraft() {
  if (!state.threadId || state.restoringDraft) return;
  const draft = {
    version: 1,
    skillId: state.selectedSkillId,
    preset: elements.skillPreset.value,
    selectedRunId: state.selectedRunId,
    message: elements.chatMessage.value,
    controls: draftControls().map((control) => ({
      value: control.value,
      checked: control.checked,
    })),
    expanded: [...elements.paramFields.querySelectorAll("details")].map((detail) => detail.open),
  };
  state.draftsByThread[state.threadId] = draft;
  saveWorkspaceStorage(DRAFT_KEY_PREFIX + state.threadId, draft);
}

function restoreThreadDraft() {
  state.restoringDraft = true;
  try {
    updateSkillSelection(null);
    elements.paramFields.replaceChildren();
    clearParamErrors();
    elements.skillPreset.value = "smoke";
    elements.outputMode.value = "auto";
    elements.outputPath.value = "";
    syncOutputMode();
    const draft = state.draftsByThread[state.threadId] || workspaceStorage(DRAFT_KEY_PREFIX + state.threadId);
    state.selectedRunId = draft?.selectedRunId || null;
    elements.chatMessage.value = draft?.message || "";
    resizeChatMessage();
    setChatFeedback("");
    if (draft?.version !== 1 || !state.skillsById[draft.skillId]) return;
    selectSkill(draft.skillId);
    elements.skillPreset.value = draft.preset === "formal" ? "formal" : "smoke";
    renderParamFields(state.skillsById[draft.skillId]);
    const controls = draftControls();
    let savedControls = draft.controls || [];
    const generatedIndex = controls.findIndex((control) => control.dataset?.generatedChannels !== undefined);
    if (generatedIndex >= 0 && savedControls[generatedIndex]?.value === "sig53") {
      savedControls = [
        ...savedControls.slice(0, generatedIndex),
        { value: controls[generatedIndex].value },
        ...savedControls.slice(generatedIndex),
      ];
    }
    const channelIndex = controls.findIndex((control) => control.dataset?.channelSelection !== undefined);
    const oldChannelCount = savedControls.length - controls.length + 1;
    if (channelIndex >= 0 && oldChannelCount > 1 && savedControls[channelIndex]?.value === "on") {
      const previous = savedControls.slice(channelIndex + 1, channelIndex + oldChannelCount);
      savedControls = [
        ...savedControls.slice(0, channelIndex),
        { value: previous.filter((control) => control.checked).map((control) => control.value).join(",") },
        ...savedControls.slice(channelIndex + oldChannelCount),
      ];
    }
    if (controls.length === savedControls.length) {
      controls.forEach((control, index) => {
        control.value = savedControls[index].value;
        if (control.type === "checkbox") control.checked = savedControls[index].checked;
      });
      if (generatedIndex >= 0) {
        controls[generatedIndex].dispatchEvent(new Event("restore-channels"));
        controls[generatedIndex].dispatchEvent(new Event("change"));
      }
      for (const control of elements.paramFields.querySelectorAll("select,input[data-choice]")) {
        control.dispatchEvent(new Event("change", { bubbles: true }));
      }
      for (const control of elements.paramFields.querySelectorAll("input[type=number]")) {
        control.dispatchEvent(new Event("input", { bubbles: true }));
      }
    }
    [...elements.paramFields.querySelectorAll("details")].forEach((detail, index) => {
      detail.open = Boolean(draft.expanded?.[index]);
    });
    syncOutputMode();
  } finally {
    state.restoringDraft = false;
  }
}

function renderWorkspaceContext() {
  const thread = state.threads.find((item) => item.id === state.threadId);
  const project = state.projects.find((item) => item.id === state.selectedProjectId);
  const sending = sendingInThread();
  elements.currentProjectLabel.textContent = project?.name || "未分组";
  elements.currentThreadTitle.textContent = thread?.title || (project ? project.name : "开始新的聊天");
  elements.threadSummary.textContent = thread
    ? "对话和实验结果保存在当前聊天中。"
    : "点击左侧“新聊天”开始。";
  elements.projectContext.textContent = project ? `新聊天将归入「${project.name}」` : "新聊天将保存在未分组中";
  elements.skillSubmit.disabled = !state.threadId || workspaceLocked() || sending;
  syncChatComposer();
  elements.skillReset.disabled = workspaceLocked() || sending;
  elements.newTaskButton.disabled = !state.threadId || workspaceLocked() || sending;
  for (const button of elements.skillSelector.querySelectorAll("button")) {
    button.disabled = !state.threadId || workspaceLocked() || sending;
  }
  elements.newChatButton.disabled = workspaceLocked();
  elements.newProjectButton.disabled = workspaceLocked();
}

function sidebarButton(text, action, className = "") {
  const button = document.createElement("button");
  button.type = "button";
  button.className = className;
  button.textContent = text;
  button.addEventListener("click", () => {
    if (workspaceLocked()) return;
    Promise.resolve(action()).catch((error) => workspaceNotice(error.message, true));
  });
  return button;
}

function closeWorkspaceMenus(except = null) {
  for (const menu of document.querySelectorAll(".workspace-menu[open]")) {
    if (menu !== except) menu.open = false;
  }
}

function workspaceMenu(label, actions) {
  const menu = document.createElement("details");
  menu.className = "workspace-menu";
  const summary = document.createElement("summary");
  summary.textContent = "⋯";
  summary.setAttribute("aria-label", `更多操作：${label}`);
  summary.addEventListener("click", () => closeWorkspaceMenus(menu));
  menu.addEventListener("pointerleave", (event) => {
    if (event.pointerType !== "touch") menu.open = false;
  });
  menu.addEventListener("focusout", (event) => {
    if (!menu.contains(event.relatedTarget)) menu.open = false;
  });
  const content = document.createElement("div");
  content.className = "workspace-menu-items";
  for (const [text, action, className] of actions) {
    content.append(sidebarButton(text, () => {
      menu.open = false;
      return action();
    }, className));
  }
  menu.append(summary, content);
  return menu;
}

function threadEntry(thread, nested = false) {
  const row = document.createElement("div");
  row.className = `thread-entry${nested ? " nested" : ""}`;
  row.classList.toggle("selected", thread.id === state.threadId);
  const button = sidebarButton(thread.title, () => switchThread(thread.id), "thread-link");
  button.title = `${thread.title} · ${thread.run_count} 个任务 · ${formatHistoryTime(thread.updated_at)}`;
  button.setAttribute("aria-current", thread.id === state.threadId ? "page" : "false");
  if (thread.last_status === "running") button.classList.add("is-running");
  row.append(button, workspaceMenu(thread.title, [
    ["重命名聊天", () => openWorkspaceDialog("rename-thread", thread)],
    ["移动到项目", () => openMoveThread(thread)],
    ["删除聊天", () => deleteWorkspaceThread(thread.id), "workspace-menu-danger"],
  ]));
  return row;
}

function renderWorkspace() {
  const query = elements.workspaceSearch.value.trim().toLocaleLowerCase();
  const matches = (value) => String(value).toLocaleLowerCase().includes(query);
  elements.projectList.replaceChildren();
  const ungrouped = sidebarButton("◇  未分组", () => selectWorkspaceProject(null), "project-link ungrouped-link");
  ungrouped.classList.toggle("selected", !state.selectedProjectId);
  elements.projectList.append(ungrouped);
  for (const project of state.projects) {
    const threads = state.threads.filter((thread) => thread.project_id === project.id);
    if (query && !matches(project.name) && !threads.some((thread) => matches(thread.title))) continue;
    const block = document.createElement("div");
    block.className = "project-block";
    const row = document.createElement("div");
    row.className = "project-row";
    row.classList.toggle("selected", project.id === state.selectedProjectId);
    const expanded = query || state.expandedProjectIds.has(project.id);
    const toggle = sidebarButton(expanded ? "▾" : "▸", () => {
      if (state.expandedProjectIds.has(project.id)) state.expandedProjectIds.delete(project.id);
      else state.expandedProjectIds.add(project.id);
      rememberWorkspace();
      renderWorkspace();
    }, "project-toggle");
    toggle.setAttribute("aria-label", `${expanded ? "折叠" : "展开"}项目：${project.name}`);
    toggle.setAttribute("aria-expanded", String(Boolean(expanded)));
    const button = sidebarButton(`▱  ${project.name}`, () => selectWorkspaceProject(project.id), "project-link");
    button.title = `${project.name} · ${project.thread_count} 个聊天`;
    row.append(toggle, button, workspaceMenu(project.name, [
      ["重命名项目", () => openWorkspaceDialog("rename-project", project)],
      ["删除项目", () => deleteWorkspaceProject(project.id), "workspace-menu-danger"],
    ]));
    block.append(row);
    if (expanded) {
      const children = document.createElement("div");
      children.className = "project-threads";
      for (const thread of threads.filter((item) => !query || matches(project.name) || matches(item.title))) {
        children.append(threadEntry(thread, true));
      }
      if (!threads.length) {
        const note = document.createElement("p");
        note.className = "sidebar-hint";
        note.textContent = "暂无聊天，选中项目后点击新聊天";
        children.append(note);
      }
      block.append(children);
    }
    elements.projectList.append(block);
  }
  elements.threadList.replaceChildren();
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const yesterday = new Date(today);
  yesterday.setDate(yesterday.getDate() - 1);
  let previousGroup = null;
  const threads = state.threads.filter((thread) => matches(thread.title) || matches(
    state.projects.find((project) => project.id === thread.project_id)?.name || "",
  ));
  for (const thread of threads) {
    const updated = new Date(thread.updated_at);
    const group = updated >= today ? "今天" : updated >= yesterday ? "昨天" : "更早";
    if (group !== previousGroup) {
      const heading = document.createElement("p");
      heading.className = "recent-date";
      heading.textContent = group;
      elements.threadList.append(heading);
      previousGroup = group;
    }
    elements.threadList.append(threadEntry(thread));
  }
  if (!threads.length) {
    const empty = document.createElement("p");
    empty.className = "sidebar-hint";
    empty.textContent = query ? "没有匹配的聊天" : "还没有聊天，点击上方新聊天开始";
    elements.threadList.append(empty);
  }
  renderWorkspaceContext();
}

async function loadWorkspace() {
  const requestVersion = ++state.workspaceRequestVersion;
  const data = await api("/api/workspace");
  if (requestVersion !== state.workspaceRequestVersion) return;
  const signature = JSON.stringify(data);
  state.projects = data.projects || [];
  state.threads = data.threads || [];
  if (signature !== state.workspaceSignature) {
    state.workspaceSignature = signature;
    renderWorkspace();
  }
}

async function switchThread(threadId) {
  if (workspaceLocked()) return;
  const thread = state.threads.find((item) => item.id === threadId);
  if (!thread) return;
  saveThreadDraft();
  state.workspaceBusy = true;
  ++state.viewVersion;
  state.threadId = threadId;
  state.sending = sendingInThread(threadId);
  state.selectedProjectId = thread.project_id;
  if (thread.project_id) state.expandedProjectIds.add(thread.project_id);
  closeEvents();
  state.messages = [];
  state.runsById = {};
  state.chatSignature = null;
  state.chatHint = DEFAULT_CHAT_HINT;
  elements.historyNotice.hidden = true;
  restoreThreadDraft();
  const preferredRunId = state.selectedRunId;
  renderThread();
  renderWorkspace();
  rememberWorkspace();
  try {
    await loadChat(preferredRunId);
  } catch (error) {
    workspaceNotice(`聊天加载失败，可点击刷新重试：${error.message}`, true);
  } finally {
    state.workspaceBusy = false;
    renderWorkspaceContext();
  }
}

async function selectWorkspaceProject(projectId) {
  if (workspaceLocked()) return;
  const thread = state.threads.find((item) => item.project_id === projectId);
  if (thread) return switchThread(thread.id);
  saveThreadDraft();
  ++state.viewVersion;
  state.threadId = null;
  state.sending = false;
  state.selectedProjectId = projectId;
  state.selectedRunId = null;
  state.messages = [];
  state.runsById = {};
  state.chatSignature = null;
  state.chatHint = DEFAULT_CHAT_HINT;
  closeEvents();
  updateSkillSelection(null);
  elements.chatMessage.value = "";
  resizeChatMessage();
  setChatFeedback("");
  elements.paramFields.replaceChildren();
  renderThread();
  renderWorkspace();
  rememberWorkspace();
}

async function startNewChat() {
  if (workspaceLocked()) return;
  saveThreadDraft();
  state.workspaceBusy = true;
  renderWorkspaceContext();
  try {
    const data = await api("/api/threads", {
      method: "POST",
      body: JSON.stringify({ project_id: state.selectedProjectId }),
    });
    await loadWorkspace();
    state.workspaceBusy = false;
    await switchThread(data.thread.id);
    elements.chatMessage.focus();
  } finally {
    state.workspaceBusy = false;
    renderWorkspaceContext();
  }
}

function openWorkspaceDialog(action, record = null) {
  if (workspaceLocked()) return;
  state.workspaceDialogAction = { action, id: record?.id };
  const isThread = action === "rename-thread";
  elements.workspaceDialogTitle.textContent = action === "create-project" ? "新建项目" : isThread ? "重命名聊天" : "重命名项目";
  elements.workspaceNameLabel.textContent = isThread ? "聊天名称" : "项目名称";
  elements.workspaceDialogDescription.textContent = "只整理记录，不启动实验，也不移动已有文件。";
  elements.workspaceName.value = record?.name || record?.title || "";
  elements.workspaceFormError.hidden = true;
  elements.workspaceDialog.showModal();
  elements.workspaceName.focus();
}

async function submitWorkspaceName(event) {
  event.preventDefault();
  if (workspaceLocked()) return;
  const { action, id } = state.workspaceDialogAction;
  state.workspaceBusy = true;
  elements.workspaceFormSubmit.disabled = true;
  elements.workspaceFormCancel.disabled = true;
  try {
    const isThread = action === "rename-thread";
    const data = await api(action === "create-project" ? "/api/projects" : `/api/${isThread ? "threads" : "projects"}/${encodeURIComponent(id)}`, {
      method: action === "create-project" ? "POST" : "PATCH",
      body: JSON.stringify({ [isThread ? "title" : "name"]: elements.workspaceName.value.trim() }),
    });
    await loadWorkspace();
    elements.workspaceDialog.close();
    state.workspaceBusy = false;
    if (action === "create-project") {
      state.expandedProjectIds.add(data.project.id);
      await selectWorkspaceProject(data.project.id);
    }
    renderWorkspace();
  } catch (error) {
    elements.workspaceFormError.textContent = error.message;
    elements.workspaceFormError.hidden = false;
  } finally {
    state.workspaceBusy = false;
    elements.workspaceFormSubmit.disabled = false;
    elements.workspaceFormCancel.disabled = false;
    renderWorkspaceContext();
  }
}

function openMoveThread(thread) {
  if (workspaceLocked()) return;
  state.moveThreadId = thread.id;
  elements.moveThreadDescription.textContent = thread.title;
  elements.moveThreadProject.replaceChildren();
  for (const project of [{ id: "", name: "未分组" }, ...state.projects]) {
    const option = document.createElement("option");
    option.value = project.id;
    option.textContent = project.name;
    elements.moveThreadProject.append(option);
  }
  elements.moveThreadProject.value = thread.project_id || "";
  elements.moveThreadError.hidden = true;
  elements.moveThreadDialog.showModal();
}

async function submitThreadMove(event) {
  event.preventDefault();
  if (workspaceLocked()) return;
  state.workspaceBusy = true;
  elements.moveThreadSubmit.disabled = true;
  elements.moveThreadCancel.disabled = true;
  try {
    const data = await api(`/api/threads/${encodeURIComponent(state.moveThreadId)}`, {
      method: "PATCH",
      body: JSON.stringify({ project_id: elements.moveThreadProject.value || null }),
    });
    if (state.threadId === data.thread.id) state.selectedProjectId = data.thread.project_id;
    if (data.thread.project_id) state.expandedProjectIds.add(data.thread.project_id);
    await loadWorkspace();
    rememberWorkspace();
    renderWorkspace();
    elements.moveThreadDialog.close();
  } catch (error) {
    elements.moveThreadError.textContent = error.message;
    elements.moveThreadError.hidden = false;
  } finally {
    state.workspaceBusy = false;
    elements.moveThreadSubmit.disabled = false;
    elements.moveThreadCancel.disabled = false;
    renderWorkspaceContext();
  }
}

async function initializeWorkspace() {
  const saved = workspaceStorage(WORKSPACE_SELECTION_KEY, {});
  state.expandedProjectIds = new Set(Array.isArray(saved.expanded) ? saved.expanded : []);
  await loadWorkspace();
  const selected = state.threads.find((thread) => thread.id === saved.threadId) || state.threads[0];
  if (selected) await switchThread(selected.id);
  else if (state.projects.some((project) => project.id === saved.projectId)) await selectWorkspaceProject(saved.projectId);
  else await startNewChat();
  startPolling();
}

async function deleteWorkspaceThread(threadId) {
  if (workspaceLocked()) return;
  const deletingCurrent = threadId === state.threadId;
  const projectId = state.selectedProjectId;
  state.workspaceBusy = true;
  renderWorkspaceContext();
  try {
    await api(`/api/threads/${encodeURIComponent(threadId)}`, {
      method: "DELETE",
      body: JSON.stringify({ confirmation: true, thread_id: threadId }),
    });
    delete state.draftsByThread[threadId];
    try {
      localStorage.removeItem(DRAFT_KEY_PREFIX + threadId);
    } catch {
      workspaceNotice("聊天已删除，但浏览器草稿清理失败。", true);
    }
    if (deletingCurrent) {
      ++state.viewVersion;
      state.threadId = null;
      state.selectedRunId = null;
      state.messages = [];
      state.runsById = {};
      state.chatSignature = null;
      closeEvents();
    }
    await loadWorkspace();
    state.workspaceBusy = false;
    if (deletingCurrent) {
      const next = state.threads.find((thread) => thread.project_id === projectId) || state.threads[0];
      if (next) await switchThread(next.id);
      else await selectWorkspaceProject(projectId);
    }
    rememberWorkspace();
    workspaceNotice("聊天已从列表移除；实验数据、报告、模型和任务文件均保留。");
  } catch (error) {
    workspaceNotice(error.message, true);
  } finally {
    state.workspaceBusy = false;
    renderWorkspaceContext();
  }
}

async function deleteWorkspaceProject(projectId) {
  if (workspaceLocked()) return;
  state.workspaceBusy = true;
  renderWorkspaceContext();
  try {
    const receipt = await api(`/api/projects/${encodeURIComponent(projectId)}`, { method: "DELETE" });
    const deletedThreadIds = new Set(receipt.deleted_thread_ids);
    const deletingCurrent = deletedThreadIds.has(state.threadId);
    let draftCleanupFailed = false;
    for (const threadId of deletedThreadIds) {
      delete state.draftsByThread[threadId];
      try {
        localStorage.removeItem(DRAFT_KEY_PREFIX + threadId);
      } catch {
        draftCleanupFailed = true;
      }
    }
    state.expandedProjectIds.delete(projectId);
    if (state.selectedProjectId === projectId) state.selectedProjectId = null;
    if (deletingCurrent) {
      ++state.viewVersion;
      state.threadId = null;
      state.selectedRunId = null;
      state.messages = [];
      state.runsById = {};
      state.chatSignature = null;
      closeEvents();
    }
    await loadWorkspace();
    state.workspaceBusy = false;
    if (deletingCurrent) {
      const next = state.threads[0];
      if (next) await switchThread(next.id);
      else await selectWorkspaceProject(null);
    }
    rememberWorkspace();
    renderWorkspace();
    workspaceNotice(`项目及其中 ${receipt.deleted_threads} 个聊天已删除；实验文件均保留。${draftCleanupFailed ? "部分浏览器草稿清理失败。" : ""}`, draftCleanupFailed);
  } catch (error) {
    workspaceNotice(error.message, true);
  } finally {
    state.workspaceBusy = false;
    renderWorkspaceContext();
  }
}

function bindWorkspaceEvents() {
  document.addEventListener("pointerdown", (event) => {
    for (const menu of document.querySelectorAll(".workspace-menu[open]")) {
      if (!menu.contains(event.target)) menu.open = false;
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    const menus = [...document.querySelectorAll(".workspace-menu[open]")];
    closeWorkspaceMenus();
    if (menus.length) {
      event.preventDefault();
      menus[0].querySelector("summary").focus();
    }
  });
  elements.newChatButton.addEventListener("click", () => startNewChat().catch((error) => workspaceNotice(error.message, true)));
  elements.newProjectButton.addEventListener("click", () => openWorkspaceDialog("create-project"));
  elements.workspaceSearch.addEventListener("input", renderWorkspace);
  elements.workspaceForm.addEventListener("submit", submitWorkspaceName);
  elements.workspaceFormCancel.addEventListener("click", () => elements.workspaceDialog.close());
  elements.moveThreadForm.addEventListener("submit", submitThreadMove);
  elements.moveThreadCancel.addEventListener("click", () => elements.moveThreadDialog.close());
  for (const dialog of [elements.workspaceDialog, elements.moveThreadDialog]) {
    dialog.addEventListener("cancel", (event) => {
      if (state.workspaceBusy) event.preventDefault();
    });
  }
  elements.skillForm.addEventListener("input", saveThreadDraft);
  elements.skillForm.addEventListener("change", saveThreadDraft);
  window.addEventListener("beforeunload", saveThreadDraft);
}
