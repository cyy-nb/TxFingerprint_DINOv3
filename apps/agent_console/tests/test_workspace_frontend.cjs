const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

function harness() {
  const nodes = new Map();
  const storage = new Map();
  const frames = [];
  const created = [];
  const documentListeners = {};
  const node = () => ({
    value: "", hidden: false, disabled: false, textContent: "", dataset: {}, style: {},
    children: [], listeners: {}, scrollTop: 0, scrollHeight: 1000, clientHeight: 200,
    addEventListener(type, listener) { this.listeners[type] = listener; },
    append(...children) { this.children.push(...children); },
    prepend(...children) { this.children.unshift(...children); },
    replaceChildren(...children) { this.children = children; },
    setAttribute(name, value) { this[name] = value; },
    getBoundingClientRect() { return { top: this.top || 0 }; },
    showModal() { this.open = true; },
    close() { this.open = false; },
    focus() { this.focused = true; },
    contains(target) { return target === this || this.children.some((child) => child.contains(target)); },
    querySelector(selector) { return selector === "summary" ? this.children[0] : null; },
    querySelectorAll(selector) {
      return this.children.flatMap((child) => [
        ...(child.className?.split(" ").includes(selector.slice(1)) ? [child] : []),
        ...child.querySelectorAll(selector),
      ]);
    },
    classList: { toggle() {} },
  });
  const context = vm.createContext({
    console,
    document: { createElement() { const element = node(); created.push(element); return element; },
      addEventListener(type, listener) { documentListeners[type] = listener; },
      querySelectorAll() { return created.filter((element) => element.className === "workspace-menu" && element.open); },
      querySelector(selector) {
      if (!nodes.has(selector)) nodes.set(selector, node());
      return nodes.get(selector);
    } },
    window: { addEventListener() {}, requestAnimationFrame(callback) { frames.push(callback); } },
    localStorage: {
      getItem(key) { return storage.get(key) ?? null; },
      setItem(key, value) { storage.set(key, value); },
      removeItem(key) { storage.delete(key); },
    },
    fetch() { throw new Error("Unexpected network request"); },
  });
  const staticRoot = path.join(__dirname, "..", "backend", "static");
  vm.runInContext(readFileSync(path.join(staticRoot, "workspace.js"), "utf8"), context);
  const source = readFileSync(path.join(staticRoot, "app.js"), "utf8")
    .replace(/bindWorkspaceEvents\(\);\s*bootstrap\(\);\s*$/, "");
  vm.runInContext(source, context);
  vm.runInContext("globalThis.hooks = { state, elements, loadChat, applyChatState, selectRun, startNewChat, switchThread, saveThreadDraft, renderThread, workspaceMenu, threadEntry, bindWorkspaceEvents, deleteWorkspaceThread, deleteWorkspaceProject, renderWorkspace, submitChat, submitSkillPlan, executeRun, bootstrap };", context);
  return { context, hooks: context.hooks, storage, documentListeners, flushFrames() {
    while (frames.length) frames.shift()();
  } };
}

function transcriptHarness() {
  const instance = harness();
  const rendered = [];
  instance.context.recordMessage = (message, run) => rendered.push({ message, run });
  vm.runInContext(`
    createChatMessage = (message, run) => {
      recordMessage(message, run);
      const row = document.createElement("div");
      const bubble = document.createElement("div");
      row.append(bubble);
      return { row, bubble };
    };
    connectEvents = () => {};
  `, instance.context);
  instance.hooks.state.threadId = "conversation";
  return { ...instance, rendered };
}

function completedRun(id, createdAt) {
  return { id, created_at: createdAt, status: "completed", request: id,
    messages: [{ role: "assistant", kind: "complete", content: id }] };
}

test("saved plans show the current fingerprint strength label", () => {
  const { hooks, context } = harness();
  const label = "沿用 3000 场景主实验的指纹强度";
  hooks.state.skillsById.signal_synthesis = {
    parameters: [{ key: "profile_mode", choice_labels: { nominal: label } }],
  };
  context.message = { role: "assistant", kind: "plan", content: "- 指纹强度：沿用 qpsk_nominal_v1" };
  const bubble = vm.runInContext("createChatMessage(message).bubble", context);
  assert.equal(bubble.querySelectorAll(".bubble-text")[0].textContent, `- 指纹强度：${label}`);
});

test("detection choices and select-all follow the current dataset", async () => {
  const { hooks, context } = harness();
  hooks.state.threadId = "conversation";
  const pending = [];
  const queue = [];
  Object.assign(context, {
    URLSearchParams,
    setTimeout(callback) { queue.push(callback); },
    clearTimeout() {},
    requestConditions(url) { return new Promise((resolve) => pending.push({ url, resolve })); },
  });
  const { choices, mode, pathField, selection, field } = vm.runInContext(`
    api = requestConditions;
    const detectionInput = document.createElement("div");
    const mode = document.createElement("select");
    mode.value = "auto";
    const pathField = document.createElement("input");
    detectionInput.querySelector = (selector) => selector === "[data-input-mode]" ? mode : pathField;
    const selection = document.createElement("input");
    selection.value = "awgn";
    const field = document.createElement("div");
    field.isConnected = true;
    const choices = document.createElement("div");
    field.querySelector = () => choices;
    bindDatasetChannels({
      querySelector: (selector) => selector.includes('"data"') ? detectionInput : field,
    }, selection, "fingerprint_detect");
    ({ choices, mode, pathField, selection, field });
  `, context);
  const first = queue.shift()();
  mode.value = "manual";
  pathField.value = "custom K.h5";
  mode.listeners.change();
  const second = queue.shift()();
  assert.match(pending[1].url, /input_mode=manual&data=custom\+K.h5/);
  pending[1].resolve({ data: "custom K.h5", conditions: ["rician_k-3p5", "rician_k15"] });
  await second;
  pending[0].resolve({ data: "history.h5", conditions: ["awgn"] });
  await first;
  assert.equal(field.dataset.resolvedDataset, "custom K.h5");
  assert.equal(choices.children[1].children[1].textContent, "Rician K=-3.5 dB");
  assert.equal(choices.children[2].children[1].textContent, "Rician K=15 dB");
  const all = choices.children[0].children[0];
  all.checked = true;
  all.listeners.change();
  assert.equal(selection.value, "rician_k-3p5,rician_k15");
});

test("Rician channel entry accepts signed, decimal and zero values", () => {
  const { context } = harness();
  const names = vm.runInContext(
    '["15", "-3.5", "-0", "0.00001", "4 dB", "99999"].map(ricianName)', context,
  );
  assert.deepEqual(Array.from(names), ["rician_k15", "rician_k-3p5", "rician_k0", "rician_k1e-05", null, null]);
});

test("image deletion preview stays in the dialogue and shows its distinct confirmation", () => {
  const { hooks, rendered } = transcriptHarness();
  const run = completedRun("imaging", "2026-12-16T01:00:00Z");
  const preview = { role: "assistant", kind: "image_delete_preview", run_id: run.id, content: "找到 2 张图片。" };
  hooks.applyChatState({ thread_id: "conversation", runs: { [run.id]: run }, messages: [preview] });
  assert.ok(rendered.some(({ message }) => message.kind === "image_delete_preview"));
  assert.equal(hooks.elements.chatMessage.placeholder, "例如：确认删除图片");
});

test("failure evidence appears in the chat and model analysis has a source label", () => {
  const { hooks, rendered, context } = transcriptHarness();
  const id = "failed-detection";
  const evidence = {
    run_id: id, stage: "指纹检测/训练", exit_code: 1, reason: "IndexError: array is 1-dimensional",
    excerpt: "predict.py, line 111\nIndexError: array is 1-dimensional",
  };
  const failed = { role: "assistant", kind: "error", run_id: id, content: "任务未完成" };
  const diagnosis = { role: "assistant", kind: "diagnostic", run_id: id, content: "验证集为空" };
  const explanation = { role: "assistant", kind: "failure_explanation_cloud", run_id: id, content: "请更换检测输入文件。" };
  const run = { id, status: "failed", result_view: { failure_diagnostic: evidence }, messages: [failed] };
  hooks.applyChatState({ thread_id: "conversation", runs: { [id]: run }, messages: [failed, diagnosis, explanation] });
  assert.ok(rendered.some(({ message }) => message.kind === "failure_notice" && message.content.includes("IndexError")));
  assert.ok(rendered.some(({ message }) => message.kind === "diagnostic" && message.failureEvidence === evidence));
  assert.ok(rendered.some(({ message }) => message.kind === "failure_explanation_cloud" && !message.failureEvidence));
  assert.equal(vm.runInContext('chatTag({ role: "assistant", kind: "failure_explanation_cloud" }).textContent', context), "云端模型分析");
  assert.equal(vm.runInContext('chatTag({ role: "assistant", kind: "failure_explanation_evidence" }).textContent', context), "本地证据说明");
});

test("only-chat mode sends an explicit conversation request without task hints", async () => {
  const { hooks, context } = transcriptHarness();
  const requests = [];
  context.recordChat = (path, options) => {
    requests.push([path, JSON.parse(options.body)]);
    return { thread_id: "conversation", runs: {}, messages: [] };
  };
  vm.runInContext("api = async (path, options) => recordChat(path, options); loadWorkspace = async () => {};", context);
  hooks.elements.chatMode.value = "conversation";
  hooks.elements.chatMode.listeners.change();
  assert.match(hooks.elements.chatMessage.placeholder, /随便聊聊/);
  assert.equal(hooks.elements.chatExamples.hidden, true);
  hooks.elements.chatMessage.value = "解释一下这个实验";
  await hooks.submitChat({ preventDefault() {} });
  assert.deepEqual(requests, [["/api/chat", {
    thread_id: "conversation", message: "解释一下这个实验", mode: "conversation",
  }]]);
});

test("a delayed response cannot replace another conversation", async () => {
  const { context, hooks } = harness();
  let resolveRequest;
  context.fetch = () => new Promise((resolve) => { resolveRequest = resolve; });
  hooks.state.threadId = "first";
  const pending = hooks.loadChat();
  hooks.state.threadId = "second";
  hooks.state.viewVersion += 1;
  hooks.state.runsById = { second_run: { id: "second_run" } };
  resolveRequest({ ok: true, json: async () => ({ thread_id: "first", messages: [], runs: { first_run: {} } }) });
  await pending;
  assert.deepEqual(Object.keys(hooks.state.runsById), ["second_run"]);
});

test("a pending chat does not lock another conversation", async () => {
  const { context, hooks, rendered } = transcriptHarness();
  const requests = [];
  let resolveFirst;
  context.requestChat = (requestPath, options = {}) => {
    if (requestPath === "/api/chat") {
      const payload = JSON.parse(options.body);
      requests.push(payload);
      if (payload.thread_id === "first") {
        return new Promise((resolve) => { resolveFirst = resolve; });
      }
      return Promise.resolve({
        thread_id: "second",
        runs: {},
        messages: [
          { role: "user", kind: "chat", content: payload.message },
          { role: "assistant", kind: "info", content: "second reply" },
        ],
      });
    }
    const threadId = decodeURIComponent(requestPath.split("/").at(-1));
    return Promise.resolve({ thread_id: threadId, runs: {}, messages: [] });
  };
  vm.runInContext("api = requestChat; loadWorkspace = async () => {};", context);
  hooks.state.threads = [
    { id: "first", title: "first", project_id: null },
    { id: "second", title: "second", project_id: null },
  ];
  hooks.state.threadId = "first";

  hooks.elements.chatMessage.value = "first message";
  const first = hooks.submitChat({ preventDefault() {} });
  assert.equal(hooks.state.sendingThreads.has("first"), true);
  assert.equal(hooks.state.sending, true);

  await hooks.switchThread("second");
  assert.equal(hooks.state.threadId, "second");
  assert.equal(hooks.state.sending, false);
  hooks.elements.chatMessage.value = "second message";
  await hooks.submitChat({ preventDefault() {} });
  assert.deepEqual(requests.map((request) => request.thread_id), ["first", "second"]);
  assert.equal(hooks.state.messages.at(-1).content, "second reply");

  resolveFirst({
    thread_id: "first",
    runs: {},
    messages: [
      { role: "user", kind: "chat", content: "first message" },
      { role: "assistant", kind: "info", content: "first reply" },
    ],
  });
  await first;
  assert.equal(hooks.state.threadId, "second");
  assert.equal(hooks.state.messages.at(-1).content, "second reply");
  assert.equal(hooks.state.sending, false);
  assert.equal(hooks.state.sendingThreads.size, 0);
  assert.equal(rendered.at(-1).message.content, "second reply");
});

test("sidebar menus dismiss on pointer exit, outside click, focus exit and Escape", () => {
  const { hooks, documentListeners } = harness();
  hooks.bindWorkspaceEvents();
  const first = hooks.workspaceMenu("one", [["rename", () => {}]]);
  const second = hooks.workspaceMenu("two", [["rename", () => {}]]);
  first.open = true;
  first.listeners.pointerleave({ pointerType: "mouse" });
  assert.equal(first.open, false);
  first.open = true;
  first.listeners.pointerleave({ pointerType: "touch" });
  assert.equal(first.open, true);
  documentListeners.pointerdown({ target: first.children[1].children[0] });
  assert.equal(first.open, true);
  second.children[0].listeners.click();
  assert.equal(first.open, false);
  second.open = true;
  documentListeners.pointerdown({ target: {} });
  assert.equal(second.open, false);
  first.open = true;
  first.listeners.focusout({ relatedTarget: first.children[1].children[0] });
  assert.equal(first.open, true);
  first.listeners.focusout({ relatedTarget: null });
  assert.equal(first.open, false);
  second.open = true;
  documentListeners.keydown({ key: "Escape", preventDefault() {} });
  assert.equal(second.open, false);
  assert.equal(second.children[0].focused, true);
});

test("chat menu deletes immediately without a confirmation or task-data deletion", () => {
  const { hooks, context } = harness();
  const deletions = [];
  context.recordDelete = (threadId) => deletions.push(threadId);
  vm.runInContext("deleteWorkspaceThread = async (threadId) => recordDelete(threadId);", context);
  const row = hooks.threadEntry({ id: "remove", title: "待删除聊天", run_count: 0 });
  const menu = row.children[1];
  const remove = menu.children[1].children.find((button) => button.textContent === "删除聊天");
  assert.equal(remove.className, "workspace-menu-danger");
  menu.open = true;
  remove.listeners.click();
  assert.equal(menu.open, false);
  assert.deepEqual(deletions, ["remove"]);
  assert.equal(hooks.elements.deleteDialog.open, undefined);
  const html = readFileSync(path.join(__dirname, "..", "backend", "static", "index.html"), "utf8");
  assert.doesNotMatch(html, /id="delete-thread-dialog"/);
});

test("deleting current chat removes only its draft and switches to another chat", async () => {
  const { hooks, context, storage } = harness();
  const requests = [];
  const selections = [];
  context.recordDelete = (requestPath, options) => requests.push({ requestPath, payload: JSON.parse(options.body) });
  context.recordSwitch = (threadId) => selections.push(threadId);
  vm.runInContext(`
    api = async (requestPath, options) => recordDelete(requestPath, options);
    loadWorkspace = async () => { state.threads = [{ id: "remaining", project_id: "project_test" }]; };
    switchThread = async (threadId) => { state.threadId = threadId; recordSwitch(threadId); };
    renderWorkspaceContext = () => {};
    closeEvents = () => {};
  `, context);
  hooks.state.threadId = "remove";
  hooks.state.selectedProjectId = "project_test";
  hooks.state.draftsByThread = { remove: {}, remaining: {} };
  storage.set("txfp-thread-draft:remove", "{}");
  storage.set("txfp-thread-draft:remaining", "{}");
  await hooks.deleteWorkspaceThread("remove");
  assert.deepEqual(requests, [{ requestPath: "/api/threads/remove", payload: { confirmation: true, thread_id: "remove" } }]);
  assert.deepEqual(selections, ["remaining"]);
  assert.equal(storage.has("txfp-thread-draft:remove"), false);
  assert.equal(storage.has("txfp-thread-draft:remaining"), true);
  assert.equal(hooks.state.workspaceBusy, false);
  assert.equal(hooks.state.threadId, "remaining");
});

test("failed chat deletion retains selection and draft and displays the error", async () => {
  const { hooks, context, storage } = harness();
  vm.runInContext(`api = async () => { throw new Error("有实验正在运行"); }; renderWorkspaceContext = () => {};`, context);
  hooks.state.threadId = "keep";
  storage.set("txfp-thread-draft:keep", "{}");
  await hooks.deleteWorkspaceThread("keep");
  assert.equal(hooks.state.threadId, "keep");
  assert.equal(storage.has("txfp-thread-draft:keep"), true);
  assert.equal(hooks.elements.workspaceNotice.hidden, false);
  assert.match(hooks.elements.workspaceNotice.textContent, /有实验正在运行/);
  assert.equal(hooks.state.workspaceBusy, false);
});

test("project menu offers immediate deletion without a confirmation", () => {
  const { hooks, context } = harness();
  const deletions = [];
  context.recordProjectDelete = (projectId) => deletions.push(projectId);
  vm.runInContext("deleteWorkspaceProject = async (projectId) => recordProjectDelete(projectId);", context);
  hooks.state.projects = [{ id: "project_test", name: "实验项目" }];
  hooks.renderWorkspace();
  const menu = hooks.elements.projectList.querySelectorAll(".workspace-menu")[0];
  const remove = menu.children[1].children.find((button) => button.textContent === "删除项目");
  assert.equal(remove.className, "workspace-menu-danger");
  remove.listeners.click();
  assert.deepEqual(deletions, ["project_test"]);
});

test("deleting selected project removes its chats and drafts and selects a surviving chat", async () => {
  const { hooks, context, storage } = harness();
  const requests = [];
  context.recordDelete = (requestPath, options) => {
    requests.push({ requestPath, method: options.method });
    return { deleted_threads: 2, deleted_thread_ids: ["removed", "also_removed"] };
  };
  vm.runInContext(`
    api = async (requestPath, options) => recordDelete(requestPath, options);
    loadWorkspace = async () => { state.projects = []; state.threads = [{ id: "kept", project_id: null }]; };
    switchThread = async (threadId) => { state.threadId = threadId; };
    closeEvents = () => {};
    renderWorkspaceContext = () => {};
    renderWorkspace = () => {};
  `, context);
  hooks.state.threadId = "removed";
  hooks.state.selectedProjectId = "project_test";
  hooks.state.expandedProjectIds.add("project_test");
  hooks.state.runsById = { removed_task: {} };
  hooks.state.messages = [{ content: "old project" }];
  hooks.state.selectedRunId = "removed_task";
  hooks.state.draftsByThread = { removed: {}, also_removed: {}, kept: {} };
  storage.set("txfp-thread-draft:removed", "{}");
  storage.set("txfp-thread-draft:also_removed", "{}");
  storage.set("txfp-thread-draft:kept", "{}");
  await hooks.deleteWorkspaceProject("project_test");
  assert.deepEqual(requests, [{ requestPath: "/api/projects/project_test", method: "DELETE" }]);
  assert.equal(hooks.state.threadId, "kept");
  assert.equal(hooks.state.selectedProjectId, null);
  assert.equal(hooks.state.expandedProjectIds.has("project_test"), false);
  assert.deepEqual(Object.keys(hooks.state.runsById), []);
  assert.equal(hooks.state.messages.length, 0);
  assert.equal(hooks.state.selectedRunId, null);
  assert.equal(hooks.state.viewVersion, 1);
  assert.equal(storage.has("txfp-thread-draft:removed"), false);
  assert.equal(storage.has("txfp-thread-draft:also_removed"), false);
  assert.deepEqual(Object.keys(hooks.state.draftsByThread), ["kept"]);
  assert.equal(storage.has("txfp-thread-draft:kept"), true);
  assert.match(hooks.elements.workspaceNotice.textContent, /2 个聊天已删除/);
  assert.equal(hooks.state.workspaceBusy, false);
});

test("deleting a project does not clear a conversation in another project", async () => {
  const { hooks, context, storage } = harness();
  vm.runInContext(`
    api = async () => ({ deleted_threads: 1, deleted_thread_ids: ["removed"] });
    loadWorkspace = async () => { state.projects = []; state.threads = [{ id: "kept", project_id: "other" }]; };
    renderWorkspaceContext = () => {};
    renderWorkspace = () => {};
  `, context);
  hooks.state.threadId = "kept";
  hooks.state.selectedProjectId = "other";
  hooks.state.runsById = { preserved: {} };
  hooks.state.draftsByThread = { removed: {}, kept: {} };
  storage.set("txfp-thread-draft:removed", "{}");
  storage.set("txfp-thread-draft:kept", "{}");
  await hooks.deleteWorkspaceProject("project_test");
  assert.equal(hooks.state.threadId, "kept");
  assert.equal(hooks.state.selectedProjectId, "other");
  assert.deepEqual(Object.keys(hooks.state.runsById), ["preserved"]);
  assert.equal(storage.has("txfp-thread-draft:removed"), false);
  assert.equal(storage.has("txfp-thread-draft:kept"), true);
});

test("deleting the final conversation's project leaves an empty workspace", async () => {
  const { hooks, context } = harness();
  const selections = [];
  context.recordSelection = (projectId) => selections.push(projectId);
  vm.runInContext(`
    api = async () => ({ deleted_threads: 1, deleted_thread_ids: ["removed"] });
    loadWorkspace = async () => { state.projects = []; state.threads = []; };
    closeEvents = () => {};
    selectWorkspaceProject = async (projectId) => recordSelection(projectId);
    renderWorkspaceContext = () => {};
    renderWorkspace = () => {};
  `, context);
  hooks.state.threadId = "removed";
  hooks.state.selectedProjectId = "project_test";
  await hooks.deleteWorkspaceProject("project_test");
  assert.equal(hooks.state.threadId, null);
  assert.equal(hooks.state.selectedProjectId, null);
  assert.deepEqual(selections, [null]);
  assert.equal(hooks.state.workspaceBusy, false);
});

test("failed project deletion preserves selected project and expansion", async () => {
  const { hooks, context } = harness();
  vm.runInContext(`api = async () => { throw new Error("有实验正在运行"); }; renderWorkspaceContext = () => {};`, context);
  hooks.state.selectedProjectId = "project_test";
  hooks.state.expandedProjectIds.add("project_test");
  await hooks.deleteWorkspaceProject("project_test");
  assert.equal(hooks.state.selectedProjectId, "project_test");
  assert.equal(hooks.state.expandedProjectIds.has("project_test"), true);
  assert.equal(hooks.elements.workspaceNotice.hidden, false);
  assert.equal(hooks.state.workspaceBusy, false);
});

test("leaving and returning to the same conversation invalidates its earlier request", async () => {
  const { context, hooks } = harness();
  let resolveRequest;
  context.fetch = () => new Promise((resolve) => { resolveRequest = resolve; });
  hooks.state.threadId = "same";
  const pending = hooks.loadChat();
  hooks.state.viewVersion += 2;
  hooks.state.runsById = { current: {} };
  resolveRequest({ ok: true, json: async () => ({ thread_id: "same", runs: { stale: {} } }) });
  await pending;
  assert.deepEqual(Object.keys(hooks.state.runsById), ["current"]);
});

test("a foreign chat payload and a foreign run selection are ignored", async () => {
  const { hooks } = harness();
  hooks.state.threadId = "current";
  hooks.state.selectedRunId = "owned";
  hooks.applyChatState({ thread_id: "other", runs: { foreign: {} } });
  await hooks.selectRun("foreign");
  assert.equal(hooks.state.selectedRunId, "owned");
  assert.deepEqual(Object.keys(hooks.state.runsById), []);
});

test("new chat creates metadata only and keeps the selected project", async () => {
  const { context, hooks } = harness();
  const requests = [];
  const selection = [];
  context.recordRequest = (requestPath, options) => {
    requests.push({ requestPath, payload: JSON.parse(options.body) });
    return { thread: { id: "created" } };
  };
  context.recordSelection = (threadId) => selection.push(threadId);
  vm.runInContext(`
    api = async (requestPath, options) => recordRequest(requestPath, options);
    loadWorkspace = async () => {};
    switchThread = async (threadId) => recordSelection(threadId);
    renderWorkspaceContext = () => {};
  `, context);
  hooks.state.selectedProjectId = "project_test";
  await hooks.startNewChat();
  assert.deepEqual(requests, [{ requestPath: "/api/threads", payload: { project_id: "project_test" } }]);
  assert.deepEqual(selection, ["created"]);
  assert.equal(hooks.state.workspaceBusy, false);
});

test("parameter drafts use separate conversation storage keys", () => {
  const { hooks, storage } = harness();
  const controls = [{ value: "73", checked: false }];
  hooks.elements.skillForm.querySelectorAll = () => controls;
  hooks.state.threadId = "first";
  hooks.state.selectedSkillId = "signal_synthesis";
  hooks.saveThreadDraft();
  controls[0].value = "500";
  hooks.state.threadId = "second";
  hooks.saveThreadDraft();
  assert.equal(JSON.parse(storage.get("txfp-thread-draft:first")).controls[0].value, "73");
  assert.equal(JSON.parse(storage.get("txfp-thread-draft:second")).controls[0].value, "500");
});

test("all task results appear chronologically without duplicate history navigation", () => {
  const { hooks, rendered } = transcriptHarness();
  const newer = completedRun("newer", "2026-12-16T02:00:00Z");
  const older = completedRun("older", "2026-12-16T01:00:00Z");
  older.updated_at = "2026-12-16T03:00:00Z";
  hooks.state.runsById = { newer, older };
  hooks.renderThread();
  assert.deepEqual(hooks.elements.chatLog.children.map((section) => section.dataset.runId), ["older", "newer"]);
  assert.deepEqual(rendered.map(({ run }) => run.id), ["older", "newer"]);
  assert.equal(rendered[0].message, older.messages[0]);
  const html = readFileSync(path.join(__dirname, "..", "backend", "static", "index.html"), "utf8");
  assert.doesNotMatch(html, /task-switcher|id="history-list"/);
  assert.match(html, /id="thread-list"/);
});

test("passive transcript refresh preserves middle scroll and follows the bottom only when pinned", () => {
  const { hooks, flushFrames } = transcriptHarness();
  hooks.state.runsById = { first: completedRun("first", "2026-12-16T01:00:00Z") };
  hooks.renderThread();
  flushFrames();
  const log = hooks.elements.chatLog;
  log.scrollTop = 315;
  hooks.renderThread();
  flushFrames();
  assert.equal(log.scrollTop, 315);
  log.scrollTop = 800;
  hooks.renderThread();
  flushFrames();
  assert.equal(log.scrollTop, log.scrollHeight);
});

test("obsolete deferred scrolls cannot overwrite a later render or conversation", () => {
  const { hooks, flushFrames } = transcriptHarness();
  hooks.state.runsById = { first: completedRun("first", "2026-12-16T01:00:00Z") };
  hooks.renderThread();
  hooks.elements.chatLog.scrollTop = 315;
  hooks.renderThread();
  flushFrames();
  assert.equal(hooks.elements.chatLog.scrollTop, 315);
  hooks.renderThread();
  hooks.state.viewVersion += 2;
  hooks.elements.chatLog.scrollTop = 125;
  flushFrames();
  assert.equal(hooks.elements.chatLog.scrollTop, 125);
});

test("new plans focus their own task and keep execution gated behind confirmation", () => {
  const { hooks, flushFrames } = transcriptHarness();
  const first = completedRun("first", "2026-12-16T01:00:00Z");
  hooks.state.runsById = { first };
  hooks.renderThread();
  flushFrames();
  hooks.elements.chatLog.scrollTop = 315;
  const planned = { id: "planned", status: "planned", created_at: "2026-12-16T02:00:00Z",
    plan: { executable: true, risk: { high_cost: true }, steps: [] },
    messages: [{ role: "assistant", kind: "plan" }] };
  hooks.applyChatState({ thread_id: "conversation", runs: { first, planned } }, "planned");
  const section = hooks.elements.chatLog.children.at(-1);
  section.top = 500;
  flushFrames();
  assert.equal(hooks.elements.chatLog.scrollTop, 815);
  const approval = section.querySelectorAll(".chat-approval")[0];
  const checkboxes = approval.children.filter((child) => child.className === "checkbox-row");
  assert.equal(checkboxes.length, 2);
  const execute = approval.children.find((child) => child.textContent === "二次确认并执行");
  assert.equal(execute.disabled, true);
  checkboxes[0].children[0].checked = true;
  checkboxes[0].children[0].listeners.change();
  assert.equal(execute.disabled, true);
  checkboxes[1].children[0].checked = true;
  checkboxes[1].children[0].listeners.change();
  assert.equal(execute.disabled, false);
});

test("old normal plans have one execute button without a confirmation checkbox", () => {
  const { hooks } = transcriptHarness();
  hooks.state.runsById = { pending: { id: "pending", status: "planned", created_at: "2026-12-16T01:00:00Z",
    plan: { executable: true, preset: "smoke", steps: [], risk: { high_cost: false } },
    messages: [{ role: "assistant", kind: "plan" }] } };
  hooks.renderThread();
  const approval = hooks.elements.chatLog.querySelectorAll(".chat-approval")[0];
  assert.equal(approval.children.filter((child) => child.className === "checkbox-row").length, 0);
  const execute = approval.children.find((child) => child.textContent === "执行");
  assert.equal(execute.disabled, false);
});

test("opening the console starts local model warmup without delaying the workspace", async () => {
  const { hooks, context } = harness();
  const calls = [];
  let finishWarmup;
  context.record = (name) => calls.push(name);
  context.warmupRequest = (path, options) => {
    calls.push([path, options.method]);
    return new Promise((resolve) => { finishWarmup = resolve; });
  };
  vm.runInContext(`
    loadModelSettings = async () => ({ provider: "local", configured: true });
    api = warmupRequest;
    refreshHealth = async () => record("health");
    loadSkills = async () => record("skills");
    initializeWorkspace = async () => record("workspace");
  `, context);
  await hooks.bootstrap();
  assert.deepEqual(calls, [["/api/model/warmup", "POST"], "health", "skills", "workspace"]);
  assert.equal(hooks.elements.modelWarmupStatus.hidden, false);
  finishWarmup({ status: "ready" });
  await new Promise(setImmediate);
  assert.equal(hooks.elements.modelWarmupStatus.hidden, true);
});

test("blank drafts are disabled for sending and example clicks only fill the composer", () => {
  const { hooks, storage } = transcriptHarness();
  const { chatMessage, chatSend, chatExamples } = hooks.elements;
  hooks.renderThread();
  assert.equal(chatMessage.disabled, false);
  assert.equal(chatSend.disabled, true);
  assert.equal(chatExamples.hidden, false);
  chatMessage.scrollHeight = 72;
  const example = { target: { closest: () => ({ dataset: { chatPrompt: "我想画星座图" } }) } };
  chatExamples.listeners.click(example);
  assert.equal(chatMessage.value, "我想画星座图");
  assert.equal(chatMessage.style.height, "72px");
  assert.equal(chatMessage.focused, true);
  assert.equal(chatSend.disabled, false);
  assert.equal(chatExamples.hidden, true);
  assert.equal(JSON.parse(storage.get("txfp-thread-draft:conversation")).message, "我想画星座图");
  chatMessage.value = "   ";
  chatMessage.listeners.input();
  assert.equal(chatSend.disabled, true);
});

test("chat prompts follow the current question and return to the default after it is answered", () => {
  const { hooks } = transcriptHarness();
  const payload = { thread_id: "conversation", runs: {} };
  const question = { role: "assistant", kind: "question", content: "要生成多少个信号？" };
  hooks.applyChatState({ ...payload, draft: { pending: "scenes" }, messages: [question] });
  assert.equal(hooks.elements.chatMessage.placeholder, "例如：30 个");
  hooks.applyChatState({ ...payload, draft: { pending: "profile_mode" }, messages: [
    question, { role: "user", kind: "chat", content: "30 个" },
    { role: "assistant", kind: "question", content: "指纹强度沿用还是自定义？" },
  ] });
  assert.equal(hooks.elements.chatMessage.placeholder, "例如：沿用默认指纹强度");
  hooks.applyChatState({ ...payload, draft: { skill: "signal_synthesis", pending: "scenes" }, messages: [
    { role: "assistant", kind: "info", content: "请提供调制方式和场景数量。" },
  ] });
  assert.equal(hooks.elements.chatMessage.placeholder, "例如：生成 30 个 QPSK 信号");
  hooks.applyChatState({ ...payload, draft: null, messages: [
    { role: "assistant", kind: "info", content: "已取消当前技能配置。" },
  ] });
  assert.equal(hooks.elements.chatMessage.placeholder, "聊聊你的问题，或描述你想做的实验…");
});

test("clicking an inline example fills an editable draft without sending it", () => {
  const { hooks, storage } = transcriptHarness();
  const { chatHintFill, chatMessage, chatSend } = hooks.elements;
  hooks.applyChatState({ thread_id: "conversation", draft: { pending: "scenes" }, runs: {}, messages: [
    { role: "assistant", kind: "question", content: "要生成多少个信号？" },
  ] });
  assert.equal(chatHintFill.hidden, false);
  assert.equal(chatHintFill.textContent, "例如：30 个");
  chatHintFill.listeners.click();
  assert.equal(chatMessage.value, "30 个");
  assert.equal(chatMessage.focused, true);
  assert.equal(chatSend.disabled, false);
  assert.equal(chatHintFill.hidden, true);
  assert.equal(hooks.state.pendingChatMessages.size, 0);
  assert.equal(JSON.parse(storage.get("txfp-thread-draft:conversation")).message, "30 个");
  chatMessage.value = "50 个";
  chatMessage.listeners.input();
  chatHintFill.listeners.click();
  assert.equal(chatMessage.value, "50 个");
});

test("Tab fills an available hint and Enter sends only after editing", () => {
  const { hooks } = transcriptHarness();
  const { chatForm, chatMessage } = hooks.elements;
  const submissions = [];
  chatForm.requestSubmit = () => submissions.push(chatMessage.value);
  const press = (key, modifiers = {}) => {
    let prevented = false;
    chatMessage.listeners.keydown({ key, ...modifiers, preventDefault() { prevented = true; } });
    return prevented;
  };
  hooks.renderThread();
  assert.equal(press("Tab"), false);
  hooks.applyChatState({ thread_id: "conversation", draft: { pending: "scenes" }, runs: {}, messages: [
    { role: "assistant", kind: "question", content: "要生成多少个信号？" },
  ] });
  assert.equal(press("Tab", { shiftKey: true }), false);
  assert.equal(press("Tab", { isComposing: true }), false);
  assert.equal(press("Tab"), true);
  assert.equal(chatMessage.value, "30 个");
  assert.equal(chatMessage.focused, true);
  assert.deepEqual(submissions, []);
  assert.equal(press("Tab"), false);
  chatMessage.value = "50 个";
  chatMessage.listeners.input();
  assert.equal(press("Enter", { shiftKey: true }), false);
  assert.equal(press("Enter"), true);
  assert.deepEqual(submissions, ["50 个"]);
});

test("chat hints follow plan approval, progress and the next useful task", () => {
  const { hooks } = transcriptHarness();
  const runId = "signal";
  const draft = { skill: "signal_synthesis", run_id: runId };
  const message = { role: "assistant", kind: "plan", run_id: runId, content: "计划已生成" };
  const cases = [
    [{ status: "planned", plan: { stage: "signal_synthesis", executable: true } }, "回复「是」执行，或继续修改参数"],
    [{ status: "planned", plan: { stage: "signal_synthesis", executable: true, preset: "formal" } }, "在右侧核对计划并确认执行"],
    [{ status: "planned", plan: { stage: "signal_synthesis", executable: false } }, "查看右侧阻止原因，再修改参数"],
    [{ status: "running" }, "任务执行中，进度在右侧更新"],
    [{ status: "failed" }, "例如：为什么失败了？"],
    [{ status: "completed", plan: { stage: "signal_synthesis" } }, "例如：用刚生成的数据画星座图"],
    [{ status: "completed", plan: { stage: "iq_imaging", config: { condition: "awgn" } } }, "例如：改画 Rayleigh 星座图"],
    [{ status: "completed", plan: { stage: "fingerprint_detect" } }, "例如：用这次检测结果生成报告"],
  ];
  for (const [run, hint] of cases) {
    hooks.applyChatState({ thread_id: "conversation", draft, messages: [message], runs: {
      [runId]: { id: runId, ...run },
    } });
    assert.equal(hooks.elements.chatMessage.placeholder, hint);
    assert.equal(hooks.elements.chatHintFill.hidden, !hint.startsWith("例如："));
  }
});

test("a new question takes priority over earlier experiments in the conversation", () => {
  const { hooks } = transcriptHarness();
  const run = { id: "old", status: "completed", plan: { stage: "signal_synthesis" } };
  hooks.applyChatState({ thread_id: "conversation", draft: { skill: "iq_imaging", pending: "condition" },
    messages: [
      { role: "assistant", kind: "question", content: "绘制哪个信道？" },
      { role: "assistant", kind: "complete", run_id: run.id, content: "信号生成已完成" },
    ], runs: { [run.id]: run },
  });
  assert.equal(hooks.elements.chatMessage.placeholder, "例如：AWGN");
});

test("dialogue clears the input before the reply and sends the message once", async () => {
  const { hooks, context, rendered, storage } = transcriptHarness();
  const requests = [];
  let resolveRequest;
  context.recordChat = (path, options) => {
    requests.push({ path, payload: JSON.parse(options.body) });
    return new Promise((resolve) => { resolveRequest = resolve; });
  };
  vm.runInContext(`api = recordChat; loadWorkspace = async () => {};`, context);
  hooks.elements.chatMessage.value = "帮我生成星座图";
  const submit = { preventDefault() {} };
  const response = hooks.submitChat(submit);
  await hooks.submitChat(submit);
  assert.deepEqual(requests, [{ path: "/api/chat", payload: { thread_id: "conversation", message: "帮我生成星座图" } }]);
  assert.equal(hooks.elements.chatMessage.value, "");
  assert.equal(JSON.parse(storage.get("txfp-thread-draft:conversation")).message, "");
  assert.equal(hooks.elements.chatSend.disabled, true);
  assert.equal(rendered.at(-1).message.content, "帮我生成星座图");
  resolveRequest({ thread_id: "conversation", runs: {}, draft: { pending: "condition" }, messages: [
    { role: "user", kind: "chat", content: "帮我生成星座图" },
    { role: "assistant", kind: "question", content: "绘制哪个信道？" },
  ] });
  await response;
  assert.equal(rendered.at(-1).message.content, "绘制哪个信道？");
  assert.equal(hooks.elements.chatMessage.value, "");
  assert.equal(hooks.elements.chatMessage.placeholder, "例如：AWGN");
  assert.equal(hooks.elements.chatMessage.style.height, "");
  assert.equal(hooks.elements.chatSend.disabled, true);
  assert.equal(hooks.elements.chatMessage.disabled, false);
});

test("a failed chat submission restores the draft with its formatting", async () => {
  const { hooks, context, storage } = transcriptHarness();
  const draft = "  请画星座图\n使用 AWGN  ";
  vm.runInContext(`api = async () => { throw new Error("网络中断"); };`, context);
  hooks.elements.chatMessage.value = draft;
  await hooks.submitChat({ preventDefault() {} });
  assert.equal(hooks.elements.chatMessage.value, draft);
  assert.equal(JSON.parse(storage.get("txfp-thread-draft:conversation")).message, draft);
  assert.equal(hooks.elements.chatSend.disabled, false);
  assert.match(hooks.elements.chatFeedback.textContent, /网络中断/);
});

test("chat polling replaces the pending bubble even when the server already has a reply", async () => {
  const { hooks, context, rendered } = transcriptHarness();
  const text = "Sig53 有多少样本？";
  const previous = { id: 20, role: "user", kind: "chat", content: text };
  const current = { id: 21, role: "user", kind: "chat", content: text };
  const reply = { id: 22, role: "assistant", kind: "info", content: "有 1,060,000 条 IQ。" };
  let resolvePost;
  let snapshot = { thread_id: "conversation", runs: {}, messages: [previous] };
  context.requestChat = (path) => path === "/api/chat"
    ? new Promise((resolve) => { resolvePost = resolve; })
    : Promise.resolve(snapshot);
  vm.runInContext("api = requestChat; loadWorkspace = async () => {};", context);
  hooks.applyChatState(snapshot);
  hooks.elements.chatMessage.value = text;
  const sending = hooks.submitChat({ preventDefault() {} });
  assert.equal(hooks.elements.dialogueLog.children.length, 2);

  snapshot = { ...snapshot, messages: [previous, current, reply] };
  await hooks.loadChat();
  assert.equal(hooks.elements.dialogueLog.children.length, 3);
  assert.equal(rendered.at(-1).message.content, reply.content);
  resolvePost(snapshot);
  await sending;
  assert.equal(hooks.elements.dialogueLog.children.length, 3);
});

test("returning to a chat before its send finishes shows the reply without a stale pending bubble", async () => {
  const { hooks, context, rendered } = transcriptHarness();
  let resolvePost;
  let resolveReturn;
  context.requestChat = (path) => {
    if (path === "/api/chat") return new Promise((resolve) => { resolvePost = resolve; });
    if (path === "/api/chat/conversation") return new Promise((resolve) => { resolveReturn = resolve; });
    return Promise.resolve({ thread_id: "other", runs: {}, messages: [] });
  };
  vm.runInContext("api = requestChat; loadWorkspace = async () => {};", context);
  hooks.state.threads = ["conversation", "other"].map((id) => ({ id, title: id, project_id: null }));
  hooks.elements.chatMessage.value = "如何增加信号样本？";
  const sending = hooks.submitChat({ preventDefault() {} });
  await hooks.switchThread("other");
  const returning = hooks.switchThread("conversation");
  const user = { id: 1, role: "user", kind: "chat", content: "如何增加信号样本？" };
  const reply = { id: 2, role: "assistant", kind: "info", content: "可以调整场景数。" };
  resolvePost({ thread_id: "conversation", runs: {}, messages: [user, reply] });
  await sending;
  resolveReturn({ thread_id: "conversation", runs: {}, messages: [user] });
  await returning;
  assert.equal(hooks.elements.dialogueLog.children.length, 2);
  assert.equal(rendered.at(-1).message.content, reply.content);
});

test("skill submit requests server-side automatic execution once, without a second execute request", async () => {
  const { hooks, context } = harness();
  const requests = [];
  let resolveRequest;
  context.recordSubmit = (requestPath, options) => {
    requests.push({ requestPath, payload: JSON.parse(options.body) });
    return new Promise((resolve) => { resolveRequest = resolve; });
  };
  vm.runInContext(`
    api = async (requestPath, options) => recordSubmit(requestPath, options);
    collectParams = () => ({ params: { scenes: 30 }, errors: [] });
    applyChatState = () => {};
    loadWorkspace = async () => {};
  `, context);
  hooks.state.threadId = "conversation";
  hooks.state.selectedSkillId = "signal_synthesis";
  hooks.state.skillsById = { signal_synthesis: { skill_id: "signal_synthesis" } };
  hooks.elements.skillPreset.value = "smoke";
  const pending = hooks.submitSkillPlan({ preventDefault() {} });
  await hooks.submitSkillPlan({ preventDefault() {} });
  assert.equal(requests.length, 1);
  assert.equal(requests[0].requestPath, "/api/skills/signal_synthesis/plan");
  assert.equal(requests[0].payload.auto_execute, true);
  assert.equal(hooks.state.sending, true);
  resolveRequest({ thread_id: "conversation", messages: [], runs: {} });
  await pending;
  assert.equal(requests.length, 1);
  assert.equal(hooks.state.sending, false);
});

test("normal manual execution has no popup and repeated clicks do not send another request", async () => {
  const { hooks, context } = harness();
  const requests = [];
  let resolveRequest;
  context.recordExecute = (requestPath, options) => {
    requests.push({ requestPath, payload: JSON.parse(options.body) });
    return new Promise((resolve) => { resolveRequest = resolve; });
  };
  vm.runInContext(`
    api = async (requestPath, options) => recordExecute(requestPath, options);
    localEvent = () => {};
    loadChat = async () => {};
    window.confirm = () => { throw new Error("Unexpected confirmation popup"); };
  `, context);
  hooks.state.threadId = "conversation";
  const run = { id: "pending", status: "planned", plan: { executable: true, preset: "smoke", plan_hash: "hash" } };
  const pending = hooks.executeRun(run, false);
  await hooks.executeRun(run, false);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].payload.confirmation, true);
  assert.equal(requests[0].payload.high_cost_confirmation, false);
  assert.equal(requests[0].payload.plan_hash, "hash");
  resolveRequest({ status: "running" });
  await pending;
  assert.equal(hooks.state.sending, false);
});

test("unconfirmed high-cost and blocked plans never reach the execute endpoint", async () => {
  const { hooks } = harness();
  await hooks.executeRun({ status: "planned", plan: { executable: true, risk: { high_cost: true } } }, false);
  await hooks.executeRun({ status: "planned", plan: { executable: false } }, false);
  assert.equal(hooks.state.sending, false);
});

test("inline task deletion retains its dialog and active-run lock", () => {
  const { hooks } = transcriptHarness();
  const first = completedRun("first", "2026-12-16T01:00:00Z");
  first.run_dir = "preserved/task/path";
  hooks.state.runsById = { first };
  hooks.renderThread();
  const button = hooks.elements.chatLog.querySelectorAll(".conversation-task-delete")[0];
  assert.equal(button.disabled, false);
  button.listeners.click();
  assert.equal(hooks.elements.deleteDialog.open, true);
  assert.equal(hooks.state.deleteTargetId, "first");
  assert.equal(hooks.elements.deleteTaskPath.textContent, first.run_dir);
  hooks.state.runsById.active = { ...completedRun("active", "2026-12-16T02:00:00Z"), status: "running" };
  hooks.renderThread();
  assert.ok(hooks.elements.chatLog.querySelectorAll(".conversation-task-delete").every((remove) => remove.disabled));
});
