"use strict";

const $ = id => document.getElementById(id);
const viewer = $("viewer");
const SVG_NS = "http://www.w3.org/2000/svg";
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

const state = {
  meta: null, job: null, model: null, topology: null, review: null, changes: [], selection: null,
  pending: [], pendingId: null, boxes: [], statuses: {}, undoDepth: 0, indexes: {},
  addMode: false, pointer: null, view: null, bypassClick: false, saving: false,
  classFilter: null, queue: [], showAllClasses: false, layers: {}, lastAddClass: null,
  savedNote: false, animation: null, reviewState: "unreviewed", compare: null,
};

/* Fixed class styles. Nine validated hues; deferred classes reuse a sibling hue with a dashed
   stroke, and 无法确认 is a dotted neutral. Every box also carries its letter code, so a class
   never depends on colour alone. */
const CLASS_STYLE = {
  circuit_breaker: {color: "#1f6fd1", code: "QF"},
  disconnector: {color: "#e8601c", code: "QS"},
  transformer: {color: "#009e80", code: "T"},
  generator: {color: "#7048d8", code: "G"},
  earthing_switch: {color: "#d6407e", code: "QE"},
  surge_arrester: {color: "#b88400", code: "F"},
  fuse: {color: "#1e8a2e", code: "FU"},
  current_transformer: {color: "#d42f2f", code: "TA"},
  voltage_transformer: {color: "#0f8fb0", code: "TV"},
  reactor: {color: "#8a4b2b", code: "L"},
  capacitor: {color: "#687a00", code: "C"},
  load_switch: {color: "#e8601c", code: "QL", dash: "7 4"},
  motor: {color: "#7048d8", code: "M", dash: "7 4"},
  contactor: {color: "#d42f2f", code: "KM", dash: "7 4"},
  unknown: {color: "#5f6b73", code: "?", dash: "2 3"},
};
const FALLBACK_STYLE = {color: "#5f6b73", code: "·", dash: "2 3"};
const REASONS = {
  low_confidence: ["低置信度", "置信度低于 0.50"],
  class_conflict: ["类别冲突", "与不同类别的框冲突或高度重叠"],
  overlap: ["重叠", "与相邻框重叠（IoU ≥ 0.25）"],
  deferred_class_candidate: ["暂缓类别", "属于暂缓类别，模型尚未正式训练"],
};
const REVIEW_STATUS = {confirmed: "已确认", changed: "已改类别", added: "已补框", existing: "已有标注"};
const TASK_STATUS = {unreviewed: "未核对", ai_checked: "AI 核对完成",
  opus_approved: "Opus 审核通过（未经电气专业人员确认）", human_approved: "人工审核通过"};
const ROLE_NAMES = {selection: "选权集", candidate_selection: "选权集", evaluation: "测试集答案"};
const SPLIT_NAMES = {frozen_holdout: "冻结留出集", r6_family_development: "R6 同族开发集"};
const resultLabels = {
  candidate: "候选", uncertain: "待确认", unconnected: "未连接", disconnected: "不连通",
  top: "上侧", bottom: "下侧", left: "左侧", right: "右侧",
  slanted: "斜线连接", ink: "图面线迹", drawout_contact: "抽出式触头",
  pdf_vector_orthogonal: "PDF 正交矢量线", raster_orthogonal: "栅格正交线",
  vector_slanted: "矢量斜线", ink_slanted: "栅格斜线",
  t_junction: "丁字交点", marked_crossing: "带连接标记的交叉",
  unmarked_crossing: "无连接标记的交叉", bend: "折点",
  overlapping_device_classes: "不同类别的设备框重叠",
  multiple_device_faces: "线端对应多个设备边缘",
  multiple_lines_on_face: "同一设备边缘对应多条线",
};

/* ---------- small helpers ---------- */

function html(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function svg(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value !== undefined && value !== null) node.setAttribute(key, value);
  }
  return node;
}

class UserMessage extends Error {}

async function api(path, options) {
  const response = await fetch(path, options);
  let data = null;
  try { data = await response.json(); } catch { data = null; }
  if (!response.ok) {
    const error = new UserMessage(typeof data?.detail === "string" ? data.detail : "请求失败，请检查所填内容。");
    error.status = response.status;
    throw error;
  }
  return data;
}

function style(name) { return CLASS_STYLE[name] || FALLBACK_STYLE; }
function zh(name) { return state.meta.classes[name]?.zh || "未知类别"; }
function classLabel(name) { return String(name).split("|").map(key => zh(key.trim())).join(" / "); }
function fmtConf(value) { return value === null || value === undefined ? "—" : value.toFixed(2); }

function swatch(name) {
  const st = style(name);
  const node = html("span", null, "swatch" + (st.dash === "2 3" ? " dotted" : st.dash ? " dashed" : ""));
  node.style.color = st.color;
  node.setAttribute("aria-hidden", "true");
  return node;
}

function shortcutClasses() {
  const names = Object.keys(state.meta.classes).filter(name => name !== "unknown").slice(0, 8);
  if (state.meta.classes.unknown) names.push("unknown");
  return names;
}

function shortcutKey(name) {
  const index = shortcutClasses().indexOf(name);
  return index < 0 ? null : String(index + 1);
}

function classOptions(select) {
  const previous = select.value;
  select.replaceChildren();
  for (const [name, entry] of Object.entries(state.meta.classes)) {
    const key = shortcutKey(name);
    const st = style(name);
    let label = (key ? key + "  " : "") + entry.zh + "  " + st.code;
    if (entry.deferred) label += "（暂缓）";
    select.append(new Option(label, name));
  }
  if ([...select.options].some(option => option.value === previous)) select.value = previous;
}

/* ---------- messages and stage states ---------- */

function message(title, text = "", {tone = "ok", path = null} = {}) {
  $("message").hidden = false;
  $("message").dataset.tone = tone;
  $("message-title").textContent = title;
  $("message-text").textContent = text;
  $("message-path").hidden = !path;
  $("message-path").textContent = path || "";
  $("message-copy").hidden = !path;
}

function clearMessage() { $("message").hidden = true; }

function setStage(name, text = "") {
  $("stage").dataset.state = name;
  if (name === "ready") document.body.dataset.ready = "";
  else delete document.body.dataset.ready;
  $("stage-empty").hidden = name !== "empty";
  $("stage-loading").hidden = name !== "loading";
  $("stage-failed").hidden = name !== "failed";
  if (name === "loading") $("loading-text").textContent = text || "等待解析";
  if (name === "failed") $("failed-text").textContent = text || "解析没有完成。";
}

function handle(fn) {
  return async event => {
    try {
      await fn(event);
    } catch (error) {
      if (!(error instanceof UserMessage)) console.error(error);
      message("操作没有完成", error instanceof UserMessage ? error.message : "请检查连接或查看服务日志。",
              {tone: "error"});
    }
  };
}

/* ---------- jobs ---------- */

function file(name) { return "/api/jobs/" + state.job + "/files/" + name; }

async function openJob(id) {
  state.job = id;
  state.changes = [];
  state.selection = null;
  state.addMode = false;
  state.classFilter = null;
  state.savedNote = false;
  state.review = null;
  state.compare = null;
  updateProgress();
  const location = new URL(window.location);
  location.searchParams.set("job", id);
  history.replaceState(null, "", location);
  setStage("loading", "正在提交解析任务");
  $("drawing-title").textContent = "正在解析";
  while (state.job === id) {
    const job = await api("/api/jobs/" + id);
    if (state.job !== id) return;
    if (job.status === "failed") {
      setStage("failed", job.progress);
      $("drawing-title").textContent = "解析失败";
      return;
    }
    if (job.status === "done") break;
    setStage("loading", job.progress);
    await new Promise(resolve => setTimeout(resolve, 700));
  }
  const data = await api("/api/jobs/" + id + "/analysis");
  if (state.job !== id) return;
  state.topology = data.topology;
  state.model = data.model;
  state.review = data.review;
  state.pendingId = data.pending_id;
  const topology = state.topology;
  state.indexes = {
    devices: new Map(topology.devices.map(item => [item.id, item])),
    originalBoxes: new Map(data.review.original_predictions.map(item => [item.id, item])),
    lines: new Map(topology.lines.map(item => [item.id, item])),
    ports: new Map(topology.ports.map(item => [item.id, item])),
    nets: new Map(topology.nets.map(item => [item.id, item])),
    junctions: new Map(topology.junctions.map(item => [item.id, item])),
    netByPort: new Map(topology.connections.map(item => [item.port_id, item.net_id])),
    netByLine: new Map(topology.nets.flatMap(net => net.line_ids.map(line => [line, net.id]))),
  };
  state.indexes.matchingDevices = new Set(data.review.original_predictions.filter(box => {
    const device = state.indexes.devices.get(box.id);
    return device?.class === box.class &&
      box.bbox_px.every((coordinate, index) => coordinate === device.bbox_px[index]);
  }).map(box => box.id));
  $("json-export").href = file("topology.json");
  $("labels-export").href = file("labels.txt");
  $("label-classes-export").href = file("label-classes.json");
  classOptions($("new-class"));
  const source = topology.source;
  $("dimensions").textContent = source.width_px + " × " + source.height_px + " 像素，第 " +
    source.page + " / " + source.page_count + " 页";
  const modelLabel = state.meta.models[data.model]?.label || data.model;
  $("drawing-title").textContent = "第 " + source.page + " 页，" + modelLabel;
  $("drawing-title").title = $("drawing-title").textContent;
  const others = ["r6", "r7"].filter(key => key !== data.model && state.meta.models[key]?.available);
  $("compare-model").replaceChildren(...others.map(key => new Option(state.meta.models[key].label, key)));
  $("compare").disabled = !others.length;
  $("compare").setAttribute("aria-pressed", "false");
  buildScene();
  setStage("ready");
  fit();
  refresh();
  clearMessage();
}

async function start(path, fields) {
  if (state.changes.length && !window.confirm("放弃尚未保存的核对修改？")) return;
  state.changes = [];
  clearMessage();
  setStage("loading", "正在提交解析任务");
  let job;
  try {
    job = await api(path, {method: "POST", body: fields});
  } catch (error) {
    setStage(state.review ? "ready" : "failed", error.message);
    throw error;
  }
  await openJob(job.id);
}

/* ---------- review state ---------- */

function replay() {
  let boxes = new Map(state.review.original_predictions.map(box => [box.id, box]));
  let statuses = {};
  let reviewState = "unreviewed";
  const snapshots = [];
  for (const edit of [...state.review.actions, ...state.changes]) {
    if (edit.kind === "undo") {
      [boxes, statuses, reviewState] = snapshots.pop();
      continue;
    }
    snapshots.push([new Map(boxes), {...statuses}, reviewState]);
    if (edit.kind === "approve") reviewState = "human_approved";
    else if (edit.kind === "opus_approve") reviewState = "opus_approved";
    else if (edit.kind === "ai_check") reviewState = "ai_checked";
    else if (["add", "change_class", "delete", "resize", "reopen"].includes(edit.kind)) reviewState = "unreviewed";
    const previous = boxes.get(edit.id);
    switch (edit.kind) {
      case "add":
        boxes.set(edit.id, {id: edit.id, class: edit.class, bbox_px: edit.bbox_px,
                            confidence: null, review_status: "added"});
        if (edit.pending_id !== undefined) statuses[edit.pending_id] = "added";
        break;
      case "delete":
        boxes.delete(edit.id);
        break;
      case "change_class":
        boxes.set(edit.id, {...previous, class: edit.class, review_status: "changed"});
        break;
      case "resize":
        boxes.set(edit.id, {...previous, bbox_px: edit.bbox_px, review_status: "changed"});
        break;
      case "confirm":
        boxes.set(edit.id, {...previous, review_status: "confirmed"});
        break;
      case "unresolved":
        statuses[edit.pending_id] = "unresolved";
        break;
    }
  }
  state.boxes = [...boxes.values()];
  state.indexes.boxes = boxes;
  state.statuses = statuses;
  state.reviewState = reviewState;
  state.undoDepth = snapshots.length;
}

/* Local queue: saved backend order and reasons, with local edits applied optimistically. */
function computeQueue() {
  const saved = new Map(state.review.queue.map((item, index) => [item.id, {index, reasons: item.reasons}]));
  const items = state.boxes
    .filter(box => !box.review_status && box.confidence !== null && box.confidence !== undefined)
    .map(box => ({
      id: box.id, class: box.class, confidence: box.confidence,
      reasons: saved.get(box.id)?.reasons || [], rank: saved.get(box.id)?.index ?? Infinity,
    }));
  items.sort((a, b) => a.rank - b.rank || a.confidence - b.confidence || String(a.id).localeCompare(String(b.id)));
  state.queueAll = items;
  state.queue = state.classFilter ? items.filter(item => item.class === state.classFilter) : items;
}

function localProgress() {
  const deleted = [...state.indexes.originalBoxes.keys()].filter(id => !state.indexes.boxes.has(id)).length;
  const total = state.boxes.length + deleted;
  const remaining = state.queueAll.length;
  return {total, remaining, reviewed: total - remaining};
}

function action(change, {advance = false} = {}) {
  const before = state.selection?.kind === "boxes" ? state.queue.findIndex(item => item.id === state.selection.id) : -1;
  state.changes.push(change);
  state.savedNote = false;
  refresh();
  if (advance && before >= 0 && state.queue.length && !state.queue.some(item => item.id === state.selection?.id)) {
    selectBox(state.queue[Math.min(before, state.queue.length - 1)].id);
  }
}

function refresh() {
  if (!state.review) return;
  replay();
  computeQueue();
  if (state.selection?.kind === "boxes" && !state.indexes.boxes.has(state.selection.id)) state.selection = null;
  const pending = state.pending.find(item => item.id === state.pendingId);
  $("pending-open").hidden = !pending;
  if (pending) {
    $("pending-description").textContent = "待确认清单条目：" + classLabel(pending.candidate_class) + "，" +
      pending.element + "，" + pending.reason + "（" + pendingStatus(state.statuses[pending.id] || "pending") + "）";
  }
  $("labels-export").hidden = state.review.revision === 0;
  $("label-classes-export").hidden = state.review.revision === 0;
  renderOverlay();
  renderDetails();
  renderLegend();
  renderBatch();
  renderQueue();
  updateProgress();
}

function updateProgress() {
  const ready = Boolean(state.review);
  $("save").disabled = !ready || state.saving || !state.changes.length;
  $("undo").disabled = !ready || !state.undoDepth;
  const approved = ready && state.reviewState === "human_approved";
  $("complete").disabled = !ready || state.saving || (!approved && state.queueAll.length > 0);
  $("complete").setAttribute("aria-pressed", String(approved));
  $("complete").textContent = approved ? "撤销人工通过" : "人工审核通过";
  $("drawing-review-state").textContent = ready ? TASK_STATUS[state.reviewState] : "";
  const saveState = $("save-state");
  if (!ready) {
    for (const id of ["progress-reviewed", "progress-total", "progress-remaining"]) $(id).textContent = "0";
    $("progress-saved").style.width = $("progress-local").style.width = "0";
    $("progress-bar").setAttribute("aria-valuenow", "0");
    saveState.dataset.state = "idle";
    saveState.textContent = "未打开图纸";
    return;
  }
  const local = localProgress();
  const saved = state.review.progress;
  $("progress-reviewed").textContent = local.reviewed;
  $("progress-total").textContent = local.total;
  $("progress-remaining").textContent = local.remaining;
  const pct = local.total ? local.reviewed / local.total * 100 : 0;
  const savedPct = saved.total ? Math.min(saved.reviewed / saved.total * 100, pct) : 0;
  $("progress-local").style.width = pct + "%";
  $("progress-saved").style.width = savedPct + "%";
  $("progress-bar").setAttribute("aria-valuenow", String(Math.round(pct)));
  if (state.changes.length) {
    saveState.dataset.state = "dirty";
    saveState.textContent = state.changes.length + " 项修改未保存";
  } else if (state.review.revision > 0) {
    saveState.dataset.state = "saved";
    saveState.textContent = "已保存，可导出";
  } else {
    saveState.dataset.state = "idle";
    saveState.textContent = "尚无核对记录";
  }
}

/* ---------- drawing ---------- */

function layerOn(name) {
  return document.querySelector('#layers input[value="' + name + '"]').checked;
}

function boxVisible(box) {
  return (!state.classFilter || box.class === state.classFilter) &&
    (box.confidence === null || box.confidence === undefined || box.confidence >= Number($("confidence").value));
}

function nonScaling(attrs, color, width) {
  return {...attrs, stroke: color, "stroke-width": width, "vector-effect": "non-scaling-stroke"};
}

function buildScene() {
  const {width_px: width, height_px: height} = state.topology.source;
  state.layers = {
    page: svg("image", {href: file("original.png"), x: 0, y: 0, width, height, class: "page",
                        preserveAspectRatio: "none"}),
    segments: svg("g"), nets: svg("g"), junctions: svg("g"), boxes: svg("g"), codes: svg("g"),
    compare: svg("g", {"pointer-events": "none"}), callout: svg("g", {"pointer-events": "none"}),
  };
  const sheet = svg("rect", {x: 0, y: 0, width, height, fill: "#fff"});
  viewer.replaceChildren(sheet, ...Object.values(state.layers));
}

function lineNode(line, attrs, color, width) {
  const [[x1, y1], [x2, y2]] = line.points_px;
  return svg("line", nonScaling({x1, y1, x2, y2, ...attrs}, color, width));
}

function renderOverlay() {
  if (!state.layers.page) return;
  const {width_px: width, height_px: height} = state.topology.source;
  const selected = state.selection;
  const marker = Math.max(3, Math.max(width, height) / 520);
  const L = state.layers;
  L.segments.replaceChildren();
  L.nets.replaceChildren();
  L.junctions.replaceChildren();
  L.boxes.replaceChildren();
  L.codes.replaceChildren();
  const selectedNet = selected?.kind === "nets" ? selected.id : null;
  if (layerOn("segments")) {
    for (const line of state.topology.lines) {
      const active = selected?.kind === "lines" && selected.id === line.id;
      L.segments.append(lineNode(line, {"data-kind": "lines", "data-id": line.id},
                                 active ? "#1c2830" : "#7d8f9a", active ? 4 : 1.6));
    }
  }
  if (layerOn("nets") || selectedNet) {
    for (const net of state.topology.nets) {
      const active = net.id === selectedNet;
      const isBus = net.line_ids.some(id => state.indexes.lines.get(id).candidate_busbar);
      if (!active && (!layerOn("nets") || (!net.port_ids.length && !isBus))) continue;
      for (const id of net.line_ids) {
        const attrs = layerOn("segments") && !active ? {"pointer-events": "none"} : {"data-kind": "nets", "data-id": net.id};
        L.nets.append(lineNode(state.indexes.lines.get(id), attrs, active ? "#1c2830" : "#4f6470", active ? 4 : 2.2));
      }
    }
  }
  if (layerOn("junctions")) {
    for (const junction of state.topology.junctions) {
      const [cx, cy] = junction.xy_px;
      const active = selected?.kind === "junctions" && selected.id === junction.id;
      const color = junction.status === "uncertain" ? "#8a4f00" : "#4f6470";
      L.junctions.append(svg("circle", nonScaling({cx, cy, r: marker * 1.35, fill: active ? color : "#fff",
                                                   "data-kind": "junctions", "data-id": junction.id}, color, 2)));
    }
  }
  const selectedBox = selected?.kind === "boxes" ? selected.id : null;
  L.boxes.classList.toggle("dim", Boolean(selectedBox));
  if (layerOn("boxes")) {
    for (const box of state.boxes.filter(boxVisible)) {
      const [x, y, right, bottom] = box.bbox_px;
      const st = style(box.class);
      const reviewed = Boolean(box.review_status);
      L.boxes.append(svg("rect", nonScaling({
        x, y, width: right - x, height: bottom - y, class: "box" + (box.id === selectedBox ? " sel" : ""),
        fill: st.color, "fill-opacity": reviewed ? 0.001 : 0.13, "stroke-dasharray": st.dash,
        "data-kind": "boxes", "data-id": box.id,
      }, st.color, reviewed ? 1.3 : 2)));
      if (layerOn("codes")) {
        const code = svg("text", {x, y, dy: "-0.3em", fill: st.color, class: "code"});
        code.textContent = st.code;
        L.codes.append(code);
      }
    }
    for (const port of state.topology.ports) {
      if (!(layerOn("segments") || port.device_id === selectedBox || selected?.id === port.id)) continue;
      const box = state.indexes.boxes.get(port.device_id);
      if (!box || !boxVisible(box) || !state.indexes.matchingDevices.has(port.device_id)) continue;
      const [cx, cy] = port.xy_px;
      const color = selected?.id === port.id ? "#1c2830" : "#34505f";
      L.boxes.append(svg("circle", nonScaling({cx, cy, r: marker, fill: port.status === "candidate" ? color : "#fff",
                                               "data-kind": "ports", "data-id": port.id}, color, 1.2)));
    }
  }
  L.compare.replaceChildren();
  for (const [boxes, color] of state.compare ? [[state.compare.only_base, "#5f6b73"], [state.compare.only_other, "#c2187a"]] : []) {
    for (const box of boxes) {
      const [x, y, right, bottom] = box.bbox_px;
      L.compare.append(svg("rect", nonScaling({x: x - marker, y: y - marker, width: right - x + 2 * marker,
        height: bottom - y + 2 * marker, fill: "none", "stroke-dasharray": "6 3"}, color, 2.4)));
      const code = svg("text", {x: right, y: bottom, dy: "1.1em", fill: color, class: "code"});
      code.textContent = style(box.class).code;
      L.compare.append(code);
    }
  }
  updateView();
}

/* Same page, second model: grey dashed boxes are found only by this page's model, magenta only by the other. */
async function compareModels() {
  if (state.compare) {
    state.compare = null;
    $("compare").setAttribute("aria-pressed", "false");
    renderOverlay();
    return;
  }
  const job = state.job;
  const fields = new FormData();
  fields.set("model", $("compare-model").value);
  $("compare").disabled = true;
  $("compare").textContent = "对比中";
  try {
    const result = await api("/api/jobs/" + job + "/compare", {method: "POST", body: fields});
    if (state.job !== job) return;
    state.compare = result;
    $("compare").setAttribute("aria-pressed", "true");
    renderOverlay();
    const list = boxes => {
      const counts = new Map();
      for (const box of boxes) counts.set(box.class, (counts.get(box.class) || 0) + 1);
      return [...counts].map(([name, count]) => zh(name) + " " + count).join("、") || "无";
    };
    const base = result.base_model.toUpperCase();
    const other = result.model.toUpperCase();
    message(base + " 与 " + other + " 对比", "两者都识别到 " + result.both + " 个。只有 " + base + "（灰色虚线）：" +
            list(result.only_base) + "。只有 " + other + "（洋红虚线）：" + list(result.only_other) +
            "。以人工核对为准，多识别不等于更准。", {tone: "info"});
  } finally {
    $("compare").disabled = false;
    $("compare").textContent = "对比";
  }
}

function unitsPerPixel() {
  return state.view.width / (viewer.clientWidth || 1);
}

/* Selected box: white halo, heavy class-coloured outline, drafting corner marks and a leader-line
   callout with class, code and confidence. Drawn in screen-constant sizes. */
function renderCallout() {
  const layer = state.layers.callout;
  if (!layer) return;
  layer.replaceChildren();
  const selected = state.selection;
  if (selected?.kind !== "boxes") return;
  const box = state.indexes.boxes.get(selected.id);
  if (!box) return;
  const u = unitsPerPixel();
  const st = style(box.class);
  const [x0, y0, x1, y1] = box.bbox_px;
  const w = x1 - x0;
  const h = y1 - y0;
  layer.append(
    svg("rect", nonScaling({x: x0, y: y0, width: w, height: h, fill: "none"}, "#ffffff", 7)),
    svg("rect", nonScaling({x: x0, y: y0, width: w, height: h, fill: st.color, "fill-opacity": 0.08,
                            "stroke-dasharray": st.dash}, st.color, 3)),
  );
  const g = 5 * u;
  const len = Math.min(12 * u, Math.max(w, h) / 2 + g);
  const corners = [
    [x0 - g, y0 - g, 1, 1], [x1 + g, y0 - g, -1, 1], [x0 - g, y1 + g, 1, -1], [x1 + g, y1 + g, -1, -1],
  ].map(([cx, cy, sx, sy]) => `M${cx + sx * len},${cy}H${cx}V${cy + sy * len}`).join("");
  layer.append(svg("path", nonScaling({d: corners, fill: "none", "stroke-linecap": "square"}, "#1c2830", 2.4)));

  const view = state.view;
  const fontSize = 13 * u;
  const flipX = x1 + 160 * u > view.x + view.width;
  const flipY = y0 - 46 * u < view.y;
  const ax = flipX ? x0 - g : x1 + g;
  const ay = flipY ? y1 + g : y0 - g;
  const bx = ax + (flipX ? -18 : 18) * u;
  const by = ay + (flipY ? 18 : -18) * u;
  const tag = svg("g", {class: "callout-tag"});
  const conf = box.confidence === null || box.confidence === undefined ? "手工补框" : fmtConf(box.confidence);
  const text = svg("text", {x: 0, y: 0, "font-size": fontSize, fill: "#fff", "dominant-baseline": "central"});
  const code = svg("tspan", {class: "num"});
  code.textContent = st.code + "  ";
  const name = svg("tspan");
  name.textContent = zh(box.class) + "  ";
  const value = svg("tspan", {class: "num"});
  value.textContent = conf;
  text.append(code, name, value);
  const bg = svg("rect", {rx: 3 * u, fill: "#1c2830"});
  tag.append(bg, text);
  layer.append(svg("path", nonScaling({d: `M${ax},${ay}L${bx},${by}`, fill: "none"}, "#1c2830", 1.6)), tag);
  const width = text.getComputedTextLength ? text.getComputedTextLength() : fontSize * 8;
  const padX = 7 * u;
  const tagW = width + padX * 2;
  const tagH = fontSize * 1.8;
  const tx = flipX ? bx - tagW : bx;
  const ty = by - tagH / 2;
  bg.setAttribute("x", tx);
  bg.setAttribute("y", ty);
  bg.setAttribute("width", tagW);
  bg.setAttribute("height", tagH);
  text.setAttribute("x", tx + padX);
  text.setAttribute("y", by);
}

function updateView() {
  if (!state.view) return;
  const {x, y, width, height} = state.view;
  viewer.setAttribute("viewBox", [x, y, width, height].join(" "));
  viewer.classList.toggle("adding", state.addMode);
  $("add").setAttribute("aria-pressed", String(state.addMode));
  $("add-hint").hidden = !state.addMode;
  const u = unitsPerPixel();
  if (state.layers.codes) {
    state.layers.codes.setAttribute("font-size", 11 * u);
    state.layers.codes.setAttribute("stroke-width", 3 * u);
    const sizes = state.boxes.map(box => box.bbox_px[2] - box.bbox_px[0]).sort((a, b) => a - b);
    const median = sizes[Math.floor(sizes.length / 2)] || 0;
    viewer.classList.toggle("codes-off", median / u < 22);
  }
  renderCallout();
}

function fit() {
  if (!state.topology) return;
  const {width_px: width, height_px: height} = state.topology.source;
  const ratio = viewer.clientWidth / viewer.clientHeight || 1;
  const margin = 1.03;
  const viewWidth = Math.max(width, height * ratio) * margin;
  const viewHeight = Math.max(height, width / ratio) * margin;
  state.view = {x: (width - viewWidth) / 2, y: (height - viewHeight) / 2,
                width: viewWidth, height: viewHeight, fitWidth: viewWidth};
  updateView();
}

function animateTo(target) {
  const view = state.view;
  if (state.animation) cancelAnimationFrame(state.animation);
  if (reduceMotion.matches) {
    Object.assign(view, target);
    updateView();
    return;
  }
  const from = {x: view.x, y: view.y, width: view.width, height: view.height};
  const startTime = performance.now();
  const duration = 240;
  const step = now => {
    const t = Math.min(1, (now - startTime) / duration);
    const e = 1 - Math.pow(1 - t, 3);
    for (const key of ["x", "y", "width", "height"]) view[key] = from[key] + (target[key] - from[key]) * e;
    updateView();
    state.animation = t < 1 ? requestAnimationFrame(step) : null;
  };
  state.animation = requestAnimationFrame(step);
}

/* Pan to the box and zoom so it fills about a sixth of the viewer. */
function focusBox(id) {
  const box = state.indexes.boxes.get(id);
  if (!box || !state.view) return;
  const [x0, y0, x1, y1] = box.bbox_px;
  const ratio = viewer.clientWidth / viewer.clientHeight || 1;
  const fitWidth = state.view.fitWidth;
  const width = Math.min(fitWidth * 0.7, Math.max((x1 - x0) * 6, (y1 - y0) * 5 * ratio, fitWidth / 16));
  const height = width / ratio;
  animateTo({x: (x0 + x1) / 2 - width / 2, y: (y0 + y1) / 2 - height / 2, width, height});
}

function zoom(factor, point) {
  const view = state.view;
  if (!view) return;
  const width = Math.min(view.fitWidth * 3, Math.max(view.fitWidth / 40, view.width * factor));
  const ratio = width / view.width;
  const center = point || {x: view.x + view.width / 2, y: view.y + view.height / 2};
  view.x = center.x + (view.x - center.x) * ratio;
  view.y = center.y + (view.y - center.y) * ratio;
  view.width = width;
  view.height *= ratio;
  updateView();
}

function centerOn([x, y]) {
  state.view.x = x - state.view.width / 2;
  state.view.y = y - state.view.height / 2;
  updateView();
}

/* ---------- selection ---------- */

function select(kind, id, focus = false) {
  state.selection = {kind, id};
  if (kind === "boxes" && focus) focusBox(id);
  else if (focus) {
    const item = state.indexes[kind]?.get(id);
    const point = item?.xy_px || item?.points_px?.[0];
    if (point) centerOn(point);
  }
  renderOverlay();
  renderDetails();
  renderQueue();
}

function selectBox(id) { select("boxes", id, true); }

function stepQueue(direction) {
  const queue = state.queue;
  if (!queue.length) {
    message("队列已清空", "本图没有待确认的设备框，可以保存核对。", {tone: "info"});
    return;
  }
  const current = state.selection?.kind === "boxes" ? queue.findIndex(item => item.id === state.selection.id) : -1;
  let next;
  if (current < 0) next = direction > 0 ? 0 : queue.length - 1;
  else next = Math.max(0, Math.min(queue.length - 1, current + direction));
  selectBox(queue[next].id);
}

function selectedBox() {
  if (state.selection?.kind !== "boxes") {
    message("请先选择设备框", "在图上点击设备框，或用方向键在队列中选择。", {tone: "info"});
    return null;
  }
  return state.indexes.boxes.get(state.selection.id) || null;
}

function confirmSelected() {
  const box = selectedBox();
  if (!box) return;
  if (box.review_status === "confirmed" || box.review_status === "added") {
    stepQueue(1);
    return;
  }
  action({kind: "confirm", id: box.id}, {advance: true});
}

function deleteSelected() {
  const box = selectedBox();
  if (box) action({kind: "delete", id: box.id}, {advance: true});
}

function changeSelected(name) {
  const box = selectedBox();
  if (!box || !state.meta.classes[name]) return;
  if (box.class === name && box.review_status) return;
  action(box.class === name ? {kind: "confirm", id: box.id} : {kind: "change_class", id: box.id, class: name},
         {advance: true});
}

function undo() {
  if (state.undoDepth) action({kind: "undo"});
}

function toggleAdd(force) {
  if (!state.review) return;
  state.addMode = force ?? !state.addMode;
  updateView();
}

/* ---------- right panel ---------- */

function link(kind, id, label = id) {
  const button = html("button", label, "chip-button");
  button.type = "button";
  button.onclick = () => select(kind, id, true);
  return button;
}

function linkGroup(nodes) {
  if (!nodes.length) return "—";
  const group = html("div", null, "links");
  group.append(...nodes);
  return group;
}

function portLink(id) {
  const port = state.indexes.ports.get(id);
  const device = state.indexes.devices.get(port.device_id);
  return link("ports", id, device ? id + "，" + classLabel(device.class) : id);
}

function referenceList(entry) {
  const references = entry?.references || [];
  const primary = references.find(reference => reference.startsWith("GB/T ")) || references[0];
  if (!primary) return "—";
  if (references.length === 1) return primary;
  return primary + "（另有 " + (references.length - 1) + " 项）";
}

function definitionList(fields) {
  const list = html("dl");
  for (const [name, value] of fields) {
    const definition = html("dd");
    definition.append(value);
    list.append(html("dt", name), definition);
  }
  return list;
}

function confidenceRow(value) {
  const row = html("div", null, "confidence");
  row.append(html("span", "置信度"));
  if (value === null || value === undefined) {
    row.append(html("span", "人工标注，无置信度"));
    return row;
  }
  const low = value < 0.5;
  const track = html("div", null, "conf-track");
  const fill = html("div", null, "conf-fill" + (low ? " low" : ""));
  fill.style.width = Math.max(2, value * 100) + "%";
  track.append(fill);
  track.title = "竖线为 0.50";
  row.append(track, html("span", value.toFixed(3), "conf-value" + (low ? " low" : "")));
  return row;
}

function renderDetails() {
  const panel = $("detail");
  $("prev").disabled = $("next").disabled = !state.queue.length;
  const position = state.selection?.kind === "boxes" ? state.queue.findIndex(item => item.id === state.selection.id) : -1;
  $("queue-position").textContent = position >= 0 ? "队列第 " + (position + 1) + " / " + state.queue.length + " 项" : "";
  if (!state.selection) {
    panel.replaceChildren(html("p", state.review ? "在图上点击设备框，或按 ↓ 从队列第一项开始。" :
                                     "打开图纸后在这里核对选中的设备框。", "placeholder"));
    return;
  }
  const {kind, id} = state.selection;
  const item = state.indexes[kind]?.get(id);
  if (!item) {
    panel.replaceChildren(html("p", "选中项已不存在。", "placeholder"));
    return;
  }
  if (kind !== "boxes") {
    renderTopologyDetails(panel, kind, id, item);
    return;
  }
  const entry = state.meta.classes[item.class];
  const st = style(item.class);
  const head = html("div", null, "detail-head");
  const status = html("span", REVIEW_STATUS[item.review_status] || "待核对", "detail-status");
  status.dataset.reviewed = String(Boolean(item.review_status));
  head.append(swatch(item.class), html("span", st.code, "detail-code"),
              html("span", zh(item.class), "detail-class"), status);
  const original = state.indexes.originalBoxes.get(id);
  const nodes = [head, confidenceRow(original?.confidence ?? item.confidence)];
  const queued = state.queueAll.find(entryItem => entryItem.id === id);
  if (queued) {
    const why = html("p", null, "why");
    why.append(html("strong", "排队原因："));
    why.append(queued.reasons.length ? queued.reasons.map(reason => REASONS[reason]?.[1] || reason).join("；") :
               "没有特别原因，按置信度排在队尾");
    nodes.push(why);
  }
  if (original && original.class !== item.class) {
    nodes.push(html("p", "核对前类别：" + zh(original.class), "placeholder"));
  }
  if (entry?.deferred) nodes.push(html("p", "暂缓类别：可以标注，但模型尚未正式训练这一类。", "placeholder"));

  const controls = html("div", null, "detail-actions");
  const confirm = html("button", "确认 ");
  confirm.type = "button";
  confirm.className = "primary";
  confirm.append(html("kbd", "Y"));
  confirm.onclick = confirmSelected;
  const remove = html("button", "删除 ");
  remove.type = "button";
  remove.append(html("kbd", "D"));
  remove.onclick = deleteSelected;
  const change = html("select");
  change.id = "change-class";
  change.setAttribute("aria-label", "改类别（1–9）");
  classOptions(change);
  change.value = item.class;
  change.onchange = () => {
    const name = change.value;
    change.blur();
    changeSelected(name);
  };
  controls.append(confirm, remove, change);
  nodes.push(controls);

  const ports = state.indexes.matchingDevices.has(id) ? state.topology.ports.filter(port => port.device_id === id) : [];
  const connections = [];
  for (const port of ports) {
    const netId = state.indexes.netByPort.get(port.id);
    if (!netId) continue;
    const net = state.indexes.nets.get(netId);
    const group = html("div");
    group.append(link("nets", netId), " ", linkGroup(net.port_ids
      .map(other => state.indexes.ports.get(other).device_id)
      .filter((device, index, ids) => device !== id && ids.indexOf(device) === index)
      .map(device => {
        const label = device + "，" + classLabel(state.indexes.devices.get(device).class);
        return state.indexes.boxes.has(device) && state.indexes.matchingDevices.has(device) ?
          link("boxes", device, label) : html("span", label);
      })));
    connections.push(group);
  }
  const more = html("details");
  more.append(html("summary", "编号、标准参考与连接"), definitionList([
    ["编号", id],
    ["英文类别", (entry?.en || item.class).replaceAll("_", " ")],
    ["标准参考", referenceList(entry)],
    ["位置（像素）", item.bbox_px.map(value => Math.round(value)).join("、")],
    ["端口", linkGroup(ports.map(port => portLink(port.id)))],
    ["同网设备", linkGroup(connections)],
  ]));
  nodes.push(more);
  panel.replaceChildren(...nodes);
}

function renderTopologyDetails(panel, kind, id, item) {
  const titles = {ports: "端口", lines: "线段", junctions: "交点", nets: "网络"};
  const fields = [["编号", id]];
  if (kind === "ports") {
    const line = state.indexes.lines.get(item.line_id);
    const device = state.indexes.devices.get(item.device_id);
    const basis = item.contact_evidence || (line?.method.includes("slanted") ? "slanted" : line ? "ink" : "—");
    const label = device ? item.device_id + "，" + classLabel(device.class) : item.device_id;
    const boxLink = state.indexes.boxes.has(item.device_id) && state.indexes.matchingDevices.has(item.device_id);
    fields.push(["设备", boxLink ? link("boxes", item.device_id, label) : label],
      ["状态", resultLabels[item.status] || "未知"], ["连接依据", resultLabels[basis] || "—"],
      ["方位", resultLabels[item.side] || "—"],
      ["网络", state.indexes.netByPort.has(id) ? link("nets", state.indexes.netByPort.get(id)) : "—"]);
  } else if (kind === "lines") {
    fields.push(["来源", resultLabels[item.method] || "未知"], ["候选母线", item.candidate_busbar ? "是" : "—"],
      ["网络", link("nets", state.indexes.netByLine.get(id))]);
  } else if (kind === "junctions") {
    fields.push(["类型", resultLabels[item.kind] || "未知"], ["状态", resultLabels[item.status] || "未知"],
      ["线段", linkGroup(item.line_ids.map(line => link("lines", line)))]);
  } else {
    const bus = item.line_ids.some(line => state.indexes.lines.get(line).candidate_busbar);
    fields.push(["类型", bus ? "候选母线" : "网络"], ["线段数", String(item.line_ids.length)],
      ["设备端口", linkGroup(item.port_ids.map(portLink))]);
  }
  const head = html("div", null, "detail-head");
  head.append(html("span", titles[kind], "detail-class"));
  panel.replaceChildren(head, definitionList(fields));
}

function renderLegend() {
  const modelClasses = state.meta.models[state.model]?.classes || [];
  const detected = new Map();
  for (const device of state.topology.devices) detected.set(device.class, (detected.get(device.class) || 0) + 1);
  const current = new Map();
  for (const box of state.boxes) current.set(box.class, (current.get(box.class) || 0) + 1);
  const waiting = new Map();
  for (const item of state.queueAll) waiting.set(item.class, (waiting.get(item.class) || 0) + 1);
  const modelTotal = modelClasses.reduce((total, name) => total + (detected.get(name) || 0), 0);
  $("prediction-total").textContent = modelTotal;
  $("device-total").textContent = state.boxes.length;
  const rows = [];
  let hidden = 0;
  for (const [name, entry] of Object.entries(state.meta.classes)) {
    const inModel = modelClasses.includes(name);
    const counts = [inModel ? detected.get(name) || 0 : null, current.get(name) || 0, waiting.get(name) || 0];
    const relevant = inModel || counts[1] || counts[2] || state.classFilter === name;
    if (!relevant && !state.showAllClasses) {
      hidden += 1;
      continue;
    }
    const row = html("tr");
    if (!counts[1] && !counts[0]) row.classList.add("zero");
    row.setAttribute("aria-selected", String(state.classFilter === name));
    if (state.classFilter && state.classFilter !== name) row.classList.add("filtered-out");
    row.tabIndex = 0;
    row.title = state.classFilter === name ? "点击显示全部类别" : "点击只显示" + entry.zh;
    const cell = html("td");
    const cls = html("span", null, "cls");
    cls.append(html("span", shortcutKey(name) || "", "key"), swatch(name), html("span", style(name).code, "code"),
               html("span", entry.zh));
    if (entry.deferred) cls.append(html("span", "暂缓", "deferred-tag"));
    cell.append(cls);
    row.append(cell, html("td", counts[0] === null ? "—" : counts[0], "n"), html("td", counts[1], "n"),
               html("td", counts[2] || "", "n"));
    const toggle = () => {
      state.classFilter = state.classFilter === name ? null : name;
      refresh();
    };
    row.onclick = toggle;
    row.onkeydown = event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        toggle();
      }
    };
    rows.push(row);
  }
  if (hidden || state.showAllClasses) {
    const row = html("tr");
    const cell = html("td");
    cell.colSpan = 4;
    const button = html("button", state.showAllClasses ? "收起未出现的类别" : "显示其余 " + hidden + " 个类别", "link");
    button.type = "button";
    button.onclick = event => {
      event.stopPropagation();
      state.showAllClasses = !state.showAllClasses;
      renderLegend();
    };
    cell.append(button);
    row.append(cell);
    rows.push(row);
  }
  $("legend-body").replaceChildren(...rows);
}

function batchCandidates() {
  const name = $("batch-class").value;
  const threshold = Number($("batch-threshold").value);
  if (!name || !(threshold >= 0 && threshold <= 1)) return [];
  return state.queueAll.filter(item => item.class === name && item.confidence >= threshold);
}

function renderBatch() {
  const select = $("batch-class");
  const previous = select.value;
  const counts = new Map();
  for (const item of state.queueAll) {
    if (item.class !== "unknown") counts.set(item.class, (counts.get(item.class) || 0) + 1);
  }
  const names = Object.keys(state.meta.classes).filter(name => counts.has(name));
  select.replaceChildren(...names.map(name => new Option(zh(name) + " " + counts.get(name) + " 项", name)));
  if (!names.length) select.append(new Option("没有待核对的类别", ""));
  if (names.includes(previous)) select.value = previous;
  else if (state.classFilter && names.includes(state.classFilter)) select.value = state.classFilter;
  updateBatchButton();
}

function updateBatchButton() {
  const matches = batchCandidates();
  const name = $("batch-class").value;
  const threshold = Number($("batch-threshold").value);
  const button = $("batch-confirm");
  button.disabled = !matches.length || state.saving;
  button.textContent = matches.length ? "确认 " + matches.length + " 个" : "无匹配";
  button.title = name ? "确认全部置信度 ≥" + threshold.toFixed(2) + " 的" + zh(name) + "，并立即保存" : "";
}

function renderQueue() {
  if (!state.review) {
    $("queue").replaceChildren();
    $("queue-total").textContent = "0";
    $("queue-empty").hidden = true;
    return;
  }
  const selectedId = state.selection?.kind === "boxes" ? state.selection.id : null;
  $("queue-total").textContent = state.queue.length + (state.classFilter ? "（" + zh(state.classFilter) + "）" : "");
  $("queue-empty").hidden = Boolean(state.queue.length);
  $("queue-empty").textContent = state.classFilter ? "该类别没有待确认的设备框。" : "本图没有待确认的设备框，可以保存核对。";
  const fragment = document.createDocumentFragment();
  let current = null;
  state.queue.forEach((item, index) => {
    const row = html("li");
    const button = html("button");
    button.type = "button";
    button.onclick = () => selectBox(item.id);
    const low = item.confidence < 0.5;
    const name = html("span", null, "q-name");
    name.append(html("span", style(item.class).code, "detail-code"), zh(item.class));
    const conf = html("span", null, "q-conf" + (low ? " low" : ""));
    const bar = html("span", null, "mini-bar");
    const fill = html("i");
    fill.style.width = item.confidence * 100 + "%";
    bar.append(fill);
    conf.append(bar, fmtConf(item.confidence));
    const reasons = html("span", null, "q-reasons");
    if (item.reasons.length) {
      for (const reason of item.reasons) reasons.append(html("span", REASONS[reason]?.[0] || reason, "reason " + reason));
    } else {
      reasons.append(html("span", "无特别原因", "reason none"));
    }
    button.append(html("span", index + 1, "rank"), swatch(item.class), name, reasons, conf);
    row.append(button);
    if (item.id === selectedId) {
      row.setAttribute("aria-current", "true");
      current = row;
    }
    fragment.append(row);
  });
  $("queue").replaceChildren(fragment);
  current?.scrollIntoView({block: "nearest"});
}

function pendingStatus(code) {
  return {pending: "待确认", added: "已补框", unresolved: "无法确认"}[code] || code;
}

/* ---------- pointer interaction ---------- */

function imagePoint(event) {
  return new DOMPoint(event.clientX, event.clientY).matrixTransform(viewer.getScreenCTM().inverse());
}

function bounds(start, end) {
  const {width_px: width, height_px: height} = state.topology.source;
  const X = value => Math.min(width, Math.max(0, Math.round(value)));
  const Y = value => Math.min(height, Math.max(0, Math.round(value)));
  return [X(Math.min(start.x, end.x)), Y(Math.min(start.y, end.y)),
          X(Math.max(start.x, end.x)), Y(Math.max(start.y, end.y))];
}

viewer.addEventListener("pointerdown", event => {
  if (event.button !== 0 || !state.view) return;
  state.bypassClick = false;
  if (state.animation) cancelAnimationFrame(state.animation);
  state.pointer = {id: event.pointerId, point: imagePoint(event), x: event.clientX, y: event.clientY,
                   view: {...state.view}, draft: null, moved: false};
});

viewer.addEventListener("pointermove", event => {
  const pointer = state.pointer;
  if (!pointer || pointer.id !== event.pointerId) return;
  const dx = event.clientX - pointer.x;
  const dy = event.clientY - pointer.y;
  if (!pointer.moved && Math.hypot(dx, dy) < 3) return;
  if (!pointer.moved) viewer.setPointerCapture(event.pointerId);
  pointer.moved = true;
  if (state.addMode) {
    const [x, y, right, bottom] = bounds(pointer.point, imagePoint(event));
    pointer.draft?.remove();
    pointer.draft = svg("rect", nonScaling({x, y, width: right - x, height: bottom - y, fill: "#1c283018",
                                           "stroke-dasharray": "5 3"}, "#1c2830", 2));
    viewer.append(pointer.draft);
  } else {
    const scale = viewer.getScreenCTM().a;
    state.view.x = pointer.view.x - dx / scale;
    state.view.y = pointer.view.y - dy / scale;
    viewer.classList.add("dragging");
    updateView();
  }
});

function endPointer(event) {
  const pointer = state.pointer;
  state.pointer = null;
  viewer.classList.remove("dragging");
  if (!pointer) return;
  pointer.draft?.remove();
  state.bypassClick = pointer.moved || state.addMode;
  if (event.type !== "pointerup" || !state.addMode || !pointer.moved) return;
  const area = bounds(pointer.point, imagePoint(event));
  if (area[0] === area[2] || area[1] === area[3]) return;
  state.addMode = false;
  state.draft = area;
  updateView();
  const pending = state.pending.find(item => item.id === state.pendingId);
  const candidate = pending && state.meta.classes[pending.candidate_class] ? pending.candidate_class : null;
  $("new-class").value = candidate || state.lastAddClass || "unknown";
  $("class-dialog").returnValue = "";
  $("class-dialog").showModal();
  $("class-dialog").querySelector("button.primary").focus();
}

viewer.addEventListener("pointerup", endPointer);
viewer.addEventListener("pointercancel", endPointer);
viewer.addEventListener("pointerleave", event => {
  if (!viewer.hasPointerCapture(event.pointerId)) endPointer(event);
});
viewer.addEventListener("click", event => {
  const target = event.target.closest?.("[data-kind]");
  if (!state.bypassClick && target) select(target.dataset.kind, target.dataset.id);
});
viewer.addEventListener("wheel", event => {
  event.preventDefault();
  if (state.animation) cancelAnimationFrame(state.animation);
  zoom(event.deltaY > 0 ? 1.18 : 1 / 1.18, imagePoint(event));
}, {passive: false});
window.addEventListener("resize", () => {
  if (!state.view) return;
  const ratio = viewer.clientWidth / viewer.clientHeight || 1;
  const cx = state.view.x + state.view.width / 2;
  const cy = state.view.y + state.view.height / 2;
  const {width_px: width, height_px: height} = state.topology.source;
  state.view.fitWidth = Math.max(width, height * ratio) * 1.03;
  state.view.height = state.view.width / ratio;
  state.view.x = cx - state.view.width / 2;
  state.view.y = cy - state.view.height / 2;
  updateView();
});

/* ---------- keyboard ---------- */

document.addEventListener("keydown", event => {
  if ($("class-dialog").open) {
    if (/^[1-9]$/.test(event.key)) {
      const name = shortcutClasses()[Number(event.key) - 1];
      if (name) {
        event.preventDefault();
        $("new-class").value = name;
      }
    }
    return;
  }
  if (document.querySelector("dialog[open]") || !state.review) return;
  const target = event.target;
  const typing = target.matches?.("input:not([type=checkbox]), select, textarea");
  const ctrl = event.ctrlKey || event.metaKey;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  if (ctrl && key === "z" && !typing) {
    event.preventDefault();
    undo();
    return;
  }
  if (ctrl && key === "s") {
    event.preventDefault();
    $("save").click();
    return;
  }
  if (typing || ctrl || event.altKey) return;
  if (key === "Escape") {
    if (state.addMode) toggleAdd(false);
    else if (state.selection) {
      state.selection = null;
      renderOverlay();
      renderDetails();
      renderQueue();
    }
    return;
  }
  const handlers = {
    y: confirmSelected, d: deleteSelected, b: () => toggleAdd(), f: fit,
    ArrowDown: () => stepQueue(1), ArrowRight: () => stepQueue(1),
    ArrowUp: () => stepQueue(-1), ArrowLeft: () => stepQueue(-1),
  };
  if (/^[1-9]$/.test(key)) {
    event.preventDefault();
    changeSelected(shortcutClasses()[Number(key) - 1]);
    return;
  }
  if (handlers[key]) {
    event.preventDefault();
    handlers[key]();
  }
});

/* ---------- dialogs and server actions ---------- */

async function exportOverlay() {
  const raster = await fetch(file("original.png"));
  if (!raster.ok) throw new UserMessage("无法读取图纸原图。");
  const blob = await raster.blob();
  const data = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
  const copy = viewer.cloneNode(true);
  const {width_px: width, height_px: height} = state.topology.source;
  copy.querySelector("image").setAttribute("href", data);
  copy.setAttribute("viewBox", "0 0 " + width + " " + height);
  copy.setAttribute("width", width);
  copy.setAttribute("height", height);
  const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(copy)], {type: "image/svg+xml"}));
  const anchor = html("a");
  anchor.href = url;
  anchor.download = "drawing-overlay.svg";
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function save() {
  if (!state.review || !state.changes.length || state.saving) return;
  const job = state.job;
  const actions = [...state.changes];
  state.saving = true;
  updateProgress();
  try {
    const human = state.reviewState === "human_approved" || actions.some(edit => edit.kind === "approve");
    const saved = await api("/api/jobs/" + job + "/review" + (human ? "/human-approval" : ""), {
      method: "PUT", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({revision: state.review.revision, actions}),
    });
    if (state.job !== job) return;
    state.review = saved;
    state.changes.splice(0, actions.length);
    refresh();
    const progress = saved.progress;
    message("已保存，可导出", "第 " + saved.revision + " 版核对记录已写入；本图已核对 " + progress.reviewed + " / " +
            progress.total + "，剩余 " + progress.remaining + "。图纸状态为“" + TASK_STATUS[saved.review_state] + "”。");
  } catch (error) {
    if (error.status === 409) error.message = "核对记录已在别处更新。请刷新页面重新打开本图后再保存。";
    throw error;
  } finally {
    state.saving = false;
    updateProgress();
  }
}

async function batchConfirm(event) {
  event.preventDefault();
  const matches = batchCandidates();
  if (!matches.length || state.saving) return;
  const name = $("batch-class").value;
  const threshold = Number($("batch-threshold").value);
  const job = state.job;
  const actions = [...state.changes];
  state.saving = true;
  updateBatchButton();
  updateProgress();
  try {
    const result = await api("/api/jobs/" + job + "/batch-confirm", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({revision: state.review.revision, class: name, min_confidence: threshold, actions}),
    });
    if (state.job !== job) return;
    state.review = result.review;
    state.changes.splice(0, actions.length);
    refresh();
    message("已确认 " + result.confirmed_ids.length + " 个" + zh(name) + "，已保存，可导出",
            "条件：置信度 ≥" + threshold.toFixed(2) + "。" + (actions.length ? "此前未保存的 " + actions.length +
            " 项修改已一并保存。" : ""));
  } catch (error) {
    if (error.status === 409) error.message = "核对记录已在别处更新。请刷新页面重新打开本图后再批量确认。";
    throw error;
  } finally {
    state.saving = false;
    updateBatchButton();
    updateProgress();
  }
}

async function exportPackage() {
  const button = $("export-package");
  button.disabled = true;
  button.textContent = "正在导出";
  try {
    const result = await api("/api/exports", {method: "POST"});
    const totals = {confirm: 0, change_class: 0, delete: 0, add: 0, resize: 0};
    for (const counts of Object.values(result.by_class || {})) {
      for (const key of Object.keys(totals)) totals[key] += counts[key] || 0;
    }
    const unsaved = state.changes.length ? "注意：本图还有 " + state.changes.length + " 项修改未保存，未包含在核对包中。" : "";
    message("核对包已导出", "包含 " + result.drawings + " 张图纸的核对记录，其中 " + result.complete_drawings +
            " 张经人工或 Opus 审核通过。确认 " + totals.confirm + "，改类别 " +
            totals.change_class + "，删除 " + totals.delete + "，补框 " + totals.add +
            "，调整框 " + totals.resize + "。" + unsaved,
            {path: result.path});
  } catch (error) {
    if (error.status === 409) error.message = "还没有已保存的核对记录。请先核对并保存，再导出核对包。";
    throw error;
  } finally {
    button.disabled = false;
    button.textContent = "导出核对包";
  }
}

function deltaNode(value, bad = false) {
  if (value === null || value === undefined) return html("span", "—");
  const node = html("span", value > 0 ? "+" + value : value < 0 ? "−" + Math.abs(value) : "0",
                    "delta num" + (value > 0 ? " up" : value < 0 ? " down" : "") + (bad ? " bad" : ""));
  return node;
}

function renderLearning(data) {
  const body = $("learning-body");
  const rounds = data.rounds || [];
  const nodes = [];
  const summary = html("div", null, "learning-summary");
  const latest = rounds[rounds.length - 1];
  const stat = (big, cap) => {
    const cell = html("div");
    cell.append(html("span", big, "big"), html("span", cap, "cap"));
    return cell;
  };
  summary.append(
    stat(rounds.map(round => round.round).join(" → ") || "—", "已记录的训练轮次"),
    stat(latest ? String(latest.reviews_used) : "0", "最近一轮使用的人工核对"),
    stat(String(data.reviews_waiting), "等待下一轮训练的核对"),
  );
  nodes.push(summary);
  if (!rounds.length) {
    nodes.push(html("p", "还没有训练记录。", "placeholder"));
    body.replaceChildren(...nodes);
    return;
  }
  const names = [...new Set(rounds.flatMap(round => Object.keys(round.instances || {})))]
    .sort((a, b) => Object.keys(state.meta.classes).indexOf(a) - Object.keys(state.meta.classes).indexOf(b));
  const maxCount = Math.max(1, ...rounds.flatMap(round => Object.values(round.instances || {})));
  const section = html("section");
  section.append(html("h3", "训练实例数（按类别）"));
  const table = html("table", null, "data");
  const head = html("tr");
  head.append(html("th", "类别"), ...rounds.map(round => html("th", round.round, "n")),
              html("th", "较上一轮", "n"), html("th", latest.round + " 实例分布"));
  const thead = html("thead");
  thead.append(head);
  const tbody = html("tbody");
  const previous = rounds[rounds.length - 2];
  for (const name of names) {
    const row = html("tr");
    const cls = html("td");
    const label = html("span", null, "bar-cell");
    label.append(swatch(name), zh(name));
    cls.append(label);
    row.append(cls, ...rounds.map(round => html("td", round.instances?.[name] ?? "—", "n")));
    const change = html("td", null, "n");
    change.append(deltaNode(latest.instance_changes ? latest.instance_changes[name] ?? null : null));
    const barCell = html("td");
    const bar = html("div", null, "bar-cell");
    const track = html("div", null, "track");
    const fill = html("i");
    fill.style.width = ((latest.instances?.[name] || 0) / maxCount * 100) + "%";
    track.append(fill);
    if (previous?.instances?.[name] !== undefined) {
      const mark = html("b");
      mark.style.left = (previous.instances[name] / maxCount * 100) + "%";
      mark.title = previous.round + "：" + previous.instances[name];
      track.append(mark);
    }
    bar.append(track);
    barCell.append(bar);
    row.append(change, barCell);
    tbody.append(row);
  }
  table.append(thead, tbody);
  section.append(table);
  if (previous) section.append(html("p", "灰色竖线为 " + previous.round + " 的实例数。", "note"));
  nodes.push(section);

  const splits = [...new Set(rounds.flatMap(round => Object.keys(round.holdout || {})))];
  for (const split of splits) {
    const block = html("section");
    block.append(html("h3", "留出集结果：" + (SPLIT_NAMES[split] || split)));
    const t = html("table", null, "data");
    const h = html("tr");
    h.append(html("th", "类别"));
    for (const round of rounds) h.append(html("th", round.round + " 正确 / 误检 / 漏检", "n"));
    h.append(html("th", "较上一轮", "n"));
    const th = html("thead");
    th.append(h);
    const tb = html("tbody");
    const classNames = [...new Set(rounds.flatMap(round => Object.keys(round.holdout?.[split] || {})))]
      .filter(name => rounds.some(round => {
        const m = round.holdout?.[split]?.[name];
        return m && (m.tp || m.fp || m.fn);
      }))
      .sort((a, b) => Object.keys(state.meta.classes).indexOf(a) - Object.keys(state.meta.classes).indexOf(b));
    for (const name of classNames) {
      const row = html("tr");
      const cls = html("td");
      const label = html("span", null, "bar-cell");
      label.append(swatch(name), zh(name));
      cls.append(label);
      row.append(cls);
      for (const round of rounds) {
        const m = round.holdout?.[split]?.[name];
        row.append(html("td", m ? m.tp + " / " + m.fp + " / " + m.fn : "—", "n"));
      }
      const d = latest.holdout_changes?.[split]?.[name];
      const cell = html("td", null, "n");
      if (d) cell.append(deltaNode(d.tp), " / ", deltaNode(d.fp, true), " / ", deltaNode(d.fn, true));
      else cell.append("—");
      row.append(cell);
      tb.append(row);
    }
    t.append(th, tb);
    block.append(t);
    block.append(html("p", "只列出有数据的类别。正确增加、误检和漏检减少为改善。", "note"));
    nodes.push(block);
  }
  body.replaceChildren(...nodes);
}

$("class-dialog").onclose = () => {
  if ($("class-dialog").returnValue !== "add") return;
  const id = "manual-" + crypto.randomUUID();
  const name = $("new-class").value;
  state.lastAddClass = name;
  const edit = {kind: "add", id, class: name, bbox_px: state.draft};
  if (state.pendingId !== null && state.pendingId !== undefined) edit.pending_id = state.pendingId;
  state.selection = {kind: "boxes", id};
  action(edit);
};
$("upload").onsubmit = handle(event => {
  event.preventDefault();
  const form = event.currentTarget;
  if (!form.elements.file.files.length) throw new UserMessage("请先选择图纸文件。");
  if (!form.elements.page.validity.valid) throw new UserMessage("页码必须为大于或等于 1 的整数。");
  if (!form.elements.dpi.validity.valid) throw new UserMessage("分辨率必须为 36 至 600 之间的整数。");
  return start("/api/upload", new FormData(form));
});
$("upload").elements.file.onchange = event => {
  $("file-name").textContent = event.target.files[0]?.name || "选择 PDF、PNG 或 JPG";
};
$("plant").onclick = handle(() => {
  const fields = new FormData();
  fields.set("model", $("model").value);
  fields.set("dpi", $("upload").elements.dpi.value);
  return start("/api/plant-p1", fields);
});
$("pending-toggle").onclick = handle(async () => {
  state.pending = await api("/api/pending");
  const rows = state.pending.map(item => {
    const row = html("tr");
    const cell = html("td");
    const open = html("button", item.drawing_id, "chip-button");
    open.type = "button";
    open.onclick = handle(() => {
      const fields = new FormData();
      fields.set("model", $("model").value);
      $("pending-dialog").close();
      return start("/api/pending/" + item.id, fields);
    });
    cell.append(open);
    const reasons = html("td");
    reasons.append(item.reason || "");
    for (const reason of item.queue_reasons || []) {
      reasons.append(" ", html("span", REASONS[reason]?.[0] || reason, "reason " + reason));
    }
    row.append(cell, html("td", classLabel(item.candidate_class)), html("td", item.element), reasons,
               html("td", pendingStatus(item.status)));
    return row;
  });
  $("pending-body").replaceChildren(...rows);
  if (!rows.length) {
    const row = html("tr");
    const cell = html("td", "没有待确认条目。");
    cell.colSpan = 5;
    row.append(cell);
    $("pending-body").append(row);
  }
  $("pending-dialog").showModal();
});
$("tasks-toggle").onclick = handle(async () => {
  const tasks = await api("/api/tasks");
  const approved = tasks.filter(task => task.status === "human_approved").length;
  const opusApproved = tasks.filter(task => task.status === "opus_approved").length;
  const checked = tasks.filter(task => task.status === "ai_checked").length;
  $("tasks-summary").textContent = tasks.length ? "人工审核通过 " + approved + " 张，Opus 审核通过 " +
    opusApproved + " 张，AI 核对完成 " + checked + " 张，未核对 " +
    (tasks.length - approved - opusApproved - checked) + " 张。" : "没有核对任务。";
  $("tasks-body").replaceChildren(...tasks.map(task => {
    const row = html("tr");
    const cell = html("td");
    const open = html("button", task.drawing_id, "chip-button");
    open.type = "button";
    open.onclick = handle(() => {
      const fields = new FormData();
      fields.set("model", state.meta.models.r7?.available ? "r7" : $("model").value);
      $("tasks-dialog").close();
      return start("/api/tasks/" + encodeURIComponent(task.drawing_id), fields);
    });
    cell.append(open);
    const note = html("td", task.reason);
    if (ROLE_NAMES[task.role]) note.append(" ", html("span", ROLE_NAMES[task.role], "reason none"));
    row.append(html("td", task.priority, "n"), cell, html("td", task.classes.map(classLabel).join("、")), note,
               html("td", task.existing_labels, "n"), html("td", TASK_STATUS[task.status]));
    return row;
  }));
  $("tasks-dialog").showModal();
});
$("tasks-close").onclick = () => $("tasks-dialog").close();
$("complete").onclick = () => action({kind: state.reviewState === "human_approved" ? "reopen" : "approve"});
$("compare").onclick = handle(compareModels);
$("pending-close").onclick = () => $("pending-dialog").close();
$("learning-toggle").onclick = handle(async () => {
  $("learning-body").replaceChildren(html("p", "正在读取训练记录", "placeholder"));
  $("learning-dialog").showModal();
  try {
    renderLearning(await api("/api/learning-records"));
  } catch (error) {
    $("learning-body").replaceChildren(html("p", "无法读取训练记录：" + error.message, "placeholder"));
  }
});
$("learning-close").onclick = () => $("learning-dialog").close();
$("unresolved").onclick = () => action({kind: "unresolved", pending_id: state.pendingId});
$("layers").onchange = renderOverlay;
$("confidence").oninput = renderOverlay;
$("zoom-in").onclick = () => zoom(.75);
$("zoom-out").onclick = () => zoom(1 / .75);
$("fit").onclick = fit;
$("add").onclick = () => toggleAdd();
$("undo").onclick = undo;
$("save").onclick = handle(save);
$("prev").onclick = () => stepQueue(-1);
$("next").onclick = () => stepQueue(1);
$("batch").onsubmit = handle(batchConfirm);
$("batch-class").onchange = updateBatchButton;
$("batch-threshold").oninput = updateBatchButton;
$("export-package").onclick = handle(exportPackage);
$("overlay-export").onclick = handle(exportOverlay);
$("message-close").onclick = clearMessage;
$("message-copy").onclick = handle(async () => {
  await navigator.clipboard.writeText($("message-path").textContent);
  $("message-copy").textContent = "已复制";
  setTimeout(() => { $("message-copy").textContent = "复制路径"; }, 1500);
});
window.addEventListener("beforeunload", event => {
  if (state.changes.length) event.preventDefault();
});

handle(async () => {
  setStage("empty");
  state.meta = await api("/api/catalog");
  $("model").replaceChildren(...Object.entries(state.meta.models).map(([key, model]) => new Option(model.label, key)));
  for (const option of $("model").options) option.disabled = state.meta.models[option.value].available === false;
  $("model").value = state.meta.default_model;
  classOptions($("new-class"));
  updateProgress();
  state.pending = await api("/api/pending");
  const id = new URL(window.location).searchParams.get("job");
  if (id) await openJob(id);
})();
