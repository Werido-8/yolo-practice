"use strict";

const $ = id => document.getElementById(id);
const viewer = $("viewer");
const namespace = "http://www.w3.org/2000/svg";
const state = {
  meta: null, job: null, model: null, topology: null, review: null, changes: [], selection: null,
  pending: [], pendingId: null, boxes: [], statuses: {}, undoDepth: 0, indexes: {},
  addMode: false, pointer: null, view: null, bypassClick: false, saving: false,
};
const colors = ["#157f70", "#345eb7", "#962775", "#b15a17", "#6255aa", "#027998"];

function html(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}

function svg(tag, attrs) {
  const node = document.createElementNS(namespace, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

function status(message, error = false) {
  $("status").textContent = message;
  $("status").dataset.error = error;
}

class UserMessage extends Error {}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    throw new UserMessage(typeof data.detail === "string" ? data.detail : "请求失败，请检查所填内容。");
  }
  return data;
}

function options(select, entries) {
  select.replaceChildren(...entries.map(([value, label]) => new Option(label, value)));
}

function classLabel(name) {
  return name.split("|").map(key => state.meta.classes[key.trim()]?.zh || "未知类别").join(" / ");
}

function reviewClassOptions(select, all = false) {
  const previous = select.value;
  const modelClasses = state.meta.models[state.model || state.meta.default_model].classes;
  const otherClasses = Object.keys(state.meta.classes).filter(name => !modelClasses.includes(name));
  select.replaceChildren(...(all ? [new Option("全部类别", "")] : []));
  for (const [title, names] of [["模型类别", modelClasses], ["其他核对类别", otherClasses]]) {
    if (!names.length) continue;
    const group = html("optgroup");
    group.label = title;
    options(group, names.map(name => [name, classLabel(name)]));
    select.append(group);
  }
  if ([...select.options].some(option => option.value === previous)) select.value = previous;
}

const resultLabels = {
  confirmed: "已确认", changed: "已改类别", added: "已补框",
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

function showModel() {
  const model = state.meta.models[$("model").value];
  $("model-classes").textContent = model.classes.map(classLabel).join("、") || "模型文件不可用";
}

async function openJob(id) {
  state.job = id;
  state.changes = [];
  state.selection = null;
  state.addMode = false;
  $("workbench").hidden = true;
  const location = new URL(window.location);
  location.searchParams.set("job", id);
  history.replaceState(null, "", location);
  while (state.job === id) {
    const job = await api("/api/jobs/" + id);
    if (state.job !== id) return;
    status(job.progress, job.status === "failed");
    if (job.status === "failed") return;
    if (job.status === "done") break;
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
  reviewClassOptions($("class-filter"), true);
  reviewClassOptions($("new-class"));
  $("dimensions").textContent = topology.source.width_px + " × " + topology.source.height_px +
    " 像素 · 第 " + topology.source.page + " / " + topology.source.page_count + " 页";
  $("workbench").hidden = false;
  fit();
  refresh();
  settleStatus(data.model);
}

function settleStatus(model) {
  status("解析完成 · " + state.meta.models[model].label + " · " +
    state.meta.models[model].classes.map(classLabel).join("、"));
}

function file(name) {
  return "/api/jobs/" + state.job + "/files/" + name;
}

async function start(path, fields) {
  if (state.changes.length && !window.confirm("放弃尚未保存的核对修改？")) return;
  status("正在提交解析任务");
  const job = await api(path, {method: "POST", body: fields});
  await openJob(job.id);
}

function action(change) {
  state.changes.push(change);
  refresh();
  status("有尚未保存的核对修改");
}

function replay() {
  let boxes = new Map(state.review.original_predictions.map(box => [box.id, box]));
  let statuses = {};
  const snapshots = [];
  for (const edit of [...state.review.actions, ...state.changes]) {
    if (edit.kind === "undo") {
      [boxes, statuses] = snapshots.pop();
      continue;
    }
    snapshots.push([new Map(boxes), {...statuses}]);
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
  state.undoDepth = snapshots.length;
}

function refresh() {
  replay();
  if (state.selection?.kind === "boxes" && !state.indexes.boxes.has(state.selection.id)) {
    state.selection = null;
  }
  const pending = state.pending.find(item => item.id === state.pendingId);
  $("pending-open").hidden = !pending;
  if (pending) {
    $("pending-description").textContent = pending.element + " · " + pending.reason +
      " · " + pendingStatus(state.statuses[pending.id] || "pending");
  }
  $("save").disabled = state.saving;
  $("undo").disabled = !state.undoDepth;
  $("labels-export").hidden = state.review.revision === 0;
  $("label-classes-export").hidden = state.review.revision === 0;
  renderOverlay();
  renderDetails();
  renderLists();
}

function visible(box) {
  return (!$("class-filter").value || box.class === $("class-filter").value) &&
    (box.confidence === null || box.confidence >= Number($("confidence").value));
}

function layerEnabled(layer) {
  return document.querySelector('#layers input[value="' + layer + '"]').checked;
}

function stroke(attrs, color, width) {
  return {...attrs, stroke: color, "stroke-width": width, "vector-effect": "non-scaling-stroke"};
}

function selectAttrs(kind, id) {
  return {"data-kind": kind, "data-id": id};
}

function lineNode(line, attrs, color, width) {
  const [[x1, y1], [x2, y2]] = line.points_px;
  return svg("line", stroke({x1, y1, x2, y2, ...attrs}, color, width));
}

function renderOverlay() {
  const {width_px: width, height_px: height} = state.topology.source;
  const selected = state.selection;
  const scene = [svg("image", {href: file("original.png"), x: 0, y: 0, width, height})];
  const segments = svg("g", {"data-layer": "segments"});
  const nets = svg("g", {"data-layer": "nets"});
  const boxes = svg("g", {"data-layer": "boxes"});
  const junctions = svg("g", {"data-layer": "junctions"});
  const marker = Math.max(3, Math.max(width, height) / 520);
  const selectedNet = selected?.kind === "nets" ? selected.id : null;

  if (layerEnabled("segments")) {
    for (const line of state.topology.lines) {
      const active = selected?.kind === "lines" && selected.id === line.id;
      segments.append(lineNode(line, selectAttrs("lines", line.id), active ? "#e37b23" : "#5074a1",
                               active ? 4 : 2));
    }
  }
  if (layerEnabled("nets") || selectedNet) {
    for (const [index, net] of state.topology.nets.entries()) {
      const active = net.id === selectedNet;
      const isBus = net.line_ids.some(id => state.indexes.lines.get(id).candidate_busbar);
      if (!active && (!layerEnabled("nets") || (!net.port_ids.length && !isBus))) continue;
      const color = active ? "#ef761d" : colors[index % colors.length];
      for (const id of net.line_ids) {
        const attrs = layerEnabled("segments") && !active ? {"pointer-events": "none"} :
          selectAttrs("nets", net.id);
        nets.append(lineNode(state.indexes.lines.get(id), attrs, color, active ? 4 : 2.5));
      }
    }
  }
  if (layerEnabled("boxes")) {
    for (const box of state.boxes.filter(visible)) {
      const [x, y, right, bottom] = box.bbox_px;
      const isSelected = selected?.kind === "boxes" && selected.id === box.id;
      const color = isSelected ? "#d65310" : box.review_status ? "#157150" : "#177c9c";
      const attrs = {x, y, width: right - x, height: bottom - y, fill: color,
                     "fill-opacity": .15, ...selectAttrs("boxes", box.id)};
      boxes.append(svg("rect", stroke(attrs, color, isSelected ? 3 : 1.5)));
    }
    for (const port of state.topology.ports) {
      const box = state.indexes.boxes.get(port.device_id);
      if (!box || !visible(box) || !state.indexes.matchingDevices.has(port.device_id)) continue;
      const [cx, cy] = port.xy_px;
      const color = selected?.id === port.id ? "#d65310" : "#145b77";
      const attrs = {cx, cy, r: marker, fill: port.status === "candidate" ? color : "#fff",
                     ...selectAttrs("ports", port.id)};
      boxes.append(svg("circle", stroke(attrs, color, 1.2)));
    }
  }
  if (layerEnabled("junctions")) {
    for (const junction of state.topology.junctions) {
      const [cx, cy] = junction.xy_px;
      const color = junction.status === "uncertain" ? "#e77b19" : "#227c56";
      junctions.append(svg("circle", stroke({cx, cy, r: marker * 1.35, fill: "#fff",
                                             ...selectAttrs("junctions", junction.id)}, color, 2)));
    }
  }
  viewer.replaceChildren(...scene, segments, nets, junctions, boxes);
  updateView();
}

function link(kind, id, label = id) {
  const button = html("button", label);
  button.type = "button";
  button.onclick = () => select(kind, id, true);
  return button;
}

function linkGroup(nodes) {
  if (!nodes.length) return "—";
  const group = html("div");
  group.className = "links";
  group.append(...nodes);
  return group;
}

function select(kind, id, focus = false) {
  state.selection = {kind, id};
  if (focus) {
    const item = state.indexes[kind]?.get(id);
    const point = item?.xy_px || item?.points_px?.[0] || item?.bbox_px?.slice(0, 2);
    if (point) centerOn(point);
  }
  renderOverlay();
  renderDetails();
}

function portLink(id) {
  const port = state.indexes.ports.get(id);
  const device = state.indexes.devices.get(port.device_id);
  return link("ports", id, device ? id + " · " + classLabel(device.class) : id);
}

function referenceList(entry) {
  const references = entry?.references || [];
  const primary = references.find(reference => reference.startsWith("GB/T ")) || references[0];
  if (!primary) return "—";
  if (references.length === 1) return primary;
  const group = html("div", primary);
  const details = html("details");
  details.append(html("summary", "其他标准参考"),
    html("div", references.filter(reference => reference !== primary).join("、")));
  group.append(details);
  return group;
}

function renderDetails() {
  const panel = $("detail");
  if (!state.selection) {
    panel.textContent = "请选择设备框、端口、线段、交点或网络。";
    return;
  }
  const {kind, id} = state.selection;
  const item = state.indexes[kind].get(id);
  const fields = [["编号", id]];
  let controls;
  if (kind === "boxes") {
    const entry = state.meta.classes[item.class];
    const ports = state.indexes.matchingDevices.has(id) ?
      state.topology.ports.filter(port => port.device_id === id) : [];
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
          const label = device + " · " + classLabel(state.indexes.devices.get(device).class);
          return state.indexes.boxes.has(device) && state.indexes.matchingDevices.has(device) ?
            link("boxes", device, label) : html("span", label);
        })));
      connections.push(group);
    }
    fields.push(["核对类别", classLabel(item.class)], ["英文类别", (entry?.en || item.class).replaceAll("_", " ")]);
    const original = state.indexes.originalBoxes.get(id);
    if (original && original.class !== item.class) fields.push(["核对前类别", classLabel(original.class)]);
    fields.push(["原始置信度", original?.confidence?.toFixed(3) ?? "手工标注"],
      ["标准参考", referenceList(entry)],
      ["位置（像素）", item.bbox_px.map(value => Math.round(value)).join("、")],
      ["核对状态", resultLabels[item.review_status] || "待确认"],
      ["端口", linkGroup(ports.map(port => portLink(port.id)))],
      ["同网设备", linkGroup(connections)]);
    controls = html("div");
    controls.className = "actions detail-actions";
    const confirm = html("button", "确认");
    confirm.onclick = () => action({kind: "confirm", id});
    const change = html("select");
    change.id = "change-class";
    reviewClassOptions(change);
    change.value = item.class;
    change.onchange = () => action({kind: "change_class", id, class: change.value});
    const changeLabel = html("label", "改类别 ");
    changeLabel.htmlFor = change.id;
    changeLabel.append(change);
    const remove = html("button", "删除");
    remove.onclick = () => action({kind: "delete", id});
    controls.append(confirm, changeLabel, remove);
  } else if (kind === "ports") {
    const line = state.indexes.lines.get(item.line_id);
    const device = state.indexes.devices.get(item.device_id);
    const basis = item.contact_evidence || (line?.method.includes("slanted") ? "slanted" : line ? "ink" : "—");
    const label = device ? item.device_id + " · " + classLabel(device.class) : item.device_id;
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
  const list = html("dl");
  for (const [name, value] of fields) {
    const term = html("dd");
    term.append(value);
    list.append(html("dt", name), term);
  }
  panel.replaceChildren(list);
  if (controls) panel.append(controls);
}

function renderLists() {
  const modelCounts = new Map(state.meta.models[state.model].classes.map(name => [name, 0]));
  for (const box of state.topology.devices) {
    if (modelCounts.has(box.class)) modelCounts.set(box.class, modelCounts.get(box.class) + 1);
  }
  $("prediction-total").textContent = [...modelCounts.values()].reduce((total, count) => total + count, 0);
  $("prediction-counts").replaceChildren(...[...modelCounts].map(([name, count]) => {
    const row = html("li");
    row.append(html("span", classLabel(name)), html("span", count));
    return row;
  }));
  const counts = new Map();
  const queue = [];
  for (const box of state.boxes) {
    counts.set(box.class, (counts.get(box.class) || 0) + 1);
    if (!box.review_status && box.confidence < .5 && visible(box)) {
      queue.push(link("boxes", box.id, "低置信度 · " + box.id + " · " + classLabel(box.class)));
    }
  }
  for (const conflict of state.topology.conflicts) {
    const targets = (conflict.device_ids || [])
      .filter(id => state.indexes.boxes.has(id) && state.indexes.matchingDevices.has(id))
      .map(id => link("boxes", id));
    if (conflict.port_id) targets.push(portLink(conflict.port_id));
    if (conflict.line_id) targets.push(link("lines", conflict.line_id));
    const row = html("div", "冲突 · " + (resultLabels[conflict.reason] || "连接证据不明确") + " ");
    row.append(linkGroup(targets));
    queue.push(row);
  }
  for (const junction of state.topology.junctions.filter(item => item.status === "uncertain")) {
    queue.push(link("junctions", junction.id, "待确认 · " + junction.id));
  }
  $("device-total").textContent = state.boxes.length;
  $("confirm-total").textContent = queue.length;
  $("counts").replaceChildren(...[...counts].map(([name, count]) => {
    const row = html("li");
    const filter = html("button", classLabel(name));
    filter.onclick = () => {
      $("class-filter").value = $("class-filter").value === name ? "" : name;
      refresh();
    };
    row.append(filter, html("span", count));
    return row;
  }));
  $("queue").replaceChildren(...queue.map(item => {
    const row = html("li");
    row.append(item);
    return row;
  }));
}
function updateView() {
  const {x, y, width, height} = state.view;
  viewer.setAttribute("viewBox", [x, y, width, height].join(" "));
  viewer.classList.toggle("adding", state.addMode);
  $("add").setAttribute("aria-pressed", String(state.addMode));
}

function fit() {
  const {width_px: width, height_px: height} = state.topology.source;
  const ratio = viewer.clientWidth / viewer.clientHeight || 1;
  const viewWidth = Math.max(width, height * ratio);
  const viewHeight = Math.max(height, width / ratio);
  state.view = {x: (width - viewWidth) / 2, y: (height - viewHeight) / 2,
                width: viewWidth, height: viewHeight, fitWidth: viewWidth};
  updateView();
}

function imagePoint(event) {
  return new DOMPoint(event.clientX, event.clientY).matrixTransform(viewer.getScreenCTM().inverse());
}

function centerOn([x, y]) {
  const view = state.view;
  view.x = x - view.width / 2;
  view.y = y - view.height / 2;
  updateView();
}

function zoom(factor, point) {
  const view = state.view;
  const width = Math.min(view.fitWidth * 3, Math.max(view.fitWidth / 35, view.width * factor));
  const ratio = width / view.width;
  const center = point || {x: view.x + view.width / 2, y: view.y + view.height / 2};
  view.x = center.x + (view.x - center.x) * ratio;
  view.y = center.y + (view.y - center.y) * ratio;
  view.width = width;
  view.height *= ratio;
  updateView();
}

function bounds(start, end) {
  const {width_px: width, height_px: height} = state.topology.source;
  const X = value => Math.min(width, Math.max(0, Math.round(value)));
  const Y = value => Math.min(height, Math.max(0, Math.round(value)));
  return [X(Math.min(start.x, end.x)), Y(Math.min(start.y, end.y)),
          X(Math.max(start.x, end.x)), Y(Math.max(start.y, end.y))];
}

viewer.addEventListener("pointerdown", event => {
  if (event.button !== 0) return;
  state.bypassClick = false;
  const point = imagePoint(event);
  state.pointer = {id: event.pointerId, point, x: event.clientX, y: event.clientY,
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
    pointer.draft = svg("rect", stroke({x, y, width: right - x, height: bottom - y,
                                       fill: "#2b9e8140"}, "#197f6e", 2));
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
  $("new-class").value = pending && state.meta.classes[pending.candidate_class] ?
    pending.candidate_class : "unknown";
  $("class-dialog").returnValue = "";
  $("class-dialog").showModal();
}

viewer.addEventListener("pointerup", endPointer);
viewer.addEventListener("pointercancel", endPointer);
viewer.addEventListener("pointerleave", event => {
  if (!viewer.hasPointerCapture(event.pointerId)) endPointer(event);
});
viewer.addEventListener("click", event => {
  if (!state.bypassClick && event.target.dataset.kind) {
    select(event.target.dataset.kind, event.target.dataset.id);
  }
});
viewer.addEventListener("wheel", event => {
  event.preventDefault();
  zoom(event.deltaY > 0 ? 1.18 : 1 / 1.18, imagePoint(event));
}, {passive: false});

function pendingStatus(code) {
  return {pending: "待确认", added: "已补框", unresolved: "无法确认"}[code];
}

function handle(fn) {
  return async event => {
    try {
      await fn(event);
    } catch (error) {
      if (!(error instanceof UserMessage)) console.error(error);
      status(error instanceof UserMessage ? error.message : "操作失败，请检查连接或查看服务日志。", true);
    }
  };
}

async function exportOverlay() {
  const raster = await fetch(file("original.png"));
  if (!raster.ok) throw new UserMessage("无法读取图纸原图。");
  const reader = new FileReader();
  const blob = await raster.blob();
  const data = await new Promise((resolve, reject) => {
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
  const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(copy)],
                                           {type: "image/svg+xml"}));
  const anchor = html("a");
  anchor.href = url;
  anchor.download = "drawing-overlay.svg";
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$("class-dialog").onclose = () => {
  if ($("class-dialog").returnValue !== "add") return;
  const id = "manual-" + crypto.randomUUID();
  const edit = {kind: "add", id, class: $("new-class").value, bbox_px: state.draft};
  if (state.pendingId !== null) edit.pending_id = state.pendingId;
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
  $("file-name").textContent = event.target.files[0]?.name || "选择文件";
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
    const open = html("button", item.drawing_id);
    open.onclick = handle(() => {
      const fields = new FormData();
      fields.set("model", $("model").value);
      $("pending-dialog").close();
      return start("/api/pending/" + item.id, fields);
    });
    cell.append(open);
    row.append(cell, html("td", classLabel(item.candidate_class)), html("td", item.element),
               html("td", item.reason), html("td", pendingStatus(item.status)));
    return row;
  });
  $("pending-body").replaceChildren(...rows);
  $("pending-dialog").showModal();
});
$("pending-close").onclick = () => $("pending-dialog").close();
$("unresolved").onclick = () => action({kind: "unresolved", pending_id: state.pendingId});
$("model").onchange = showModel;
$("layers").onchange = renderOverlay;
$("class-filter").onchange = refresh;
$("confidence").oninput = refresh;
$("zoom-in").onclick = () => zoom(.75);
$("zoom-out").onclick = () => zoom(1 / .75);
$("fit").onclick = fit;
$("add").onclick = () => { state.addMode = !state.addMode; updateView(); };
$("undo").onclick = () => action({kind: "undo"});
$("overlay-export").onclick = handle(exportOverlay);
$("save").onclick = handle(async () => {
  const job = state.job;
  const actions = [...state.changes];
  state.saving = true;
  $("save").disabled = true;
  try {
    const saved = await api("/api/jobs/" + job + "/review", {
      method: "PUT", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({revision: state.review.revision, actions}),
    });
    if (state.job !== job) return;
    state.review = saved;
    state.changes.splice(0, actions.length);
    refresh();
    status(state.changes.length ? "有尚未保存的核对修改" : "核对记录已保存");
  } finally {
    state.saving = false;
    $("save").disabled = false;
  }
});
window.addEventListener("beforeunload", event => {
  if (state.changes.length) event.preventDefault();
});

handle(async () => {
  state.meta = await api("/api/catalog");
  options($("model"), Object.entries(state.meta.models).map(([key, model]) => [key, model.label]));
  $("model").querySelector('option[value="r6"]').disabled = state.meta.models.r6.available === false;
  $("model").value = state.meta.default_model;
  reviewClassOptions($("class-filter"), true);
  reviewClassOptions($("new-class"));
  showModel();
  state.pending = await api("/api/pending");
  const id = new URL(window.location).searchParams.get("job");
  if (id) await openJob(id);
})();
