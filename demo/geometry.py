from collections import defaultdict
from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np


@dataclass
class Stroke:
    id: str
    xy: tuple
    axis: int
    width: int

    @property
    def ends(self):
        return self.xy[:2], self.xy[2:]

    @property
    def length(self):
        return self.xy[self.axis + 2] - self.xy[self.axis]


def ink_mask(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    return cv2.threshold(gray, 0, 255, flags)[1]


def cut_devices(mask, devices, pad):
    blocked = np.zeros_like(mask)
    for device in devices:
        x0, y0, x1, y1 = device["bbox_px"]
        cv2.rectangle(blocked, (int(x0) - pad, int(y0) - pad),
                      (ceil(x1) + pad, ceil(y1) + pad), 255, -1)
    return cv2.subtract(mask, blocked), blocked


def find_strokes(ink, length):
    strokes = []
    for axis in (0, 1):
        size = (length, 1) if axis == 0 else (1, length)
        opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(size[::-1], np.uint8))
        _, components, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        for label, (x, y, w, h, _) in enumerate(stats[1:].tolist(), 1):
            major, minor = (w, h) if axis == 0 else (h, w)
            if major < length or major < 3 * minor:
                continue
            # Choose the most supported centerline through the component.
            local = components[y:y+h, x:x+w] == label
            runs = local if axis == 0 else local.T
            counts = runs.sum(axis=1)
            best_rows = np.flatnonzero(counts == counts.max())
            center = int(best_rows[len(best_rows) // 2])
            visible = np.flatnonzero(runs[center])
            start, end = int(visible[0]), int(visible[-1])
            if not runs[center, start:end+1].all():
                continue
            xy = (x+start, y+center, x+end, y+center) if axis == 0 else (
                x+center, y+start, x+center, y+end)
            strokes.append(Stroke(f"l{len(strokes)+1}", xy, axis, int(minor)))
    return strokes


def dot_evidence(mask, x, y, horizontal, vertical):
    # A connection dot should add ink beyond both projected stroke widths on
    # all four diagonals. A thick bus by itself satisfies none of the quadrants.
    dx = (vertical.width + 1) // 2 + 1
    dy = (horizontal.width + 1) // 2 + 1
    if not (dx <= x < mask.shape[1]-dx and dy <= y < mask.shape[0]-dy):
        return False
    return all(mask[y + sy*dy, x + sx*dx] > 0 for sx in (-1, 1) for sy in (-1, 1))


def inspect_intersections(strokes, ink, blocked, tolerance):
    horizontal = [line for line in strokes if line.axis == 0]
    vertical = [line for line in strokes if line.axis == 1]
    joins = []
    for row in horizontal:
        x0, y, x1, _ = row.xy
        for col in vertical:
            x, y0, _, y1 = col.xy
            if not (x0 - tolerance <= x <= x1 + tolerance and y0 - tolerance <= y <= y1 + tolerance):
                continue
            if blocked[y, x] or not ink[y, x]:
                continue
            end_x = min(max(x, x0), x1)
            end_y = min(max(y, y0), y1)
            if (blocked[y, min(x, end_x):max(x, end_x)+1].any()
                    or blocked[min(y, end_y):max(y, end_y)+1, x].any()):
                continue
            if (not ink[y, min(x, end_x):max(x, end_x)+1].all()
                    or not ink[min(y, end_y):max(y, end_y)+1, x].all()):
                continue
            row_end = min(x - x0, x1 - x) <= tolerance
            col_end = min(y - y0, y1 - y) <= tolerance
            if row_end and col_end:
                kind, status = "bend", "candidate"
            elif row_end or col_end:
                kind, status = "t_junction", "candidate"
            elif dot_evidence(ink, x, y, row, col):
                kind, status = "marked_crossing", "candidate"
            else:
                kind, status = "unmarked_crossing", "uncertain"
            joins.append({"id": f"j{len(joins)+1}", "xy_px": [x, y], "kind": kind,
                          "status": status, "line_ids": [row.id, col.id]})
    return joins


def attach_ports(devices, strokes, joins, blocked, limit, slanted_contacts=(), *, ink=None, faint_ink=None):
    ports = []
    conflicts = []
    matches = defaultdict(list)
    strokes_by_id = {line.id: line for line in strokes}
    junction_endpoints = {
        (line_id, i) for join in joins if join["status"] == "candidate"
        for line_id in join["line_ids"] if line_id in strokes_by_id
        for i, xy in enumerate(strokes_by_id[line_id].ends)
        if max(abs(xy[k] - join["xy_px"][k]) for k in (0, 1)) <= limit
    }
    for line in strokes:
        for i, end in enumerate(line.ends):
            if ink is None and (line.id, i) in junction_endpoints:
                continue
            along, across = end[line.axis], end[1-line.axis]
            candidates = []
            for device in devices:
                box = device["bbox_px"]
                face = box[line.axis + 2*(1-i)]
                distance = (face - along) * (1 if i else -1)
                cross_min, cross_max = box[1-line.axis], box[3-line.axis]
                if not cross_min <= across <= cross_max:
                    continue
                point = (face, across) if line.axis == 0 else (across, face)
                side = (("right", "left") if line.axis == 0 else ("bottom", "top"))[i]
                if ink is not None and limit < distance <= 2 * limit:
                    from .r6_topology import drawout_contact

                    target = tuple(map(round, point))
                    evidence = faint_ink if line.id.startswith("f") else ink
                    if (evidence is not None and drawout_contact(evidence, line.axis, end, face, limit // 6)
                            and not any(box_intersects(other["bbox_px"], end, target)
                                        for other in devices if other["id"] != device["id"])):
                        candidates.append((device["id"], side, point, "drawout_contact"))
                    continue
                if 0 <= distance <= limit:
                    if ink is not None:
                        from .r6_topology import ink_face_contact

                        evidence = faint_ink if line.id.startswith("f") else ink
                        target = tuple(map(round, point))
                        if not ink_face_contact(evidence, blocked, line.axis, end, face):
                            continue
                        if any(box_intersects(other["bbox_px"], end, target)
                               for other in devices if other["id"] != device["id"]):
                            continue
                        candidates.append((device["id"], side, point, "device_face_tangent"))
                        continue
                    # Extend the tangent to the box, but require its first mask
                    # hit to be in this symbol's padding, not an intervening box.
                    step = 1 if i else -1
                    face_pixel = round(face)
                    hits = [
                        pos for pos in range(along, face_pixel + step, step)
                        if (blocked[across, pos] if line.axis == 0 else blocked[pos, across])
                    ]
                    if hits and abs(hits[0] - face_pixel) <= limit // 2 + 1:
                        candidates.append((device["id"], side, point, None))
            if len(candidates) == 1:
                device_id, side, point, kind = candidates[0]
                matches[device_id, side].append((point, line.id, end, kind))
            elif candidates:
                conflicts.append({"xy_px": end, "line_id": line.id, "status": "uncertain",
                                  "reason": "multiple_device_faces",
                                  "faces": [candidate[:3] for candidate in candidates]})
    for device_id, side, point, line_id, end in slanted_contacts:
        matches[device_id, side].append((point, line_id, end, None))
    for device in devices:
        d = device["id"]
        sides = [side for side in ("left", "right", "top", "bottom") if (d, side) in matches]
        x0, y0, x1, y1 = device["bbox_px"]
        w, h = x1-x0, y1-y0
        horizontal = any(side in ("left", "right") for side in sides)
        vertical = any(side in ("top", "bottom") for side in sides)
        if horizontal or (not vertical and w > h):
            sides += [side for side in ("left", "right") if side not in sides]
        if vertical or (not horizontal and h >= w):
            sides += [side for side in ("top", "bottom") if side not in sides]
        default = {"left": (x0, (y0+y1)/2), "right": (x1, (y0+y1)/2),
                   "top": ((x0+x1)/2, y0), "bottom": ((x0+x1)/2, y1)}
        for side in sides:
            found = matches.get((d, side), [])
            port = {"id": f"{d}_{side}", "device_id": d, "side": side,
                    "xy_px": default[side], "status": "unconnected"}
            if len(found) == 1:
                point, line_id, end, kind = found[0]
                port.update(xy_px=point, line_id=line_id, line_endpoint_px=end, status="candidate")
                if kind == "drawout_contact":
                    port["contact_evidence"] = kind
            elif found:
                port.update(status="uncertain", candidate_line_ids=[match[1] for match in found])
                conflicts.append({"port_id": port["id"], "status": "uncertain",
                                  "reason": "multiple_lines_on_face",
                                  "line_ids": port["candidate_line_ids"]})
            ports.append(port)
    return ports, conflicts


def box_intersects(bounds, a, b):
    x0, y0, x1, y1 = map(round, bounds)
    return cv2.clipLine((x0, y0, x1 - x0 + 1, y1 - y0 + 1), a, b)[0]


def wire_support(line, probabilities):
    x0, y0, x1, y1 = line.xy
    if line.axis == 0:
        strand = probabilities[max(0, y0-1):y0+2, x0:x1+1].max(axis=0)
    else:
        strand = probabilities[y0:y1+1, max(0, x0-1):x0+2].max(axis=1)
    return float(np.mean(strand >= 0.50))


def topology(image, devices, vector=None, wire_probability=None, relation_model=None, *,
             slanted=False, slanted_vectors=None, r6=False):
    height, width = image.shape[:2]
    scale = max(1, round(min(width, height) / 750))
    ink = ink_mask(image)
    layout = None
    frame_mask = None
    if r6:
        from .r6_topology import page_frame

        frame_mask, layout = page_frame(ink, scale)
        ink = cv2.subtract(ink, frame_mask)
    path_ink = cv2.subtract(vector, frame_mask) if vector is not None and r6 else vector
    paths, blocked = cut_devices(path_ink if path_ink is not None else ink, devices, scale if r6 else 2*scale)
    if r6:
        blocked = cv2.bitwise_or(blocked, frame_mask)
    strokes = find_strokes(paths, 11*scale)
    support = {}
    rejected = []
    if wire_probability is not None:
        if vector is not None or wire_probability.shape != ink.shape:
            raise ValueError("Wire segmentation can filter raster strokes in the same coordinates only")
        support = {stroke.id: wire_support(stroke, wire_probability) for stroke in strokes}
        rejected = [{"line_id": stroke.id, "points_px": stroke.ends,
                     "wire_model_support": round(support[stroke.id], 4)}
                    for stroke in strokes if support[stroke.id] < 0.60]
        strokes = [stroke for stroke in strokes if support[stroke.id] >= 0.60]
    visible = cv2.subtract(ink, blocked)
    joins = inspect_intersections(strokes, visible, blocked, 2*scale)
    relations = None
    if relation_model is not None:
        from .line_relations import evaluate_relations

        strokes, joins, relations = evaluate_relations(
            strokes, joins, paths, visible, blocked, scale, relation_model, wire_probability
        )
    recovered = []
    faint_ink = None
    if r6 and vector is None:
        from .r6_topology import recover_faint_drops

        recovered, faint_visible, relaxed_ink = recover_faint_drops(image, strokes, blocked, scale)
        if wire_probability is not None:
            recovered = [line for line in recovered if wire_support(line, wire_probability) >= 0.60]
        if recovered:
            detected = {line.id for line in recovered}
            for join in inspect_intersections([*strokes, *recovered], faint_visible, blocked, scale):
                if detected.intersection(join["line_ids"]):
                    join.update(id=f"j{len(joins)+1}", evidence={"type": "continuous_low_contrast_ink"})
                    joins.append(join)
            faint_ink = cv2.subtract(relaxed_ink, frame_mask)
            strokes.extend(recovered)
    angled = []
    contacts = []
    if slanted:
        from .slanted import find_slanted, slanted_topology

        angled = find_slanted(visible, scale, slanted_vectors, wire_probability)
        angled_joins, contacts = slanted_topology(strokes, angled, devices, ink, visible, blocked, scale)
        for join in angled_joins:
            join["id"] = f"j{len(joins)+1}"
            joins.append(join)
    ports, conflicts = attach_ports(devices, strokes, joins, blocked, 6*scale, contacts,
                                    ink=ink if r6 else None, faint_ink=faint_ink)

    all_strokes = [*strokes, *angled]
    parents = {stroke.id: stroke.id for stroke in all_strokes}

    def root(line_id):
        while parents[line_id] != line_id:
            parents[line_id] = parents[parents[line_id]]
            line_id = parents[line_id]
        return line_id

    for join in joins:
        if join["status"] == "candidate":
            a, b = join["line_ids"]
            parents[root(b)] = root(a)
    groups = defaultdict(list)
    for stroke in all_strokes:
        groups[root(stroke.id)].append(stroke)
    nets, by_line = [], {}
    for group in groups.values():
        net = {"id": f"n{len(nets)+1}", "line_ids": [line.id for line in group],
               "port_ids": [], "junction_ids": [], "uncertain_junction_ids": []}
        nets.append(net)
        for line in group:
            by_line[line.id] = net
    for join in joins:
        if join["status"] == "disconnected":
            continue
        key = "junction_ids" if join["status"] == "candidate" else "uncertain_junction_ids"
        for line_id in join["line_ids"]:
            values = by_line[line_id][key]
            if join["id"] not in values:
                values.append(join["id"])
    connections = []
    for port in ports:
        if port["status"] == "candidate":
            net = by_line[port["line_id"]]
            net["port_ids"].append(port["id"])
            connections.append({"port_id": port["id"], "net_id": net["id"], "status": "candidate",
                                "evidence_line_id": port["line_id"]})
            if port["line_id"].startswith("a") or r6:
                connections[-1]["evidence"] = {"type": "ink", "kind": port.get("contact_evidence", "device_face_tangent"),
                                               "contact_points_px": [port["line_endpoint_px"], port["xy_px"]]}
    method = "pdf_vector_orthogonal" if vector is not None else "raster_orthogonal"
    lines = [
        {"id": s.id, "points_px": s.ends, "method": method, "stroke_width_px": s.width,
         "candidate_busbar": s.axis == 0 and s.length >= width * 0.25
         and sum(j["kind"] == "t_junction" and s.id in j["line_ids"] for j in joins) >= 2}
        for s in strokes
    ]
    lines.extend({"id": s.id, "points_px": s.ends, "method": s.evidence["type"] + "_slanted",
                  "stroke_width_px": s.width, "candidate_busbar": False, "evidence": s.evidence}
                 for s in angled)
    result = {"devices": devices, "ports": ports, "lines": lines, "junctions": joins,
              "nets": nets, "connections": connections, "conflicts": conflicts}
    if r6:
        result["page_layout"] = layout
        recovered_ids = {line.id for line in recovered}
        for line in lines:
            if line["id"] in recovered_ids:
                line["evidence"] = {"type": "continuous_low_contrast_ink"}
    if relations is not None:
        result["line_relations"] = relations
    if wire_probability is not None:
        for line in lines:
            if line["id"] in support:
                line["wire_model_support"] = round(support[line["id"]], 4)
        result["rejected_raster_strokes"] = rejected
    return result
