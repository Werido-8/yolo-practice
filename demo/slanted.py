"""Visible straight conductor candidates and evidence-gated slanted joins."""

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np
import pymupdf


@dataclass
class SlantedStroke:
    id: str
    ends: tuple
    width: int
    evidence: dict


def pdf_segments(page, pixel_to_pdf, shape):
    """Return solid straight paths in the same coordinates as the rendered page."""
    matrix = ~pymupdf.Matrix(*pixel_to_pdf)
    bounds = (0, 0, shape[1], shape[0])
    for index, path in enumerate(page.get_drawings()):
        color = path.get("color")
        if (color is None or min(color) >= 0.92 or not path.get("stroke_opacity", 1)
                or path.get("dashes") not in (None, "[] 0") or path.get("closePath")
                or any(item[0] != "l" for item in path["items"])):
            continue
        for item_index, (_, p, q) in enumerate(path["items"]):
            a, b = (tuple(round(v) for v in point * matrix) for point in (p, q))
            inside, a, b = cv2.clipLine(bounds, a, b)
            if inside:
                yield a, b, {"type": "vector", "path_index": index, "item_index": item_index}


def is_slanted(a, b, min_length):
    dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
    return hypot(dx, dy) >= min_length and min(dx, dy) >= 0.22 * max(dx, dy)


def trace_parts(mask, a, b, radius):
    """Find portions with a connected pixel path inside a narrow straight corridor."""
    size = max(abs(b[0] - a[0]), abs(b[1] - a[1])) + 1
    centers = np.rint(np.linspace(a, b, size)).astype(np.int32)
    major = int(abs(b[1] - a[1]) > abs(b[0] - a[0]))
    across = 1 - major
    width = 2 * radius + 1
    coords = np.broadcast_to(centers[:, None, :], (size, width, 2)).copy()
    coords[:, :, across] += np.arange(-radius, radius + 1)
    x, y = coords[:, :, 0], coords[:, :, 1]
    h, w = mask.shape
    valid = (0 <= x) & (x < w) & (0 <= y) & (y < h)
    valid[valid] = mask[y[valid], x[valid]] > 0
    active = valid.copy()
    start, reachable = 0, active[0]
    for i in range(1, size + 1):
        following = np.zeros(width, dtype=bool)
        if i < size and reachable.any():
            prev = coords[i - 1, reachable, across]
            following = valid[i] & (abs(coords[i, :, across, None] - prev) <= 1).any(axis=1)
        if following.any():
            active[i] = following
            reachable = active[i]
            continue
        if reachable.any():
            yield start, i - 1, coords, active, valid
        if i < size:
            start, reachable = i, active[i]


def traced_pixels(part, radius):
    start, end, coords, active, _ = part
    k = min(np.flatnonzero(active[end]), key=lambda i: abs(i - radius))
    track = [coords[end, k]]
    for i in range(end - 1, start - 1, -1):
        near = np.max(abs(coords[i] - track[-1]), axis=1) <= 1
        choices = np.flatnonzero(active[i] & near)
        k = min(choices, key=lambda j: abs(j - radius))
        track.append(coords[i, k])
    return np.asarray(track[::-1])


def slanted_seeds(mask, scale):
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, 14 * scale, minLineLength=14 * scale,
                            maxLineGap=2 * scale)
    edges = cv2.createLineSegmentDetector().detect(mask)[0]
    bounds = (0, 0, mask.shape[1], mask.shape[0])
    for segments in (lines, edges):
        if segments is None:
            continue
        for row in segments.reshape(-1, 2, 2):
            a, b = row.astype(float)
            length = np.linalg.norm(b - a)
            if length < 14 * scale:
                continue
            extension = (b - a) * (4 * scale / length)
            inside, p, q = cv2.clipLine(bounds, tuple(np.rint(a - extension).astype(int)),
                                        tuple(np.rint(b + extension).astype(int)))
            if inside:
                yield p, q, {"type": "ink"}


def find_slanted(mask, scale, vector_segments, wire_probability):
    min_length = 27 * scale
    radius = scale + 1
    seeds = slanted_seeds(mask, scale) if vector_segments is None else vector_segments
    candidates = []
    for a, b, evidence in seeds:
        if not is_slanted(a, b, min_length):
            continue
        for part in trace_parts(mask, a, b, radius):
            if part[1] - part[0] < 0.7 * min_length:
                continue
            track = traced_pixels(part, radius)
            if np.linalg.norm(track[-1] - track[0]) < min_length:
                continue
            p, q = sorted(map(tuple, track[[0, -1]].tolist()))
            evidence = {**evidence, "continuous_ink_samples": len(track)}
            if wire_probability is not None:
                support = wire_probability[track[:, 1], track[:, 0]] >= 0.50
                evidence["model_probability"] = {"type": "model_probability", "role": "corroboration",
                                                 "threshold": 0.50,
                                                 "support_fraction": round(float(support.mean()), 4)}
            # Reuse the sampled centerline for path endpoints and estimate local width.
            width = round(float(np.median(part[4][part[0]:part[1]+1].sum(axis=1))))
            candidates.append(SlantedStroke("", (p, q), width, evidence))
    candidates.sort(key=lambda line: (-line.evidence["continuous_ink_samples"], line.ends))
    unique = []
    for line in candidates:
        if any(overlaps(line, other, 3 * scale) for other in unique):
            continue
        line.id = f"a{len(unique) + 1}"
        unique.append(line)
    return unique


def overlaps(a, b, tolerance):
    p, q = np.asarray(b.ends, dtype=float)
    delta = q - p
    length = np.linalg.norm(delta)
    unit = delta / length
    offsets = np.asarray(a.ends) - p
    along = offsets @ unit
    cross = offsets @ np.array([-unit[1], unit[0]])
    return (max(abs(cross)) <= tolerance and min(along) >= -1.5 * tolerance
            and max(along) <= length + 1.5 * tolerance)


def continuous_link(mask, a, b):
    """Check local 8-connectivity without a dilation that could bridge a white gap."""
    h, w = mask.shape
    left, top = max(0, min(a[0], b[0]) - 1), max(0, min(a[1], b[1]) - 1)
    right, bottom = min(w, max(a[0], b[0]) + 2), min(h, max(a[1], b[1]) + 2)
    _, labels = cv2.connectedComponents(mask[top:bottom, left:right], connectivity=8)
    label = labels[a[1] - top, a[0] - left]
    return bool(label and label == labels[b[1] - top, b[0] - left])


def intersection(a, b, mask, scale):
    p, q = np.asarray(a.ends, dtype=float)
    r, s = np.asarray(b.ends, dtype=float)
    matrix = np.column_stack((q - p, r - s))
    if abs(np.linalg.det(matrix)) < 0.15 * np.linalg.norm(q - p) * np.linalg.norm(s - r):
        return None
    distance, i, j = min((hypot(ax - bx, ay - by), i, j)
                         for i, (ax, ay) in enumerate(a.ends) for j, (bx, by) in enumerate(b.ends))
    if distance <= 6 * scale and continuous_link(mask, a.ends[i], b.ends[j]):
        return {"xy_px": list(a.ends[i]), "kind": "bend", "status": "candidate",
                "line_ids": [a.id, b.id],
                "evidence": {"type": "ink", "contact_points_px": [a.ends[i], b.ends[j]]}}, [i, j]
    t, u = np.linalg.solve(matrix, r - p)
    point = p + t * (q - p)
    nearest = [p + np.clip(t, 0, 1) * (q - p), r + np.clip(u, 0, 1) * (s - r)]
    limit = 4 * scale
    if any(np.linalg.norm(end - point) > limit for end in nearest):
        return None
    contacts = [tuple(np.rint(end).astype(int).tolist()) for end in nearest]
    x, y = np.rint(point).astype(int).tolist()
    if not continuous_link(mask, *contacts):
        return None
    indices = []
    for line in (a, b):
        distances = [hypot(ex - x, ey - y) for ex, ey in line.ends]
        index = int(np.argmin(distances))
        indices.append(index if distances[index] <= limit else None)
    count = sum(index is not None for index in indices)
    return {"xy_px": [x, y], "kind": ("unmarked_crossing", "t_junction", "bend")[count],
            "status": "candidate" if count else "uncertain", "line_ids": [a.id, b.id],
            "evidence": {"type": "ink", "contact_points_px": contacts}}, indices


def device_contact(line, index, devices, ink, blocked, scale):
    """Follow an endpoint tangent through visible ink up to a unique box face."""
    end, far = np.asarray([line.ends[index], line.ends[1-index]], dtype=float)
    direction = (end - far) / np.linalg.norm(end - far)
    matches = []
    for device in devices:
        box = device["bbox_px"]
        for axis in (0, 1):
            positive = bool(direction[axis] > 0)
            face = box[axis + 2 * (not positive)]
            distance = (face - end[axis]) / direction[axis]
            if not 0 <= distance <= 6 * scale:
                continue
            point = end + distance * direction
            across = 1 - axis
            if not box[across] <= point[across] <= box[across + 2]:
                continue
            a, b = tuple(end.astype(int)), tuple(np.rint(point).astype(int))
            if not (0 <= b[0] < ink.shape[1] and 0 <= b[1] < ink.shape[0]):
                continue
            if not blocked[b[1], b[0]] or not continuous_link(ink, a, b):
                continue
            side = (("right", "left"), ("bottom", "top"))[axis][positive]
            matches.append((device["id"], side, point.tolist(), line.id, line.ends[index]))
    if len(matches) != 1:
        return None
    contact = matches[0]
    # A different device may occupy the short approach even when its own
    # face has no usable endpoint evidence.
    a, b = tuple(end.astype(int)), tuple(np.rint(contact[2]).astype(int))
    for device in devices:
        if device["id"] == contact[0]:
            continue
        x0, y0, x1, y1 = map(round, device["bbox_px"])
        if cv2.clipLine((x0, y0, x1 - x0 + 1, y1 - y0 + 1), a, b)[0]:
            return None
    return contact


def slanted_topology(strokes, slanted, devices, ink, visible, blocked, scale):
    proposals = []
    for i, line in enumerate(slanted):
        for other in [*strokes, *slanted[:i]]:
            hit = intersection(line, other, visible, scale)
            if hit is not None:
                proposals.append(hit)

    faces = {}
    for line in slanted:
        for i in (0, 1):
            contact = device_contact(line, i, devices, ink, blocked, scale)
            if contact is not None:
                faces[line.id, i] = contact

    slanted_ids = {line.id for line in slanted}
    ends = [{(line_id, i) for line_id, i in zip(join["line_ids"], indices)
             if i is not None and line_id in slanted_ids} for join, indices in proposals]
    required = [{(line_id, end) for line_id, i in zip(join["line_ids"], indices)
                 if line_id in slanted_ids for end in (0, 1) if end != i} for join, indices in proposals]
    # An unboxed blade with a free end may look like a short feeder. An endpoint
    # joint needs a traceable continuation at the other end of the angled run.
    eligible = {i for i, (join, _) in enumerate(proposals) if join["status"] == "candidate"}
    while True:
        supported = set(faces).union(*(ends[i] for i in eligible))
        kept = {i for i in eligible if required[i] <= supported}
        if kept == eligible:
            break
        eligible = kept
    joins = []
    joined_ends = set()
    for i, (join, _) in enumerate(proposals):
        if i in eligible:
            joined_ends.update(ends[i])
        elif join["status"] == "candidate":
            join.update(status="uncertain", reason="unverified_slanted_continuation")
        joins.append(join)
    contacts = [face for end, face in faces.items() if end not in joined_ends
                and (end[0], 1 - end[1]) in supported]
    return joins, contacts


def draw_evidence(output, image, result):
    from .dataset import save_png

    panel = cv2.addWeighted(image, 0.45, np.full_like(image, 255), 0.55, 0)
    scale = max(1, round(max(image.shape[:2]) / 1000))
    colors = {"vector": (170, 65, 160), "ink": (190, 95, 25),
              "continuous_low_contrast_ink": (125, 115, 20)}
    for line in result["lines"]:
        evidence = line.get("evidence")
        if evidence is None:
            continue
        a, b = map(tuple, line["points_px"])
        cv2.line(panel, a, b, colors[evidence["type"]], scale, cv2.LINE_AA)
    for junction in result["junctions"]:
        if "evidence" in junction:
            xy = tuple(junction["xy_px"])
            if junction["status"] == "candidate":
                cv2.circle(panel, xy, 3 * scale, (40, 145, 30), -1, cv2.LINE_AA)
            else:
                cv2.circle(panel, xy, 4 * scale, (0, 139, 235), scale, cv2.LINE_AA)
    for connection in result["connections"]:
        if "evidence" in connection:
            a, b = (tuple(round(v) for v in xy) for xy in connection["evidence"]["contact_points_px"])
            cv2.line(panel, a, b, (40, 145, 30), scale, cv2.LINE_AA)
            cv2.circle(panel, b, 3 * scale, (40, 145, 30), -1, cv2.LINE_AA)
    save_png(output / "slanted_evidence.png", panel)
