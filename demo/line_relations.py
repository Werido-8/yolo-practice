"""Opt-in, evidence-gated decisions for local orthogonal wire relations."""

from collections import defaultdict
from dataclasses import replace

import cv2
import numpy as np
import torch
from torch import nn

from .geometry import find_strokes, inspect_intersections, wire_support

UNKNOWN = "uncertain"
CONNECTED = "connected"
DISCONNECTED = "disconnected"
THRESHOLD = 0.70
PATCH = 17
FEATURES = 2 * PATCH**2


def relation_network():
    return nn.Sequential(nn.Linear(FEATURES, 24), nn.ReLU(), nn.Linear(24, 1))


def load_relation_model(path):
    model = relation_network()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def recover_short_strokes(strokes, paths, visible, blocked, scale, wire_probability):
    """Keep short, directly touching leads with an existing perpendicular trunk."""
    short = []
    for part in find_strokes(paths, 5*scale | 1):
        if part.length >= 11*scale - 1:
            continue
        axis = part.axis
        if any(line.axis == axis and abs(part.xy[1-axis] - line.xy[1-axis]) <= scale
               and line.xy[axis] <= part.xy[axis+2] and part.xy[axis] <= line.xy[axis+2]
               for line in strokes):
            continue
        if wire_probability is not None and wire_support(part, wire_probability) < 0.60:
            continue
        part = replace(part, id=f"s{len(short)+1}")
        for trunk in strokes:
            if trunk.axis == axis:
                continue
            touches = inspect_intersections([part, trunk], visible, blocked, 0)
            if touches and touches[0]["status"] == "candidate":
                short.append(part)
                break
    return short


def gap_candidates(strokes, paths, blocked, scale):
    """Find transverse strokes with aligned stubs and visible clearance on both sides."""
    by_axis = defaultdict(list)
    for line in strokes:
        by_axis[line.axis].append(line)
    for axis in (0, 1):
        for through in by_axis[axis]:
            center = through.xy[1-axis]
            before, after = defaultdict(list), defaultdict(list)
            for stub in by_axis[1-axis]:
                cross = stub.xy[axis]
                if not through.xy[axis] + 2*scale < cross < through.xy[axis+2] - 2*scale:
                    continue
                if 1 <= center - stub.xy[3-axis] <= 8*scale:
                    before[cross].append(stub)
                if 1 <= stub.xy[1-axis] - center <= 8*scale:
                    after[cross].append(stub)
            for cross in sorted(before.keys() & after.keys()):
                if len(before[cross]) != 1 or len(after[cross]) != 1:
                    continue
                a, = before[cross]
                b, = after[cross]
                start, stop = a.xy[3-axis], b.xy[1-axis]
                channel = paths[:, cross] if axis == 0 else paths[cross, :]
                barrier = blocked[:, cross] if axis == 0 else blocked[cross, :]
                if barrier[start:stop+1].any():
                    continue
                if channel[start+1:center].all() or channel[center+1:stop].all():
                    continue
                yield {
                    "xy_px": [cross, center] if axis == 0 else [center, cross],
                    "kind": "interrupted_crossing", "line_ids": [through.id, a.id, b.id],
                    "evidence": "bilateral_gap", "geometry_relation": DISCONNECTED,
                }


def construct_candidates(strokes, joins, paths, visible, blocked, scale, wire_probability):
    short = recover_short_strokes(strokes, paths, visible, blocked, scale, wire_probability)
    original = {tuple(join["line_ids"]): join for join in joins}
    if short:
        strokes = [*strokes, *short]
        extra = inspect_intersections(strokes, visible, blocked, 2*scale)
        recovered_ids = {line.id for line in short}
        joins = [*joins, *(join for join in extra if len(recovered_ids.intersection(join["line_ids"])) == 1)]
    short_ids = {line.id for line in strokes if line.length <= 12*scale}
    candidates = []
    for join in joins:
        ids = join["line_ids"]
        certain = join["status"] == "candidate"
        candidates.append({
            "xy_px": join["xy_px"], "kind": join["kind"], "line_ids": ids,
            "evidence": "continuous_ink" if certain else "unmarked_crossing",
            "geometry_relation": CONNECTED if certain and tuple(ids) in original else UNKNOWN,
            "join": join,
        })
    candidates.extend(gap_candidates(strokes, paths, blocked, scale))
    for i, candidate in enumerate(candidates, 1):
        candidate["id"] = f"r{i}"
        candidate["short_line_ids"] = [key for key in candidate["line_ids"] if key in short_ids]
    return strokes, candidates


def ink_patch(visible, xy, scale):
    x, y = xy
    radius = (PATCH // 2) * scale
    x0, x1 = max(0, x-radius), min(visible.shape[1], x+radius+1)
    y0, y1 = max(0, y-radius), min(visible.shape[0], y+radius+1)
    crop = np.zeros((2*radius+1, 2*radius+1), np.uint8)
    left, top = x0-x+radius, y0-y+radius
    crop[top:top+y1-y0, left:left+x1-x0] = visible[y0:y1, x0:x1]
    patch = cv2.resize(crop, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
    return patch.astype(np.float32).reshape(-1) / 255


def features(visible, xy, scale):
    return np.concatenate([ink_patch(visible, xy, scale), ink_patch(visible, xy, 2*scale)])


def decide(candidates, visible, scale, model):
    scored = [candidate for candidate in candidates if candidate["evidence"] != "unmarked_crossing"]
    probabilities = {}
    if scored:
        batch = torch.from_numpy(np.stack([features(visible, c["xy_px"], scale) for c in scored]))
        with torch.inference_mode():
            scores = model(batch).sigmoid().flatten().tolist()
        probabilities = dict(zip((c["id"] for c in scored), scores, strict=True))
    for candidate in candidates:
        p = probabilities.get(candidate["id"])
        evidence = candidate["evidence"]
        relation = UNKNOWN
        if evidence == "continuous_ink" and p >= THRESHOLD:
            relation = CONNECTED
        elif p is not None and 1-p >= THRESHOLD:
            relation = DISCONNECTED
        candidate["predicted_relation"] = relation
        candidate["connected_probability"] = round(p, 6) if p is not None else None
        candidate["confidence"] = round(p if relation == CONNECTED else 1-p, 6) if relation != UNKNOWN else None


def evaluate_relations(strokes, joins, paths, visible, blocked, scale, model, wire_probability):
    strokes, candidates = construct_candidates(
        strokes, joins, paths, visible, blocked, scale, wire_probability
    )
    decide(candidates, visible, scale, model)
    joins = []
    for candidate in candidates:
        join = candidate.pop("join", None)
        if join is not None:
            relation = candidate["predicted_relation"]
            status = "candidate" if relation == CONNECTED else relation
            join.update(id=f"j{len(joins)+1}", status=status, relation_id=candidate["id"])
            joins.append(join)
    return strokes, joins, candidates
