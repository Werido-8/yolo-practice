"""Opt-in page layout and visible-wire evidence for the R6 development demo."""

from dataclasses import replace
from math import hypot
import re

import cv2
import numpy as np

from .geometry import find_strokes, inspect_intersections


def page_frame(ink, scale):
    """Find an outer rectangle and its enclosed lower-right title block."""
    height, width = ink.shape
    tolerance = 4 * scale
    strokes = find_strokes(ink, 11 * scale)
    rows = [line for line in strokes if line.axis == 0 and line.length >= 0.65 * width]
    cols = [line for line in strokes if line.axis == 1 and line.length >= 0.36 * height]
    rectangles = []
    for top in rows:
        x0, y0, x1, _ = top.xy
        if y0 > 0.18 * height or x0 > 0.20 * width or x1 < 0.80 * width:
            continue
        for bottom in rows:
            bx0, y1, bx1, _ = bottom.xy
            if y1 - y0 < 0.36 * height or max(abs(bx0 - x0), abs(bx1 - x1)) > tolerance:
                continue
            sides = [col for col in cols if abs(col.xy[1] - y0) <= tolerance
                     and abs(col.xy[3] - y1) <= tolerance]
            left = next((col for col in sides if abs(col.xy[0] - x0) <= tolerance), None)
            right = next((col for col in sides if abs(col.xy[0] - x1) <= tolerance), None)
            if left and right:
                rectangles.append((top, bottom, left, right))
    mask = np.zeros_like(ink)
    if not rectangles:
        return mask, {}
    top, bottom, left, right = max(rectangles, key=lambda box: box[0].length * box[2].length)
    for line in (top, bottom, left, right):
        cv2.line(mask, *line.ends, 255, line.width + 2 * scale)
    x0, x1 = left.xy[0], right.xy[0]
    y0, y1 = top.xy[1], bottom.xy[1]
    layout = {"frame_px": [x0, y0, x1, y1]}
    # Require a closed corner cell with a real divider. A long horizontal alone
    # could be a busbar even near the bottom of the page.
    for line in sorted(strokes, key=lambda part: part.xy[1]):
        x, y, end, _ = line.xy
        if not (line.axis == 0 and abs(end - x1) <= tolerance
                and 0.12 * (x1 - x0) <= line.length <= 0.40 * (x1 - x0)
                and 0.72 * (y1 - y0) <= y - y0 < 0.96 * (y1 - y0)):
            continue
        divider = next((part for part in strokes if part.axis == 1
                        and max(abs(part.xy[0] - x), abs(part.xy[1] - y),
                                abs(part.xy[3] - y1)) <= tolerance), None)
        if divider:
            cv2.rectangle(mask, (x - scale, y - scale), (x1, y1), 255, -1)
            layout["title_block_px"] = [x, y, x1, y1]
            break
    return mask, layout


def recover_faint_drops(image, strokes, blocked, scale):
    """Recover a continuous low-contrast vertical stroke touching a dark trunk."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cutoff, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU | cv2.THRESH_BINARY)
    # Across a clean raster stroke, at least one shoulder must be brighter.
    shoulder = cv2.dilate(gray, np.ones((1, 4 * scale + 1), dtype=np.uint8))
    relaxed_cutoff = min(220, max(145, cutoff + 32))
    faint = ((gray <= relaxed_cutoff) & (shoulder >= gray.astype(np.int16) + 25))
    relaxed = (faint | (gray <= cutoff)).astype(np.uint8) * 255
    visible = cv2.subtract(relaxed, blocked)
    minimum = 8 * scale | 1
    candidates = find_strokes(visible, minimum)
    trunks = [line for line in strokes if line.axis == 0 and line.length >= 35 * scale]
    recovered = []
    for line in candidates:
        x, y0, _, y1 = line.xy
        if line.axis != 1 or line.width > 3 * scale:
            continue
        if not np.any(faint[y0:y1+1, x] & (gray[y0:y1+1, x] > cutoff)):
            continue
        if any(old.axis == 1 and abs(old.xy[0] - x) <= scale
               and old.xy[1] <= y0 + scale and old.xy[3] >= y1 - scale for old in strokes):
            continue
        line = replace(line, id=f"f{len(recovered)+1}")
        touches = inspect_intersections([*trunks, line], visible, blocked, scale)
        if any(join["status"] == "candidate" and join["kind"] == "t_junction"
               and abs(join["xy_px"][1] - y0) <= scale for join in touches):
            recovered.append(line)
    return recovered, visible, relaxed


def ink_face_contact(ink, blocked, axis, end, face):
    """Require continuous ink through the short tangent from endpoint to face."""
    from .slanted import continuous_link

    across = end[1-axis]
    point = (round(face), across) if axis == 0 else (across, round(face))
    x, y = point
    if not (0 <= x < ink.shape[1] and 0 <= y < ink.shape[0]) or not blocked[y, x]:
        return False
    return continuous_link(ink, end, point)


def drawout_contact(ink, axis, end, face, scale):
    """Accept a gap bridged by a visible withdrawable-contact chevron on the conductor axis.

    Every ink row in the gap must lie on the conductor itself or form a mirror
    pair about its centre, and the pairs must cover most of the gap and reach
    the face. A blank gap, an asymmetric mark or a single stray stroke is rejected.
    """
    mask = (ink if axis == 1 else ink.T) > 0
    x, y = (end[0], end[1]) if axis == 1 else (end[1], end[0])
    face = round(face)
    step = 1 if face > y else -1
    rows = list(range(y + step, face, step))
    reach = 8 * scale
    wire = [y - step * k for k in range(2, 2 + 3 * scale)]
    if (not rows or not (0 <= x - reach and x + reach < mask.shape[1])
            or not all(0 <= row < mask.shape[0] for row in (*wire, *rows))):
        return False
    # Measure the conductor's own width and centre on the wire before the apex.
    runs = []
    for row in wire:
        if not mask[row, x]:
            return False
        a = b = x
        while a - 1 >= x - reach and mask[row, a - 1]:
            a -= 1
        while b + 1 <= x + reach and mask[row, b + 1]:
            b += 1
        runs.append((a, b))
    a, b = np.median(runs, axis=0)
    centre, band = (a + b) / 2, (b - a) / 2 + scale
    offsets = np.arange(x - reach, x + reach + 1) - centre
    paired = []
    for row in rows:
        found = offsets[mask[row, x-reach:x+reach+1] & (np.abs(offsets) > band)]
        left, right = -found[found < 0], found[found > 0]
        if left.size and right.size:
            if abs(left.min() - right.min()) > scale + 1:
                return False
            paired.append(row)
        elif left.size or right.size:
            return False
    if len(paired) < 0.5 * len(rows):
        return False
    return abs(paired[-1] - face) <= 3 * scale and abs(paired[0] - y) <= 3 * scale


def double_v_symbol(ink, bounds):
    """Identify two stacked rings each containing a V in the same orientation."""
    x0, y0, x1, y1 = map(round, bounds)
    crop = ink[max(0, y0):y1+1, max(0, x0):x1+1]
    if min(crop.shape, default=0) < 15:
        return False
    if crop.shape[1] > crop.shape[0]:
        crop = np.rot90(crop)
    h, w = crop.shape
    if not 1.45 <= h / w <= 2.5:
        return False
    sample = cv2.resize(crop, (48, 84), interpolation=cv2.INTER_AREA) >= 55
    near = cv2.dilate(sample.astype(np.uint8), np.ones((5, 5), np.uint8))
    angles = np.deg2rad(np.arange(0, 360, 15))
    xx = np.rint(23.5 + 20 * np.cos(angles)).astype(int)
    for flip in (False, True):
        mask = near[::-1] if flip else near
        ring_scores, mark_scores = [], []
        for cy in (22, 62):
            yy = np.rint(cy + 18 * np.sin(angles)).astype(int)
            ring_scores.append(min(np.mean(chunk) for chunk in np.split(mask[yy, xx], 4)))
            for x in (15, 32):
                vx = np.rint(np.linspace(x, 24, 9)).astype(int)
                vy = np.rint(np.linspace(cy - 5, cy + 5, 9)).astype(int)
                mark_scores.append(np.mean(mask[vy, vx]))
        if min(ring_scores) >= 0.5 and min(mark_scores) >= 7 / 9:
            return True
    return False


TV_WORD = re.compile(r"(?:\d*TV\d*|\d*PT\d*|\u6bcd\u7ebf\u538b\u53d8|\u7535\u538b\u4e92\u611f\u5668)", re.I)


def resolve_voltage_transformers(image, devices, conflicts, text_boxes=()):
    from .geometry import ink_mask

    ink = ink_mask(image)
    by_id = {device["id"]: device for device in devices}
    overlap = {}
    for conflict in conflicts:
        first, second = (by_id[key] for key in conflict["device_ids"])
        for gen, other in ((first, second), (second, first)):
            if gen["class_id"] == 3 and other["class_id"] in {2, 10}:
                overlap.setdefault(gen["id"], []).append(other)
    replaced, removed = {}, set()
    for device in devices:
        if device["class_id"] != 3:
            continue
        x0, y0, x1, y1 = device["bbox_px"]
        center = ((x0+x1)/2, (y0+y1)/2)
        reach = 1.5 * max(x1-x0, y1-y0)
        cue = any(hypot(center[0]-x, center[1]-y) <= reach for x, y in text_boxes)
        candidates = overlap.get(device["id"], [])
        if not cue and not (candidates and double_v_symbol(ink, device["bbox_px"])):
            continue
        if len(candidates) > 1:
            continue
        winner = candidates[0] if candidates else device
        if winner["id"] in replaced:
            continue
        replaced[winner["id"]] = {**winner, "class_id": 10, "class": "voltage_transformer",
                                  "class_evidence": {"type": "nearby_tv_text" if cue else "double_v_symbol",
                                                     "model_class_id": winner["class_id"]}}
        if candidates:
            removed.add(device["id"])
    result = [replaced.get(device["id"], device) for device in devices if device["id"] not in removed]
    ids = {device["id"]: device["class_id"] for device in result}
    remaining = [conflict for conflict in conflicts if removed.isdisjoint(conflict["device_ids"])
                 and len({ids[key] for key in conflict["device_ids"]}) > 1]
    return result, remaining
