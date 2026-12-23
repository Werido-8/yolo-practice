"""One-time Test-S2 synthetic CAD-style stress test, run only after the R7 freeze.

The answer conversion below was written before the freeze, without viewing the images, labels or answer
CSVs, and is applied mechanically. Every class is reported both raw and converted. Results are a synthetic
stress test, never a real-drawing acceptance result.

Conversion, applied in this order:
  C1 withdrawable breaker: a breaker answer whose instance-table row has a complete alt_core_* box is replaced
     by that core box (crossed contact and blade only); our convention does not label plug contacts.
  C2 arrester earth: our arrester box includes its own earth mark. A ground answer lying on the arrester's
     long axis (centre offset <= half the wider box, overlap or gap <= 2 x arrester length, nearest first,
     each ground used once) is merged into the arrester box, lead included. An arrester without one is unchanged.
  C3 (supplementary, reported separately): straight lead stubs are trimmed from every scored non-arrester box
     with the same trim_leads rule used to align the synthetic training pack.
Deferred classes (earth, resistor incl. NGR, cable termination, outgoing feeder end) are counted, not scored.
"""

import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from .dataset import rows, sha256
from .eval_core_classes import CONFIDENCE, MATCH_IOU, WEIGHTS, score_page, write_json
from .eval_device_expansion import aggregate
from .eval_r7 import R6_PROFILE, TILE_SIZE
from .infer import detection, profile_detection, read_device_profile
from .r7_data import ROOT, verify_receipt
from .r7_training import DEFERRED_CLASS_IDS, NAMES, SYNTHETIC_NAME_MAP, trim_leads

FREEZE = ROOT / "test_s2_freeze.json"
RUN_LOCK = ROOT / "test_s2_run.json"
# Local, ignored: names the two answer-side tables by their sealed-manifest drawing_id and by the key of their
# digest in the freeze record, so no Test-S2 file name appears in committed code.
ANSWER_TABLES = ROOT / "test_s2_answer_tables.json"
ROLE = "test_s2"
CENTER_KEYS = (("alt_core_cx", "alt_core_cy", "alt_core_width", "alt_core_height"),
               ("alt_core_cx", "alt_core_cy", "alt_core_w", "alt_core_h"))
CORNER_KEYS = (("alt_core_x0", "alt_core_y0", "alt_core_x1", "alt_core_y1"),
               ("alt_core_xmin", "alt_core_ymin", "alt_core_xmax", "alt_core_ymax"))
SCORED = set(range(len(NAMES))) - set(DEFERRED_CLASS_IDS)


def to_pixels(cx, cy, w, h, width, height):
    return [round((cx-w/2)*width), round((cy-h/2)*height), round((cx+w/2)*width), round((cy+h/2)*height)]


def visual_names(mapping_rows):
    """Provisional visual ID -> our class ID, by English visual name only."""
    ids = {name: i for i, name in enumerate(NAMES)}
    out = {}
    for row in mapping_rows:
        key, name = int(row["provisional_visual_id"]), row["visual_en"]
        target = ids[SYNTHETIC_NAME_MAP[name]]
        if out.setdefault(key, target) != target:
            raise ValueError(f"Visual ID {key} maps to two classes")
    return out


def core_box(row, width, height):
    """The alt_core_* box of an instance row in pixels, or None when absent or incomplete."""
    for keys, corner in [*((k, False) for k in CENTER_KEYS), *((k, True) for k in CORNER_KEYS)]:
        if all(row.get(k, "").strip() for k in keys):
            values = [float(row[k]) for k in keys]
            if corner:
                if max(values) <= 1.0:
                    values = [values[0]*width, values[1]*height, values[2]*width, values[3]*height]
                return [round(v) for v in values]
            if max(values) <= 1.0:
                return to_pixels(*values, width, height)
            cx, cy, w, h = values
            return [round(cx-w/2), round(cy-h/2), round(cx+w/2), round(cy+h/2)]
    return None


def size_keys(row):
    """Instance box columns: the thermal pack uses width/height, Test-S2 uses w/h (header read after attempt 1)."""
    return ("cx", "cy", "width", "height") if "width" in row else ("cx", "cy", "w", "h")


def convert_breakers(answers, instances, breaker_visual_id, width, height, log):
    """C1. answers: [(visual_id, (cx, cy, w, h), pixel box)]."""
    out = []
    for visual, normalized, box in answers:
        if visual == breaker_visual_id:
            match = [row for row in instances if int(row["visual_id"]) == visual and all(
                abs(float(row[k]) - v) <= 1e-4 for k, v in zip(size_keys(row), normalized))]
            core = core_box(match[0], width, height) if len(match) == 1 else None
            if len(match) != 1:
                log["c1_breaker_without_unique_instance_row"] += 1
            elif core is None:
                log["c1_breaker_without_core_box"] += 1
            else:
                box = core
                log["c1_breaker_replaced_by_core"] += 1
        out.append((visual, normalized, box))
    return out


def merge_arrester_earth(boxes, arrester, earth, log):
    """C2. boxes: [(class_id, x0, y0, x1, y1)] in our IDs."""
    used, merged = set(), []
    grounds = [(i, b) for i, b in enumerate(boxes) if b[0] == earth]
    for k, (c, x0, y0, x1, y1) in enumerate(boxes):
        if c != arrester:
            continue
        vertical = (y1 - y0) >= (x1 - x0)
        length = (y1 - y0) if vertical else (x1 - x0)
        best = None
        for i, (_, a, b, cc, d) in grounds:
            if i in used:
                continue
            if vertical:
                offset, limit = abs((a+cc)/2 - (x0+x1)/2), max(x1-x0, cc-a) / 2
                gap = max(b - y1, y0 - d)
            else:
                offset, limit = abs((b+d)/2 - (y0+y1)/2), max(y1-y0, d-b) / 2
                gap = max(a - x1, x0 - cc)
            if offset <= limit and gap <= 2 * length and (best is None or gap < best[0]):
                best = (gap, i)
        if best:
            i = best[1]
            used.add(i)
            _, a, b, cc, d = boxes[i]
            boxes[k] = (c, min(x0, a), min(y0, b), max(x1, cc), max(y1, d))
            merged.append(k)
            log["c2_arrester_merged_with_earth"] += 1
        else:
            log["c2_arrester_without_earth"] += 1
    return [b for i, b in enumerate(boxes) if i not in used], used, merged


def references(image, label_text, instances, visual_to_id, log):
    """Raw, converted (C1+C2) and supplementary (C1+C2+C3) references for one page."""
    height, width = image.shape[:2]
    answers = []
    for line in label_text.splitlines():
        if line.strip():
            visual, *values = line.split()
            values = tuple(map(float, values))
            answers.append((int(visual), values, to_pixels(*values, width, height)))
    raw = [(visual_to_id[v], *box) for v, _, box in answers]
    breaker = next(v for v, c in visual_to_id.items() if c == NAMES.index("circuit_breaker"))
    converted = convert_breakers(answers, instances, breaker, width, height, log)
    converted = [(visual_to_id[v], *box) for v, _, box in converted]
    converted, _, _ = merge_arrester_earth(converted, NAMES.index("surge_arrester"), NAMES.index("earth"), log)
    arresters = {i for i, b in enumerate(converted) if b[0] == NAMES.index("surge_arrester")}
    ink = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 160
    trimmed = []
    for i, (c, *box) in enumerate(converted):
        if c in SCORED and i not in arresters:
            new = trim_leads(ink, tuple(box))
            log["c3_trimmed"] += new != tuple(box)
            box = list(new)
        trimmed.append((c, *box))
    return raw, converted, trimmed


def check_freeze(record, profile):
    """The R7 freeze must be committed and match the candidate profile before Test-S2 is opened."""
    freeze = json.loads(record.read_text(encoding="utf-8"))
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "demo"], capture_output=True, text=True,
                           check=True).stdout.strip()
    path, classes = read_device_profile(profile)
    _, settings = profile_detection(profile, classes)
    if (freeze.get("commit") != head or dirty or freeze.get("weights_sha256") != sha256(path)
            or freeze.get("confidence") != CONFIDENCE or freeze.get("tile_size") != TILE_SIZE
            or freeze.get("imgsz") != settings.get("imgsz") or not freeze.get("post_processing")):
        raise ValueError("Test-S2 requires a committed R7 freeze matching the candidate profile")
    return freeze


def sealed_files(freeze_cases):
    """Test-S2 files from the local sealed registry, verified against the pre-freeze hash record."""
    sealed = [row for row in rows() if row.get("split") == "sealed" and row.get("annotation") == ROLE]
    by_name = {Path(row["source"]).name: row for row in sealed}
    for row in sealed:
        if sha256(Path(row["source"])) != row["sha256"]:
            raise ValueError("A Test-S2 file differs from its seal")
    cases = []
    for case in freeze_cases:
        image, labels = by_name[f"{case['case_id']}.png"], by_name[f"{case['case_id']}.txt"]
        if (image["sha256"], labels["sha256"]) != (case["image_sha256"], case["labels_sha256"]):
            raise ValueError("Test-S2 hashes differ between the seal and the freeze record")
        cases.append((case["case_id"], Path(image["source"]), Path(labels["source"])))
    return cases


def answer_tables(record, config=ANSWER_TABLES):
    """The class table and instance table, found by sealed-manifest ID from the local config and checked against
    the pre-freeze record."""
    tables = json.loads(config.read_text(encoding="utf-8"))
    sealed = {row["drawing_id"]: row for row in rows()
              if row.get("split") == "sealed" and row.get("annotation") == ROLE}
    paths = []
    for kind in ("class_table", "instance_table"):
        entry = tables[kind]
        row = sealed[entry["drawing_id"]]
        path = Path(row["source"])
        if sha256(path) != row["sha256"] or row["sha256"] != record[entry["freeze_key"]]:
            raise ValueError("Test-S2 answer tables differ from the seal or the freeze record")
        paths.append(path)
    return paths


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--freeze-record", type=Path, required=True)
    parser.add_argument("--candidate-profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or RUN_LOCK.exists():
        raise FileExistsError("Test-S2 runs once")
    freeze = check_freeze(args.freeze_record, args.candidate_profile)
    record = json.loads(FREEZE.read_text(encoding="utf-8"))
    verify_receipt(FREEZE)
    cases = sealed_files(record["cases"])
    class_table, instance_table = answer_tables(record)
    write_json(RUN_LOCK, {"freeze": freeze, "rule_sha256": sha256(Path(__file__)), "output": args.output.as_posix()})
    visual_to_id = visual_names(read_rows(class_table))
    instances = read_rows(instance_table)
    five_path, five_names, _ = WEIGHTS["five_class"]
    models = {"five_class": (five_path, five_names, {"imgsz": 512})}
    for name, profile in (("r6", R6_PROFILE), ("r7", args.candidate_profile)):
        path, classes = read_device_profile(profile)
        model_names, settings = profile_detection(profile, classes)
        models[name] = (path, model_names, settings)
    torch.set_num_threads(4)
    log, scores, counts = Counter(), {"raw": {}, "converted": {}, "converted_trimmed": {}}, Counter()
    for case_id, image_path, labels_path in cases:
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        page = [row for row in instances if Path(row["image"]).stem == case_id]
        refs = references(image, labels_path.read_text(encoding="ascii"), page, visual_to_id, log)
        counts.update(NAMES[b[0]] for b in refs[0])
        detections = {v: detection(image, p, CONFIDENCE, expected_names=n, **{**s, "tile_size": TILE_SIZE})[0]
                      for v, (p, n, s) in models.items()}
        for kind, reference in zip(scores, refs):
            reference = [b for b in reference if b[0] in SCORED]
            scores[kind][case_id] = {v: score_page([d for d in found if d["class_id"] in SCORED], reference, NAMES)
                                     for v, found in detections.items()}
    write_json(args.output, {
        "purpose": "synthetic CAD-style stress test; not a real-drawing acceptance result",
        "freeze": freeze, "rule_sha256": sha256(Path(__file__)), "confidence": CONFIDENCE,
        "same_class_iou": MATCH_IOU, "tile_size": TILE_SIZE, "one_to_one": True,
        "answer_boxes_by_class": dict(sorted(counts.items())),
        "not_scored_classes": [NAMES[k] for k in DEFERRED_CLASS_IDS], "conversion_log": dict(log),
        "overall": {kind: aggregate(pages, models, NAMES) for kind, pages in scores.items()},
        "confusion_labels": [*NAMES, "background"],
        "confusion": {kind: {v: [[sum(p[v]["confusion_matrix"][i][j] for p in pages.values())
                                  for j in range(len(NAMES) + 1)] for i in range(len(NAMES) + 1)]
                             for v in models} for kind, pages in scores.items()},
        "by_case": scores})
    print(args.output)


if __name__ == "__main__":
    main()
