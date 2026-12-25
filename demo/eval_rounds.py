"""Compare model rounds on one fixed set of real drawings: precision, recall, mAP, false and missed detections.

The set is every registry drawing with role evaluation. Its families, documents and figures are absent from
training and checkpoint selection, but earlier rounds have already looked at the results, so it is a development
holdout and not a blind acceptance test. Synthetic drawings are never part of this report.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .dataset import sha256
from .eval_core_classes import CONFIDENCE, MATCH_IOU, score_page
from .infer import detection, profile_detection, read_device_profile
from .r6_data import read_image
from .r7_data import class_names
from .r8_data import ROOT, load_registry
from .webui_review import box_iou, write_json

TILE_SIZE = 896
LOW_CONFIDENCE = 0.01
AP_IOUS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
PROFILES = {name: Path(f"runs/core_classes_{name}/device_profile.json") for name in ("r6", "r7")}
NOTE = ("real drawings, isolated from training by family, document and figure; results were seen in earlier "
        "rounds, so this is a development holdout, not a blind acceptance test")
# Classes whose reference boxes are known to be missing on a page are not scored there.
UNLABELLED = {"r6": {"load_switch", "contactor"}}


def scored(drawing, names):
    listed = drawing["exhaustive"]
    if listed == "classes_of_round":
        keep = set(names) - UNLABELLED.get(drawing["label_round"], set())
    else:
        keep = set(names) if listed == "all_enabled" else set(listed.split(","))
    return keep - {"earth", "resistor", "cable_termination", "outgoing_feeder_end"}


def reference_digest(drawings):
    """Binds the images and boxes of the set, so two reports can be compared only on the same answers."""
    content = [[d["drawing_id"], d["image_sha256"], sorted(d["boxes"])] for d in drawings]
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def average_precision(pages, name, threshold):
    """All-point AP of one class over whole images; None without a reference box."""
    ranked = sorted(((d["confidence"], page, tuple(d["bbox_px"])) for page, (devices, _) in enumerate(pages)
                     for d in devices if d["class"] == name), reverse=True)
    truth = [[box for label, box in reference if label == name] for _, reference in pages]
    total = sum(map(len, truth))
    if not total:
        return None
    used, hits = [set() for _ in pages], []
    for _, page, box in ranked:
        best, index = max(((box_iou(box, other), i) for i, other in enumerate(truth[page]) if i not in used[page]),
                          default=(0, -1))
        if best >= threshold:
            used[page].add(index)
        hits.append(best >= threshold)
    if not hits:
        return 0.0
    tp = np.cumsum(hits)
    recall, precision = tp / total, tp / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * envelope))


def ratio(a, b):
    return round(a / b, 4) if b else None


def summarize(pages, matrix, names, known):
    """Per-class report from low-threshold pages plus the confusion matrix at the working confidence."""
    classes, background = {}, len(names)
    for i, name in enumerate(names):
        reference = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        if not reference and not predicted:
            continue
        tp = matrix[i][i]
        aps = [average_precision(pages, name, t) for t in AP_IOUS]
        classes[name] = {
            "reference": reference, "tp": tp, "fp": predicted - tp, "fn": reference - tp,
            "precision": ratio(tp, predicted), "recall": ratio(tp, reference),
            "ap50": None if aps[0] is None else round(aps[0], 4),
            "ap50_95": None if aps[0] is None else round(float(np.mean(aps)), 4),
            "in_model": name in known,
            "confused_with": {names[j]: matrix[i][j] for j in range(background) if j != i and matrix[i][j]},
            "missed_as_background": matrix[i][background], "false_on_background": matrix[background][i],
        }
    tp, fp, fn = (sum(row[key] for row in classes.values()) for key in ("tp", "fp", "fn"))
    return {"classes": classes, "total": {"tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp),
                                          "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn)}}


def mean_ap(report, names):
    values = [report["classes"][n] for n in names if report["classes"].get(n, {}).get("ap50") is not None]
    return {"classes": len(values), "map50": round(float(np.mean([v["ap50"] for v in values])), 4) if values else None,
            "map50_95": round(float(np.mean([v["ap50_95"] for v in values])), 4) if values else None}


def evaluate(profile, drawings, names, *, ap_confidence=LOW_CONFIDENCE):
    weights, classes = read_device_profile(profile)
    known, settings = profile_detection(profile, classes)
    groups = defaultdict(lambda: ([], [[0] * (len(names) + 1) for _ in range(len(names) + 1)]))
    pages = {}
    for drawing in drawings:
        keep = scored(drawing, names)
        reference = [box for box in drawing["boxes"] if names[box[0]] in keep]
        devices, _, _ = detection(read_image(Path(drawing["image"])), weights, ap_confidence, expected_names=known,
                                  **{**settings, "tile_size": TILE_SIZE})
        devices = [d for d in devices if d["class"] in keep]
        ignored = drawing.get("ignored") or []
        devices = [d for d in devices if not any(
            d["bbox_px"][0] < x1 and d["bbox_px"][2] > x0 and d["bbox_px"][1] < y1 and d["bbox_px"][3] > y0
            for x0, y0, x1, y1 in ignored)]
        report = score_page([d for d in devices if d["confidence"] >= CONFIDENCE], reference, names)
        pages[drawing["drawing_id"]] = {
            "family": drawing["family"], "totals": {k: v for k, v in report["totals"].items()
                                                    if v["reference"] or v["fp"]},
            "missed_boxes": report["missed_boxes"], "false_detections": report["false_detections"]}
        for group in ("all", drawing["family"]):
            stored, matrix = groups[group]
            stored.append((devices, [(names[c], tuple(b)) for c, *b in reference]))
            for i, row in enumerate(report["confusion_matrix"]):
                for j, value in enumerate(row):
                    matrix[i][j] += value
    summaries = {group: {**summarize(stored, matrix, names, known), "confusion_matrix": matrix}
                 for group, (stored, matrix) in groups.items()}
    return {"weights_sha256": sha256(weights), "classes_in_model": known, "groups": summaries, "pages": pages}


def replacement(old, new, common):
    """Whether a candidate may replace the default: better overall on real drawings, no old class clearly worse."""
    before, after = old["groups"]["all"], new["groups"]["all"]
    a, b = mean_ap(before, common), mean_ap(after, common)
    reasons = []
    if not after["total"]["f1"] > before["total"]["f1"]:
        reasons.append(f"F1 没有提高（{before['total']['f1']} → {after['total']['f1']}）")
    if not b["map50"] > a["map50"]:
        reasons.append(f"共有类别 mAP50 没有提高（{a['map50']} → {b['map50']}）")
    if after["total"]["fp"] > before["total"]["fp"]:
        reasons.append(f"误检增加（{before['total']['fp']} → {after['total']['fp']}）")
    for name in common:
        x, y = (g["classes"].get(name, {}) for g in (before, after))
        lost = x.get("tp", 0) - y.get("tp", 0)
        if x.get("reference", 0) >= 3 and lost >= max(2, 0.1 * x["reference"]):
            reasons.append(f"{name} 正确数减少 {lost} 个（{x['tp']} → {y.get('tp', 0)}，共 {x['reference']} 个）")
    return {"replace_default": not reasons, "reasons": reasons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", metavar="NAME=PROFILE", help="Defaults to the R6 and R7 profiles")
    parser.add_argument("--baseline", default="r6", help="Default model that a candidate must beat")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    profiles = dict(item.split("=", 1) for item in args.model) if args.model else PROFILES
    if args.baseline not in profiles:
        parser.error("--baseline must be one of the compared models")
    torch.set_num_threads(8)
    names = class_names()
    drawings = [d for d in load_registry()["drawings"] if d["role"] == "evaluation"]
    reports = {name: evaluate(Path(path), drawings, names) for name, path in profiles.items()}
    common = [n for n in names if all(n in r["classes_in_model"] for r in reports.values())]
    for report in reports.values():
        report["map_common_classes"] = mean_ap(report["groups"]["all"], common)
        report["map_own_classes"] = mean_ap(report["groups"]["all"], report["classes_in_model"])
    result = {"note": NOTE, "domain": "real", "confidence": CONFIDENCE, "iou": MATCH_IOU, "tile_size": TILE_SIZE,
              "reference_sha256": reference_digest(drawings), "registry_sha256": sha256(ROOT / "registry.json"),
              "drawings": [d["drawing_id"] for d in drawings], "common_classes": common,
              "confusion_matrix_labels": [*names, "background"], "models": reports,
              "decisions": {name: replacement(reports[args.baseline], report, common)
                            for name, report in reports.items() if name != args.baseline}}
    write_json(args.output, result)
    for name, report in reports.items():
        print(name, report["groups"]["all"]["total"], "common", report["map_common_classes"],
              "own", report["map_own_classes"])
    print(json.dumps(result["decisions"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
