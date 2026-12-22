"""Compare the old and expanded detectors on exactly the same source drawings."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pymupdf
import torch
from torchvision.ops import box_iou

from .dataset import device_plan, embedded, sha256
from .infer import DEFAULT_WEIGHTS, detection


def score_devices(devices, reference, names):
    selected = sorted(devices, key=lambda device: -device["confidence"])
    remaining = set(range(len(reference)))
    found = Counter()
    false_detections = []
    if selected and reference:
        overlap = box_iou(torch.tensor([device["bbox_px"] for device in selected]),
                          torch.tensor([box[1:] for box in reference]))
    for i, device in enumerate(selected):
        alternatives = [(float(overlap[i, j]), -j) for j in remaining
                        if reference[j][0] == device["class_id"]]
        best, index = max(alternatives, default=(0, 0))
        if best >= 0.5:
            remaining.remove(-index)
            found[device["class"]] += 1
        else:
            false_detections.append(device)
    predicted = Counter(device["class"] for device in selected)
    truth = Counter(names[box[0]] for box in reference)
    totals = {name: {"tp": found[name], "fp": predicted[name]-found[name],
                     "fn": truth[name]-found[name], "reference": truth[name]} for name in names}
    return {"totals": totals, "false_detections": false_detections,
            "missed_boxes": [reference[i] for i in sorted(remaining)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows, labels, names = device_plan(expanded=True)
    weights = {"baseline": DEFAULT_WEIGHTS, "expanded": args.weights}
    reports = {}
    for row in rows:
        if row["split"] != "internal_val":
            continue
        page = int(row["page"])
        if sha256(row["source"]) != row["sha256"]:
            raise ValueError("Development input differs from the frozen manifest")
        with pymupdf.open(row["source"]) as pdf:
            image, _ = embedded(pdf, page, int(row["image_xref"]))
        reports[row["drawing_id"]] = {
            version: score_devices(detection(image, path, 0.25)[0], labels[page], names)
            for version, path in weights.items()
        }
    keys = ("tp", "fp", "fn", "reference")
    overall = {
        version: {name: {key: sum(report[version]["totals"][name][key] for report in reports.values())
                         for key in keys} for name in names} for version in weights
    }
    result = {"role": "same_source_internal_only", "confidence": 0.25, "class_matched_iou": 0.5,
              "weights_sha256": {name: sha256(path) for name, path in weights.items()},
              "overall": overall, "by_page": reports}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
