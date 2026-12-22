"""Compare the old and expanded detectors on exactly the same source drawings."""

import argparse
import json
from collections import Counter
from hashlib import sha256 as bytes_sha256
from pathlib import Path

import pymupdf
import torch
from torchvision.ops import box_iou

from .dataset import COMPILATION, device_class_plan, device_plan, embedded, sha256
from .device_detector import detection

DEFAULT_WEIGHTS = Path("runs/baseline/weights/best.pt")
EXPANDED_WEIGHTS = Path("runs/device_expansion/weights/best.pt")


def score_devices(devices, reference, names, diagnostics=False):
    selected = sorted(devices, key=lambda device: -device["confidence"])
    remaining = set(range(len(reference)))
    found = Counter()
    false_detections = []
    overlap = None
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
            false_detection = device.copy()
            if diagnostics and overlap is not None:
                best_iou, nearest = overlap[i].max(dim=0)
                if best_iou > 0:
                    category, *box = reference[int(nearest)]
                    false_detection["reference_overlap"] = {
                        "class": names[category], "bbox_px": box, "iou": float(best_iou),
                    }
            false_detections.append(false_detection)
    predicted = Counter(device["class"] for device in selected)
    truth = Counter(names[box[0]] for box in reference)
    totals = {name: {"tp": found[name], "fp": predicted[name]-found[name],
                     "fn": truth[name]-found[name], "reference": truth[name]} for name in names}
    report = {"totals": totals, "false_detections": false_detections,
              "missed_boxes": [reference[i] for i in sorted(remaining)]}
    if diagnostics:
        counts = Counter(
            (item["reference_overlap"]["class"], item["class"]) for item in false_detections
            if item.get("reference_overlap", {}).get("iou", 0) >= 0.5
            and item["reference_overlap"]["class"] != item["class"]
        )
        report["class_confusions"] = [{"reference": truth, "predicted": predicted, "count": count}
                                      for (truth, predicted), count in sorted(counts.items())]
    return report


def aggregate(reports, weights, names):
    keys = ("tp", "fp", "fn", "reference")
    return {
        version: {name: {key: sum(report[version]["totals"][name][key] for report in reports.values())
                         for key in keys} for name in names} for version in weights
    }


def compare_device_classes(weights_path, provenance_path):
    from .device_classes import load_holdout

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    frozen, holdout_digest = load_holdout()
    if (provenance.get("status") != "completed" or provenance.get("holdout_sha256") != holdout_digest
            or provenance.get("best_sha256") != sha256(weights_path)):
        raise ValueError("Holdout comparison requires the internally selected checkpoint from the recorded run")
    if provenance["pretrained_sha256"] != sha256(EXPANDED_WEIGHTS):
        raise ValueError("The comparison five-class weights differ from the training initialization")
    if sha256(COMPILATION) != frozen["source_sha256"]:
        raise ValueError("Textbook source differs from the frozen holdout")
    weights = {"baseline": DEFAULT_WEIGHTS, "five_class": EXPANDED_WEIGHTS, "six_class": weights_path}
    rows, labels, names = device_class_plan()
    by_role = {"internal_val": {}, "frozen_holdout": {}, "train_diagnostic": {}}

    def compare(image, reference):
        return {version: score_devices(detection(image, path, 0.25)[0], reference, names,
                                       diagnostics=True) for version, path in weights.items()}

    with pymupdf.open(COMPILATION) as pdf:
        for row in rows:
            page = int(row["page"])
            if row["split"] != "internal_val" and page != 27:
                continue
            role = "train_diagnostic" if page == 27 else "internal_val"
            image, _ = embedded(pdf, page, int(row["image_xref"]))
            by_role[role][row["drawing_id"]] = compare(image, labels[page])
        for case in frozen["cases"]:
            page = case["page"]
            image, _ = embedded(pdf, page, case["xref"])
            if bytes_sha256(image.tobytes()).hexdigest() != case["bgr_sha256"]:
                raise ValueError("Extracted holdout image differs from the pre-training freeze")
            by_role["frozen_holdout"][f"p{page:03}"] = compare(image, case["reference"])
    return {
        "role": "same_source_device_class_experiment", "confidence": 0.25, "class_matched_iou": 0.5,
        "holdout_sha256": holdout_digest,
        "weights_sha256": {name: sha256(path) for name, path in weights.items()},
        "splits": {role: {"overall": aggregate(reports, weights, names), "by_page": reports}
                   for role, reports in by_role.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device-classes", action="store_true")
    parser.add_argument("--provenance", type=Path, help="Completed training record for the selected checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.device_classes:
        if args.provenance is None:
            parser.error("--device-classes requires --provenance")
        result = compare_device_classes(args.weights, args.provenance)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
        print(json.dumps({role: value["overall"] for role, value in result["splits"].items()}, indent=2))
        return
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
    overall = aggregate(reports, weights, names)
    result = {"role": "same_source_internal_only", "confidence": 0.25, "class_matched_iou": 0.5,
              "weights_sha256": {name: sha256(path) for name, path in weights.items()},
              "overall": overall, "by_page": reports}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
