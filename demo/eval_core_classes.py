"""Freeze and compare whole-page device references and synthetic recognition checks."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256 as bytes_sha256
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import torch
from torchvision.ops import box_iou

from .catalog_real import INTERNAL_VALIDATION_GROUPS
from .dataset import COMPILATION, device_class_plan, embedded, sha256
from .device_classes import DEVICE_CLASS_NAMES, TEXTBOOK_SHA256, load_holdout
from .device_expansion import EXPANDED_NAMES
from .eval_device_expansion import EXPANDED_WEIGHTS, aggregate, score_devices
from .infer import detection, profile_detection, read_device_profile


REFERENCE = Path("runs/core_classes_review/frozen_pages.json")
CONFIDENCE = 0.25
MATCH_IOU = 0.5
INTERNAL_PAGES = {57: 705, 59: 723}
INTERNAL_VALIDATION_CONTEXT = {
    "purpose": "same_source_checkpoint_selection_and_development",
    "independent_drawing_family_evidence": False,
    "by_case": {f"p{page:03}": group for page, group in INTERNAL_VALIDATION_GROUPS.items()},
}
WEIGHTS = {
    "five_class": (EXPANDED_WEIGHTS, EXPANDED_NAMES,
                   "954ed5e133550dc5a334f74c72861993ea671dad8a74e3a989b3502869ef79c6"),
    "six_class": (Path("runs/device_classes_r4/weights/best.pt"), DEVICE_CLASS_NAMES,
                  "360d19084a917903dcb10c5780eba2f215c1b21823bd110324c527feb58c7271"),
}


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def freeze_pages(path):
    """Bind the prior holdout and checkpoint-selection references before this training."""
    holdout, holdout_digest = load_holdout()
    if sha256(COMPILATION) != holdout["source_sha256"]:
        raise ValueError("Textbook source differs from the existing holdout")
    if holdout["evaluation"] != {"confidence": CONFIDENCE, "same_class_iou": MATCH_IOU, "whole_page": True}:
        raise ValueError("Existing holdout scoring settings differ")
    rows, labels, _ = device_class_plan()
    internal = {int(row["page"]): int(row["image_xref"]) for row in rows if row["split"] == "internal_val"}
    if internal != INTERNAL_PAGES:
        raise ValueError("Existing checkpoint-selection page set differs")
    cases = [{**case, "split": "frozen_holdout"} for case in holdout["cases"]]
    with pymupdf.open(COMPILATION) as pdf:
        for page, xref in sorted(internal.items()):
            image, _ = embedded(pdf, page, xref)
            cases.append({"page": page, "xref": xref, "split": "internal_val", "reference": labels[page],
                          "size": list(image.shape[:2][::-1]),
                          "bgr_sha256": bytes_sha256(image.tobytes()).hexdigest()})
    receipt = path.with_suffix(".sha256")
    if path.exists() or receipt.exists():
        raise FileExistsError(f"A freeze file or receipt already exists for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"source_sha256": holdout["source_sha256"], "holdout_sha256": holdout_digest,
                      "evaluation": holdout["evaluation"], "cases": cases})
    with receipt.open("x", encoding="ascii", newline="\n") as file:
        file.write(sha256(path) + "\n")


def frozen_pages(path):
    digest = sha256(path)
    if digest != path.with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise ValueError("Device evaluation references differ from the freeze receipt")
    data = json.loads(path.read_text(encoding="utf-8"))
    holdout, holdout_digest = load_holdout()
    if (data["holdout_sha256"] != holdout_digest or data["source_sha256"] != TEXTBOOK_SHA256
            or sha256(COMPILATION) != TEXTBOOK_SHA256 or data["evaluation"] != holdout["evaluation"]):
        raise ValueError("Device evaluation source or scoring differs from the prior holdout")
    if ([case for case in data["cases"] if case["split"] == "frozen_holdout"]
            != [{**case, "split": "frozen_holdout"} for case in holdout["cases"]]
            or sorted((case["page"], case["xref"]) for case in data["cases"] if case["split"] == "internal_val")
            != sorted(INTERNAL_PAGES.items()) or len(data["cases"]) != len(holdout["cases"]) + len(INTERNAL_PAGES)):
        raise ValueError("Device evaluation pages differ from the freeze definition")
    with pymupdf.open(COMPILATION) as pdf:
        for case in data["cases"]:
            page = case["page"]
            image, _ = embedded(pdf, page, case["xref"])
            if (list(image.shape[:2][::-1]) != case["size"]
                    or bytes_sha256(image.tobytes()).hexdigest() != case["bgr_sha256"]):
                raise ValueError(f"P{page} differs from its frozen evaluation raster")
            yield case["split"], f"p{page:03}", image, case["reference"]


def standard_checks(path):
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    index = path / "scenes.jsonl"
    if (summary["origin"] != "synthetic" or summary["purpose"] != "standard_check"
            or sha256(index) != summary["scenes_sha256"]):
        raise ValueError("Expected a generated standard symbol check set")
    with index.open(encoding="utf-8") as file:
        for line in file:
            case = json.loads(line)
            image_path = path / "images" / f'{case["id"]}.png'
            if sha256(image_path) != case["image_sha256"]:
                raise ValueError(f"Synthetic raster differs from its index: {case['id']}")
            image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            reference = [(obj["class_id"], *obj["bbox_px"]) for obj in case["objects"]]
            yield "synthetic_standard_check", case["id"], image, reference


def score_page(devices, reference, names):
    report = score_devices(devices, reference, names, diagnostics=True)
    report["wrong_class_overlaps"] = report.pop("class_confusions")
    missed = report["missed_boxes"]
    false = report["false_detections"]
    background = len(names)
    matrix = [[0] * (background + 1) for _ in range(background + 1)]
    for i, name in enumerate(names):
        matrix[i][i] = report["totals"][name]["tp"]

    unmatched = set(range(len(missed)))
    if missed and false:
        overlaps = box_iou(torch.tensor([item["bbox_px"] for item in false]),
                           torch.tensor([box[1:] for box in missed])).tolist()
    else:
        overlaps = [[] for _ in false]
    for item, overlap in zip(false, overlaps, strict=True):
        prediction = item["class_id"]
        iou, neg_index = max(((overlap[j], -j) for j in unmatched if missed[j][0] != prediction),
                             default=(0, 0))
        truth = background
        if iou >= MATCH_IOU:
            unmatched.remove(-neg_index)
            truth = missed[-neg_index][0]
        matrix[truth][prediction] += 1
    for j in unmatched:
        matrix[missed[j][0]][background] += 1
    report["confusion_matrix"] = matrix
    return report


def compare(cases, weights, names, *, model_settings=None, **detection_settings):
    per_model = model_settings or {}
    by_split = defaultdict(dict)
    for split, case_id, image, reference in cases:
        if case_id in by_split[split]:
            raise ValueError(f"Repeated evaluation case: {case_id}")
        if any(not 0 <= box[0] < len(names) for box in reference):
            raise ValueError(f"Evaluation case uses a class without a configured name: {case_id}")
        by_split[split][case_id] = {
            version: score_page(detection(image, path, CONFIDENCE, expected_names=expected_names,
                                          **{**per_model.get(version, {}), **detection_settings})[0],
                                reference, names)
            for version, (path, expected_names, _) in weights.items()
        }
    size = len(names) + 1
    return {split: {
        "overall": aggregate(pages, weights, names),
        "confusion_matrices": {
            version: [[sum(page[version]["confusion_matrix"][i][j] for page in pages.values())
                       for j in range(size)] for i in range(size)] for version in weights
        },
        "by_case": pages,
    } for split, pages in by_split.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "compare"))
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidate-profile", type=Path)
    parser.add_argument("--candidate-provenance", type=Path)
    parser.add_argument("--standard-check", type=Path)
    parser.add_argument("--include-r5", action="store_true", help="Compare the eight-class R5 baseline")
    parser.add_argument("--r6-manifest", type=Path)
    parser.add_argument("--r6-holdout", type=Path)
    parser.add_argument("--r6-training-check", action="store_true", help="Also evaluate full R6 training drawings")
    parser.add_argument("--imgsz", type=int, help="Use the same input resolution for every checkpoint")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze_pages(args.reference)
        print(args.reference)
        return
    if args.output is None:
        parser.error("compare requires --output")
    if args.output.exists():
        raise FileExistsError(args.output)
    if bool(args.r6_manifest) != bool(args.r6_holdout):
        parser.error("R6 development evaluation requires --r6-manifest and --r6-holdout")
    if args.r6_training_check and not args.r6_manifest:
        parser.error("--r6-training-check requires the R6 manifest and frozen holdout")
    names = DEVICE_CLASS_NAMES
    weights = dict(WEIGHTS)
    model_settings = {}
    if args.include_r5:
        from .r6_training import R5_NAMES, R5_SHA256, R5_WEIGHTS

        names = R5_NAMES
        weights["eight_class_r5"] = (R5_WEIGHTS, R5_NAMES, R5_SHA256)
    if bool(args.candidate_profile) != bool(args.candidate_provenance):
        parser.error("candidate evaluation requires both --candidate-profile and --candidate-provenance")
    if args.candidate_profile:
        path, classes = read_device_profile(args.candidate_profile)
        provenance = json.loads(args.candidate_provenance.read_text(encoding="utf-8"))
        digest = sha256(path)
        if (provenance.get("status") != "completed" or provenance.get("best_sha256") != digest
                or provenance.get("reference_sha256") != sha256(args.reference)):
            raise ValueError("Candidate evaluation requires the recorded checkpoint from the frozen run")
        candidate_names = [item["name"] for item in classes]
        shared = min(len(candidate_names), len(names))
        if candidate_names[:shared] != names[:shared]:
            raise ValueError("The candidate profile must preserve the evaluation class IDs")
        if len(candidate_names) >= len(names):
            names = candidate_names
        model_names, profile_settings = profile_detection(args.candidate_profile, classes)
        if profile_settings:
            model_settings["candidate"] = profile_settings
        weights["candidate"] = (path, model_names, digest)
    for path, _, expected_digest in weights.values():
        if sha256(path) != expected_digest:
            raise ValueError(f"Eval weights differ from their recorded SHA-256: {path}")
    torch.set_num_threads(4)
    settings = {"model_settings": model_settings}
    if args.imgsz:
        settings["imgsz"] = args.imgsz
    splits = compare(frozen_pages(args.reference), weights, names, **settings)
    result = {
        "reference_sha256": sha256(args.reference), "confidence": CONFIDENCE, "same_class_iou": MATCH_IOU,
        "weights_sha256": {version: digest for version, (_, _, digest) in weights.items()},
        "confusion_matrix_labels": [*names, "background"],
        "confusion_matrix_axes": ["reference", "predicted"],
        "internal_validation_context": INTERNAL_VALIDATION_CONTEXT,
        "splits": splits,
    }
    if args.standard_check:
        splits.update(compare(standard_checks(args.standard_check), weights, names, **settings))
        result["standard_check_sha256"] = sha256(args.standard_check / "scenes.jsonl")
    if args.r6_manifest:
        from .r6_training import MODEL_ID, NAMES, normalize_current_transformers, r6_drawings

        manifest_hash, holdout_hash = sha256(args.r6_manifest), sha256(args.r6_holdout)
        if (names != NAMES or not args.candidate_provenance
                or provenance.get("r6_manifest_sha256") != manifest_hash
                or provenance.get("r6_development_holdout_sha256") != holdout_hash):
            raise ValueError("R6 evaluation input must match the candidate training provenance")
        drawings = r6_drawings(args.r6_manifest, args.r6_holdout)
        val_cases = (("r6_family_development", name, image, boxes)
                     for split, name, _, image, boxes in drawings if split == "val")
        splits.update(compare(val_cases, weights, names, **settings))
        if args.r6_training_check:
            from .catalog_real import ROOT
            from .core_classes_data import reviewed_drawings

            original, _, _, _ = reviewed_drawings(ROOT)
            train_cases = []
            for split, name, _, image, boxes in drawings:
                if split == "train" and any(box[0] in MODEL_ID for box in boxes):
                    normalized, _ = normalize_current_transformers(image, boxes)
                    train_cases.append(("r6_training_diagnostic", name, image,
                                        [box for box in normalized if box[0] in MODEL_ID]))
            train_cases.extend(("r6_legacy_training_diagnostic", row["drawing_id"], image, boxes)
                               for row, image, boxes in original)
            splits.update(compare(train_cases, {"candidate": weights["candidate"]}, names, **settings))
        result.update(r6_manifest_sha256=manifest_hash, r6_development_holdout_sha256=holdout_hash)
    if args.candidate_provenance:
        result["candidate_provenance_sha256"] = sha256(args.candidate_provenance)
    if model_settings or args.imgsz:
        result["detection"] = settings
    write_json(args.output, result)
    print(json.dumps({split: data["overall"] for split, data in splits.items()}, indent=2))


if __name__ == "__main__":
    main()
