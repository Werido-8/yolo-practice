"""Compare the five-class baseline, R6 and R7 candidates on frozen same-source/same-genre pages.

Every model runs on 896 px source windows at confidence 0.25; matches need the same class and IoU >= 0.5,
one-to-one. Results are same-source/same-genre internal validation, not an independent test.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from . import r6_training as r6
from .dataset import sha256
from .eval_core_classes import CONFIDENCE, MATCH_IOU, REFERENCE, WEIGHTS, frozen_pages, score_page, write_json
from .eval_device_expansion import aggregate
from .infer import detection, profile_detection, read_device_profile
from .r7_data import ROOT, verify_receipt
from .r7_training import DEFERRED_CLASS_IDS, NAMES, R6_HOLDOUT, R6_MANIFEST, read_yolo

TILE_SIZE = 896
R6_PROFILE = Path("runs/core_classes_r6/device_profile.json")
PURPOSE = "same-source/same-genre internal validation; not an independent test"
ROLE = {"internal_val": "p57_p59_same_family_selection", "frozen_holdout": "p25_frozen"}
R7_ROLE = {"selection": "r7_selection", "selection_same_family": "r7_selection_same_family",
           "holdout_r7": "r7_new_source_holdout"}


# The R6 holdout was labelled before load switch and contactor existed (its page sec_p012 shows unlabelled
# contactors), so those two classes are not scored there; motor was labelled in R6 and stays scored.
R6_HOLDOUT_UNLABELLED = {8, 15}


def scored_classes(row):
    """Classes whose reference boxes are complete on a page; deferred classes are never scored."""
    listed = row.get("exhaustive_classes", "all_enabled")
    keys = set(range(len(NAMES))) if listed == "all_enabled" else {NAMES.index(n) for n in listed.split(",")}
    return keys - set(DEFERRED_CLASS_IDS)


def cases(root=ROOT):
    for split, case_id, image, reference in frozen_pages(REFERENCE):
        yield ROLE[split], case_id, image, [tuple(box) for box in reference], None
    for split, name, _, image, boxes in r6.r6_drawings(R6_MANIFEST, R6_HOLDOUT):
        if split == "val":
            yield "r6_family_holdout", name, image, boxes, \
                set(range(len(NAMES))) - set(DEFERRED_CLASS_IDS) - R6_HOLDOUT_UNLABELLED
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["split_freeze_sha256"] != verify_receipt(root / "split_freeze.json"):
        raise ValueError("The R7 manifest was not built against the frozen split")
    frozen = {c["drawing_id"]: c for c in json.loads((root / "split_freeze.json").read_text(encoding="utf-8"))["cases"]}
    for row in manifest["drawings"]:
        if row["split"] not in R7_ROLE:
            continue
        labels = root / row["labels"]
        if sha256(labels) != frozen[row["drawing_id"]]["labels_sha256"] or sha256(root / row["image"]) != row["image_sha256"]:
            raise ValueError(f"R7 evaluation page differs from the freeze: {row['drawing_id']}")
        image = cv2.imdecode(np.fromfile(root / row["image"], dtype=np.uint8), cv2.IMREAD_COLOR)
        yield R7_ROLE[row["split"]], row["drawing_id"], image, read_yolo(labels, row["width"], row["height"]), \
            scored_classes(row)


def models(candidates):
    five_path, five_names, five_sha = WEIGHTS["five_class"]
    out = {"five_class": (five_path, five_names, five_sha, {"imgsz": 512})}
    for name, profile in [("r6", R6_PROFILE), *candidates]:
        path, classes = read_device_profile(profile)
        model_names, settings = profile_detection(profile, classes)
        out[name] = (path, model_names, sha256(path), settings)
    return out


def compare(weights, names=NAMES, root=ROOT):
    by_split = defaultdict(dict)
    for split, case_id, image, reference, keys in cases(root):
        keys = set(range(len(names))) - set(DEFERRED_CLASS_IDS) if keys is None else keys
        reference = [box for box in reference if box[0] in keys]
        by_split[split][case_id] = {}
        for version, (path, expected, _, settings) in weights.items():
            devices, _, _ = detection(image, path, CONFIDENCE, expected_names=expected,
                                      **{**settings, "tile_size": TILE_SIZE})
            devices = [d for d in devices if d["class_id"] in keys]
            by_split[split][case_id][version] = score_page(devices, reference, names)
    size = len(names) + 1
    return {split: {
        "overall": aggregate(pages, weights, names),
        "confusion_matrices": {v: [[sum(p[v]["confusion_matrix"][i][j] for p in pages.values())
                                    for j in range(size)] for i in range(size)] for v in weights},
        "by_case": pages,
    } for split, pages in by_split.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="append", default=[], metavar="NAME=PROFILE",
                        help="R7 device profile to compare (repeatable)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    candidates = [(item.split("=", 1)[0], Path(item.split("=", 1)[1])) for item in args.candidate]
    weights = models(candidates)
    for path, _, digest, _ in weights.values():
        if sha256(path) != digest:
            raise ValueError(f"Weights changed: {path}")
    torch.set_num_threads(4)
    splits = compare(weights)
    write_json(args.output, {
        "purpose": PURPOSE, "confidence": CONFIDENCE, "same_class_iou": MATCH_IOU, "tile_size": TILE_SIZE,
        "one_to_one": True, "weights_sha256": {v: w[2] for v, w in weights.items()},
        "detection": {v: {**w[3], "tile_size": TILE_SIZE} for v, w in weights.items()},
        "reference_sha256": sha256(REFERENCE), "r7_split_freeze_sha256": sha256(ROOT / "split_freeze.json"),
        "confusion_matrix_labels": [*NAMES, "background"], "confusion_matrix_axes": ["reference", "predicted"],
        "deferred_class_ids": list(DEFERRED_CLASS_IDS), "splits": splits})
    print(args.output)


if __name__ == "__main__":
    main()
