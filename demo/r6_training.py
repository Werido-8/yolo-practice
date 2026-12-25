"""Prepare and verify local R6 data, and expand the R5 classification head."""

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".venv/ultralytics").resolve()))

import cv2
import numpy as np
import torch
import yaml
from ultralytics.models.yolo.detect import DetectionTrainer

from .catalog import CATALOG
from .catalog_real import ROOT, validate_boxes
from .core_classes_data import NAMES as R5_NAMES, reviewed_drawings
from .dataset import fit_labels, save_png, sha256, windows, yolo_labels
from .eval_core_classes import INTERNAL_VALIDATION_CONTEXT, REFERENCE, write_json

NAMES = [*R5_NAMES, "load_switch", "motor", "voltage_transformer", "reactor", "capacitor"]
TAGS = ["CB", "DS", "TR", "GEN", "ES", "SA", "FU", "CT", "LS", "M", "TV", "L", "C"]
MODEL_CLASS_IDS = (*range(len(R5_NAMES)), 10, 11, 12)
MODEL_NAMES = [NAMES[key] for key in MODEL_CLASS_IDS]
MODEL_ID = {key: i for i, key in enumerate(MODEL_CLASS_IDS)}
R5_WEIGHTS = Path("runs/core_classes_r5/weights/best.pt")
R5_SHA256 = "607b7e74f9a23771fc88322aab8867a93a3bc07166e8f89295172e84a0fc30ad"
CONFIG = Path("demo/r6_training_config.json")


def read_boxes(path, width, height):
    boxes = []
    for line in path.read_text(encoding="ascii").splitlines():
        category, cx, cy, w, h = line.split()
        cx, cy, w, h = map(float, (cx, cy, w, h))
        bounds = [(cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height]
        rounded = [round(value) for value in bounds]
        if int(category) == 8 or any(abs(a-b) > 0.002 for a, b in zip(bounds, rounded)):
            raise ValueError(f"Unexpected R6 class or non-native pixel coordinates in {path}")
        boxes.append((int(category), *rounded))
    validate_boxes(boxes, width, height, len(NAMES))
    return boxes


def read_original(root, row):
    image_path, label_path = (root / row[key] for key in ("image", "labels"))
    if sha256(image_path) != row["image_sha256"] or sha256(label_path) != row["labels_sha256"]:
        raise ValueError(f"R6 drawing or labels changed: {row['drawing_id']}")
    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    width, height = row["width"], row["height"]
    if image is None or image.shape[:2] != (height, width):
        raise ValueError(f"R6 drawing dimensions differ: {row['drawing_id']}")
    return image, read_boxes(label_path, width, height)


def r6_drawings(manifest_path, holdout_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    holdout_hash = sha256(holdout_path)
    if (holdout_path.with_suffix(".sha256").read_text(encoding="ascii").strip() != holdout_hash
            or manifest["holdout_freeze_sha256"] != holdout_hash):
        raise ValueError("R6 development holdout differs from its receipt or training manifest")
    if holdout["evaluation"] != {"confidence": 0.25, "same_class_iou": 0.5, "whole_image": True}:
        raise ValueError("R6 development holdout scoring differs from the established settings")
    if manifest["training_names"] != NAMES:
        raise ValueError("R6 data must keep the catalog ID order, including reserved ID 8")
    ids, digests = set(), set()
    families = set(holdout["families"])
    frozen = {row["drawing_id"]: (row["family"], row["sha256"], row["labels_sha256"])
              for row in holdout["cases"]}
    if not families or not frozen or len(frozen) != len(holdout["cases"]):
        raise ValueError("R6 requires a nonempty frozen source-family development split")
    drawings = []
    for row in manifest["drawings"]:
        name, family = row["drawing_id"], row["family"]
        if not name or not family or name in ids or row["image_sha256"] in digests:
            raise ValueError(f"Repeated or incomplete R6 drawing identity: {name}")
        ids.add(name)
        digests.add(row["image_sha256"])
        split = "val" if family in families else "train"
        disposition = "holdout_internal" if split == "val" else "train"
        if row["split"] != disposition:
            raise ValueError(f"R6 drawing belongs to the wrong source-family split: {name}")
        if split == "val" and frozen.get(name) != (family, row["image_sha256"], row["labels_sha256"]):
            raise ValueError(f"R6 drawing does not match the frozen holdout: {name}")
        image, boxes = read_original(manifest_path.parent, row)
        drawings.append((split, name, family, image, boxes))
    if ({row[1] for row in drawings if row[0] == "val"} != frozen.keys()
            or {row[2] for row in drawings if row[0] == "val"} != families):
        raise ValueError("Missing R6 frozen drawing(s) in the manifest")
    return drawings


def normalize_current_transformers(image, boxes):
    """Combine adjacent cores on one visibly continuous phase conductor."""
    ct = sorted((box for box in boxes if box[0] == 7), key=lambda box: box[2])
    if len(ct) < 2:
        return boxes, 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    options = {}
    for i, a in enumerate(ct):
        _, ax0, ay0, ax1, ay1 = a
        for b in ct[i+1:]:
            _, bx0, by0, bx1, by1 = b
            width, height = max(ax1-ax0, bx1-bx0), max(ay1-ay0, by1-by0)
            difference = (by0+by1-ay0-ay1)/2
            if not (0.75 * height <= difference <= 1.5 * height
                    and abs(ax0+ax1-bx0-bx1) <= 0.6 * width
                    and by0 >= ay1 - 0.15 * height):
                continue
            left = round(max(ax0, bx0) + 0.25 * min(ax1-ax0, bx1-bx0))
            right = round(min(ax1, bx1) - 0.25 * min(ax1-ax0, bx1-bx0))
            y0, y1 = (ay0+ay1)//2, (by0+by1)//2
            channel = ink[y0:y1+1, left:right+1]
            if channel.size and np.any(channel.all(axis=0)):
                options.setdefault(a, []).append(b)
                options.setdefault(b, []).append(a)
    combined, paired = [], set()
    for a, candidates in options.items():
        if len(candidates) != 1 or a in paired or len(options[candidates[0]]) != 1:
            continue
        b, = candidates
        combined.append((7, min(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4])))
        paired.update((a, b))
    return [box for box in boxes if box not in paired] + combined, len(combined)


def selected_tiles(image, boxes, ignored=(), *, include_tight_windows=False):
    height, width = image.shape[:2]
    if not boxes:
        return []
    boxes = list(map(tuple, boxes))
    minor = np.quantile([min(x1-x0, y1-y0) for _, x0, y0, x1, y1 in boxes], 0.25)
    size = min(1024, max(384, round(640 * float(minor) / 20 / 32) * 32))
    # The mapping is used only for coverage selection. Identical class/box
    # entries have already been rejected by the original label validator.
    remaining = set(boxes)
    candidates = []
    regions = [(0, 0, width, height)]
    for _, a, b, c, d in ignored:
        safe = []
        for x0, y0, x1, y1 in regions:
            if a >= x1 or c <= x0 or b >= y1 or d <= y0:
                safe.append((x0, y0, x1, y1))
            else:
                safe.extend(((x0, y0, min(a, x1), y1), (max(c, x0), y0, x1, y1),
                             (x0, y0, x1, min(b, y1)), (x0, max(d, y0), x1, y1)))
        regions = [region for region in dict.fromkeys(safe) if region[0] < region[2] and region[1] < region[3]]
    tiles = ((a+x0, b+y0, c+x0, d+y0) for x0, y0, x1, y1 in regions
             for a, b, c, d in windows(x1-x0, y1-y0, size, size // 4))
    for tile in tiles:
        fitted, members = fit_labels(tile, boxes)
        x0, y0, x1, y1 = fitted
        if members and not any(a < x1 and c > x0 and b < y1 and d > y0 for _, a, b, c, d in ignored):
            candidates.append((fitted, members))
    if include_tight_windows and ignored:
        covered = {box for _, members in candidates for box in members}
        for box in boxes:
            if box in covered:
                continue
            fitted, members = fit_labels(box[1:], boxes)
            x0, y0, x1, y1 = fitted
            if not any(a < x1 and c > x0 and b < y1 and d > y0 for _, a, b, c, d in ignored):
                candidates.append((fitted, members))
                covered.update(members)
    chosen = []
    while remaining:
        def coverage(tile):
            (x0, y0, x1, y1), members = tile
            gain = remaining.intersection(members)
            usable = sum(min(b[3]-b[1], b[4]-b[2]) * 640 / max(x1-x0, y1-y0) >= 12 for b in gain)
            return usable, len(gain), -max(x1-x0, y1-y0)

        tile, members = max(candidates, key=coverage, default=(None, []))
        if remaining.isdisjoint(members):
            raise ValueError("A labelled R6 device is missing from the tile plan")
        chosen.append((tile, members))
        remaining.difference_update(members)
    return chosen


def save_tile(work, index, split, name, family, image, tile, boxes):
    image_path = work / "images" / split / f"{name}.png"
    labels_path = work / "labels" / split / f"{name}.txt"
    x0, y0, x1, y1 = tile
    save_png(image_path, image[y0:y1, x0:x1])
    labels_path.write_text(yolo_labels([(MODEL_ID[key], *coords) for key, *coords in boxes], tile), encoding="ascii")
    counts = Counter(box[0] for box in boxes)
    index.append({"id": name, "split": split, "source_family": family, "window_px": tile,
                  "counts": dict(counts), "image_sha256": sha256(image_path), "labels_sha256": sha256(labels_path)})


def balance_tiles(work, index):
    train = [row for row in index if row["split"] == "train"]
    counts = Counter()
    for row in train:
        counts.update(row["counts"])
    rare = [key for key, count in counts.items() if count < counts.total() / (2 * len(counts))]
    per_family = Counter()
    # Repeat real, labelled context once at most. Prefer a rare object in a
    # less-repeated family and cap additional tiles at a quarter of the epoch.
    for _ in range(len(train) // 4):
        if not rare or not train:
            break
        row = max(train, key=lambda item: (sum(key in item["counts"] for key in rare),
                                           -per_family[item["source_family"]]))
        if not any(key in row["counts"] for key in rare):
            break
        train.remove(row)
        per_family[row["source_family"]] += 1
        duplicate = {**row, "id": row["id"] + "_repeat", "repeated_from": row["id"]}
        for directory, ext in (("images", "png"), ("labels", "txt")):
            parent = work / directory / "train"
            shutil.copyfile(parent / f'{row["id"]}.{ext}', parent / f'{duplicate["id"]}.{ext}')
        index.append(duplicate)
    return per_family.total()


def prepare(manifest, holdout, output, legacy=ROOT):
    if output.exists():
        raise FileExistsError(output)
    with CATALOG.open(encoding="utf-8-sig", newline="") as file:
        catalog = {int(row["class_id"]): row["class_name"] for row in csv.DictReader(file)}
    # Later rounds append catalog IDs; R6 keeps its own 13-class prefix.
    if [catalog.get(i) for i in range(len(NAMES))] != NAMES:
        raise ValueError("R6 class IDs differ from the symbol catalog")
    drawings = r6_drawings(manifest, holdout)
    old, frozen, _, _ = reviewed_drawings(legacy)
    old_families = {row["family"] for row, _, _ in old}
    new_families = {family for split, _, family, _, _ in drawings if split == "val"}
    if old_families & new_families:
        raise ValueError("An R6 development family is present in the legacy training data")
    ct_merges = {}
    normalized = []
    for split, name, family, image, boxes in drawings:
        if split == "train":
            boxes, merged = normalize_current_transformers(image, boxes)
            if merged:
                ct_merges[name] = merged
        normalized.append(("development" if split == "val" else split, name, family, image, boxes))
    normalized += [("train", row["drawing_id"], row["family"], image, boxes) for row, image, boxes in old]
    families_by_case = INTERNAL_VALIDATION_CONTEXT["by_case"]
    normalized += [("selection", name, families_by_case[name]["family"], image, boxes)
                   for split, name, image, boxes in frozen if split == "internal_val"]
    splits = ("train", "selection", "development")
    if {split for split, _, _, _, boxes in normalized if boxes} != set(splits):
        raise ValueError("R6 needs labelled training, checkpoint-selection and development drawings")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        work = Path(staging) / output.name
        for directory in ("images", "labels"):
            for split in splits:
                (work / directory / split).mkdir(parents=True)
        index = []
        for split, name, family, image, boxes in normalized:
            active = [box for box in boxes if box[0] in MODEL_ID]
            ignored = [box for box in boxes if box[0] not in MODEL_ID] if split == "train" else []
            for i, (tile, members) in enumerate(selected_tiles(image, active, ignored)):
                save_tile(work, index, split, f"{name}_{i:03}", family, image, tile, members)
        if len({row["id"] for row in index}) != len(index):
            raise ValueError("R6 tile IDs must be unique")
        repeats = balance_tiles(work, index)
        (work / "tiles.jsonl").write_text("".join(json.dumps(row) + "\n" for row in index), encoding="utf-8")
        config = {"path": output.resolve().as_posix(), "train": "images/train", "val": "images/selection",
                  "test": "images/development", "names": dict(enumerate(MODEL_NAMES))}
        (work / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        counts = {split: Counter(box[0] for found, _, _, _, boxes in normalized if found == split
                                 for box in boxes if box[0] in MODEL_ID) for split in splits}
        write_json(work / "dataset_summary.json", {
            "manifest_sha256": sha256(manifest), "development_holdout_sha256": sha256(holdout),
            "legacy_manifest_sha256": sha256(legacy / "manifest.json"), "reference_sha256": sha256(REFERENCE),
            "data_sha256": sha256(work / "data.yaml"), "tile_index_sha256": sha256(work / "tiles.jsonl"),
            "tiles": dict(Counter(row["split"] for row in index)), "train_repeat_tiles": repeats,
            "original_instances": counts, "development_families": sorted(new_families),
            "selection_drawings": sorted(families_by_case), "model_class_ids": MODEL_CLASS_IDS,
            "ct_core_merges": ct_merges,
            "excluded_motor_instances": sum(box[0] == 9 for split, *_, boxes in normalized
                                            if split == "train" for box in boxes),
        })
        work.rename(output)


def validate_prepared(dataset):
    summary = json.loads((dataset / "dataset_summary.json").read_text(encoding="utf-8"))
    index = dataset / "tiles.jsonl"
    yaml_path = dataset / "data.yaml"
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if (sha256(REFERENCE) != summary["reference_sha256"] or sha256(index) != summary["tile_index_sha256"]
            or sha256(yaml_path) != summary["data_sha256"] or config["names"] != dict(enumerate(MODEL_NAMES))
            or Path(config["path"]).resolve() != dataset.resolve()
            or (config["train"], config["val"], config["test"])
            != ("images/train", "images/selection", "images/development")):
        raise ValueError("Prepared R6 dataset has changed or has unexpected names")
    files = set()
    for line in index.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["source_family"] in summary["development_families"]:
            expected_split = "development"
        elif row["id"].rsplit("_", 1)[0] in summary["selection_drawings"]:
            expected_split = "selection"
        else:
            expected_split = "train"
        if row["split"] != expected_split or (expected_split != "train" and "repeated_from" in row):
            raise ValueError("R6 source-family split or repeat disposition changed")
        for kind, ext, digest in (("images", "png", "image_sha256"), ("labels", "txt", "labels_sha256")):
            path = dataset / kind / row["split"] / f'{row["id"]}.{ext}'
            if path in files or sha256(path) != row[digest]:
                raise ValueError(f"Missing, repeated or changed prepared R6 file: {path}")
            files.add(path)
    found = {path for kind in ("images", "labels") for path in (dataset / kind).rglob("*")
             if path.is_file() and path.suffix != ".cache"}
    if files != found:
        raise ValueError("Files in the R6 tile tree differ from its index")
    return summary


class R6Trainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        if weights is None or list(weights.names.values()) != R5_NAMES or model.model[-1].nc != len(MODEL_NAMES):
            raise ValueError("R6 must initialize its expanded head from the ordered R5 model")
        with torch.no_grad():
            for old, new in zip(weights.model[-1].cv3, model.model[-1].cv3, strict=True):
                source, target = old[-1], new[-1]
                count = len(R5_NAMES)
                target.weight[:count].copy_(source.weight)
                target.bias[:count].copy_(source.bias)
        return model


def validation_metrics(metrics):
    box = metrics.box
    scores = {int(key): (float(box.p[i]), float(box.r[i]), float(box.ap50[i]))
              for i, key in enumerate(box.ap_class_index)}
    report = {}
    for i, name in enumerate(MODEL_NAMES):
        count = int(metrics.nt_per_class[i])
        values = scores.get(i, (0.0, 0.0, 0.0) if count else (None, None, None))
        report[name] = {"instances": count, **dict(zip(("precision", "recall", "ap50"), values))}
    return {name: report.get(name, {"instances": 0, "precision": None, "recall": None, "ap50": None})
            for name in NAMES}


def inference_tile_size(dataset):
    """Source window whose resize to the training input matches the median training scale."""
    sizes = []
    for line in (dataset / "tiles.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["split"] == "train" and "repeated_from" not in row:
            x0, y0, x1, y1 = row["window_px"]
            sizes.append(max(x1-x0, y1-y0))
    if not sizes:
        raise ValueError("The R6 dataset has no training tiles")
    return round(float(np.median(sizes)) / 32) * 32


def write_profile(path, weights, digest, metrics, imgsz, tile_size=None):
    classes = []
    for i, (name, tag) in enumerate(zip(NAMES, TAGS, strict=True)):
        status = "experimental" if i < 5 or (i in MODEL_ID and metrics[name]["ap50"]) else "unlearned"
        classes.append({"id": i, "name": name, "tag": tag, "status": status})
    detection = {"imgsz": imgsz} if tile_size is None else {"imgsz": imgsz, "tile_size": tile_size}
    write_json(path, {"weights": weights.as_posix(), "weights_sha256": digest, "classes": classes,
                      "model_class_ids": MODEL_CLASS_IDS, "detection": detection,
                      "status": "experimental_opt_in"})


def rewrite_profile(run, dataset):
    """Rebuild a completed run's profile with training-scale inference tiles."""
    provenance = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    best = run / "weights/best.pt"
    if provenance.get("status") != "completed" or sha256(best) != provenance["best_sha256"]:
        raise ValueError("Only a completed run with its recorded checkpoint can be profiled")
    if sha256(dataset / "tiles.jsonl") != provenance["tile_index_sha256"]:
        raise ValueError("The profile must use the dataset the run was trained on")
    path = run / "device_profile.json"
    path.unlink(missing_ok=True)
    write_profile(path, best, provenance["best_sha256"], provenance["best_validation_by_class"],
                  provenance["options"]["imgsz"], inference_tile_size(dataset))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile-run", type=Path, help="Rewrite a completed run's device profile")
    parser.add_argument("--dataset", type=Path, help="Prepared R6 dataset used by --profile-run")
    args = parser.parse_args()
    if args.profile_run:
        if not args.dataset:
            parser.error("--profile-run requires --dataset")
        print(rewrite_profile(args.profile_run, args.dataset))
        return
    if not (args.manifest and args.holdout and args.output):
        parser.error("dataset preparation requires --manifest, --holdout and --output")
    prepare(args.manifest, args.holdout, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
