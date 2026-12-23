"""Prepare and verify local R7 data, align the synthetic thermal pack, and expand the R6 head.

R7 keeps the R6 rule set (896 px inference tiles, whole-image one-to-one scoring) and adds three
experimental classes: load switch (8), motor (9) and contactor (15). Earth (13), resistor (14),
cable termination (16) and outgoing feeder end (17) stay deferred; their reference boxes are kept
in the annotations and dropped from training.
"""

import argparse
import csv
import json
import os
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".venv/ultralytics").resolve()))

import cv2
import numpy as np
import torch
import yaml
from ultralytics.models.yolo.detect import DetectionTrainer

from . import r6_training as r6
from .catalog_real import ROOT as R5_ROOT
from .core_classes_data import reviewed_drawings
from .dataset import save_png, sha256, windows, yolo_labels
from .eval_core_classes import INTERNAL_VALIDATION_CONTEXT, REFERENCE, write_json
from .r7_data import ROOT, class_names, parse_annotations, verify_receipt

NAMES = [*r6.NAMES, "earth", "resistor", "contactor", "cable_termination", "outgoing_feeder_end"]
TAGS = [*r6.TAGS, "E", "R", "KM", "CH", "OUT"]
NEW_CLASS_IDS = (8, 9, 15)
DEFERRED_CLASS_IDS = (13, 14, 16, 17)
MODEL_CLASS_IDS = tuple(sorted((*r6.MODEL_CLASS_IDS, *NEW_CLASS_IDS)))
MODEL_NAMES = [NAMES[key] for key in MODEL_CLASS_IDS]
MODEL_ID = {key: i for i, key in enumerate(MODEL_CLASS_IDS)}
R6_WEIGHTS = Path("runs/core_classes_r6/weights/best.pt")
R6_SHA256 = "f842154e61b60dd69a786fcff68dc267e43c46d8db401b5f92c5ef1380a57d71"
R6_MANIFEST = Path("data/original_labels/r6/manifest.json")
R6_HOLDOUT = Path("data/original_labels/r6/holdout_freeze.json")
CONFIG = Path("demo/r7_training_config.json")
SYNTHETIC = Path("DOCS/电气图/火电厂电气设备_YOLO训练素材包")
SYNTHETIC_FAMILY = "SYNTHETIC_THERMAL_PACK"
# The pack's own IDs differ from ours; map them by English name only.
SYNTHETIC_NAME_MAP = {
    "breaker": "circuit_breaker", "disconnector": "disconnector", "transformer": "transformer",
    "generator": "generator", "earthing_switch": "earthing_switch", "fuse": "fuse",
    "current_transformer": "current_transformer", "capacitor": "capacitor",
    "surge_arrester": "surge_arrester", "voltage_transformer": "voltage_transformer",
    "reactor": "reactor", "motor": "motor", "load_break_switch": "load_switch", "ground": "earth",
    "resistor": "resistor", "contactor": "contactor", "cable_termination": "cable_termination",
    "outgoing_terminal": "outgoing_feeder_end",
}
# Synthetic boxes per class are capped at this share of the real training boxes of that class.
SYNTHETIC_SHARE = 0.25
SPLITS = ("train", "selection", "development")
# Label-free hard-negative windows per fully labelled R7 training drawing (rotated text, tables, wiring).
BACKGROUND_PER_DRAWING = 2


def check_catalog():
    if class_names() != NAMES:
        raise ValueError("R7 class IDs differ from the symbol catalog")


# ---------------------------------------------------------------- synthetic alignment
def read_yolo(path, width, height):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        category, cx, cy, w, h = line.split()
        cx, cy, w, h = map(float, (cx, cy, w, h))
        boxes.append((int(category), round((cx-w/2)*width), round((cy-h/2)*height),
                      round((cx+w/2)*width), round((cy+h/2)*height)))
    return boxes


def trim_leads(ink, box, width=4, run=3):
    """Drop straight lead stubs entering a box along one axis, then tighten to ink.

    A stub is at least `run` consecutive thin lines on one axis; a diagonal blade never forms one.
    """
    x0, y0, x1, y1 = box

    def trim(rows):
        blank, lead, axis = 0, 0, None
        for row in rows:
            cols = np.nonzero(row)[0]
            if not len(cols):
                if lead:
                    break
                blank += 1
                continue
            centre = (cols.min() + cols.max()) / 2
            if cols.max() - cols.min() >= width or (axis is not None and abs(centre - axis) > 0.5):
                break
            axis = centre if axis is None else axis
            lead += 1
        return blank + lead if lead >= run else blank

    for _ in range(2):
        patch = ink[y0:y1, x0:x1]
        if patch.size == 0:
            break
        top, bottom = trim(patch), trim(patch[::-1])
        if top + bottom < patch.shape[0] - 4:
            y0, y1 = y0 + top, y1 - bottom
        patch = ink[y0:y1, x0:x1]
        left, right = trim(patch.T), trim(patch.T[::-1])
        if left + right < patch.shape[1] - 4:
            x0, x1 = x0 + left, x1 - right
    patch = ink[y0:y1, x0:x1]
    ys, xs = np.nonzero(patch)
    if len(xs):
        x0, y0, x1, y1 = x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1
    return int(x0), int(y0), int(x1), int(y1)


def align_synthetic(image, pack_boxes, pack_names):
    """Map pack IDs by name and apply our box convention.

    Returns (aligned boxes, ignored boxes, change log). Our arrester box includes its own earth
    mark; every pack arrester either has no earth or reaches it through a lead, so arresters are
    kept out of training as nonconforming and their regions are avoided by the tile plan.
    """
    ink = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 160
    ids = {name: i for i, name in enumerate(NAMES)}
    aligned, ignored, changes = [], [], Counter()
    for c, a, b, cc, d in pack_boxes:
        key = ids[SYNTHETIC_NAME_MAP[pack_names[c]]]
        if key in DEFERRED_CLASS_IDS:
            changes[f"dropped_deferred_{NAMES[key]}"] += 1
        elif key == ids["surge_arrester"]:
            ignored.append((key, a, b, cc, d))
            changes["masked_nonconforming_surge_arrester"] += 1
        else:
            new = trim_leads(ink, (a, b, cc, d))
            if new != (a, b, cc, d):
                changes["leads_trimmed_or_tightened"] += 1
            aligned.append((key, *new))
    return aligned, ignored, changes


def synthetic_drawings(pack=SYNTHETIC):
    with (pack / "class_mapping.csv").open(encoding="utf-8-sig", newline="") as file:
        pack_names = {int(row["suggested_visual_id"]): row["visual_name"] for row in csv.DictReader(file)
                      if row["status"] == "visual_candidate"}
    if sorted(pack_names) != list(range(18)) or set(pack_names.values()) != set(SYNTHETIC_NAME_MAP):
        raise ValueError("The synthetic pack's class list differs from the reviewed mapping")
    drawings, changes, before = [], Counter(), Counter()
    for path in sorted((pack / "images" / "train").glob("*.png")):
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        boxes = read_yolo(pack / "labels" / "train" / f"{path.stem}.txt", w, h)
        before.update(SYNTHETIC_NAME_MAP[pack_names[c]] for c, *_ in boxes)
        aligned, ignored, log = align_synthetic(image, boxes, pack_names)
        changes.update(log)
        drawings.append((path.stem, image, aligned, ignored, sha256(path)))
    return drawings, {"pack_boxes_by_class": dict(sorted(before.items())), "changes": dict(sorted(changes.items()))}


# ---------------------------------------------------------------- drawings
def r7_manifest(root=ROOT):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["training_names"] != NAMES:
        raise ValueError("R7 manifest names differ from the R7 class list")
    freeze = root / "split_freeze.json"
    if manifest["split_freeze_sha256"] != verify_receipt(freeze):
        raise ValueError("R7 manifest was not built against the frozen selection and holdout labels")
    frozen = {case["drawing_id"]: case for case in json.loads(freeze.read_text(encoding="utf-8"))["cases"]}
    drawings = {}
    for row in manifest["drawings"]:
        image_path, label_path = root / row["image"], root / row["labels"]
        if sha256(image_path) != row["image_sha256"] or sha256(label_path) != row["labels_sha256"]:
            raise ValueError(f"R7 drawing or labels changed: {row['drawing_id']}")
        if row["split"] in {"selection", "selection_same_family", "holdout_r7"}:
            case = frozen.get(row["drawing_id"])
            if not case or case["labels_sha256"] != row["labels_sha256"]:
                raise ValueError(f"R7 drawing does not match the frozen split: {row['drawing_id']}")
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        boxes = read_yolo(label_path, row["width"], row["height"])
        drawings[row["drawing_id"]] = (row, image, boxes)
    return manifest, drawings


def legacy_additions(root=ROOT):
    spec = json.loads((root / "annotations.json").read_text(encoding="utf-8"))
    return spec.get("legacy_r5_additions", {})


def collect(root=ROOT, legacy_same_family_selection=False):
    """All real drawings as (split, name, family, image, boxes, origin)."""
    check_catalog()
    _, r7 = r7_manifest(root)
    out, seen = [], set()
    additions = legacy_additions(root)
    old, frozen, _, _ = reviewed_drawings(R5_ROOT)
    for row, image, boxes in old:
        extra = additions.get(row["drawing_id"], [])
        if extra:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            extra = parse_annotations({row["drawing_id"]: {"boxes": extra}}, {row["drawing_id"]: gray},
                                      len(NAMES))[row["drawing_id"]]
        out.append(("train", row["drawing_id"], row["family"], image, [*boxes, *extra], "r5"))
    families = INTERNAL_VALIDATION_CONTEXT["by_case"]
    out += [("selection", name, families[name]["family"], image, boxes, "r5_frozen")
            for split, name, image, boxes in frozen if split == "internal_val"]
    for split, name, family, image, boxes in r6.r6_drawings(R6_MANIFEST, R6_HOLDOUT):
        if split == "val":
            out.append(("development", name, family, image, boxes, "r6_holdout"))
        else:
            if name in r7:
                boxes = r7[name][2]
            boxes, _ = r6.normalize_current_transformers(image, boxes)
            out.append(("train", name, family, image, boxes, "r6" if name not in r7 else "r6_r7_relabel"))
        seen.add(name)
    split_of = {"train": "train", "selection": "selection", "selection_same_family": "selection",
                "holdout_r7": "development"}
    for name, (row, image, boxes) in r7.items():
        if name in seen:
            continue
        out.append((split_of[row["split"]], name, row["family"], image, boxes, "r7_" + row["split"]))
    names = [item[1] for item in out]
    if len(names) != len(set(names)):
        raise ValueError("A drawing appears in more than one R7 source")
    check_family_splits(out, legacy_same_family_selection)
    return out


def check_family_splits(drawings, legacy_same_family_selection=False):
    """Development and checkpoint-selection families must not occur in training.

    drawings: (split, name, family, ...) tuples. The legacy flag reproduces the frozen R7 build only, whose
    selection set also held same-family pages (MNS-E, SFG, P57/P59); then only the independent R7 selection
    subset is checked, as R7 did.
    """
    train = {item[2] for item in drawings if item[0] == "train"}
    overlap = sorted({item[2] for item in drawings if item[0] == "development"} & train)
    if overlap:
        raise ValueError(f"Development families also occur in training: {', '.join(overlap)}")
    selection = [item for item in drawings if item[0] == "selection"]
    if legacy_same_family_selection:
        selection = [item for item in selection if item[5] == "r7_selection"]
    overlap = sorted({item[2] for item in selection} & train)
    if overlap:
        raise ValueError(f"Checkpoint-selection families also occur in training: {', '.join(overlap)}. "
                         "Selection must be family-disjoint; --legacy-r7-selection only reproduces the frozen R7 build")


def cap_synthetic(tiles, real_counts, share=SYNTHETIC_SHARE, seed=42):
    """Keep whole synthetic tiles in a fixed shuffled order while every class stays under its cap."""
    caps = {key: int(share * real_counts.get(key, 0)) for key in MODEL_CLASS_IDS}
    kept, used = [], Counter()
    order = list(range(len(tiles)))
    random.Random(seed).shuffle(order)
    for i in order:
        counts = Counter(box[0] for box in tiles[i][3])
        if counts and all(used[key] + n <= caps[key] for key, n in counts.items()):
            kept.append(tiles[i])
            used.update(counts)
    return sorted(kept, key=lambda item: item[0]), dict(sorted(used.items())), caps


def background_tiles(image, boxes, count=BACKGROUND_PER_DRAWING, min_ink=0.03):
    """Ink-rich windows (text, tables, wiring) that touch no labelled box, at the drawing's tile scale."""
    if not boxes:
        return []
    height, width = image.shape[:2]
    minor = np.quantile([min(x1-x0, y1-y0) for _, x0, y0, x1, y1 in boxes], 0.25)
    size = min(1024, max(384, round(640 * float(minor) / 20 / 32) * 32))
    ink = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 160
    candidates = []
    for x0, y0, x1, y1 in windows(width, height, size, size // 2):
        if any(a < x1 and c > x0 and b < y1 and d > y0 for _, a, b, c, d in boxes):
            continue
        share = float(ink[y0:y1, x0:x1].mean())
        if share >= min_ink:
            candidates.append((share, (x0, y0, x1, y1)))
    chosen = []
    for _, (x0, y0, x1, y1) in sorted(candidates, reverse=True):
        if all(min(x1, c) <= max(x0, a) or min(y1, d) <= max(y0, b) for a, b, c, d in chosen):
            chosen.append((x0, y0, x1, y1))
        if len(chosen) == count:
            break
    return chosen


def exhaustive_drawings(root=ROOT):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return {row["drawing_id"] for row in manifest["drawings"]
            if row["split"] == "train" and row["exhaustive_classes"] == "all_enabled"}


def prepare(output, synthetic=False, background=True, root=ROOT, legacy_same_family_selection=False):
    if output.exists():
        raise FileExistsError(output)
    drawings = collect(root, legacy_same_family_selection)
    complete = exhaustive_drawings(root) if background else set()
    plan, real = [], {split: Counter() for split in SPLITS}
    for split, name, family, image, boxes, origin in drawings:
        active = [tuple(box) for box in boxes if box[0] in MODEL_ID]
        real[split].update(box[0] for box in active)
        for i, (tile, members) in enumerate(r6.selected_tiles(image, active)):
            plan.append((split, f"{name}_{i:03}", family, image, tile, members, origin))
        if split == "train" and name in complete:
            # Every box, deferred classes included, is avoided, so no unlabelled device enters as background.
            for i, tile in enumerate(background_tiles(image, [tuple(box) for box in boxes])):
                plan.append((split, f"{name}_bg{i}", family, image, tile, [], "background"))
    synthetic_summary = None
    if synthetic:
        pack, alignment = synthetic_drawings()
        candidates = []
        for name, image, boxes, ignored, _ in pack:
            for i, (tile, members) in enumerate(r6.selected_tiles(image, boxes, ignored)):
                candidates.append((f"syn_{name}_{i:03}", image, tile, members))
        kept, used, caps = cap_synthetic(candidates, real["train"])
        plan += [("train", n, SYNTHETIC_FAMILY, img, t, m, "synthetic") for n, img, t, m in kept]
        synthetic_summary = {**alignment, "share_cap": SYNTHETIC_SHARE,
                             "caps": {NAMES[k]: v for k, v in caps.items()},
                             "used_boxes": {NAMES[k]: v for k, v in used.items()},
                             "candidate_tiles": len(candidates), "kept_tiles": len(kept)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        work = Path(staging) / output.name
        for directory in ("images", "labels"):
            for split in SPLITS:
                (work / directory / split).mkdir(parents=True)
        index = []
        for split, name, family, image, tile, members, origin in plan:
            save_tile(work, index, split, name, family, image, tile, members, origin)
        if len({row["id"] for row in index}) != len(index):
            raise ValueError("R7 tile IDs must be unique")
        repeats = balance_real(work, index)
        (work / "tiles.jsonl").write_text("".join(json.dumps(row) + "\n" for row in index), encoding="utf-8")
        config = {"path": output.resolve().as_posix(), "train": "images/train", "val": "images/selection",
                  "test": "images/development", "names": dict(enumerate(MODEL_NAMES))}
        (work / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        families = {split: sorted({d[2] for d in drawings if d[0] == split}) for split in SPLITS}
        write_json(work / "dataset_summary.json", {
            "r7_manifest_sha256": sha256(root / "manifest.json"),
            "r7_split_freeze_sha256": sha256(root / "split_freeze.json"),
            "r6_manifest_sha256": sha256(R6_MANIFEST), "r6_holdout_sha256": sha256(R6_HOLDOUT),
            "legacy_manifest_sha256": sha256(R5_ROOT / "manifest.json"), "reference_sha256": sha256(REFERENCE),
            "data_sha256": sha256(work / "data.yaml"), "tile_index_sha256": sha256(work / "tiles.jsonl"),
            "tiles": dict(Counter(row["split"] for row in index)),
            "synthetic_tiles": sum(row["origin"] == "synthetic" for row in index),
            "background_tiles": sum(row["origin"] == "background" for row in index),
            "train_repeat_tiles": repeats,
            "real_instances": {split: {NAMES[k]: v for k, v in sorted(c.items())} for split, c in real.items()},
            "families": families, "model_class_ids": MODEL_CLASS_IDS,
            "deferred_class_ids": DEFERRED_CLASS_IDS, "synthetic": synthetic_summary,
            "drawings": [{"split": d[0], "drawing_id": d[1], "family": d[2], "origin": d[5]} for d in drawings],
        })
        work.rename(output)
    return output


def save_tile(work, index, split, name, family, image, tile, boxes, origin):
    image_path = work / "images" / split / f"{name}.png"
    labels_path = work / "labels" / split / f"{name}.txt"
    x0, y0, x1, y1 = tile
    save_png(image_path, image[y0:y1, x0:x1])
    labels_path.write_text(yolo_labels([(MODEL_ID[key], *coords) for key, *coords in boxes], tile), encoding="ascii")
    index.append({"id": name, "split": split, "source_family": family, "origin": origin, "window_px": list(tile),
                  "counts": {str(k): v for k, v in Counter(box[0] for box in boxes).items()},
                  "image_sha256": sha256(image_path), "labels_sha256": sha256(labels_path)})


def balance_real(work, index):
    """R6 repeat rule on labelled real training tiles only; synthetic and background tiles are never repeated."""
    real = [row for row in index if row["origin"] not in {"synthetic", "background"}]
    count = len(real)
    repeated = r6.balance_tiles(work, real)
    index.extend(real[count:])
    return repeated


def validate_prepared(dataset):
    summary = json.loads((dataset / "dataset_summary.json").read_text(encoding="utf-8"))
    index = dataset / "tiles.jsonl"
    yaml_path = dataset / "data.yaml"
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if (sha256(index) != summary["tile_index_sha256"] or sha256(yaml_path) != summary["data_sha256"]
            or config["names"] != dict(enumerate(MODEL_NAMES)) or Path(config["path"]).resolve() != dataset.resolve()
            or sha256(ROOT / "split_freeze.json") != summary["r7_split_freeze_sha256"]):
        raise ValueError("Prepared R7 dataset has changed or has unexpected names")
    splits = {d["drawing_id"]: d["split"] for d in summary["drawings"]}
    files = set()
    for line in index.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        source = row.get("repeated_from", row["id"]).rsplit("_", 1)[0]
        expected = "train" if row["origin"] == "synthetic" else splits.get(source)
        if row["split"] != expected or (expected != "train" and "repeated_from" in row):
            raise ValueError(f"R7 tile split changed: {row['id']}")
        for kind, ext, digest in (("images", "png", "image_sha256"), ("labels", "txt", "labels_sha256")):
            path = dataset / kind / row["split"] / f'{row["id"]}.{ext}'
            if path in files or sha256(path) != row[digest]:
                raise ValueError(f"Missing, repeated or changed prepared R7 file: {path}")
            files.add(path)
    found = {path for kind in ("images", "labels") for path in (dataset / kind).rglob("*")
             if path.is_file() and path.suffix != ".cache"}
    if files != found:
        raise ValueError("Files in the R7 tile tree differ from its index")
    return summary


class R7Trainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        if (weights is None or list(weights.names.values()) != r6.MODEL_NAMES
                or model.model[-1].nc != len(MODEL_NAMES)):
            raise ValueError("R7 must initialize its expanded head from the ordered R6 model")
        with torch.no_grad():
            for old, new in zip(weights.model[-1].cv3, model.model[-1].cv3, strict=True):
                source, target = old[-1], new[-1]
                for i, key in enumerate(r6.MODEL_CLASS_IDS):
                    target.weight[MODEL_ID[key]].copy_(source.weight[i])
                    target.bias[MODEL_ID[key]].copy_(source.bias[i])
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
    """Median non-repeated real training window, rounded to 32 (the R6 896 rule)."""
    sizes = []
    for line in (dataset / "tiles.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["split"] == "train" and "repeated_from" not in row and row["origin"] not in {"synthetic", "background"}:
            x0, y0, x1, y1 = row["window_px"]
            sizes.append(max(x1-x0, y1-y0))
    return round(float(np.median(sizes)) / 32) * 32


def write_profile(path, weights, digest, metrics, imgsz, tile_size):
    """Old R6 classes stay experimental; a new class is experimental only with checkpoint-selection AP50 > 0."""
    classes = []
    for i, (name, tag) in enumerate(zip(NAMES, TAGS, strict=True)):
        learned = i in MODEL_ID and (i not in NEW_CLASS_IDS or bool(metrics[name]["ap50"]))
        classes.append({"id": i, "name": name, "tag": tag, "status": "experimental" if learned else "unlearned"})
    write_json(path, {"weights": weights.as_posix(), "weights_sha256": digest, "classes": classes,
                      "model_class_ids": list(MODEL_CLASS_IDS),
                      "detection": {"imgsz": imgsz, "tile_size": tile_size},
                      "status": "experimental_opt_in"})


def rewrite_profile(run, dataset):
    """Rebuild a completed run's profile from its checkpoint-selection metrics."""
    provenance = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    best = run / "weights/best.pt"
    if provenance.get("status") != "completed" or sha256(best) != provenance["best_sha256"]:
        raise ValueError("Only a completed run with its recorded checkpoint can be profiled")
    if sha256(dataset / "tiles.jsonl") != provenance["tile_index_sha256"]:
        raise ValueError("The profile must use the dataset the run was trained on")
    path = run / "device_profile.json"
    path.unlink(missing_ok=True)
    write_profile(path, best, provenance["best_sha256"], provenance["best_selection_by_class"],
                  provenance["options"]["imgsz"], inference_tile_size(dataset))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile-run", type=Path, help="Rewrite a completed run's device profile")
    parser.add_argument("--dataset", type=Path, help="Prepared R7 dataset used by --profile-run")
    parser.add_argument("--synthetic", action="store_true", help="Mix the capped, aligned synthetic pack")
    parser.add_argument("--no-background", action="store_true", help="Omit label-free hard-negative tiles")
    parser.add_argument("--legacy-r7-selection", action="store_true",
                        help="Legacy: reproduce the frozen R7 build, whose selection set held same-family pages. "
                             "New rounds must use a family-disjoint selection set")
    args = parser.parse_args()
    if args.profile_run:
        if not args.dataset:
            parser.error("--profile-run requires --dataset")
        print(rewrite_profile(args.profile_run, args.dataset))
        return
    if not args.output:
        parser.error("dataset preparation requires --output")
    print(prepare(args.output, synthetic=args.synthetic, background=not args.no_background,
                  legacy_same_family_selection=args.legacy_r7_selection))


if __name__ == "__main__":
    main()
