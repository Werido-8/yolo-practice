"""Verify reviewed originals against the frozen pages and prepare local R5 tiles."""

import argparse
import csv
import json
import shutil
from collections import Counter
from hashlib import sha256 as bytes_sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pymupdf
import yaml

from .catalog import load_catalog, training_names
from .catalog_real import PROTECTED, ROOT, image_view, perceptual_hash, validate_boxes
from .dataset import COMPILATION, embedded, fit_labels, save_png, sha256, windows, yolo_labels
from .device_classes import DEVICE_CLASS_NAMES, TEXTBOOK_SHA256
from .eval_core_classes import REFERENCE, frozen_pages, write_json
from .synthetic_scenes import TRAIN_SEED, TRAIN_TEMPLATES

WORKSPACE = Path("runs/core_classes_data")
SYNTHETIC_TRAIN = Path("runs/core_classes_synthetic/train")
NAMES = [*DEVICE_CLASS_NAMES, "fuse", "current_transformer"]


def read_boxes(path, width, height):
    boxes = []
    for line in path.read_text(encoding="ascii").splitlines():
        category, *values = line.split()
        cx, cy, w, h = map(float, values)
        bounds = [(cx - w / 2) * width, (cy - h / 2) * height,
                  (cx + w / 2) * width, (cy + h / 2) * height]
        rounded = [round(value) for value in bounds]
        if any(abs(pixel - value) > 0.001 for pixel, value in zip(rounded, bounds)):
            raise ValueError(f"Label does not match the native pixel grid: {path}")
        boxes.append((int(category), *rounded))
    validate_boxes(boxes, width, height, len(NAMES))
    return boxes


def reviewed_drawings(root):
    manifest_path = root / "manifest.json"
    groups_path = root / "source_groups.csv"
    review_path = root / "review.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["training_names"] != NAMES or training_names(load_catalog()) != NAMES:
        raise ValueError("The catalog and reviewed drawings must have the expected ordered class IDs")
    if sha256(groups_path) != manifest["source_groups_sha256"] or sha256(review_path) != manifest["review_sha256"]:
        raise ValueError("Review files differ from the real drawing manifest")
    with groups_path.open(encoding="utf-8", newline="") as file:
        groups = list(csv.DictReader(file))
    protected = {int(row["page"]): row["family"] for row in groups
                 if row["disposition"] == "exclude_protected"}
    train_groups = {int(row["page"]): row["family"] for row in groups if row["disposition"] == "train_native"}
    pages = [row["page"] for row in manifest["drawings"]]
    if (not PROTECTED <= protected.keys() or len(pages) != len(set(pages)) or set(pages) != train_groups.keys()
            or set(pages) & protected.keys() or set(train_groups.values()) & set(protected.values())):
        raise ValueError("Training drawings overlap protected pages or families, or disagree with the reviewed groups")
    if sha256(COMPILATION) != TEXTBOOK_SHA256:
        raise ValueError("Textbook source differs from the frozen compilation")

    frozen = list(frozen_pages(REFERENCE))
    views = {int(case_id[1:]): cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
             for _, case_id, image, _ in frozen}
    known_rasters = {bytes_sha256(image.tobytes()).hexdigest() for _, _, image, _ in frozen}
    review = json.loads(review_path.read_text(encoding="utf-8"))
    drawings, distances = [], {}
    with pymupdf.open(COMPILATION) as pdf:
        for page in protected.keys() - views.keys():
            views[page] = image_view(pdf, page, review["review_xrefs"].get(str(page)))
        protected_hashes = {page: int(perceptual_hash(gray), 16) for page, gray in sorted(views.items())}
        for row in manifest["drawings"]:
            page = row["page"]
            if (row["drawing_id"] != f"p{page:03}" or row["source"] != COMPILATION or row["split"] != "train"
                    or row["source_sha256"] != TEXTBOOK_SHA256 or row["family"] != train_groups[page]):
                raise ValueError(f"Drawing P{page} differs from its reviewed source metadata")
            path, labels = root / row["image"], root / row["labels"]
            if sha256(path) != row["image_sha256"] or sha256(labels) != row["labels_sha256"]:
                raise ValueError(f"Drawing or label bytes changed on P{page}")
            image, _ = embedded(pdf, page, row["xref"])
            decoded = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image.shape[:2] != (row["height"], row["width"]) or not np.array_equal(image, decoded):
                raise ValueError(f"Training raster differs from its PDF drawing on P{page}")
            digest = bytes_sha256(image.tobytes()).hexdigest()
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            phash = int(perceptual_hash(gray), 16)
            distances[page] = {other: (phash ^ other_hash).bit_count()
                               for other, other_hash in protected_hashes.items()}
            if digest in known_rasters or any(np.array_equal(gray, other) for other in views.values()):
                raise ValueError(f"Training raster P{page} duplicates a protected page")
            boxes = read_boxes(labels, row["width"], row["height"])
            counts = Counter(NAMES[box[0]] for box in boxes)
            if counts != {name: count for name, count in row["counts"].items() if name in NAMES}:
                raise ValueError(f"Training labels disagree with the verified counts on P{page}")
            drawings.append((row, image, boxes))
    return drawings, frozen, distances, views


def write_tiles(root, index, image, boxes, split, parent):
    counts = Counter()
    height, width = image.shape[:2]
    for i, window in enumerate(windows(width, height)):
        fitted, included = fit_labels(window, boxes)
        x0, y0, x1, y1 = fitted
        stem = f"{parent}_{i:02}"
        image_path = root / "images" / split / f"{stem}.png"
        label_path = root / "labels" / split / f"{stem}.txt"
        save_png(image_path, image[y0:y1, x0:x1])
        label_path.write_text(yolo_labels(included, fitted), encoding="ascii")
        index.append({"id": stem, "parent": parent, "split": split, "origin": "real",
                      "window_px": fitted, "image_sha256": sha256(image_path), "labels_sha256": sha256(label_path)})
        counts.update(NAMES[box[0]] for box in included)
    return counts


def copy_synthetic(root, index, source):
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    scene_file = source / "scenes.jsonl"
    if (summary["origin"] != "synthetic" or summary["purpose"] != "train" or summary["seed"] != TRAIN_SEED
            or set(summary["templates"]) != set(TRAIN_TEMPLATES) or sha256(scene_file) != summary["scenes_sha256"]):
        raise ValueError("Expected the generated training scenes")
    counts = Counter()
    for line in scene_file.read_text(encoding="utf-8").splitlines():
        scene = json.loads(line)
        stem = scene["id"]
        image_path = source / "images" / f"{stem}.png"
        label_path = source / "labels" / f"{stem}.txt"
        width, height = scene["size"]
        boxes = read_boxes(label_path, width, height)
        if (scene["origin"] != "synthetic" or scene["purpose"] != "train" or scene["seed"] != TRAIN_SEED
                or scene["template"] not in TRAIN_TEMPLATES or sha256(image_path) != scene["image_sha256"]
                or boxes != [(obj["class_id"], *obj["bbox_px"]) for obj in scene["objects"]]):
            raise ValueError(f"Synthetic scene differs from its training index: {stem}")
        shutil.copyfile(image_path, root / "images/train" / image_path.name)
        shutil.copyfile(label_path, root / "labels/train" / label_path.name)
        index.append({"id": stem, "split": "train", "origin": "synthetic", "template": scene["template"],
                      "image_sha256": scene["image_sha256"], "labels_sha256": sha256(label_path)})
        counts.update(NAMES[box[0]] for box in boxes)
    if {NAMES[int(i)]: count for i, count in summary["instances_by_class_id"].items()} != counts:
        raise ValueError("Synthetic class counts differ from the scene summary")
    return counts


def review_sheet(path, views):
    canvas = np.full(((len(views) + 5) // 6 * 250, 6 * 200), 246, dtype=np.uint8)
    for i, (page, gray) in enumerate(views):
        top, left = (i // 6) * 250, (i % 6) * 200
        h, w = gray.shape
        factor = min(190 / w, 220 / h)
        thumb = cv2.resize(gray, (round(w * factor), round(h * factor)), interpolation=cv2.INTER_AREA)
        canvas[top + 21:top + 21 + thumb.shape[0], left:left + thumb.shape[1]] = thumb
        cv2.putText(canvas, f"P{page}", (left + 4, top + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, 0, 1, cv2.LINE_AA)
    save_png(path, canvas)


def prepare(root, synthetic, output):
    if output.exists():
        raise FileExistsError(output)
    drawings, frozen, distances, protected = reviewed_drawings(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        work = Path(temporary) / output.name
        for kind in ("images", "labels"):
            for split in ("train", "internal_val"):
                (work / "tiles" / kind / split).mkdir(parents=True)
        index = []
        original_counts, real_counts, val_counts = Counter(), Counter(), Counter()
        for row, image, boxes in drawings:
            real_counts.update(write_tiles(work / "tiles", index, image, boxes, "train", row["drawing_id"]))
            original_counts.update(NAMES[box[0]] for box in boxes)
        for split, case_id, image, boxes in frozen:
            if split == "internal_val":
                val_counts.update(write_tiles(work / "tiles", index, image, boxes, split, case_id))
        synthetic_counts = copy_synthetic(work / "tiles", index, synthetic)
        if sum(real_counts.values()) <= sum(synthetic_counts.values()) or len(drawings) != len(distances):
            raise ValueError("Real training instances must outnumber synthetic training instances")
        index_path = work / "tiles.jsonl"
        index_path.write_text("".join(json.dumps(row) + "\n" for row in index), encoding="utf-8", newline="\n")
        config = {"path": (output / "tiles").resolve().as_posix(), "train": "images/train",
                  "val": "images/internal_val", "names": dict(enumerate(NAMES))}
        (work / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        write_json(work / "dataset_summary.json", {
            "drawings": len(drawings), "families": len({row["family"] for row, _, _ in drawings}),
            "real_original_instances": original_counts, "real_training_tile_instances": real_counts,
            "synthetic_training_instances": synthetic_counts, "validation_tile_instances": val_counts,
            "tiles": {f"{split}_{origin}": count for (split, origin), count in
                      Counter((row["split"], row["origin"]) for row in index).items()},
            "real_manifest_sha256": sha256(root / "manifest.json"), "groups_sha256": sha256(root / "source_groups.csv"),
            "synthetic_scenes_sha256": sha256(synthetic / "scenes.jsonl"), "reference_sha256": sha256(REFERENCE),
            "tile_index_sha256": sha256(index_path), "data_sha256": sha256(work / "data.yaml"),
            "protected_phash_distances": distances,
        })
        review_sheet(work / "protected_review.png", sorted(protected.items()))
        review_sheet(work / "training_review.png", [(row["page"], cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
                                                     for row, image, _ in drawings])
        work.rename(output)


def validate_prepared(work):
    summary_path = work / "dataset_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    index_path = work / "tiles.jsonl"
    if (summary["reference_sha256"] != sha256(REFERENCE)
            or summary["data_sha256"] != sha256(work / "data.yaml")
            or summary["tile_index_sha256"] != sha256(index_path)):
        raise ValueError("Prepared training inputs differ from their recorded digests")
    expected = set()
    split_counts = Counter()
    for line in index_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        split = row["split"]
        if row["origin"] == "real":
            parent = int(row["parent"][1:])
            if ((split == "train" and str(parent) not in summary["protected_phash_distances"])
                    or (split == "internal_val" and parent not in {57, 59})):
                raise ValueError(f"Unexpected real training or validation tile source: {row['id']}")
        elif row["origin"] != "synthetic" or split != "train":
            raise ValueError(f"Unexpected tile origin or split: {row['id']}")
        for kind, suffix, digest in (("images", ".png", "image_sha256"), ("labels", ".txt", "labels_sha256")):
            path = work / "tiles" / kind / split / (row["id"] + suffix)
            if path in expected or sha256(path) != row[digest]:
                raise ValueError(f"Unexpected or changed prepared tile: {path}")
            expected.add(path)
        split_counts[f'{split}_{row["origin"]}'] += 1
    actual = {path for path in (work / "tiles").rglob("*") if path.is_file() and path.suffix != ".cache"}
    if expected != actual or split_counts != summary["tiles"]:
        raise ValueError("Files in the prepared tile tree differ from its index")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, default=ROOT)
    parser.add_argument("--synthetic", type=Path, default=SYNTHETIC_TRAIN)
    parser.add_argument("--output", type=Path, default=WORKSPACE)
    args = parser.parse_args()
    prepare(args.real, args.synthetic, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
