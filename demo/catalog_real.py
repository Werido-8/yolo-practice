"""Validate reviewed textbook boxes and materialize a local R5 training manifest."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image

from .catalog import CATALOG, load_catalog, training_names
from .dataset import COMPILATION, embedded, save_png, sha256, yolo_labels
from .device_classes import DEVICE_CLASS_BOXES, EXCLUDED_PAGES, TEXTBOOK_SHA256


ROOT = Path("data/original_labels/gbt_core")
PROTECTED = EXCLUDED_PAGES | {57, 59}
INTERNAL_VALIDATION_GROUPS = {
    57: {"family": "auxiliary_supply", "disposition": "internal_val",
         "review": "同源教材内部选权，未认定图族独立"},
    59: {"family": "thermal_300mw", "disposition": "internal_val_shared_family",
         "review": "与训练页 P24/P60 同属 300 MW 机组，P59/P60 同为 6 kV 1A/1B 厂用接线"},
}


def source_groups(rows):
    """Keep validation pages out of training and distinguish page and family exclusions."""
    groups = {}
    for row in rows:
        page = int(row["page"])
        if page in groups:
            raise ValueError("Source groups contain duplicate page assignments")
        internal = INTERNAL_VALIDATION_GROUPS.get(page)
        if internal:
            if row["disposition"] not in {internal["disposition"], "exclude_protected"}:
                raise ValueError(f"P{page} must be assigned to internal validation")
            row = {**row, **internal}
        groups[page] = row
    family_exclusions = {page: row["family"] for page, row in groups.items()
                         if row["disposition"] == "exclude_protected"}
    if not EXCLUDED_PAGES <= family_exclusions.keys() or not INTERNAL_VALIDATION_GROUPS.keys() <= groups.keys():
        raise ValueError("Source groups must register each evaluation or companion page")
    return groups, family_exclusions.keys() | INTERNAL_VALIDATION_GROUPS.keys(), set(family_exclusions.values())


def perceptual_hash(gray):
    """Compute a 64-bit DCT hash after normalizing whitespace and scale."""
    x, y, width, height = cv2.boundingRect((gray < 175).astype(np.uint8))
    if not width or not height:
        raise ValueError("Cannot hash an empty drawing")
    ink = gray[y:y + height, x:x + width]
    resized = cv2.resize(ink, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(resized)[:8, :8].flatten()
    bits = (low > np.median(low[1:])).astype(np.uint8)
    bits[0] = 0
    return np.packbits(bits).tobytes().hex()


def image_view(pdf, page, xref):
    if xref:
        image, _ = embedded(pdf, page, xref)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    pixmap = pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(2, 2), colorspace=pymupdf.csGRAY)
    return np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width)


def crop_view(gray, bounds):
    if bounds is None:
        return gray
    x, y, right, bottom = bounds
    if not (0 <= x < right <= gray.shape[1] and 0 <= y < bottom <= gray.shape[0]):
        raise ValueError(f"Invalid drawing region: {bounds}")
    return gray[y:bottom, x:right]


def audit_figures(pdf, figures, references, figure_dir):
    from .source_exclusions import SourceExclusions

    exclusions = SourceExclusions()
    if exclusions.excludes(figure_dir):
        raise ValueError("Figure source directory is excluded")
    if sorted(row["figure"] for row in figures) != list(range(20, 35)):
        raise ValueError("Review must cover each of user figures 20–34 once")
    views = {str(page): image_view(pdf, int(page), xref) for page, xref in references.items()}
    if not {str(page) for page in PROTECTED | set(DEVICE_CLASS_BOXES)} <= views.keys():
        raise ValueError("Audit must compare the annotated and protected textbook pages")
    ref_hashes = {page: perceptual_hash(image) for page, image in views.items()}
    audited = []
    for row in figures:
        path = figure_dir / f"{row['figure']}.png"
        if exclusions.excludes(path):
            raise ValueError(f"Source figure {row['figure']} is excluded")
        with Image.open(path) as source:
            gray = np.asarray(source.convert("L"))
        figure_hash = perceptual_hash(crop_view(gray, row.get("figure_crop")))
        matched_view = crop_view(views[str(row["page"])], row.get("reference_crop"))
        matched_hash = perceptual_hash(matched_view)
        distances = {page: (int(figure_hash, 16) ^ int(digest, 16)).bit_count()
                     for page, digest in ref_hashes.items()}
        matched_distance = (int(figure_hash, 16) ^ int(matched_hash, 16)).bit_count()
        if row["page"] in PROTECTED and row["disposition"] != "exclude_protected":
            raise ValueError(f"Figure {row['figure']} matches a protected page")
        audited.append({**row, "sha256": sha256(path), "phash": figure_hash,
                        "matched_phash": matched_hash, "matched_distance": matched_distance,
                        "reference_distances": distances})
    return audited, ref_hashes


def validate_boxes(boxes, width, height, class_count):
    seen = set()
    for box in boxes:
        class_id, x0, y0, x1, y1 = box
        if not (0 <= class_id < class_count and 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"Invalid class or pixel extent: {box}")
        if tuple(box) in seen:
            raise ValueError(f"Duplicate box: {box}")
        seen.add(tuple(box))


def prepare(review_path, catalog, compilation, figure_dir, output):
    from .source_exclusions import SourceExclusions

    if SourceExclusions().excludes(compilation):
        raise ValueError("Compilation source PDF is excluded")
    source_digest = sha256(compilation)
    if source_digest != TEXTBOOK_SHA256:
        raise ValueError("Textbook PDF does not match the frozen source")
    plan = json.loads(review_path.read_text(encoding="utf-8"))
    entries = load_catalog(catalog)
    names = training_names(entries)
    all_classes = {entry.class_id: entry.class_name for entry in entries}
    groups, excluded, excluded_families = source_groups(plan["groups"])

    with pymupdf.open(compilation) as pdf:
        audited, hashes = audit_figures(pdf, plan["figures"], plan["review_xrefs"], figure_dir)
        seen = set()
        pending = []
        for row in plan["drawings"]:
            page, xref = row["page"], row["xref"]
            if page in seen or page in excluded or row["family"] in excluded_families:
                raise ValueError(f"Duplicate or protected source drawing P{page}")
            group = groups.get(page)
            if group is None or group["disposition"] != "train_native" or group["family"] != row["family"]:
                raise ValueError(f"Training drawing P{page} is missing its reviewed source group")
            seen.add(page)
            image, _ = embedded(pdf, page, xref)
            height, width = image.shape[:2]
            additions = row["boxes"]
            boxes = [*DEVICE_CLASS_BOXES[page], *additions] if row["inherit_r4"] else additions
            validate_boxes(boxes, width, height, len(all_classes))
            training_boxes = [box for box in boxes if box[0] < len(names)]
            counts = Counter(all_classes[box[0]] for box in boxes)
            added = Counter(all_classes[box[0]] for box in additions)
            pending.append((image, training_boxes, {
                "drawing_id": f"p{page:03}", "source": compilation.as_posix(),
                "source_sha256": source_digest, "page": page, "xref": xref,
                "family": row["family"], "split": "train",
                "width": width, "height": height,
                "counts": counts, "added_counts": added,
            }))

    output.mkdir(parents=True, exist_ok=True)
    with (output / "source_groups.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["figure", "page", "family", "disposition", "review", "sha256", "phash",
                  "matched_phash", "matched_distance"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(audited)
        writer.writerows(groups.values())

    audit = {"source_sha256": source_digest, "reference_phashes": hashes, "figures": audited}
    (output / "dedup.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    images = output / "images"
    labels = output / "labels"
    images.mkdir(exist_ok=True)
    labels.mkdir(exist_ok=True)
    drawings = []
    for image, boxes, row in pending:
        image_path = images / f"{row['drawing_id']}.png"
        label_path = labels / f"{row['drawing_id']}.txt"
        save_png(image_path, image)
        label_path.write_text(yolo_labels(boxes, (0, 0, row["width"], row["height"])), encoding="ascii")
        drawings.append({**row, "image": image_path.relative_to(output).as_posix(),
                         "labels": label_path.relative_to(output).as_posix(),
                         "image_sha256": sha256(image_path), "labels_sha256": sha256(label_path)})
    manifest = {"schema_version": 1, "training_names": names, "review_sha256": sha256(review_path),
                "source_groups_sha256": sha256(output / "source_groups.csv"), "drawings": drawings}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=ROOT / "review.json")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--compilation", type=Path, default=Path(COMPILATION))
    parser.add_argument("--figures", type=Path, default=Path("DOCS/user_figures_20261222"))
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    manifest = prepare(args.review, args.catalog, args.compilation, args.figures, args.output)
    print(f"{len(manifest['drawings'])} reviewed drawings written to {args.output}")


if __name__ == "__main__":
    main()
