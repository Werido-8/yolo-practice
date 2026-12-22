import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import yaml

from .labels import BOXES, NAMES

DATA = Path("data")
MANIFEST = DATA / "manifest.csv"
COMPILATION = "DOCS/发电厂电气部分_设备图例与电气接线图汇总_YOLO训练用.pdf"
PAGES = {
    23: (372, "thermal_plant_main"),
    32: (461, "single_bus"),
    40: (541, "breaker_and_half"),
    44: (577, "unit_connection"),
    47: (604, "bridge_connection"),
    57: (705, "auxiliary_supply"),
}


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def freeze_sources():
    digest = sha256(COMPILATION)
    with MANIFEST.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["drawing_id", "source", "document_group", "drawing_family", "page",
                         "image_xref", "sha256", "permission", "split", "annotation"])
        for page, (xref, family) in PAGES.items():
            split = "internal_val" if page == 57 else "train"
            writer.writerow([f"p{page:03}", COMPILATION, "textbook_compilation", family,
                             page, xref, digest, "user_provided_local_demo", split,
                             "agent_visual_review_development_only"])
        writer.writerow(["external_val", "", "", "", "", "", "", "pending", "val", "pending"])
        writer.writerow(["external_test", "", "", "", "", "", "", "pending", "test", "pending"])


def rows():
    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save_png(path, image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError(f"PNG encoding failed: {path}")
    path.write_bytes(encoded.tobytes())


def embedded(doc, page_number, xref):
    page = doc[page_number - 1]
    info, = [item for item in page.get_image_info(xrefs=True) if item["xref"] == xref]
    a, b, c, d, tx, ty = info["transform"]
    obj, = [item for item in page.get_images(full=True) if item[0] == xref]
    if page.rotation or b or c or min(a, d) <= 0 or obj[1]:
        raise ValueError(f"P{page_number} image requires rendered extraction")
    pix = pymupdf.Pixmap(doc, xref)
    if pix.colorspace.n != 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    if pix.alpha:
        raise ValueError("Unexpected transparent embedded image")
    raster = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(raster, cv2.COLOR_RGB2BGR), [a / pix.width, 0, 0, d / pix.height, tx, ty]


def windows(width, height, size=512, overlap=128):
    def starts(length):
        span = max(0, length - size)
        steps = max(1, (span + size - overlap - 1) // (size - overlap))
        return sorted({round(span * i / steps) for i in range(steps + 1)})

    for y in starts(height):
        for x in starts(width):
            yield x, y, min(x + size, width), min(y + size, height)


def fit_labels(window, boxes):
    x0, y0, x1, y1 = window
    # Expand windows that cut a labelled symbol. This keeps visible targets labelled.
    while True:
        included = [box for box in boxes if box[1] < x1 and box[3] > x0
                    and box[2] < y1 and box[4] > y0]
        expanded = (min([x0] + [b[1] for b in included]), min([y0] + [b[2] for b in included]),
                    max([x1] + [b[3] for b in included]), max([y1] + [b[4] for b in included]))
        if expanded == (x0, y0, x1, y1):
            return expanded, included
        x0, y0, x1, y1 = expanded


def yolo_labels(boxes, window):
    x, y, x1, y1 = window
    w, h = x1 - x, y1 - y
    return "".join(
        f"{category} {((a+c)/2-x)/w:.7f} {((b+d)/2-y)/h:.7f} {(c-a)/w:.7f} {(d-b)/h:.7f}\n"
        for category, a, b, c, d in boxes
    )


def device_plan(expanded=False):
    plan = [row for row in rows() if row["split"] in {"train", "internal_val"}]
    if not expanded:
        return plan, BOXES, NAMES
    from .device_expansion import EXPANDED_BOXES, EXPANDED_NAMES, EXTRA_PAGES

    digest = "73f7a98c361b71423d4af86629117f8a43fabbc0221ad991e3768291bfb4255d"
    extras = [{
        "drawing_id": f"p{page:03}", "source": COMPILATION,
        "document_group": "textbook_compilation", "drawing_family": family,
        "page": str(page), "image_xref": str(xref), "sha256": digest,
        "permission": "user_provided_local_demo", "split": split,
        "annotation": "agent_visual_review_development_only",
    } for page, (xref, family, split) in EXTRA_PAGES.items()]
    plan += extras
    return plan, EXPANDED_BOXES, EXPANDED_NAMES


def prepare(expanded=False):
    workspace = DATA / "expanded_devices" if expanded else DATA
    workspace.mkdir(parents=True, exist_ok=True)
    root = workspace / "tiles"
    planned, annotations, names = device_plan(expanded)
    sources = {row["source"] for row in planned}
    if sources != {COMPILATION}:
        raise ValueError("Baseline accepts only the frozen compilation")
    digest = sha256(COMPILATION)
    summary = {}
    for row in planned:
        if row["sha256"] != digest or row["permission"] != "user_provided_local_demo":
            raise ValueError("Training input differs from the frozen manifest")
    if expanded:
        (workspace / "plan.json").write_text(json.dumps(planned, ensure_ascii=False, indent=2), encoding="utf-8")
    with pymupdf.open(COMPILATION) as pdf, (workspace / "tiles.jsonl").open("w", encoding="utf-8") as index:
        for row in planned:
            page, xref = int(row["page"]), int(row["image_xref"])
            split, name = row["split"], row["drawing_id"]
            image, affine = embedded(pdf, page, xref)
            h, w = image.shape[:2]
            boxes = annotations[page]
            if any(not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)
                   for _, x0, y0, x1, y1 in boxes):
                raise ValueError(f"Out-of-bounds annotation on P{page}")
            originals = workspace / "original_labels"
            originals.mkdir(exist_ok=True)
            (originals / f"{name}.txt").write_text(yolo_labels(boxes, (0, 0, w, h)), encoding="utf-8")
            images = root / "images" / split
            labels = root / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            count = 0
            for i, window in enumerate(windows(w, h)):
                fitted, included = fit_labels(window, boxes)
                x0, y0, x1, y1 = fitted
                stem = f"{name}_{i:02}"
                save_png(images / f"{stem}.png", image[y0:y1, x0:x1])
                (labels / f"{stem}.txt").write_text(yolo_labels(included, fitted), encoding="utf-8")
                index.write(json.dumps({"tile": stem, "parent": name, "split": split, "page": page,
                                        "window_px": fitted, "original_size_px": [w, h],
                                        "original_to_pdf_pt": affine}) + "\n")
                count += 1
            summary[name] = {"split": split, "native_size": [w, h], "tiles": count,
                             "original_boxes": Counter(names[box[0]] for box in boxes)}
    (workspace / "data.yaml").write_text(yaml.safe_dump({
        "path": root.resolve().as_posix(), "train": "images/train", "val": "images/internal_val",
        "names": dict(enumerate(names)),
    }, sort_keys=False), encoding="utf-8")
    (workspace / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "prepare"))
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze_sources()
    else:
        prepare(args.expanded)
