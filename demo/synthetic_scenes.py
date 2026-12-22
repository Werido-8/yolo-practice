"""Build local, labelled device scenes from isolated symbol crops."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .dataset import save_png, sha256, yolo_labels


TRAIN_SEED = 2026122201
CHECK_SEED = 2026122202
TRAIN_TEMPLATES = ("double_bus", "staggered_feeders")
CHECK_TEMPLATE = "single_device_offset_spur"


@dataclass(frozen=True)
class Symbol:
    symbol_id: str
    class_id: int
    digest: str
    ink: np.ndarray
    terminals: str


def load_symbols(manifest):
    """Read crop rows with optional axis and terminal sides after axis normalization."""
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    by_class = defaultdict(list)
    seen = set()
    for row in rows:
        symbol_id, class_id = row["symbol_id"], row["class_id"]
        if (not isinstance(symbol_id, str) or not symbol_id or symbol_id in seen
                or type(class_id) is not int or class_id < 0):
            raise ValueError(f"Invalid or repeated symbol identity: {symbol_id!r}")
        seen.add(symbol_id)
        path = manifest.parent / row["path"]
        digest = sha256(path)
        if digest != row["sha256"]:
            raise ValueError(f"Symbol crop differs from its manifest: {symbol_id}")
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint8:
            raise ValueError(f"Expected an 8-bit raster crop: {symbol_id}")
        if image.ndim == 2:
            gray = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.shape[2] == 4:
                alpha = image[:, :, 3].astype(np.uint16)
                gray = 255 - ((255 - gray.astype(np.uint16)) * alpha + 127) // 255
                gray = gray.astype(np.uint8)
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        if not ink.any() or ink.all():
            raise ValueError(f"Symbol crop needs dark ink on a light background: {symbol_id}")
        axis = row.get("axis", "vertical")
        if axis == "horizontal":
            ink = cv2.rotate(ink, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif axis != "vertical":
            raise ValueError(f"Invalid terminal axis for {symbol_id}: {axis}")
        sides = row.get("terminals", "both")
        if sides not in {"both", "top", "bottom"}:
            raise ValueError(f"Invalid terminal sides for {symbol_id}: {sides}")
        by_class[class_id].append(Symbol(symbol_id, class_id, digest, ink, sides))
    if not by_class:
        raise ValueError("The symbol manifest is empty")
    return {key: sorted(by_class[key], key=lambda item: item.symbol_id) for key in sorted(by_class)}


def prepare_glyph(ink, scale_px, stroke_adjustment, flipped):
    x, y, w, h = cv2.boundingRect(ink)
    crop = ink[y:y + h, x:x + w]
    scale = scale_px / max(w, h)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    glyph = cv2.resize(crop, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=interpolation)
    glyph = cv2.copyMakeBorder(glyph, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    if stroke_adjustment > 0:
        glyph = cv2.dilate(glyph, kernel)
    elif stroke_adjustment < 0:
        thinned = cv2.erode(glyph, kernel)
        if np.count_nonzero(thinned) >= 0.65 * np.count_nonzero(glyph):
            glyph = thinned
        else:
            stroke_adjustment = 0
    if flipped:
        glyph = cv2.rotate(glyph, cv2.ROTATE_180)
    x, y, w, h = cv2.boundingRect(glyph)
    return glyph[y:y + h, x:x + w], stroke_adjustment


def wire(canvas, points, shade, width):
    cv2.polylines(canvas, [np.array(points, dtype=np.int32)], False, shade, width, cv2.LINE_AA)


def terminals(glyph, left, top):
    # Select a real ink pixel on each extreme row, nearest the centre of the symbol.
    columns = [min(np.flatnonzero(row).tolist(), key=lambda x: abs(x - glyph.shape[1] / 2))
               for row in (glyph[0], glyph[-1])]
    return (left + columns[0], top), (left + columns[1], top + glyph.shape[0] - 1)


def rotate_box(box, size, quarter_turns):
    x0, y0, x1, y1 = box
    for _ in range(quarter_turns):
        x0, y0, x1, y1 = y0, size - x1, y1, size - x0
    return [x0, y0, x1, y1]


def render_scene(symbols, template, rng):
    size = rng.choice((384, 480, 512, 640))
    paper, ink_level = rng.randint(237, 255), rng.randint(8, 60)
    line_width = rng.randint(1, max(2, size // 160))
    margin = round(size * 0.09)
    upper, lower = round(size * 0.20), round(size * 0.80)
    canvas = np.full((size, size), paper, dtype=np.uint8)
    if template == CHECK_TEMPLATE:
        end = size // 2
        wire(canvas, [(margin, upper), (end, upper)], ink_level, line_width + 2)
        wire(canvas, [(end, lower), (size - margin, lower)], ink_level, line_width + 2)
        wire(canvas, [(margin, lower), (size // 3, lower), (size // 3, size - margin)],
             ink_level, line_width)
    else:
        wire(canvas, [(margin, upper), (size - margin, upper)], ink_level, line_width + 2)
        if template == "double_bus":
            wire(canvas, [(margin, lower), (size - margin, lower)], ink_level, line_width + 2)

    objects = []
    rotation = rng.randrange(4)
    for index, symbol in enumerate(symbols, 1):
        center_x = round(size * index / (len(symbols) + 1)) + rng.randint(-10, 10)
        center_y = round(size * rng.uniform(0.43, 0.57))
        scale_px = round(size * rng.uniform(0.055, 0.135))
        flipped = rng.choice((False, True))
        glyph, adjusted = prepare_glyph(symbol.ink, scale_px, rng.randint(-1, 1), flipped)
        h, w = glyph.shape
        x, y = center_x - w // 2, center_y - h // 2
        start, end = terminals(glyph, x, y)
        if template == CHECK_TEMPLATE:
            offset = round(size * 0.14)
            upper_path = [(start[0] - offset, upper), (start[0] - offset, y - 16), (start[0], y - 16), start]
            lower_path = [end, (end[0], y + h + 16), (end[0] + offset, y + h + 16), (end[0] + offset, lower)]
        elif template == "staggered_feeders":
            offset = rng.choice((-1, 1)) * round(size * 0.035)
            upper_path = [(start[0] + offset, upper), (start[0] + offset, y - 12), (start[0], y - 12), start]
            lower_path = [end, (end[0], lower - 14), (end[0] - offset, lower - 14), (end[0] - offset, lower)]
        else:
            upper_path = [(start[0], upper), start]
            lower_path = [end, (end[0], lower)]
        if symbol.terminals != ("top" if flipped else "bottom"):
            wire(canvas, upper_path, ink_level, line_width)
        if symbol.terminals != ("bottom" if flipped else "top"):
            wire(canvas, lower_path, ink_level, line_width)
        roi = canvas[y:y + h, x:x + w]
        np.minimum(roi, paper - np.rint(glyph * ((paper - ink_level) / 255)).astype(np.uint8), out=roi)
        label = f"{rng.choice(('X', 'F', 'W', 'Q'))}{rng.randrange(1, 99)}"
        cv2.putText(canvas, label, (x + w + 6, center_y), cv2.FONT_HERSHEY_SIMPLEX,
                    size / 1100, ink_level, 1, cv2.LINE_AA)
        objects.append({"class_id": symbol.class_id, "symbol_id": symbol.symbol_id,
                        "symbol_sha256": symbol.digest,
                        "bbox_px": rotate_box((x, y, x + w, y + h), size, rotation),
                        "scale_px": scale_px, "stroke_adjustment": adjusted, "flipped": flipped})
    return np.ascontiguousarray(np.rot90(canvas, rotation)), objects, rotation, line_width


def generate(manifest, output, purpose, count):
    """Write an independent YOLO image/label tree and a deterministic scene index."""
    if purpose not in {"train", "standard_check"} or count < 1:
        raise ValueError("Choose train or standard_check and a positive sample count")
    by_class = load_symbols(manifest)
    check = purpose == "standard_check"
    seed = CHECK_SEED if check else TRAIN_SEED
    templates = (CHECK_TEMPLATE,) if check else TRAIN_TEMPLATES
    rng = Random(seed)
    categories = list(by_class)
    if not check and count * 3 < len(categories):
        raise ValueError("The scene count cannot cover every input class")
    if not check:
        rng.shuffle(categories)
    samples = count * len(categories) if check else count
    destination = output / purpose
    if destination.exists():
        raise FileExistsError(destination)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary) / purpose
        (staging / "images").mkdir(parents=True)
        (staging / "labels").mkdir()
        totals = Counter()
        with (staging / "scenes.jsonl").open("w", encoding="utf-8", newline="\n") as index:
            for i in range(samples):
                if check:
                    variants = by_class[categories[i // count]]
                    # Cover all variants when the per-class quota allows it.
                    symbols = [variants[(i % count) % len(variants)]]
                else:
                    symbols = [rng.choice(by_class[categories[j % len(categories)]])
                               for j in range(3 * i, 3 * i + 3)]
                template = rng.choice(templates)
                image, objects, rotation, line_width = render_scene(symbols, template, rng)
                size = image.shape[0]
                stem = f"{purpose}_{i:05}"
                image_path = staging / "images" / f"{stem}.png"
                save_png(image_path, image)
                boxes = [(obj["class_id"], *obj["bbox_px"]) for obj in objects]
                (staging / "labels" / f"{stem}.txt").write_text(
                    yolo_labels(boxes, (0, 0, size, size)), encoding="utf-8", newline="\n")
                index.write(json.dumps({"id": stem, "origin": "synthetic", "purpose": purpose,
                                        "image_sha256": sha256(image_path), "seed": seed,
                                        "template": template, "size": [size, size],
                                        "rotation_ccw": rotation * 90, "wire_width": line_width,
                                        "objects": objects}) + "\n")
                totals.update(obj["class_id"] for obj in objects)
        (staging / "summary.json").write_text(json.dumps({
            "origin": "synthetic", "purpose": purpose, "seed": seed, "templates": templates,
            "symbol_manifest_sha256": sha256(manifest), "scenes_sha256": sha256(staging / "scenes.jsonl"),
            "samples": samples, "instances_by_class_id": dict(sorted(totals.items())),
        }, indent=2) + "\n", encoding="utf-8", newline="\n")
        staging.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/core_classes_synthetic"))
    parser.add_argument("--purpose", choices=("train", "standard_check"), required=True)
    parser.add_argument("--count", type=int, required=True,
                        help="Training scene count or number of recognition scenes per class")
    args = parser.parse_args()
    print(generate(args.manifest, args.output, args.purpose, args.count))


if __name__ == "__main__":
    main()
