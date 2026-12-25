"""Extract isolated GB/T symbols and the supplied DL/T transformer examples."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image

from .catalog import CATALOG, STANDARD_FILES, load_catalog, training_names
from .dataset import COMPILATION, sha256
from .source_exclusions import SourceExclusions


def standard_symbol_rect(page, symbol_id):
    headings = [word for word in page.get_text("words")
                if word[0] < 110 and len(word[4]) == 6 and word[4][0] == "S"
                and word[4][1:].isdigit()]
    anchor, = [word for word in headings if word[4] == symbol_id]
    next_heading = min((word[1] for word in headings if word[1] > anchor[1]),
                       default=page.rect.y1)
    candidates = [pymupdf.Rect(image["bbox"]) for image in page.get_image_info()
                  if anchor[3] <= image["bbox"][1] < image["bbox"][3] < next_heading
                  and 125 < image["bbox"][0] < 180]
    if len(candidates) != 1:
        raise ValueError(f"P{page.number + 1} {symbol_id}: expected one isolated image")
    return candidates[0]


def render_gray(page, rect, scale):
    if not rect in page.rect:
        raise ValueError(f"P{page.number + 1}: crop lies outside page")
    pixmap = page.get_pixmap(clip=rect, matrix=pymupdf.Matrix(scale, scale),
                            colorspace=pymupdf.csGRAY)
    return np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width)


def trim_symbol(gray, *, pdf_grid=False):
    # The GB/T bitmaps use an approximately 30-pixel grid at 300 DPI.
    # Remove isolated grid dots only. A sizable polarity dot or glyph is part of the symbol.
    foreground = (gray < (150 if pdf_grid else 200)).astype(np.uint8)
    if pdf_grid:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
        grid_dots = ((stats[:, cv2.CC_STAT_WIDTH] <= 7)
                     & (stats[:, cv2.CC_STAT_HEIGHT] <= 7)
                     & (stats[:, cv2.CC_STAT_AREA] <= 33))
        foreground[grid_dots[labels]] = 0

    x, y, width, height = cv2.boundingRect(foreground)
    if min(width, height) < 5:
        raise ValueError("No isolated symbol ink found")
    if pdf_grid:
        result = 255 - 255 * foreground[y:y + height, x:x + width]
    else:
        result = gray[y:y + height, x:x + width]
    margin = max(2, round(max(width, height) * 0.04))
    return Image.fromarray(np.pad(result, margin, constant_values=255))


def extract(catalog, docs, output):
    exclusions = SourceExclusions()
    if exclusions.excludes(docs):
        raise ValueError("Symbol source directory is excluded")
    entries = load_catalog(catalog)
    pending = []
    digests = {}
    with ExitStack() as stack:
        documents = {}
        for entry in entries:
            if entry.source_kind == "reference":
                continue
            if entry.source_kind == "user_figure":
                source = docs / "user_figures_20261222" / f"{entry.figure}.png"
                if exclusions.excludes(source):
                    raise ValueError("Symbol source image is excluded")
                with Image.open(source) as image:
                    if entry.crop[2] > image.width or entry.crop[3] > image.height:
                        raise ValueError(f"{source}: crop lies outside image")
                    gray = np.asarray(image.convert("L").crop(entry.crop))
                rect = entry.crop
            else:
                if entry.source_kind == "standard_pdf":
                    source, = docs.glob(STANDARD_FILES[entry.standard])
                else:
                    source = docs / Path(COMPILATION).name
                if source not in documents:
                    if exclusions.excludes(source):
                        raise ValueError("Symbol source PDF is excluded")
                    documents[source] = stack.enter_context(pymupdf.open(source))
                page = documents[source][entry.physical_page - 1]
                rect = (standard_symbol_rect(page, entry.symbol_id)
                        if entry.source_kind == "standard_pdf" else pymupdf.Rect(entry.crop))
                gray = render_gray(page, rect, 300 / 72)

            symbol = trim_symbol(gray, pdf_grid=entry.source_kind == "standard_pdf")
            if source not in digests:
                digests[source] = sha256(source)
            rel_path = Path(entry.class_name) / f"{entry.symbol_id}.png"
            pending.append((symbol, rel_path, {
                "class_id": entry.class_id, "class_name": entry.class_name,
                "standard": entry.standard, "physical_page": entry.physical_page,
                "symbol_id": entry.symbol_id, "variant": entry.variant,
                "source_kind": entry.source_kind, "source": source.as_posix(),
                "source_sha256": digests[source], "source_rect": list(rect),
                "source_rect_units": "px" if entry.figure else "pt",
                "image": rel_path.as_posix(), "train": entry.train,
            }))

    output.mkdir(parents=True, exist_ok=False)
    assets = []
    for symbol, rel_path, metadata in pending:
        destination = output / rel_path
        destination.parent.mkdir(exist_ok=True)
        symbol.save(destination)
        metadata["sha256"] = sha256(destination)
        metadata["size"] = list(symbol.size)
        assets.append(metadata)
    manifest = {"schema_version": 1, "catalog_sha256": sha256(catalog),
                "training_names": training_names(entries), "symbols": assets}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    synthetic = [{"symbol_id": asset["symbol_id"], "class_id": asset["class_id"],
                  "path": asset["image"], "sha256": asset["sha256"],
                  "terminals": "top" if asset["class_name"] in {"generator", "earthing_switch"}
                  or asset["symbol_id"] == "TEXTBOOK-P016-F" else "both"}
                 for asset in assets if asset["train"]]
    (output / "synthetic_manifest.json").write_text(json.dumps(synthetic, indent=2) + "\n",
                                                   encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--docs", type=Path, default=Path("DOCS"))
    parser.add_argument("--output", type=Path, default=Path("runs/standard_symbols"))
    args = parser.parse_args()
    manifest = extract(args.catalog, args.docs, args.output)
    print(f"{len(manifest['symbols'])} symbol crops written to {args.output}")


if __name__ == "__main__":
    main()
