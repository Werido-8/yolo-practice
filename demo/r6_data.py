"""R6 real-drawing data: public downloads, source groups, dedup, holdout freeze and YOLO manifest.

All images, downloads, labels and manifests stay local (DOCS/, data/original_labels/, runs/ are ignored).
"""

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .catalog import load_catalog
from .catalog_real import perceptual_hash, validate_boxes
from .dataset import save_png, sha256

ROOT = Path("data/original_labels/r6")
R5_ROOT = Path("data/original_labels/gbt_core")
PACKAGE = Path("DOCS/电气图/一次接线图训练与测试素材包")
DOWNLOADS = Path("DOCS/r6_downloads")
WORK = Path("runs/r6_data")
DPI = 360
HOLDOUT_FAMILIES = ("KUNYOU", "SEC18C")
PROTECTED_PAGES = (25, 26, 57, 59, 62)
NEAR_DUPLICATE_BITS = 10

# Retry log for the 30-minute public download window (2026-12-22). Only public files were fetched.
DOWNLOAD_ATTEMPTS = [
    ("CHINT", "正泰 XGN15-12 中压开关设备", "https://elec.chint.com/upload/ueditor/file/20160908/1473302139107166.pdf",
     "failed", "HTTPS TLS handshake failed; HTTP empty reply"),
    ("EATON", "伊顿 EX-7L EX-7Li 电容器", "https://www.eaton.com/content/dam/eaton/products/utility-and-grid-solutions/"
     "capacitor/ex-7l-ex-7li-capacitor/Eaton-ex-7l-ex-7li-capacitor-catalog-zh-cn.pdf", "failed", "HTTP 403 Access Denied"),
    ("SHENHENG", "申恒电力产品手册", "https://chshdl.com/static/upload/file/20220808/1659947837824593.pdf",
     "failed", "HTTP 200 but returns site home page HTML, not a PDF"),
    ("PEOPLE", "人民电器 RDJR6-ZX 系列软起动", "https://www.chinapeople.com/chanpin/diya/4/4/RDJR6-ZX/RDJR6-ZX.pdf",
     "downloaded", "6 pages; p6 main circuit with motor"),
    ("LINMAI", "林迈电气产品手册", "http://www.cnlinmai.com/%E6%9E%97%E8%BF%88%E7%94%B5%E6%B0%94.pdf",
     "downloaded", "HTTPS certificate untrusted; HTTP succeeded; 70 scanned pages"),
    ("KYN_MANUAL", "KYN28A-12 产品手册（第三方托管）", "https://www.manuallib.com/download/DC29F4E1580F26C9E56AC7AAF07B18EB.pdf",
     "failed", "HTTP 403 browser challenge page"),
    ("CN03", "水知识服务助手《主接线》", "https://www.shuizhishi.cn/c/2020-04-09/524201.shtml",
     "downloaded", "3 page images; image 1 is a symbol legend"),
    ("CN05", "襄阳腾辉电气 KYN 系列产品页", "https://www.xfthdq.com/products_details/55.html",
     "failed", "page fetched; one-line image host refused TLS and HTTP"),
    ("CN06", "江苏江工开关柜产品页", "http://www.chjsjgecc.com/html/cpzs2/Prod_12.htm",
     "downloaded", "HTTPS certificate untrusted; HTTP succeeded; 13 scheme images with element tables"),
    ("CN07", "江苏力阳 KYN28A-24 产品页", "https://www.jsliyang.cn/Mobile/MProducts/kyn28a24zz_page1.html",
     "downloaded", "16 scheme images with element tables; shares page assets with CN06"),
    ("CN08", "福建雄风电气产品页", "https://zh.fjxfdq.com/show/product-18.html",
     "downloaded", "6 scheme images; element counts in HTML table"),
    ("CN09", "XinNeng 预装式变电站样本", "https://xin-neng.com/wp-content/uploads/2022/03/"
     "Brochure_Prefabricated-Substation-XinNeng.pdf", "downloaded", "6 pages; p4 HV/LV primary schemes"),
]

# Source families for downloads. CN06/CN07 share identical page images, so they form one group.
DOWNLOAD_FAMILY = {"PEOPLE": "DL_PEOPLE", "LINMAI": "DL_LINMAI", "CN03": "DL_SHUIZHISHI",
                   "CN06": "DL_JS_KYN_WEB", "CN07": "DL_JS_KYN_WEB", "CN08": "DL_FJXF", "CN09": "DL_XINNENG"}

# (drawing_id, source, pdf page, clip in PDF points, note)
PDF_RENDERS = [
    ("linmai_p038", "LINMAI", 38, (652, 444, 1134, 718), "TBBZ 一次原理图：TV/FV/TA/FU/C/L 文字标注"),
    ("linmai_p058a", "LINMAI", 58, (56, 452, 538, 624), "JP 方案 01-05；同页图例给出 CT/避雷器/电容器"),
    ("linmai_p058b", "LINMAI", 58, (652, 120, 1134, 294), "JP 方案 06-10；同页图例"),
    ("cn09_p004a", "CN09", 4, (96, 254, 342, 518), "高压环网一次方案 01-06"),
    ("cn09_p004b", "CN09", 4, (468, 150, 715, 437), "低压一次方案 01-06"),
    ("people_p006", "PEOPLE", 6, (79, 158, 288, 634), "软起动主回路，电动机 M"),
]
# (drawing_id, source, raw file relative to DOWNLOADS/raw, note)
WEB_IMAGES = [
    *[(f"cn03_{i:02}", "CN03", f"CN03/img/{i:02}.bin", note) for i, note in
      ((1, "图1 符号举例（图例）"), (2, "图2 发电机-变压器连接"), (3, "图3 升压变压器-开关站连接"))],
    *[(f"cn06_{i:02}", "CN06", f"CN06/img/{i:02}.jpg", "12kV 方案表（含元件配置）") for i in range(5, 18)],
    *[(f"cn07_{i:02}", "CN07", f"CN07/img/{i:02}.jpg", "24kV 方案表（含元件配置）") for i in range(33, 49)],
    *[(f"cn08_{i:02}", "CN08", f"CN08/img/{i:02}.png", "方案 5 列一组；元件数在网页表格") for i in range(18, 24)],
]
REFERENCE_ONLY = {"cn03_01"}


def class_names(entries=None):
    entries = entries or load_catalog()
    names = {entry.class_id: entry.class_name for entry in entries}
    return [names[i] for i in range(len(names))]


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def write_png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_png(path, image)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


# ---------------------------------------------------------------- downloads
def render(downloads=DOWNLOADS):
    import pymupdf
    from .source_exclusions import SourceExclusions

    exclusions = SourceExclusions()

    raw, out = downloads / "raw", downloads / "png"
    url = {source: link for source, _, link, _, _ in DOWNLOAD_ATTEMPTS}
    sources, drawings = [], []
    for source, title, link, status, note in DOWNLOAD_ATTEMPTS:
        pdf, page_file = raw / source / "src.pdf", raw / source / "page.html"
        pages, digest = "", ""
        if status == "downloaded" and not exclusions.excludes(pdf):
            if pdf.exists():
                with pymupdf.open(pdf) as doc:
                    pages = doc.page_count
                digest = sha256(pdf)
            elif not exclusions.excludes(page_file):
                digest = sha256(page_file)
        sources.append([source, title, link, status, note, pages, digest, DOWNLOAD_FAMILY.get(source, "")])
    for drawing_id, source, page, clip, note in PDF_RENDERS:
        pdf = raw / source / "src.pdf"
        if exclusions.excludes(pdf):
            continue
        with pymupdf.open(pdf) as doc:
            pix = doc[page - 1].get_pixmap(dpi=DPI, clip=pymupdf.Rect(*clip), colorspace=pymupdf.csRGB, alpha=False)
            image = cv2.cvtColor(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3),
                                 cv2.COLOR_RGB2BGR)
        path = out / f"{drawing_id}.png"
        write_png(path, image)
        drawings.append([drawing_id, source, DOWNLOAD_FAMILY[source], url[source], page, " ".join(map(str, clip)),
                         DPI, image.shape[1], image.shape[0], sha256(path), sha256(pdf), note])
    for drawing_id, source, relative, note in WEB_IMAGES:
        if exclusions.excludes(raw / relative):
            continue
        image = read_image(raw / relative)
        path = out / f"{drawing_id}.png"
        write_png(path, image)
        drawings.append([drawing_id, source, DOWNLOAD_FAMILY[source], url[source], "", "", "native",
                         image.shape[1], image.shape[0], sha256(path), sha256(raw / relative), note])
    write_csv(downloads / "sources.csv", ["source", "title", "url", "status", "note", "pdf_pages",
                                          "raw_sha256", "family"], sources)
    write_csv(downloads / "drawings.csv", ["drawing_id", "source", "family", "url", "pdf_page", "clip_pt", "dpi",
                                           "width", "height", "png_sha256", "raw_sha256", "note"], drawings)
    return sources, drawings


# ---------------------------------------------------------------- source groups
def package_rows(package=PACKAGE):
    from .source_exclusions import SourceExclusions

    exclusions = SourceExclusions()
    rows = []
    inventory = package / "图纸清单.csv"
    if exclusions.excludes(inventory):
        raise ValueError("Drawing inventory is excluded")
    for row in read_csv(inventory):
        if (row.get("split") == "sealed" or exclusions.excludes(row.get("source"))
                or exclusions.excludes(package / row["file"], row["sha256"])):
            continue
        if sha256(package / row["file"]) != row["sha256"]:
            raise ValueError(f"Package image differs from its listed digest: {row['file']}")
        rows.append(row)
    return rows


def package_drawing_id(file):
    stem = Path(file).stem
    parts = stem.split("_")
    base = f"{parts[0]}_{parts[1]}".lower()
    suffix = "".join(ch for ch in parts[-1] if ch.isdigit())
    if stem.startswith("TBB_EXTRA"):
        return f"tbbx_{parts[2].lower()}"
    if stem.startswith(("TUP", "SEC", "HUAPU", "KUNYOU")):
        return base
    return f"{base}_{suffix}" if suffix else base


def assign_groups(package_list, download_list, holdout=HOLDOUT_FAMILIES):
    """Return one row per candidate image; whole source families go to holdout, never split."""
    rows, seen = [], set()
    for row in package_list:
        family = row["source_family"]
        if row["split"] == "reference_only":
            disposition = "reference_only"
        elif family in holdout:
            disposition = "holdout_internal"
        else:
            disposition = "train_candidate"
        drawing_id = package_drawing_id(row["file"]) if disposition != "reference_only" else ""
        rows.append({"drawing_id": drawing_id, "origin": "package", "family": family, "source": row["source"],
                     "file": row["file"], "page": row["source_pdf_page"], "disposition": disposition,
                     "sha256": row["sha256"]})
    for row in download_list:
        if row["family"] in holdout:
            raise ValueError("Holdout families must come from the material package")
        disposition = "reference_only" if row["drawing_id"] in REFERENCE_ONLY else "train_candidate"
        rows.append({"drawing_id": row["drawing_id"], "origin": "download", "family": row["family"],
                     "source": row["source"], "file": f"png/{row['drawing_id']}.png", "page": row["pdf_page"],
                     "disposition": disposition, "sha256": row["png_sha256"]})
    families = {}
    for row in rows:
        if row["drawing_id"]:
            if row["drawing_id"] in seen:
                raise ValueError(f"Duplicate drawing ID: {row['drawing_id']}")
            seen.add(row["drawing_id"])
        if row["disposition"] != "reference_only":
            families.setdefault(row["family"], set()).add(row["disposition"])
    split = [family for family, values in families.items() if len(values) > 1]
    if split:
        raise ValueError(f"Source families split across train and holdout: {split}")
    missing = set(holdout) - {f for f, v in families.items() if v == {"holdout_internal"}}
    if missing:
        raise ValueError(f"Holdout families have no candidate images: {sorted(missing)}")
    return rows


GROUP_FIELDS = ["drawing_id", "origin", "family", "source", "file", "page", "disposition", "sha256"]


def write_groups(root=ROOT, package=PACKAGE, downloads=DOWNLOADS):
    rows = assign_groups(package_rows(package), read_csv(downloads / "drawings.csv"))
    write_csv(root / "source_groups.csv", GROUP_FIELDS, [[row[k] for k in GROUP_FIELDS] for row in rows])
    return rows


def candidate_path(row, package=PACKAGE, downloads=DOWNLOADS):
    return (package if row["origin"] == "package" else downloads) / row["file"]


# ---------------------------------------------------------------- dedup
def hash_distance(a, b):
    return (int(a, 16) ^ int(b, 16)).bit_count()


def nearest(hashes, references):
    """For each candidate hash, the closest reference by Hamming distance (excluding itself)."""
    result = {}
    for key, value in hashes.items():
        best = min(((hash_distance(value, other), name) for name, other in references.items() if name != key),
                   default=(64, ""))
        result[key] = {"distance": best[0], "match": best[1]}
    return result


def protected_views():
    """Gray rasters of the 18 R5 training originals and the protected pages P25/P26/P57/P59/P62."""
    import pymupdf

    from .catalog_real import image_view
    from .dataset import COMPILATION

    views = {}
    manifest = json.loads((R5_ROOT / "manifest.json").read_text(encoding="utf-8"))
    for row in manifest["drawings"]:
        views[f"r5_{row['drawing_id']}"] = cv2.cvtColor(read_image(R5_ROOT / row["image"]), cv2.COLOR_BGR2GRAY)
    review = json.loads((R5_ROOT / "review.json").read_text(encoding="utf-8"))
    xrefs = {**review["review_xrefs"], "25": None, "57": 705, "59": 723}
    with pymupdf.open(COMPILATION) as pdf:
        for page in PROTECTED_PAGES:
            views[f"protected_p{page:03}"] = image_view(pdf, page, xrefs.get(str(page)))
    return views


def dedup(root=ROOT):
    from .source_exclusions import SourceExclusions

    exclusions = SourceExclusions()
    rows = [row for row in read_csv(root / "source_groups.csv")
            if row.get("split") != "sealed" and not exclusions.excludes(
                candidate_path(row), row.get("source_sha256"), row.get("png_sha256"), row.get("sha256"))]
    hashes, families = {}, {}
    for row in rows:
        key = row["drawing_id"] or f"ref:{Path(row['file']).stem}"
        gray = cv2.cvtColor(read_image(candidate_path(row)), cv2.COLOR_BGR2GRAY)
        hashes[key] = perceptual_hash(gray)
        families[key] = row["family"]
    protected = {name: perceptual_hash(gray) for name, gray in protected_views().items()}
    against_protected = nearest(hashes, protected)
    internal = nearest(hashes, hashes)
    flags = []
    for key in hashes:
        if against_protected[key]["distance"] <= NEAR_DUPLICATE_BITS:
            flags.append({"drawing": key, "against": against_protected[key]["match"],
                          "distance": against_protected[key]["distance"], "kind": "protected_or_r5"})
        match = internal[key]["match"]
        if internal[key]["distance"] <= NEAR_DUPLICATE_BITS and families.get(match) != families[key]:
            flags.append({"drawing": key, "against": match, "distance": internal[key]["distance"],
                          "kind": "cross_family"})
    report = {"threshold_bits": NEAR_DUPLICATE_BITS, "hashes": hashes, "protected_hashes": protected,
              "nearest_protected": against_protected, "nearest_internal": internal, "flags": flags}
    write_json(root / "dedup.json", report)
    return report


# ---------------------------------------------------------------- holdout freeze
def freeze_holdout(root=ROOT, stage="selection"):
    """Stage 'selection' binds holdout images before annotation; 'labels' binds their reference boxes."""
    rows = [row for row in read_csv(root / "source_groups.csv") if row["disposition"] == "holdout_internal"]
    if {row["family"] for row in rows} != set(HOLDOUT_FAMILIES):
        raise ValueError("Holdout rows do not match the declared families")
    cases = [{"drawing_id": row["drawing_id"], "family": row["family"], "file": row["file"],
              "sha256": sha256(candidate_path(row))} for row in rows]
    purpose = "same-genre internal development validation; not an independent test"
    if stage == "selection":
        path = root / "holdout_selection.json"
        data = {"purpose": purpose, "families": list(HOLDOUT_FAMILIES),
                "groups_sha256": sha256(root / "source_groups.csv"), "cases": cases}
    else:
        selection = root / "holdout_selection.json"
        receipt = verify_receipt(selection)
        selected = {c["drawing_id"]: c["sha256"] for c in json.loads(selection.read_text(encoding="utf-8"))["cases"]}
        if selected != {c["drawing_id"]: c["sha256"] for c in cases}:
            raise ValueError("Holdout images differ from the frozen selection")
        for case in cases:
            labels = root / "labels" / f"{case['drawing_id']}.txt"
            if sha256(root / "images" / f"{case['drawing_id']}.png") != case["sha256"]:
                raise ValueError(f"Holdout image copy differs: {case['drawing_id']}")
            case["labels_sha256"] = sha256(labels)
            case["boxes"] = len(labels.read_text(encoding="ascii").splitlines())
        path = root / "holdout_freeze.json"
        data = {"purpose": purpose, "selection_sha256": receipt, "families": list(HOLDOUT_FAMILIES),
                "evaluation": {"confidence": 0.25, "same_class_iou": 0.5, "whole_image": True}, "cases": cases}
    receipt_path = path.with_suffix(".sha256")
    if path.exists() or receipt_path.exists():
        raise FileExistsError(path)
    write_json(path, data)
    receipt_path.write_text(sha256(path) + "\n", encoding="ascii", newline="\n")
    return path


def verify_receipt(path):
    digest = sha256(path)
    if digest != Path(path).with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise ValueError(f"{path} differs from its receipt")
    return digest


# ---------------------------------------------------------------- annotation helpers
def ink_mask(gray, threshold=None):
    if threshold is None:
        threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        # Otsu returns the dark level itself (0) for a purely two-tone image; fall back to mid-grey there.
        threshold = min(threshold, 200) if threshold >= 1 else 128
    return (gray < threshold).astype(np.uint8)


def stroke_width(mask):
    """Median length of ink runs across rows and columns, i.e. the drawn line thickness."""
    def runs(m):
        padded = np.pad(m.astype(np.int8), ((0, 0), (1, 1)))
        diff = np.diff(padded, axis=1)
        starts, ends = np.nonzero(diff == 1), np.nonzero(diff == -1)
        return ends[1] - starts[1]

    lengths = np.concatenate([runs(mask), runs(mask.T)])
    return max(1, int(np.median(lengths))) if len(lengths) else 2


def lead_trim(mask, thickness=None):
    """Drop edge rows/columns that hold only a thin lead (the external wire) entering the symbol."""
    def extents(m, axis):
        filled = m.any(axis=axis)
        first = m.argmax(axis=axis)
        last = m.shape[axis] - 1 - np.flip(m, axis=axis).argmax(axis=axis)
        return np.where(filled, last - first + 1, 0)

    rows, cols = extents(mask, 1), extents(mask, 0)
    if thickness is None:
        thickness = stroke_width(mask)
    limit = max(3, thickness * 2)
    top, bottom, left, right = 0, len(rows), 0, len(cols)
    while top < bottom - 1 and rows[top] <= limit:
        top += 1
    while bottom - 1 > top and rows[bottom - 1] <= limit:
        bottom -= 1
    while left < right - 1 and cols[left] <= limit:
        left += 1
    while right - 1 > left and cols[right - 1] <= limit:
        right -= 1
    return top, bottom, left, right


def tighten(gray, box, margin=1, trim=True):
    """Shrink a rough box to the ink it contains (minus thin external leads), keeping a small margin."""
    x0, y0, x1, y1 = box
    mask = ink_mask(gray)[y0:y1, x0:x1]
    if not mask.any():
        return tuple(box)
    oy, ox = 0, 0
    if trim:
        for _ in range(2):
            top, bottom, left, right = lead_trim(mask)
            mask = mask[top:bottom, left:right]
            oy, ox = oy + top, ox + left
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return tuple(box)
    h, w = gray.shape
    return (max(0, x0 + ox + int(xs.min()) - margin), max(0, y0 + oy + int(ys.min()) - margin),
            min(w, x0 + ox + int(xs.max()) + 1 + margin), min(h, y0 + oy + int(ys.max()) + 1 + margin))


COLORS = [(255, 0, 0), (0, 150, 0), (0, 0, 255), (150, 0, 150), (0, 140, 140), (0, 110, 255), (255, 0, 255),
          (40, 40, 40), (128, 128, 0), (0, 170, 255), (200, 80, 0), (90, 0, 200), (0, 90, 30)]


def overlay(image, boxes, numbered=False, scale=1.0):
    canvas = image.copy()
    if scale != 1.0:
        canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for i, (category, x0, y0, x1, y1) in enumerate(boxes):
        color = COLORS[category % len(COLORS)] if category >= 0 else (0, 0, 255)
        p0, p1 = (round(x0 * scale), round(y0 * scale)), (round(x1 * scale), round(y1 * scale))
        cv2.rectangle(canvas, p0, p1, color, 1)
        text = str(i) if numbered else str(category)
        cv2.putText(canvas, text, (p0[0], max(9, p0[1] - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return canvas


def grid(image, step=50):
    canvas = image.copy()
    h, w = canvas.shape[:2]
    for x in range(0, w, step):
        cv2.line(canvas, (x, 0), (x, h), (200, 200, 255) if x % (step * 2) else (120, 120, 255), 1)
        cv2.putText(canvas, str(x), (x + 1, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 200), 1)
    for y in range(0, h, step):
        cv2.line(canvas, (0, y), (w, y), (200, 255, 200) if y % (step * 2) else (100, 200, 100), 1)
        cv2.putText(canvas, str(y), (1, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 120, 0), 1)
    return canvas


def grid_views(root=ROOT, ids=None, work=WORK / "grid", step=50):
    rows = [r for r in read_csv(root / "source_groups.csv") if r["drawing_id"] and (not ids or r["drawing_id"] in ids)]
    for row in rows:
        image = read_image(candidate_path(row))
        scale = 2 if image.shape[1] < 900 else 1
        if scale > 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        canvas = grid(image, step * scale)
        if scale > 1:  # relabel ticks with native pixel coordinates
            for x in range(0, canvas.shape[1], step * scale):
                cv2.rectangle(canvas, (x + 1, 0), (x + 30, 12), (255, 255, 255), -1)
                cv2.putText(canvas, str(x // scale), (x + 1, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 200), 1)
            for y in range(0, canvas.shape[0], step * scale):
                cv2.rectangle(canvas, (0, y + 1), (30, y + 12), (255, 255, 255), -1)
                cv2.putText(canvas, str(y // scale), (1, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 120, 0), 1)
        write_png(work / f"{row['drawing_id']}.png", canvas)
    return [r["drawing_id"] for r in rows]


# ---------------------------------------------------------------- labels and manifest
def parse_annotations(spec, gray_by_id, class_count):
    """Spec boxes are [class, x0, y0, x1, y1(, mode)] in native pixels; mode tight (default), trim or raw."""
    labelled = {}
    for drawing_id, entry in spec.items():
        gray = gray_by_id[drawing_id]
        h, w = gray.shape
        boxes = []
        for item in entry["boxes"]:
            category, *box = item[:5]
            box = [max(0, min(w, box[0])), max(0, min(h, box[1])), max(0, min(w, box[2])), max(0, min(h, box[3]))]
            mode = item[5] if len(item) > 5 else entry.get("mode", "tight")
            if mode != "raw":
                box = list(tighten(gray, box, trim=mode == "trim"))
            boxes.append((int(category), *map(int, box)))
        validate_boxes(boxes, w, h, class_count)
        labelled[drawing_id] = boxes
    return labelled


def yolo_text(boxes, width, height):
    return "".join(f"{c} {(a + b2) / 2 / width:.7f} {(b + d) / 2 / height:.7f} {(b2 - a) / width:.7f} "
                   f"{(d - b) / height:.7f}\n" for c, a, b, b2, d in boxes)


def load_spec(root=ROOT, spec_path=None):
    path = spec_path or root / "annotations.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def preview(root=ROOT, spec_path=None, ids=None, work=WORK / "preview"):
    """Write box overlays (2x for small images) for a draft annotation file without touching the manifest."""
    _, spec = load_spec(root, spec_path)
    groups = {r["drawing_id"]: r for r in read_csv(root / "source_groups.csv") if r["drawing_id"]}
    chosen = {k: v for k, v in spec["drawings"].items() if not ids or k in ids}
    images = {k: read_image(candidate_path(groups[k])) for k in chosen}
    labelled = parse_annotations(chosen, {k: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for k, v in images.items()},
                                 len(class_names()))
    for k, boxes in labelled.items():
        w = images[k].shape[1]
        write_png(work / f"{k}.png", overlay(images[k], boxes, scale=2.0 if w < 1000 else 1.0))
    return labelled


def build(root=ROOT, spec_path=None, work=WORK):
    names = class_names()
    spec_path, spec = load_spec(root, spec_path)
    groups = {r["drawing_id"]: r for r in read_csv(root / "source_groups.csv") if r["drawing_id"]}
    downloads = {r["drawing_id"]: r for r in read_csv(DOWNLOADS / "drawings.csv")}
    unknown = set(spec["drawings"]) - groups.keys()
    if unknown:
        raise ValueError(f"Annotations name unknown drawings: {sorted(unknown)}")
    images = {k: read_image(candidate_path(groups[k])) for k in spec["drawings"]}
    gray = {k: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for k, v in images.items()}
    labelled = parse_annotations(spec["drawings"], gray, len(names))
    drawings = []
    totals = {"train": Counter(), "holdout_internal": Counter()}
    family_sets = {"train": {}, "holdout_internal": {}}
    for drawing_id, boxes in labelled.items():
        group = groups[drawing_id]
        if group["disposition"] not in {"train_candidate", "holdout_internal"}:
            raise ValueError(f"{drawing_id} is reference-only")
        split = "train" if group["disposition"] == "train_candidate" else "holdout_internal"
        image = images[drawing_id]
        h, w = image.shape[:2]
        image_path, label_path = root / "images" / f"{drawing_id}.png", root / "labels" / f"{drawing_id}.txt"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(candidate_path(group), image_path)
        label_path.write_text(yolo_text(boxes, w, h), encoding="ascii", newline="\n")
        write_png(work / "overlays" / f"{drawing_id}.png", overlay(image, boxes, scale=2.0 if w < 1000 else 1.0))
        counts = Counter(names[b[0]] for b in boxes)
        totals[split].update(counts)
        for name in counts:
            family_sets[split].setdefault(name, set()).add(group["family"])
        dl = downloads.get(drawing_id, {})
        drawings.append({
            "drawing_id": drawing_id, "origin": group["origin"], "source": group["source"],
            "source_file": group["file"], "source_sha256": group["sha256"], "url": dl.get("url", ""),
            "page": group["page"], "family": group["family"], "split": split, "width": w, "height": h,
            "counts": dict(sorted(counts.items())), "note": spec["drawings"][drawing_id].get("note", ""),
            "image": f"images/{drawing_id}.png", "labels": f"labels/{drawing_id}.txt",
            "image_sha256": sha256(image_path), "labels_sha256": sha256(label_path)})
    freeze = root / "holdout_freeze.json"
    manifest = {"schema_version": 1, "round": "r6", "training_names": names,
                "source_groups_sha256": sha256(root / "source_groups.csv"), "annotations_sha256": sha256(spec_path),
                "holdout_freeze_sha256": sha256(freeze) if freeze.exists() else None,
                "box_convention": "device body incl. its own earth/terminal mark; external leads excluded (gbt_core)",
                "drawings": drawings}
    write_json(root / "manifest.json", manifest)
    summary = {split: {"drawings": sum(d["split"] == split for d in drawings),
                       "boxes": dict(sorted(totals[split].items())),
                       "families": {k: sorted(v) for k, v in sorted(family_sets[split].items())}} for split in totals}
    write_json(root / "counts.json", summary)
    return manifest, summary


def verify_manifest(root=ROOT):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    names = manifest["training_names"]
    if names != class_names()[:len(names)]:
        raise ValueError("Manifest class order differs from the catalog")
    if sha256(root / "source_groups.csv") != manifest["source_groups_sha256"]:
        raise ValueError("Source groups changed after the manifest")
    groups = {r["drawing_id"]: r for r in read_csv(root / "source_groups.csv") if r["drawing_id"]}
    if {d["family"] for d in manifest["drawings"] if d["split"] == "train"} & set(HOLDOUT_FAMILIES):
        raise ValueError("Holdout family leaked into training")
    for row in manifest["drawings"]:
        if groups[row["drawing_id"]]["family"] != row["family"]:
            raise ValueError(f"Family mismatch for {row['drawing_id']}")
        if sha256(root / row["image"]) != row["image_sha256"] or sha256(root / row["labels"]) != row["labels_sha256"]:
            raise ValueError(f"Bytes changed for {row['drawing_id']}")
    if manifest["holdout_freeze_sha256"] != verify_receipt(root / "holdout_freeze.json"):
        raise ValueError("Manifest is not bound to the holdout freeze")
    frozen = {c["drawing_id"]: c for c in json.loads((root / "holdout_freeze.json").read_text(encoding="utf-8"))["cases"]}
    held = {row["drawing_id"]: row for row in manifest["drawings"] if row["split"] == "holdout_internal"}
    if held.keys() != frozen.keys():
        raise ValueError("Holdout drawings differ from the freeze")
    for drawing_id, row in held.items():
        if frozen[drawing_id]["sha256"] != row["image_sha256"] or frozen[drawing_id]["labels_sha256"] != row["labels_sha256"]:
            raise ValueError(f"Holdout {drawing_id} differs from the freeze")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("render", "groups", "dedup", "build", "verify"):
        sub.add_parser(name)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--stage", choices=["selection", "labels"], required=True)
    for name in ("grid", "preview"):
        sub.add_parser(name).add_argument("ids", nargs="*")
    args = parser.parse_args()
    if args.command == "render":
        sources, drawings = render()
        print(f"{len(sources)} sources, {len(drawings)} rendered drawings")
    elif args.command == "groups":
        print(Counter(row["disposition"] for row in write_groups()))
    elif args.command == "dedup":
        print(json.dumps(dedup()["flags"], ensure_ascii=False, indent=1))
    elif args.command == "freeze":
        print(freeze_holdout(stage=args.stage))
    elif args.command == "grid":
        print(grid_views(ids=set(args.ids)))
    elif args.command == "preview":
        for k, boxes in preview(ids=set(args.ids)).items():
            print(k, dict(Counter(b[0] for b in boxes)))
    elif args.command == "build":
        print(json.dumps(build()[1], ensure_ascii=False, indent=1))
    elif args.command == "verify":
        print(f"{len(verify_manifest()['drawings'])} drawings verified")


if __name__ == "__main__":
    main()
