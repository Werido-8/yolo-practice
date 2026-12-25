"""R7 real-drawing data: new public downloads, the gemini page package, source groups, dedup,
frozen checkpoint-selection and holdout groups, annotation helpers and the R7 whole-image manifest.

Images, downloads, labels and manifests stay local (DOCS/, data/original_labels/, runs/ are ignored).
The gemini folder with the two independent CAD drawings is never listed or read here: those files are
sealed in the local manifest and refused by infer, the Web UI and review merge.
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
from .dataset import sha256
from .r6_data import (
    DOWNLOADS as R6_DOWNLOADS, ROOT as R6_ROOT, hash_distance, overlay, protected_views, read_csv, read_image,
    tighten, write_csv, write_json, write_png, yolo_text,
)

ROOT = Path("data/original_labels/r7")
DOWNLOADS = Path("DOCS/r7_downloads")
GEMINI = Path("DOCS/电气图/一次接线图训练与测试素材包_gemini")
WORK = Path("runs/r7_data")
DPI = 300
NEAR_DUPLICATE_BITS = 10

# Public download attempts on 2026-12-23. TLS, 403 and browser checks were not bypassed.
DOWNLOAD_ATTEMPTS = [
    ("SIEMENS_8DJH", "西门子 8DJH 环网柜样本", "https://assets.new.siemens.com/siemens/assets/api/uuid:"
     "2de02ed9-0f92-4f17-be19-7ccbaabfdbb4/8djh-12-2022-10-cn.pdf", "failed", "TLS handshake failed"),
    ("ABB_SAFERING", "ABB SafeRing/SafePlus Air 样本", "https://library.e.abb.com/public/6947c5d17d90446aa229c943310cbdeb/"
     "D750%20SafeRing-SafePlus%20Air%2012kV%20630_Catalogue_ZH_1YVA000027_REV%20A_02-2026_web_26.02.10.pdf",
     "failed", "HTTP 403"),
    ("ABB_SFG", "ABB SFG 三工位负荷开关样本", "https://library.e.abb.com/public/8a16f109556148ff9f0bcb275022a859/"
     "1YXA000013_SF6_Catalogue_ZH_REV%20B_STC%2011-2020.pdf", "downloaded", "p4 RMU network single-lines"),
    ("ABB_SECTOS", "ABB Sectos NXB/NXBD 柱上负荷开关样本", "https://library.e.abb.com/public/"
     "75d760b3bcd24d0d99440570d3038cb3/Sectos_Catalogue_ZH_1YHA000354_REV%20D%2012-2021.pdf",
     "downloaded", "p5 load-switch application single-lines"),
    ("ABB_MNS2", "ABB MNS 2.0 低压开关柜", "https://library.e.abb.com/public/0047ce7b57df488e9a2d646ef2830411/"
     "1SXF900001C2006_082014_MNS2.0.pdf", "downloaded", "same catalogue as package ABB P014-P020; not added again"),
    ("ABB_MNSE", "ABB MNS-E 低压动力配电及控制箱", "https://library.e.abb.com/public/d893984657a549d59f47b4ad31714a17/"
     "1SXF900003C2004_072011_MNS-E.pdf", "downloaded", "motor-circuit scheme tables p6-p21"),
    ("ABB_MCC_GUIDE", "ABB MNS-MCC 应用指南", "https://new.abb.com/docs/librariesprovider84/lpls/"
     "mns-mcc-%E5%BA%94%E7%94%A8%E6%8C%87%E5%8D%97.pdf?sfvrsn=2", "downloaded", "no single-line page"),
    ("RENLE_GCS", "雷诺尔 GCS 样本", "https://www.renle.com/DEMO/download/BOOK/ALBUM/Y-GCS.pdf", "failed", "HTTP 404"),
    ("SEC_MNS", "上海电气 MNS 资料", "https://www.shanghai-electric.com/group/upload/resources/file/2025/04/30//111173.pdf",
     "failed", "HTTP 521"),
    ("SEC_SVC", "上海电气 SVC 资料", "https://www.shanghai-electric.com/group/upload/resources/file/2025/04/30//111224.pdf",
     "failed", "TLS handshake failed"),
    ("ABB_UNIGEAR", "ABB UniGear ZS1 技术规范", "https://library.e.abb.com/public/5c7a75dcfd52cd78c1257b1300573b86/"
     "UniGear%20ZS1%20Specification_Rev.%20H.pdf", "downloaded",
     "same product source as gemini UniGear pages; grouped with them, no extra page added"),
    ("CNC_KYN28", "CNC KYN28-12 样本", "https://cncele.com/uploads/KYN28-12-Metalclad-AC-Enclosed-Switchgeare.pdf",
     "failed", "HTTP 301 then TLS handshake failed"),
    ("DANOTHERM_NER", "Danotherm 中性点接地电阻样本", "https://astrolkwx.com/wp-content/uploads/NER-Product-catalogue.pdf",
     "downloaded", "no usable single-line page"),
    ("EATON_HRG", "Eaton 高阻接地资料", "https://www.eaton.com/content/dam/eaton/services/eess/eess-documents/"
     "vol12-tab16.pdf", "failed", "HTTP 403"),
    ("CNC_HXGN15", "CNC HXGN15 环网柜样本", "https://cncele.com/uploads/HXGN15-Ring-Main-Unit.pdf", "failed",
     "TLS handshake failed"),
    ("RENLE_RNMV", "雷诺尔高压软起动资料（5 个链接）", "https://renle.com/upload/202505/20250506152047867.pdf",
     "failed", "HTTP 404 for all five search-result links"),
    ("SIEMENS_NXAIRS", "西门子 NXAirS LP 样本", "https://assets.new.siemens.com/siemens/assets/api/uuid:"
     "5b3b6ace-f1fc-487e-af53-d1b4197d0dd1/nxairs-lp-sample-cn.pdf", "downloaded",
     "only secondary schematics and dimension drawings; no single-line page"),
    ("ABB_1SFC132013", "ABB 软起动器选型样本", "https://library.e.abb.com/public/f0d0de05bd5811b5c1257e1b00410a58/"
     "1SFC132013B2001.pdf", "downloaded", "comparison tables only; no single-line page"),
]

DOWNLOAD_FAMILY = {"ABB_SFG": "DL7_ABB_SFG", "ABB_SECTOS": "DL7_ABB_SECTOS", "ABB_MNSE": "DL7_ABB_MNSE"}

# (drawing_id, source, pdf page, clip in PDF points, note)
PDF_RENDERS = [
    ("sfg_p004a", "ABB_SFG", 4, (30, 370, 565, 795), "环网负荷开关网络一次图（左半页）"),
    ("sfg_p004b", "ABB_SFG", 4, (625, 425, 1180, 700), "环网负荷开关网络一次图（右半页）"),
    ("sectos_p005", "ABB_SECTOS", 5, (40, 338, 542, 752), "柱上负荷开关应用一次图"),
    *[(f"mnse_p{page:03}", "ABB_MNSE", page, (50, 95, 562, 760), "电动机回路一次方案表")
      for page in (6, 7, 8, 10, 12, 14, 15, 17)],
]

# Gemini folders 01-04 (training candidates) and 06 (legend, reference only). Entries are
# (folder prefix, 1-based index in the sorted folder, drawing_id, family, rotate_180, note).
# GEMINI_CROPS keeps only the single-line region of pages that also carry layout drawings.
GEMINI_PAGES = [
    ("01", 1, "gm_chint_01", "GM_CHINT_MV", False, "正泰中压开关柜一次方案 01-07"),
    ("01", 2, "gm_chint_02", "GM_CHINT_MV", False, "正泰中压开关柜一次方案 08-14 与工程实例"),
    ("01", 3, "gm_unigear_01", "GM_ABB_UNIGEAR", False, "UniGear 主接线方案 001-010"),
    ("01", 4, "gm_unigear_02", "GM_ABB_UNIGEAR", False, "UniGear 主接线方案 011-016"),
    ("01", 5, "gm_unigear_03", "GM_ABB_UNIGEAR", False, "UniGear 主接线方案 021-030"),
    ("01", 6, "gm_unigear_04", "GM_ABB_UNIGEAR", False, "UniGear 主接线方案 031-040"),
    ("01", 7, "gm_mvnex_01", "GM_SCHNEIDER_MV", False, "MVnex 12kV 进出线柜 001-008"),
    ("01", 8, "gm_mvnex_02", "GM_SCHNEIDER_MV", False, "MVnex 12kV 母线 PT 与避雷器柜 053-058"),
    ("01", 9, "gm_mvnex_03", "GM_SCHNEIDER_MV", False, "MVnex 550 紧凑型方案 p37"),
    ("01", 10, "gm_mvnex_04", "GM_SCHNEIDER_MV", False, "MVnex 550 紧凑型方案 p39"),
    ("02", 1, "gm_yineng_01", "GM_YINENG_TBBZ", False, "毅能 TBBZ 电容器与电抗器"),
    ("02", 2, "gm_delle_01", "GM_DELLE", False, "德勒 TBB10 电容器与电抗器"),
    ("02", 3, "gm_acrel_01", "GM_ACREL", False, "安科瑞 AZCL 低压电容补偿"),
    ("02", 4, "gm_lzgw_01", "GM_LZ_GREATWALL", False, "兰州长城 35kV 变电站主接线"),
    ("03", 1, "gm_snplant_01", "GM_SCHNEIDER_PLANT", True, "施耐德火电厂 380V PC/MCC 1（原页倒置，转正）"),
    ("03", 2, "gm_snplant_02", "GM_SCHNEIDER_PLANT", True, "施耐德火电厂 380V PC/MCC 2（原页倒置，转正）"),
    ("03", 3, "gm_delle_02", "GM_DELLE", False, "德勒 GCK MCC 电动机主电路 1"),
    ("03", 4, "gm_delle_03", "GM_DELLE", False, "德勒 GCK MCC 电动机主电路 2"),
    ("04", 1, "gm_sgcc_01", "GM_SGCC_SD", False, "国网山东 10kV 高供低计箱变"),
    ("04", 2, "gm_sgcc_02", "GM_SGCC_SD", False, "国网山东 10kV 高供高计箱变"),
    ("04", 3, "gm_sgcc_03", "GM_SGCC_SD", False, "国网山东 10kV 台架变"),
    ("04", 4, "gm_sgcc_04", "GM_SGCC_SD", False, "国网山东 10kV 高供高计配电室"),
    ("06", 1, "gm_legend_01", "GM_ABB_UNIGEAR", False, "UniGear 符号图例页（只作核对）"),
]
GEMINI_REFERENCE = {"gm_legend_01"}
GEMINI_CROPS = {"gm_yineng_01": (300, 480, 2150, 1620)}
# Dense 380 V plant tables: device symbols are 10-16 px at 300 DPI and the motors are drawn as kW
# circles without an M mark, so these pages are recorded but not labelled in R7.
GEMINI_EXCLUDED = {"gm_snplant_01": "symbols below labelling scale; motors drawn as unlabelled kW circles",
                   "gm_snplant_02": "symbols below labelling scale; motors drawn as unlabelled kW circles",
                   **{f"gm_delle_0{k}": "low-resolution catalogue page; symbols 8-20 px, below labelling scale"
                      for k in (1, 2, 3)},
                   "gm_acrel_01": "compensator control wiring (secondary circuit), not a primary single-line diagram"}

# Frozen before training. Selection families drive checkpoint selection and early stopping, the
# holdout families are evaluated once after training. Neither is ever used for training.
R6_HOLDOUT_FAMILIES = ("KUNYOU", "SEC18C")
SELECTION_FAMILIES = ("GM_LZ_GREATWALL", "GM_YINENG_TBBZ", "DL7_ABB_SECTOS")
R7_HOLDOUT_FAMILIES = ("GM_SGCC_SD",)
# Same-family selection pages, following the R6 P57/P59 precedent. The independent selection families
# above carry almost no motor and few load-switch positives, so two whole pages from each of those
# training families are moved out of training to give early stopping a signal on the new classes.
# They are recorded as same-family selection pages and are never cited as generalisation evidence.
SELECTION_SAME_FAMILY = ("mnse_p015", "mnse_p017", "sfg_p004b")
PURPOSE = "same-genre internal development validation; not an independent test"


def class_names(entries=None):
    entries = entries or load_catalog()
    names = {entry.class_id: entry.class_name for entry in entries}
    return [names[i] for i in range(len(names))]


def gemini_file(prefix, index, gemini=GEMINI):
    from .source_exclusions import SourceExclusions

    if prefix not in {"01", "02", "03", "04", "06"}:
        raise ValueError("Only gemini folders 01-04 and 06 may be read")
    exclusions = SourceExclusions()
    if exclusions.excludes(gemini):
        raise ValueError("Gemini source directory is excluded")
    folder, = [path for path in gemini.iterdir()
               if path.name.startswith(prefix + "_") and not exclusions.excludes(path) and path.is_dir()]
    source = sorted(path for path in folder.iterdir() if path.suffix.lower() == ".png")[index - 1]
    if exclusions.excludes(source):
        raise ValueError("Gemini source file is excluded")
    return source


# ---------------------------------------------------------------- render
def render(downloads=DOWNLOADS, gemini=GEMINI):
    import pymupdf
    from .source_exclusions import SourceExclusions

    exclusions = SourceExclusions()

    raw, out = downloads / "raw", downloads / "png"
    url = {source: link for source, _, link, _, _ in DOWNLOAD_ATTEMPTS}
    sources, drawings = [], []
    for source, title, link, status, note in DOWNLOAD_ATTEMPTS:
        pdf = raw / source / "src.pdf"
        pages, digest = "", ""
        if status == "downloaded" and not exclusions.excludes(pdf):
            with pymupdf.open(pdf) as doc:
                pages = doc.page_count
            digest = sha256(pdf)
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
        drawings.append([drawing_id, "download", source, DOWNLOAD_FAMILY[source], url[source], page,
                         " ".join(map(str, clip)), DPI, "", image.shape[1], image.shape[0], sha256(path),
                         sha256(pdf), note])
    for prefix, index, drawing_id, family, rotate, note in GEMINI_PAGES:
        source = gemini_file(prefix, index, gemini)
        if exclusions.excludes(source):
            continue
        image = read_image(source)
        if rotate:
            image = cv2.rotate(image, cv2.ROTATE_180)
        crop = GEMINI_CROPS.get(drawing_id)
        if crop:
            image = image[crop[1]:crop[3], crop[0]:crop[2]]
        path = out / f"{drawing_id}.png"
        write_png(path, image)
        drawings.append([drawing_id, "gemini", f"gemini_{prefix}_{index:02}", family, "", "",
                         " ".join(map(str, crop)) if crop else "", "300 (package)",
                         "180" if rotate else "", image.shape[1], image.shape[0], sha256(path), sha256(source),
                         note])
    write_csv(downloads / "sources.csv", ["source", "title", "url", "status", "note", "pdf_pages", "raw_sha256",
                                          "family"], sources)
    write_csv(downloads / "drawings.csv", ["drawing_id", "origin", "source", "family", "url", "pdf_page",
                                           "clip_pt", "dpi", "rotation", "width", "height", "png_sha256",
                                           "raw_sha256", "note"], drawings)
    return sources, drawings


# ---------------------------------------------------------------- groups
def disposition(family, drawing_id=""):
    if drawing_id in GEMINI_REFERENCE:
        return "reference_only"
    if drawing_id in GEMINI_EXCLUDED:
        return "excluded"
    if family in R6_HOLDOUT_FAMILIES:
        return "holdout_r6"
    if family in R7_HOLDOUT_FAMILIES:
        return "holdout_r7"
    if family in SELECTION_FAMILIES:
        return "selection"
    if drawing_id in SELECTION_SAME_FAMILY:
        return "selection_same_family"
    return "train"


GROUP_FIELDS = ["drawing_id", "origin", "family", "source", "file", "page", "disposition", "sha256"]


def assign_groups(r6_rows, r7_rows):
    rows, seen = [], set()
    for row in r6_rows:
        if row["disposition"] == "reference_only" or not row["drawing_id"]:
            continue
        rows.append({**row, "origin": "r6_" + row["origin"], "disposition": disposition(row["family"])})
    for row in r7_rows:
        rows.append({"drawing_id": row["drawing_id"], "origin": "r7_" + row["origin"], "family": row["family"],
                     "source": row["source"], "file": f"png/{row['drawing_id']}.png", "page": row["pdf_page"],
                     "disposition": disposition(row["family"], row["drawing_id"]), "sha256": row["png_sha256"]})
    families = {}
    for row in rows:
        if row["drawing_id"] in seen:
            raise ValueError(f"Duplicate drawing ID: {row['drawing_id']}")
        seen.add(row["drawing_id"])
        if row["disposition"] not in {"reference_only", "excluded", "selection_same_family"}:
            families.setdefault(row["family"], set()).add(row["disposition"])
    split = sorted(family for family, values in families.items() if len(values) > 1)
    if split:
        raise ValueError(f"Source families split across dispositions: {split}")
    for family in (*R6_HOLDOUT_FAMILIES, *SELECTION_FAMILIES, *R7_HOLDOUT_FAMILIES):
        if family not in families:
            raise ValueError(f"Declared family has no candidate drawing: {family}")
    for drawing_id in SELECTION_SAME_FAMILY:
        if drawing_id not in seen:
            raise ValueError(f"Declared same-family selection page is missing: {drawing_id}")
    return rows


def write_groups(root=ROOT):
    rows = assign_groups(read_csv(R6_ROOT / "source_groups.csv"), read_csv(DOWNLOADS / "drawings.csv"))
    write_csv(root / "source_groups.csv", GROUP_FIELDS, [[row[k] for k in GROUP_FIELDS] for row in rows])
    return rows


def candidate_path(row):
    from .r6_data import PACKAGE

    origin = row["origin"]
    if origin == "r6_package":
        return PACKAGE / row["file"]
    if origin == "r6_download":
        return R6_DOWNLOADS / row["file"]
    return DOWNLOADS / row["file"]


def groups(root=ROOT):
    return {row["drawing_id"]: row for row in read_csv(root / "source_groups.csv")}


# ---------------------------------------------------------------- dedup
def dedup(root=ROOT):
    from .source_exclusions import SourceExclusions

    exclusions = SourceExclusions()
    rows = [row for row in read_csv(root / "source_groups.csv")
            if row.get("split") != "sealed" and not exclusions.excludes(row.get("source"))
            and not exclusions.excludes(
                candidate_path(row), row.get("source_sha256"), row.get("png_sha256"), row.get("sha256"))]
    hashes = {row["drawing_id"]: perceptual_hash(cv2.cvtColor(read_image(candidate_path(row)), cv2.COLOR_BGR2GRAY))
              for row in rows}
    family = {row["drawing_id"]: row["family"] for row in rows}
    new = {row["drawing_id"] for row in rows if row["origin"].startswith("r7_")}
    protected = {name: perceptual_hash(gray) for name, gray in protected_views().items()}
    flags, nearest = [], {}
    for key in sorted(new):
        others = [(hash_distance(hashes[key], value), name) for name, value in hashes.items()
                  if name != key and family[name] != family[key]]
        others += [(hash_distance(hashes[key], value), name) for name, value in protected.items()]
        distance, match = min(others)
        nearest[key] = {"distance": distance, "match": match}
        if distance <= NEAR_DUPLICATE_BITS:
            flags.append({"drawing": key, "against": match, "distance": distance})
    report = {"threshold_bits": NEAR_DUPLICATE_BITS, "nearest_other_family_or_protected": nearest, "flags": flags,
              "hashes": hashes}
    write_json(root / "dedup.json", report)
    return report


# ---------------------------------------------------------------- freeze
def freeze(root=ROOT, stage="selection"):
    """'selection' binds the selection and holdout images; 'labels' binds their reference boxes."""
    from .source_exclusions import SourceExclusions

    exclusions = SourceExclusions()
    rows = [row for row in read_csv(root / "source_groups.csv")
            if row["disposition"] in {"selection", "selection_same_family", "holdout_r7"}]
    if any(row.get("split") == "sealed" or exclusions.excludes(row.get("source"))
           or exclusions.excludes(candidate_path(row), row.get("source_sha256"), row.get("png_sha256"))
           for row in rows):
        raise ValueError("The R7 freeze lists an excluded source")
    cases = [{"drawing_id": row["drawing_id"], "family": row["family"], "role": row["disposition"],
              "sha256": sha256(candidate_path(row))} for row in rows]
    data = {"purpose": PURPOSE, "selection_families": list(SELECTION_FAMILIES),
            "selection_same_family_pages": list(SELECTION_SAME_FAMILY),
            "holdout_r7_families": list(R7_HOLDOUT_FAMILIES), "holdout_r6_families": list(R6_HOLDOUT_FAMILIES),
            "groups_sha256": sha256(root / "source_groups.csv"),
            "evaluation": {"confidence": 0.25, "same_class_iou": 0.5, "whole_image": True, "tile_size": 896}}
    if stage == "selection":
        path = root / "split_selection.json"
    else:
        path = root / "split_freeze.json"
        selection = root / "split_selection.json"
        data["selection_sha256"] = verify_receipt(selection)
        chosen = {c["drawing_id"]: c["sha256"] for c in json.loads(selection.read_text(encoding="utf-8"))["cases"]}
        if chosen != {c["drawing_id"]: c["sha256"] for c in cases}:
            raise ValueError("Selection or holdout images differ from the frozen choice")
        for case in cases:
            labels = root / "labels" / f"{case['drawing_id']}.txt"
            if sha256(root / "images" / f"{case['drawing_id']}.png") != case["sha256"]:
                raise ValueError(f"Image copy differs: {case['drawing_id']}")
            case["labels_sha256"] = sha256(labels)
            case["boxes"] = len(labels.read_text(encoding="ascii").splitlines())
    data["cases"] = cases
    receipt = path.with_suffix(".sha256")
    if path.exists() or receipt.exists():
        raise FileExistsError(path)
    write_json(path, data)
    receipt.write_text(sha256(path) + "\n", encoding="ascii", newline="\n")
    return path


def verify_receipt(path):
    digest = sha256(path)
    if digest != Path(path).with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise ValueError(f"{path} differs from its receipt")
    return digest


# ---------------------------------------------------------------- annotation helpers
def template_matches(gray, template, threshold=0.8, scales=(1.0,)):
    """All non-overlapping matches of an ink template; vector-rendered symbols repeat pixel-exactly."""
    found = []
    for scale in scales:
        t = template if scale == 1.0 else cv2.resize(template, None, fx=scale, fy=scale,
                                                    interpolation=cv2.INTER_AREA)
        h, w = t.shape
        if h >= gray.shape[0] or w >= gray.shape[1]:
            continue
        score = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.nonzero(score >= threshold)
        found += [(float(score[y, x]), int(x), int(y), int(x + w), int(y + h)) for y, x in zip(ys, xs)]
    found.sort(reverse=True)
    kept = []
    for item in found:
        _, x0, y0, x1, y1 = item
        if all(min(x1, b[3]) - max(x0, b[1]) <= 0.3 * (x1 - x0) or min(y1, b[4]) - max(y0, b[2]) <= 0.3 * (y1 - y0)
               for b in kept):
            kept.append(item)
    return kept


def parse_annotations(spec, gray_by_id, class_count):
    """Boxes are [class, x0, y0, x1, y1(, mode)] in native pixels; mode tight (default), trim or raw."""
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


# ---------------------------------------------------------------- manifest
def build(root=ROOT, spec_path=None, work=WORK):
    names = class_names()
    spec_path = spec_path or root / "annotations.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    registry = groups(root)
    unknown = set(spec["drawings"]) - registry.keys()
    if unknown:
        raise ValueError(f"Annotations name unknown drawings: {sorted(unknown)}")
    images = {k: read_image(candidate_path(registry[k])) for k in spec["drawings"]}
    gray = {k: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for k, v in images.items()}
    labelled = parse_annotations(spec["drawings"], gray, len(names))
    drawings, totals, families = [], {}, {}
    for drawing_id, boxes in sorted(labelled.items()):
        group = registry[drawing_id]
        split = group["disposition"]
        if split not in {"train", "selection", "selection_same_family", "holdout_r6", "holdout_r7"}:
            raise ValueError(f"{drawing_id} cannot be labelled for use ({split})")
        image = images[drawing_id]
        h, w = image.shape[:2]
        image_path, label_path = root / "images" / f"{drawing_id}.png", root / "labels" / f"{drawing_id}.txt"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(candidate_path(group), image_path)
        label_path.write_text(yolo_text(boxes, w, h), encoding="ascii", newline="\n")
        write_png(work / "overlays" / f"{drawing_id}.png", overlay(image, boxes, scale=2.0 if w < 1000 else 1.0))
        counts = Counter(names[b[0]] for b in boxes)
        totals.setdefault(split, Counter()).update(counts)
        for name in counts:
            families.setdefault(split, {}).setdefault(name, set()).add(group["family"])
        entry = spec["drawings"][drawing_id]
        drawings.append({
            "drawing_id": drawing_id, "origin": group["origin"], "source": group["source"],
            "source_file": group["file"], "source_sha256": group["sha256"], "page": group["page"],
            "family": group["family"], "split": split, "width": w, "height": h,
            "counts": dict(sorted(counts.items())), "note": entry.get("note", ""),
            "exhaustive_classes": entry.get("exhaustive_classes", "all_enabled"),
            "image": f"images/{drawing_id}.png", "labels": f"labels/{drawing_id}.txt",
            "image_sha256": sha256(image_path), "labels_sha256": sha256(label_path)})
    freeze_path = root / "split_freeze.json"
    manifest = {"schema_version": 1, "round": "r7", "training_names": names,
                "source_groups_sha256": sha256(root / "source_groups.csv"), "annotations_sha256": sha256(spec_path),
                "split_freeze_sha256": sha256(freeze_path) if freeze_path.exists() else None,
                "r6_holdout_freeze_sha256": sha256(R6_ROOT / "holdout_freeze.json"),
                "box_convention": "device body incl. its own earth/terminal mark; external leads excluded (gbt_core)",
                "drawings": drawings}
    write_json(root / "manifest.json", manifest)
    summary = {split: {"drawings": sum(d["split"] == split for d in drawings),
                       "boxes": dict(sorted(totals[split].items())),
                       "families": {k: sorted(v) for k, v in sorted(families[split].items())}}
               for split in sorted(totals)}
    write_json(root / "counts.json", summary)
    return manifest, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("render", "groups", "dedup", "build"):
        sub.add_parser(name)
    stage = sub.add_parser("freeze")
    stage.add_argument("--stage", choices=["selection", "labels"], required=True)
    args = parser.parse_args()
    if args.command == "render":
        sources, drawings = render()
        print(f"{len(sources)} sources, {len(drawings)} drawings")
    elif args.command == "groups":
        print(Counter(row["disposition"] for row in write_groups()))
    elif args.command == "dedup":
        print(json.dumps(dedup()["flags"], ensure_ascii=False, indent=1))
    elif args.command == "freeze":
        print(freeze(stage=args.stage))
    elif args.command == "build":
        print(json.dumps(build()[1], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
