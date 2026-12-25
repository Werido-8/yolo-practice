"""Check, deduplicate and archive review packages exported by the Web UI. Never starts training.

A drawing becomes a training sample only after a whole-drawing approval, every model box is reviewed,
its source family is known, and no evaluation, selection or sealed
drawing shows the same figure.
"""

import argparse
import json
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256 as digest_of
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from .dataset import sha256
from .r6_data import hash_distance, yolo_text
from .r7_data import class_names
from .r8_data import (
    ARCHIVE, FEATURES, ISOLATED, PLANNED_SELECTION_FAMILIES, PRIORITY_CLASSES, ROOT, cached_features, merged_drawings, page_hash,
    pixel_digest, shortfalls,
)
from .webui_package import pending_sealed_digests, sealed_digest, source_guard, textbook_group
from .webui_review import (
    APPROVED_STATES, OPUS_REVIEW_NOTE, UNREVIEWED, box_iou, read_json, replay_actions, review_state, review_view, write_json,
)
from .source_exclusions import SourceExclusions

MIN_SIDE = 6
DUPLICATE_IOU = 0.9
CONFLICT_IOU = 0.8
# Fewer agreeing points than a certain match, but enough that a person must say whether it is the same figure.
SUSPECT_INLIERS = 20
NEAR_HASH_BITS = 6
MAX_MEMBER = 200 * 1024 * 1024
STATES = {"accepted": "可入库", "held": "暂缓，需补充", "duplicate": "重复，不重复计数",
          "evaluation": "测试集图纸，只记录纠错，不训练", "refused": "拒绝"}
# R8 may start only when all of these hold. They are planning thresholds, not accuracy guarantees.
MIN_NEW_DRAWINGS = 15
MIN_NEW_PRIORITY_BOXES = 40


class PackageError(ValueError):
    """The package as a whole cannot be read or trusted."""


def member(package, name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise PackageError(f"Invalid path in the package: {name}")
    try:
        info = package.getinfo(name)
    except KeyError as error:
        raise PackageError(f"Missing file in the package: {name}") from error
    if info.file_size > MAX_MEMBER:
        raise PackageError(f"File is too large: {name}")
    return package.read(info)


def label_problems(boxes, width, height):
    """boxes: (class name, x0, y0, x1, y1). Returns problems a person must fix before training."""
    problems = []
    for i, (name, x0, y0, x1, y1) in enumerate(boxes):
        where = f"{name} ({x0:.0f}, {y0:.0f})"
        if not (0 <= x0 < x1 <= width + 0.5 and 0 <= y0 < y1 <= height + 0.5):
            problems.append(f"标注框超出图纸：{where}")
            continue
        if min(x1 - x0, y1 - y0) < MIN_SIDE:
            problems.append(f"标注框小于 {MIN_SIDE} 像素：{where}")
        for other, *bounds in boxes[:i]:
            iou = box_iou((x0, y0, x1, y1), bounds)
            if name == other and iou >= DUPLICATE_IOU:
                problems.append(f"同一设备重复标注：{where}")
            elif name != other and iou >= CONFLICT_IOU:
                problems.append(f"同一位置有两个类别：{where} 与 {other}")
    return problems


def record_problems(record, manifest_row, names, labels):
    """The review record must replay to its own boxes, and the exported labels must equal them."""
    try:
        replayed = replay_actions(record, names)
    except (KeyError, TypeError, ValueError) as error:
        return [f"修改记录无法重放：{error}"], UNREVIEWED
    problems = []
    if replayed["review_state"] != review_state(record):
        problems.append("核对状态与修改记录不一致")
    if "review_state" in manifest_row and manifest_row["review_state"] != review_state(record):
        problems.append("核对状态与清单不一致")
    if replayed["final_boxes"] != record["final_boxes"]:
        problems.append("修改记录与最终标注框不一致")
    if not record.get("model") or not record.get("weights_sha256"):
        problems.append("缺少模型版本或权重指纹")
    width, height = manifest_row["width"], manifest_row["height"]
    expected = sorted((names.index(b["class"]), *b["bbox_px"]) for b in record["final_boxes"])
    label_lines = labels.decode("ascii").splitlines()
    canonical = yolo_text(expected, width, height)
    # Compare native exports as unordered rows before inverting their rounded coordinates.
    if sorted(line.split() for line in label_lines) == sorted(line.split() for line in canonical.splitlines()):
        return problems, replayed["review_state"]
    found = []
    for line in label_lines:
        category, *values = line.split()
        x, y, w, h = map(float, values)
        found.append((int(category), (x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height))
    found.sort()
    if len(found) != len(expected) or any(
            a[0] != b[0] or max(abs(p - q) for p, q in zip(a[1:], b[1:], strict=True)) > 1
            for a, b in zip(found, expected, strict=False)):
        problems.append("标签文件与核对记录不一致")
    return problems, replayed["review_state"]


def nearest_drawing(image, drawings, cache):
    """(match kind, drawing): identical, same_figure, suspect or None."""
    from .figure_match import features, same_figure, scan

    digest = pixel_digest(image)
    for drawing in drawings:
        if drawing["pixels_sha256"] == digest:
            return "identical", drawing
    by_id = {d["drawing_id"]: d for d in drawings}
    known = {d["drawing_id"]: cached_features(d["image_sha256"], d["image"], cache) for d in drawings}
    # Names of registry drawings never contain a space, so the probe cannot collide with one.
    ranked = scan({"new drawing": features(image)}, known) if known else []
    if ranked and same_figure(ranked[0]):
        return "same_figure", by_id[ranked[0]["b"]]
    if ranked and ranked[0]["inliers"] >= SUSPECT_INLIERS:
        return "suspect", by_id[ranked[0]["b"]]
    own = page_hash(image)
    for drawing in drawings:
        if own and drawing["page_hash"] and hash_distance(own, drawing["page_hash"]) <= NEAR_HASH_BITS:
            return "suspect", drawing
    return None, None


def family_key(name):
    return "user:" + re.sub(r"\s+", "_", name.strip()).casefold()


def judge(row, record, problems, status, match, drawings):
    """Decide one drawing's state. Returns (state, reasons, registry fields)."""
    kind, other = match
    reasons = list(problems)
    source = record["source"]
    if row["review_progress"]["remaining"]:
        reasons.append(f"还有 {row['review_progress']['remaining']} 个识别框没有核对")
    if status not in APPROVED_STATES:
        return "held", [*reasons, "尚无人工审核通过或 Opus 终审通过的记录，请检查全图有没有漏标设备"], {}
    if row.get("dataset_role") == "development_plant_p1":
        return "evaluation", ["厂内 P1 只用于开发观察，不进入训练"], {}
    textbook = textbook_group(row["source_sha256"], row["page"])
    if textbook and textbook[1] != "train":
        return "evaluation", ["教材的留出页或其关联页，不进入训练"], {}
    if other and kind in {"identical", "same_figure"}:
        target = next((d for d in drawings if d["drawing_id"] == other["duplicate_of"]), other) \
            if other.get("duplicate_of") else other
        if target["role"] in {"evaluation", "regression"}:
            return "evaluation", [f"与测试或回归图 {target['drawing_id']} 是同一张图", *reasons], \
                {"drawing_id": target["drawing_id"]}
        if kind == "same_figure" and target["boxes"] is not None or other.get("duplicate_of"):
            return "duplicate", [f"与已有标注图 {target['drawing_id']} 是同一张图"], {"drawing_id": target["drawing_id"]}
        role = "train" if target["role"] == "candidate_train" else target["role"]
        if target["family"] in PLANNED_SELECTION_FAMILIES:
            role = "candidate_selection"
        fields = {"drawing_id": target["drawing_id"], "family": target["family"], "document": target["document"],
                  "role": role}
    else:
        family = (source.get("source_name") or "").strip()
        document = f"file:{row['source_sha256']}"
        same_file = next((d for d in drawings if d["source_sha256"] == row["source_sha256"]), None)
        if kind == "suspect":
            reasons.append(f"疑似与 {other['drawing_id']} 同图，请确认来源")
        if same_file:
            # Another page of a registered file keeps that file's family role; textbook pages may only train.
            role = "train" if same_file["role"] in {"train", "regression", "candidate_train"} else same_file["role"]
            fields = {"drawing_id": f"review_{row['image_sha256'][:12]}", "document": same_file["document"],
                      "family": family_key(family) if family and role == "train" else same_file["family"],
                      "role": role}
        else:
            if not family:
                reasons.append("没有填写图纸来源，无法判断是否与测试集同源")
            family = family_key(family) if family else ""
            registered = {d["family"]: d["role"] for d in drawings if d["role"] in ISOLATED}
            fields = {"drawing_id": f"review_{row['image_sha256'][:12]}", "document": document, "family": family,
                      "role": registered.get(family, "train")}
        if fields["role"] == "evaluation":
            return "evaluation", ["与测试集同一来源，不进入训练", *reasons], fields
    wants_selection = "candidate_selection" in {row.get("split"), source.get("split"), record.get("role")}
    if wants_selection and fields["role"] != "candidate_selection":
        return "held", [*reasons, "选权候选需先在图纸登记中确认角色"], {}
    if fields["role"] == "candidate_selection":
        fields["split"] = "candidate_selection"
    return ("held" if reasons else "accepted"), reasons, fields


def inspect(path, *, root=ROOT, archive=ARCHIVE, cache=FEATURES):
    """Check every drawing of a package. Reads only; nothing is archived."""
    catalog = class_names()
    sealed, pending = sealed_digest(), pending_sealed_digests()
    exclusions = SourceExclusions()
    drawings = merged_drawings(root, archive)
    results, images = [], {}
    try:
        with ZipFile(path) as package:
            if len(set(package.namelist())) != len(package.namelist()):
                raise PackageError("Duplicate file names in the package")
            manifest = json.loads(member(package, "manifest.json"))
            version = manifest.get("package_version")
            if version not in {1, 2, 3}:
                raise PackageError("Unsupported review package version")
            names = manifest["training_names"]
            unknown = [n for n in names if n != "unknown" and n not in catalog]
            if unknown or len(names) != len(set(names)):
                raise PackageError(f"Class names do not match the catalog: {', '.join(unknown)}")
            for row in manifest["drawings"]:
                result = {"review": row["drawing_id"], "revision": row.get("review_revision")}
                results.append(result)
                try:
                    source_guard(row, sealed, pending)
                    if (row.get("split") == "sealed" or row["image_sha256"] == sealed or row["image_sha256"] in pending
                            or exclusions.excludes(row["image"], row["image_sha256"])
                            or exclusions.excludes(row["labels"]) or exclusions.excludes(row["review"])
                            or exclusions.excludes(row.get("source")) or exclusions.excludes(row.get("source_file"))):
                        raise ValueError("This drawing is sealed")
                    record = json.loads(member(package, row["review"]))
                    source = record["source"]
                    if exclusions.excludes(source.get("path"), source.get("sha256")) or any(
                            exclusions.excludes(source.get(key)) for key in ("drawing_id", "filename")):
                        raise ValueError("This drawing is sealed")
                except ValueError as error:
                    if isinstance(error, (PackageError, json.JSONDecodeError)):
                        raise
                    result.update(state="refused", reasons=[f"封存图纸：{error}"])
                    continue
                data, labels = member(package, row["image"]), member(package, row["labels"])
                if digest_of(data).hexdigest() != row["image_sha256"] or \
                        digest_of(labels).hexdigest() != row["labels_sha256"]:
                    result.update(state="refused", reasons=["原图或标签与清单指纹不符"])
                    continue
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != (row["height"], row["width"]):
                    result.update(state="refused", reasons=["原图无法读取，或尺寸与清单不符"])
                    continue
                problems, status = record_problems(record, row, names, labels)
                if version == 3 and ("review_state" not in record or "review_state" not in row):
                    problems.append("核对包缺少明确的核对状态")
                    status = UNREVIEWED
                row = {**row, "review_progress": review_view(record, {})["progress"]}
                final = [(b["class"], *b["bbox_px"]) for b in record["final_boxes"]]
                problems += label_problems([b for b in final if b[0] != "unknown"], row["width"], row["height"])
                match = nearest_drawing(image, drawings, cache)
                approval = status if review_state(record) == status else UNREVIEWED
                state, reasons, fields = judge(row, record, problems, approval, match, drawings)
                result.update(
                    state=state, review_state=status, reasons=reasons,
                    match={"kind": match[0], "drawing_id": match[1]["drawing_id"]}
                    if match[1] else None, model=record.get("model"), weights_sha256=record.get("weights_sha256"),
                    counts=dict(Counter(b[0] for b in final)),
                    actions=dict(Counter(a["kind"] for a in record["actions"])))
                if state in {"accepted", "evaluation"} and fields.get("drawing_id"):
                    images[row["drawing_id"]] = data
                    labelled = [b for b in record["final_boxes"] if b["class"] != "unknown"]
                    result["drawing"] = {
                        **fields, "page": str(row["page"]), "source_sha256": row["source_sha256"],
                        "width": row["width"], "height": row["height"], "image_sha256": row["image_sha256"],
                        "boxes": [[catalog.index(n), *(round(v) for v in b)] for n, *b in final if n != "unknown"],
                        "box_subtypes": {str(i): b["subtype"] for i, b in enumerate(labelled) if b.get("subtype")},
                        # Regions a person could not name are kept out of training tiles.
                        "ignored": [[round(v) for v in b] for n, *b in final if n == "unknown"],
                        "page_hash": page_hash(image), "pixels_sha256": pixel_digest(image),
                        "complete": status in APPROVED_STATES and not problems and not row["review_progress"]["remaining"],
                        "review_state": status,
                        "label_round": "review", "exhaustive": "all_enabled", "duplicate_of": None,
                        "review": {"key": row["drawing_id"], "revision": row.get("review_revision"),
                                   "model": record.get("model"), "weights_sha256": record.get("weights_sha256")}}
    except (BadZipFile, KeyError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PackageError(f"Unreadable review package: {error}") from error
    # Two reviews of one figure in the same package count once; the later one waits for a decision.
    taken = {}
    for result in results:
        key = result.get("drawing", {}).get("drawing_id") if result["state"] == "accepted" else None
        if key in taken:
            result.update(state="duplicate", reasons=[f"与本包中的 {taken[key]} 是同一张图"])
        elif key:
            taken[key] = result["review"]
    return results, images


def store(path, *, root=ROOT, archive=ARCHIVE, cache=FEATURES):
    """Archive a package and its accepted drawings. Importing the same package again changes nothing."""
    digest = sha256(path)
    folder = archive / "packages" / digest[:16]
    if (folder / "report.json").is_file():
        return {**read_json(folder / "report.json"), "already_imported": True}
    results, images = inspect(path, root=root, archive=archive, cache=cache)
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, folder / "package.zip")
    for result in results:
        drawing = result.get("drawing")
        if not drawing:
            continue
        group = "accepted" if result["state"] == "accepted" else "evaluation_corrections"
        if result["state"] not in {"accepted", "evaluation"}:
            continue
        target = archive / group / drawing["drawing_id"]
        current = read_json(target / "drawing.json") if (target / "drawing.json").is_file() else None
        if current and current["review"]["key"] == drawing["review"]["key"] and \
                current["review"]["revision"] >= drawing["review"]["revision"]:
            result.update(state="duplicate", reasons=["已有相同或更新版本的核对结果"])
            continue
        archive.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=archive, ignore_cleanup_errors=True) as staging:
            work = Path(staging) / "drawing"
            work.mkdir()
            (work / "image.png").write_bytes(images[result["review"]])
            write_json(work / "drawing.json", {**drawing, "image": (target / "image.png").as_posix(),
                                               "package_sha256": digest})
            if target.exists():
                history = archive / "superseded" / f"{drawing['drawing_id']}-r{current['review']['revision']}-" \
                                                   f"{current['package_sha256'][:8]}"
                history.parent.mkdir(parents=True, exist_ok=True)
                target.rename(history)
            target.parent.mkdir(parents=True, exist_ok=True)
            work.rename(target)
    report = {"package": Path(path).name, "package_sha256": digest,
              "imported_at": datetime.now(timezone.utc).isoformat(),
              "review_note": OPUS_REVIEW_NOTE,
              "states": dict(Counter(r["state"] for r in results)),
              "drawings": [{k: v for k, v in r.items() if k != "drawing"} |
                           {"drawing_id": r.get("drawing", {}).get("drawing_id")} for r in results]}
    write_json(folder / "report.json", report)
    return report


def readiness(root=ROOT, archive=ARCHIVE):
    """Whether the archived data justifies starting R8, with every unmet condition."""
    drawings = merged_drawings(root, archive)
    new = [d for d in drawings if d["label_round"] == "review" and d["role"] == "train"
           and not (d.get("review") or {}).get("base_labels_sha256")]
    names = class_names()
    added = Counter(names[box[0]] for d in new for box in d["boxes"])
    missing = shortfalls(drawings)
    blockers = []
    for role, text in (("train", "训练集"), ("selection", "选权集"), ("evaluation", "测试集答案")):
        issues = [d["drawing_id"] for d in drawings if d["role"] == role and d["open_label_issues"]]
        if issues:
            blockers.append(f"{text}中还有 {len(issues)} 张图的标注要修正：{'、'.join(issues)}")
    if len(new) < MIN_NEW_DRAWINGS:
        blockers.append(f"新核对的训练图 {len(new)} 张，少于 {MIN_NEW_DRAWINGS} 张")
    for name in PRIORITY_CLASSES:
        if added[name] < MIN_NEW_PRIORITY_BOXES:
            blockers.append(f"{name} 新增 {added[name]} 个，少于 {MIN_NEW_PRIORITY_BOXES} 个")
        if missing[name]["missing"]["selection_boxes"]:
            blockers.append(f"选权集缺 {missing[name]['missing']['selection_boxes']} 个 {name}")
    return {"ready": not blockers, "blockers": blockers, "new_drawings": len(new), "new_boxes": dict(added),
            "classes": missing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("check", "Check a package without changing anything"),
                       ("import", "Check and archive a package")):
        command = commands.add_parser(name, help=text)
        command.add_argument("package", type=Path)
    commands.add_parser("status", help="Show whether the archived reviews justify a new training round")
    args = parser.parse_args()
    if args.command == "status":
        print(json.dumps(readiness(), ensure_ascii=False, indent=1))
        return
    results = inspect(args.package)[0] if args.command == "check" else store(args.package)["drawings"]
    for result in results:
        print(f"{result['review'][:12]}  {STATES[result['state']]}  {'；'.join(result['reasons'])}")


if __name__ == "__main__":
    main()
