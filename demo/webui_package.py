"""Local review packages, next-round data merges, and training history."""

import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from .catalog_real import INTERNAL_VALIDATION_GROUPS
from . import infer
from .dataset import sha256
from .device_classes import TEXTBOOK_SHA256
from .webui_review import export_dataset, read_json, review_view, write_json

BASE_MANIFESTS = (
    Path("data/original_labels/gbt_core/manifest.json"),
    Path("data/original_labels/r6/manifest.json"),
)
RUNS = Path("runs")
STAT_ACTIONS = ("confirm", "change_class", "delete", "add")
# Registered evaluation pages stay held out even when their drawing family also trains.
HOLDOUT_PAGE_RULE = "registered_holdout_page"


def source_guard(drawing, sealed, pending=()):
    source_digest = drawing["source_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", source_digest):
        raise ValueError("Invalid source SHA-256")
    if source_digest in pending:
        raise ValueError(pending_refusal(pending, source_digest))
    plant = drawing.get("dataset_role") == "development_plant_p1"
    if plant and (source_digest != sealed or str(drawing["page"]) != "1"):
        raise ValueError("Invalid registered plant development page")
    if not plant and (source_digest == sealed or drawing.get("dataset_role") == "final_test"
                      or drawing.get("source") == "external_test"):
        raise ValueError("The confirmed final test PDF is sealed")
    return plant


def sealed_digest():
    """The sealed test SHA-256; raises ValueError when the registry is missing or incomplete."""
    return infer.sealed_registration()["sha256"]


def pending_sealed_digests():
    """Sealed drawings other than the final test, mapped to the refusal naming their sealed role."""
    return {row["sha256"]: infer.sealed_refusal(row) for row in infer.sealed_registrations()[1:]}


def pending_refusal(pending, digest):
    return pending.get(digest, infer.PENDING_SEAL_MESSAGE) if isinstance(pending, dict) else infer.PENDING_SEAL_MESSAGE


def textbook_group(digest, page):
    if digest != TEXTBOOK_SHA256:
        return None
    registered = INTERNAL_VALIDATION_GROUPS.get(int(page))
    if registered:
        return registered["family"], "holdout_internal"
    registry = BASE_MANIFESTS[0].with_name("source_groups.csv")
    if registry.is_file():
        with registry.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["page"] != str(page):
                    continue
                if row["disposition"] in {"train_native", "exclude_protected"}:
                    return row["family"], ("train" if row["disposition"] == "train_native"
                                           else "holdout_internal")
    return None


def action_counts(record, known):
    """Count recorded actions per class; raises ValueError when the record cannot be replayed."""
    counts = Counter()
    try:
        classes = {box["id"]: box["class"] for box in record["original_predictions"]}
        history = []
        for action in record["actions"]:
            kind = action["kind"]
            if kind == "undo":
                classes = history.pop()
                continue
            history.append(classes.copy())
            if kind not in STAT_ACTIONS:
                continue
            key = action["id"]
            name = action["class"] if kind in {"change_class", "add"} else classes[key]
            if name not in known:
                raise KeyError(name)
            counts[name, kind] += 1
            if kind == "delete":
                del classes[key]
            else:
                classes[key] = name
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise ValueError(f"Malformed review record: {type(error).__name__}") from error
    return counts


def export_package(root, classes):
    saved = [(path.stem, read_json(path)) for path in sorted((root / "reviews").glob("*.json"))]
    if not saved:
        raise ValueError("没有已保存的核对记录。")
    sealed = sealed_digest()
    pending = pending_sealed_digests()
    stats = {name: dict.fromkeys(STAT_ACTIONS, 0) for name in classes}
    records, skipped = [], []
    for key, record in saved:
        try:
            counts = action_counts(record, stats)
        except ValueError as error:
            # A damaged record is left out of the package and reported, never a server error.
            skipped.append({"review": key, "reason": str(error)})
            continue
        source = record["source"]
        source_guard({**source, "source_sha256": source["sha256"], "source": source["drawing_id"]}, sealed, pending)
        for (name, kind), count in counts.items():
            stats[name][kind] += count
        records.append((key, record))
    if not records:
        raise ValueError("没有可导出的核对记录，已保存的记录均无法读取。")
    exports = root / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc)
    package = exports / f"reviews-{timestamp:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.zip"
    with TemporaryDirectory(dir=exports, ignore_cleanup_errors=True) as temp:
        directory = Path(temp) / "package"
        manifest = export_dataset(
            root, directory, list(classes), records=records,
            class_names_zh={name: entry["zh"] for name, entry in classes.items()},
        )
        for drawing, (key, record) in zip(manifest["drawings"], records, strict=True):
            job_dir = root / "jobs" / record["image_job"]
            job = read_json(job_dir / "job.json")
            topology = read_json(job_dir / "analysis" / "topology.json")
            model = job["model"]
            record["model"] = model
            record["weights_sha256"] = topology.get("inference", {}).get("weights_sha256")
            for action in record["actions"]:
                action.setdefault("model", model)
            drawing["review"] = f"reviews/{key}.json"
            drawing["review_revision"] = record["revision"]
            drawing["review_progress"] = review_view(record, topology)["progress"]
            write_json(directory / drawing["review"], record)
        manifest.update(package_version=1, exported_at=timestamp.isoformat())
        write_json(directory / "manifest.json", manifest)
        write_json(directory / "stats.json", {"drawings": len(records), "by_class": stats, "skipped": skipped})
        archive = Path(temp) / "package.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zipped:
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    zipped.write(path, path.relative_to(directory).as_posix())
        archive.replace(package)
    return {"path": package.as_posix(), "drawings": len(records), "by_class": stats, "skipped": skipped}


def asset_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError("Invalid asset path")
    return name


def label_rows(data, source_names, dest_names):
    lines, counts = [], Counter()
    for line in data.decode("ascii").splitlines():
        category, *coords = line.split()
        index = int(category)
        if not 0 <= index < len(source_names) or len(coords) != 4:
            raise ValueError("Invalid YOLO class or box")
        x, y, w, h = map(float, coords)
        if (not all(math.isfinite(value) for value in (x, y, w, h)) or w <= 0 or h <= 0
                or min(x-w/2, y-h/2) < -1e-6 or max(x+w/2, y+h/2) > 1+1e-6):
            raise ValueError("YOLO box is outside the image")
        name = source_names[index]
        if name != "unknown":
            lines.append(f"{dest_names.index(name)} {' '.join(coords)}\n")
            counts[name] += 1
    return "".join(lines), dict(counts)


def base_registry(manifests, sealed, pending=()):
    groups, views = {}, {}
    for manifest in manifests:
        for drawing in manifest["drawings"]:
            family, split = drawing["family"], drawing["split"]
            if split not in {"train", "holdout_internal"} or source_guard(drawing, sealed, pending) and split == "train":
                raise ValueError("Invalid base split")
            view = drawing["source_sha256"], str(drawing["page"])
            if drawing.get("split_rule") == HOLDOUT_PAGE_RULE:
                if split != "holdout_internal":
                    raise ValueError("Invalid base split")
            elif groups.setdefault(family, split) != split:
                raise ValueError("Conflicting source groups in base manifests")
            if views.setdefault(view, family) != family:
                raise ValueError("Conflicting source groups in base manifests")
    return groups, views


def merge_package(package, output, base_paths=BASE_MANIFESTS):
    """Combine whole-image records, keeping holdout separate from training material."""
    if output.exists():
        raise FileExistsError(output)
    bases = [(path, read_json(path)) for path in base_paths]
    sealed = sealed_digest()
    pending = pending_sealed_digests()
    groups, views = base_registry([manifest for _, manifest in bases], sealed, pending)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(package) as zipped, TemporaryDirectory(dir=output.parent, ignore_cleanup_errors=True) as temp:
        if len(set(zipped.namelist())) != len(zipped.namelist()):
            raise ValueError("Duplicate ZIP members")
        review = json.loads(zipped.read("manifest.json"))
        if review.get("package_version") != 1:
            raise ValueError("Unsupported review package")
        names = list(dict.fromkeys(
            name for manifest in [*(base for _, base in bases), review]
            for name in manifest["training_names"] if name != "unknown"
        ))
        directory = Path(temp) / "data"
        records = {}
        stems = set()

        def add(row, source_names, open_asset, prefix, replace=False):
            key = row["drawing_id"]
            if not re.fullmatch(r"[\w.-]+", key) or key in {".", ".."}:
                raise ValueError("Invalid drawing ID")
            image_digest = row["image_sha256"]
            if image_digest == sealed:
                raise ValueError("The confirmed final test PDF is sealed")
            if image_digest in pending:
                raise ValueError(pending_refusal(pending, image_digest))
            existing = records.get(image_digest)
            if existing and (existing["family"], existing["split"]) != (row["family"], row["split"]):
                raise ValueError("Identical image assigned to conflicting source groups")
            if existing and not replace:
                raise ValueError("Duplicate base image")
            split = row["split"]
            stem = existing["drawing_id"] if existing else f"{prefix}-{key}"
            if not existing and stem.casefold() in stems:
                raise ValueError("Duplicate drawing ID")
            stems.add(stem.casefold())
            image = f"images/{split}/{stem}.png"
            labels = f"labels/{split}/{stem}.txt"
            for dest in (image, labels):
                (directory / dest).parent.mkdir(parents=True, exist_ok=True)
            with open_asset(asset_name(row["image"])) as source, (directory / image).open("wb") as dest:
                shutil.copyfileobj(source, dest)
            if sha256(directory / image) != image_digest:
                raise ValueError("Image digest mismatch")
            with open_asset(asset_name(row["labels"])) as file:
                data = file.read()
            if hashlib.sha256(data).hexdigest() != row["labels_sha256"]:
                raise ValueError("Label digest mismatch")
            output_labels, counts = label_rows(data, source_names, names)
            (directory / labels).write_bytes(output_labels.encode("ascii"))
            entry = {k: row[k] for k in ("source_sha256", "page", "family", "split", "width", "height")}
            if row.get("split_rule"):
                entry["split_rule"] = row["split_rule"]
            if replace:
                entry["review_progress"] = row["review_progress"]
                entry["unresolved_instances"] = row["counts"].get("unknown", 0)
            records[image_digest] = dict(entry, drawing_id=stem, image=image, labels=labels,
                                         image_sha256=image_digest, counts=counts,
                                         labels_sha256=sha256(directory / labels), origin=prefix)

        planned = []
        for row in review["drawings"]:
            plant = source_guard(row, sealed, pending)
            view = row["source_sha256"], str(row["page"])
            textbook = textbook_group(*view)
            registered_family, registered_split = textbook or (row["family"], row["split"])
            family = views.get(view, registered_family)
            if textbook and registered_split == "holdout_internal" and not plant:
                if views.setdefault(view, family) != family:
                    raise ValueError("Conflicting review source group")
                planned.append({**row, "family": family, "split": "holdout_internal",
                                "split_rule": HOLDOUT_PAGE_RULE})
                continue
            if plant:
                if groups.get(family) == "train":
                    # The designated plant page always and exclusively stays in development.
                    family = "development_plant_p1"
                split = "holdout_internal"
            else:
                split = groups.get(family, registered_split)
            if split not in {"train", "holdout_internal"} or groups.setdefault(family, split) != split:
                raise ValueError("Conflicting review splits for source group")
            views[view] = family
            planned.append({**row, "family": family, "split": split})

        for index, (path, manifest) in enumerate(bases):
            for row in manifest["drawings"]:
                add(row, manifest["training_names"], lambda name: (path.parent / name).open("rb"), f"base{index}")
        by_view = {(record["source_sha256"], str(record["page"])): digest for digest, record in records.items()}
        used, held = {}, []
        for row in planned:
            if row["drawing_id"] in used or any(item["drawing_id"] == row["drawing_id"] for item in held):
                raise ValueError("Duplicate review ID")
            view = row["source_sha256"], str(row["page"])
            digest = by_view.get(view) or (row["image_sha256"] if row["image_sha256"] in records else None)
            previous = records.get(digest)
            if row["review_progress"]["remaining"]:
                # Only completely reviewed pages become labels; unreviewed predictions never do.
                held.append({"drawing_id": row["drawing_id"],
                             "base_drawing": previous["drawing_id"] if previous else None,
                             "review_revision": row["review_revision"],
                             "review_progress": row["review_progress"]})
                continue
            if previous and digest != row["image_sha256"]:
                # Another render of the same page is replaced, never duplicated.
                for name in (previous["image"], previous["labels"]):
                    (directory / name).unlink()
                del records[digest]
            add(row, review["training_names"], zipped.open, "review", replace=True)
            by_view[view] = row["image_sha256"]
            used[row["drawing_id"]] = row["review_revision"]
        directory.mkdir(exist_ok=True)
        manifest = {"schema_version": 1, "round": "next", "training_names": names,
                    "drawings": list(records.values()), "merged_review_revisions": used,
                    "held_reviews": held}
        write_json(directory / "manifest.json", manifest)
        directory.rename(output)
    return manifest


def training_rounds(runs):
    comparison = runs / "core_classes_review" / "comparison_r6.json"
    splits = read_json(comparison)["splits"] if comparison.is_file() else {}
    for version, folder, model in (
        ("R5", "core_classes_data", "eight_class_r5"),
        ("R6", "core_classes_r6_data", "candidate"),
    ):
        path = runs / folder / "dataset_summary.json"
        summary = read_json(path) if path.is_file() else None
        instances = None
        if summary is not None:
            if version == "R5":
                instances = summary["real_original_instances"]
            else:
                names = read_json(BASE_MANIFESTS[1])["training_names"] if BASE_MANIFESTS[1].is_file() else []
                instances = {names[int(key)]: count for key, count in summary["original_instances"]["train"].items()
                             if int(key) < len(names)}
        holdout = {
            name: {key: {metric: values[metric] for metric in ("tp", "fp", "fn")}
                   for key, values in splits[name]["overall"][model].items()}
            for name in ("frozen_holdout", "r6_family_development") if name in splits
        }
        yield {"round": version, "used_review_revisions": {}, "instances": instances, "holdout": holdout}
    for file in sorted((runs / "review_rounds").glob("*.json")):
        yield read_json(file)


def changes(values, previous):
    if values is None or previous is None:
        return None
    return {key: values.get(key, 0) - previous.get(key, 0) for key in sorted(values.keys() | previous.keys())}


def learning_records(root, runs=RUNS):
    result, used = [], {}
    previous = {"instances": None, "holdout": {}}
    for item in training_rounds(runs):
        revisions = item["used_review_revisions"]
        for key, revision in revisions.items():
            used[key] = max(used.get(key, 0), revision)
        holdout = item["holdout"]
        deltas = {
            split: {name: changes(metrics, previous["holdout"][split][name])
                    for name, metrics in values.items() if name in previous["holdout"][split]}
            for split, values in holdout.items() if split in previous["holdout"]
        }
        result.append({"round": item["round"], "reviews_used": len(revisions), "instances": item["instances"],
                       "instance_changes": changes(item["instances"], previous["instances"]),
                       "holdout": holdout, "holdout_changes": deltas})
        previous = item
    waiting = sum(read_json(path)["revision"] > used.get(path.stem, 0)
                  for path in (root / "reviews").glob("*.json"))
    return {"rounds": result, "reviews_waiting": waiting}
