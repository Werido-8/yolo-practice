"""Local review packages and training history. Packages enter the data archive through demo.review_intake."""

import csv
import json
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from .catalog_real import INTERNAL_VALIDATION_GROUPS
from . import infer
from .device_classes import TEXTBOOK_SHA256
from .webui_review import APPROVED_STATES, OPUS_REVIEW_NOTE, export_dataset, normalize_review, read_json, review_view, write_json

BASE_MANIFESTS = (
    Path("data/original_labels/gbt_core/manifest.json"),
    Path("data/original_labels/r6/manifest.json"),
    Path("data/original_labels/r7/manifest.json"),
)
RUNS = Path("runs")
STAT_ACTIONS = ("confirm", "change_class", "delete", "add", "resize")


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
        records.append((key, normalize_review(record)))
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
            drawing["review_state"] = record["review_state"]
            write_json(directory / drawing["review"], record)
        manifest.update(package_version=3, exported_at=timestamp.isoformat(), review_note=OPUS_REVIEW_NOTE)
        write_json(directory / "manifest.json", manifest)
        write_json(directory / "stats.json", {"drawings": len(records), "by_class": stats, "skipped": skipped})
        archive = Path(temp) / "package.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zipped:
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    zipped.write(path, path.relative_to(directory).as_posix())
        archive.replace(package)
    complete = sum(row["review_state"] in APPROVED_STATES and not row["review_progress"]["remaining"]
                   for row in manifest["drawings"])
    return {"path": package.as_posix(), "drawings": len(records), "complete_drawings": complete,
            "by_class": stats, "skipped": skipped}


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
