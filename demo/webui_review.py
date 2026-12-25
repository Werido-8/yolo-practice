"""Review history and grouped YOLO exports for the local workbench."""

import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from uuid import uuid4

from .dataset import sha256
from .r6_data import yolo_text

# Classes that always go to the review queue: R7 experimental classes and classes deferred in the catalog.
DEFERRED_CLASSES = {"load_switch", "motor", "contactor", "earth", "resistor", "cable_termination",
                    "outgoing_feeder_end"}
LOW_CONFIDENCE = 0.50
OVERLAP_IOU = 0.25
QUEUE_REASONS = ("low_confidence", "class_conflict", "overlap", "deferred_class_candidate")
UNREVIEWED = "unreviewed"
AI_CHECKED = "ai_checked"
OPUS_APPROVED = "opus_approved"
HUMAN_APPROVED = "human_approved"
APPROVED_STATES = frozenset({HUMAN_APPROVED, OPUS_APPROVED})
OPUS_REVIEW_NOTE = "opus_approved 的标注未经电气专业人员确认"


def review_state(record):
    if "review_state" in record:
        return record["review_state"]
    return HUMAN_APPROVED if record.get("page_complete") is True else UNREVIEWED


def normalize_review(record):
    if "review_state" in record:
        return record
    migrated = {key: value for key, value in record.items() if key != "page_complete"}
    return {**migrated, "review_state": review_state(record), "actions": [
        {**action, "kind": "approve"} if action["kind"] == "complete" else action
        for action in record["actions"]
    ]}


def box_iou(a, b):
    x0, y0, x1, y1 = a
    u0, v0, u1, v1 = b
    intersection = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
    union = (x1 - x0) * (y1 - y0) + (u1 - u0) * (v1 - v0) - intersection
    return intersection / union if union > 0 else 0


def review_view(record, topology):
    boxes = record["final_boxes"]
    current = {box["id"]: box["class"] for box in boxes}
    original = {box["id"]: box["class"] for box in record["original_predictions"]}
    conflicts = {
        key for conflict in topology.get("conflicts", [])
        if conflict.get("reason") == "overlapping_device_classes"
        and all(other in current and current[other] == original.get(other)
                for other in conflict.get("device_ids", []))
        for key in conflict.get("device_ids", [])
    }
    queue = []
    for box in boxes:
        if box.get("review_status") or box.get("confidence") is None:
            continue
        confidence = box["confidence"]
        overlap = False
        conflict = box["id"] in conflicts
        for other in boxes:
            if other["id"] == box["id"]:
                continue
            iou = box_iou(box["bbox_px"], other["bbox_px"])
            overlap |= iou >= OVERLAP_IOU
            conflict |= iou >= 0.50 and box["class"] != other["class"]
        reasons = [
            reason for reason, applies in zip(QUEUE_REASONS, (
                confidence < LOW_CONFIDENCE, conflict, overlap, box["class"] in DEFERRED_CLASSES,
            )) if applies
        ]
        queue.append({"id": box["id"], "class": box["class"], "confidence": confidence,
                      "reasons": reasons})
    queue.sort(key=lambda item: (
        tuple(reason not in item["reasons"] for reason in QUEUE_REASONS),
        item["confidence"], item["id"],
    ))
    deleted = len(original.keys() - current.keys())
    total = len(boxes) + deleted
    return {**normalize_review(record), "queue": queue, "progress": {
        "reviewed": total - len(queue), "remaining": len(queue), "total": total,
    }}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def initial_review(source, predictions, job_id):
    return {
        "source": source, "image_job": job_id, "original_predictions": predictions,
        "actions": [], "final_boxes": predictions, "pending": {}, "review_state": UNREVIEWED, "revision": 0,
    }


def seeded_predictions(labels, devices, names):
    """Existing labels first, then only the model boxes that no existing label of the same class explains."""
    seeds = [{"id": f"label-{i + 1}", "class": name, "class_id": names.index(name), "bbox_px": list(box),
              "confidence": None, "review_status": "existing"} for i, (name, *box) in enumerate(labels)]
    extra = [device for device in devices if not any(
        seed["class"] == device["class"] and box_iou(seed["bbox_px"], device["bbox_px"]) >= 0.5 for seed in seeds)]
    return seeds + extra


def replay_actions(record, classes):
    """Replay persisted history, including earlier human approvals."""
    record = normalize_review(record)
    return _replay(record, record["actions"], classes)


def apply_actions(record, incoming, classes, *, human=False, opus=False):
    record = normalize_review(record)
    if any(action["kind"] == "complete" or (action["kind"] == "approve" and not human)
           for action in incoming):
        raise ValueError("Approval requires the human review action")
    if any(action["kind"] == "opus_approve" for action in incoming) and not opus:
        raise ValueError("Opus approval requires a verified verdict")
    updated = _replay(record, [*record["actions"], *incoming], classes)
    if not human and updated["review_state"] == HUMAN_APPROVED:
        raise ValueError("Automated edits cannot save an approved review")
    return {**updated, "revision": record["revision"] + 1}


def _replay(record, actions, classes):
    source = record["source"]
    boxes = {box["id"]: dict(box) for box in record["original_predictions"]}
    pending, status, snapshots = {}, UNREVIEWED, []
    for action in actions:
        kind = action["kind"]
        if kind == "undo":
            if not snapshots:
                raise ValueError("There is no action to undo")
            boxes, pending, status = snapshots.pop()
        else:
            snapshots.append((boxes.copy(), pending.copy(), status))
        approvals = {"ai_check": AI_CHECKED, "opus_approve": OPUS_APPROVED, "approve": HUMAN_APPROVED}
        if kind in approvals:
            if any(box.get("confidence") is not None and not box.get("review_status") for box in boxes.values()):
                raise ValueError("Every model box must be reviewed before the drawing is marked complete")
            status = approvals[kind]
        elif kind in {"add", "change_class", "delete", "resize", "reopen"}:
            # An edit after the whole-drawing check asks for that check again.
            status = UNREVIEWED
        if kind in {"add", "resize"}:
            bounds = action["bbox_px"]
            x0, y0, x1, y1 = bounds
            if not (0 <= x0 < x1 <= source["width_px"] and 0 <= y0 < y1 <= source["height_px"]):
                raise ValueError("Box must have positive area and fit inside the image")
        if kind == "add":
            if action["id"] in boxes:
                raise ValueError("A box with that ID exists")
            name = action["class"]
            boxes[action["id"]] = {
                "id": action["id"], "class": name, "class_id": classes.index(name),
                "bbox_px": bounds, "confidence": None, "review_status": "added",
            }
            if action.get("subtype"):
                boxes[action["id"]]["subtype"] = action["subtype"]
            if action.get("pending_id") is not None:
                pending[str(action["pending_id"])] = "added"
        elif kind == "unresolved":
            pending[str(action["pending_id"])] = "unresolved"
        elif kind not in {"undo", "reopen"} and kind not in approvals:
            box = boxes.get(action["id"])
            if box is None:
                raise ValueError("Box does not exist")
            if kind == "delete":
                del boxes[action["id"]]
            elif kind == "change_class":
                name = action["class"]
                boxes[action["id"]] = {**box, "class": name, "class_id": classes.index(name),
                                       "review_status": "changed"}
                boxes[action["id"]].pop("subtype", None)
                if action.get("subtype"):
                    boxes[action["id"]]["subtype"] = action["subtype"]
            elif kind == "resize":
                boxes[action["id"]] = {**box, "bbox_px": bounds, "review_status": "changed"}
            elif kind == "confirm":
                boxes[action["id"]] = {**box, "review_status": "confirmed"}
            else:
                raise ValueError(f"Unknown review action: {kind}")
    return {**record, "final_boxes": list(boxes.values()), "actions": actions, "pending": pending,
            "review_state": status}


def timestamp_actions(actions, pending_id, model=None):
    timestamp = datetime.now(timezone.utc).isoformat()
    result = []
    for action in actions:
        if action.get("pending_id") is not None and action["pending_id"] != pending_id:
            raise ValueError("Pending item does not match this drawing")
        if action["kind"] == "unresolved" and pending_id is None:
            raise ValueError("There is no pending item on this drawing")
        result.append({**action, "timestamp": timestamp, **({"model": model} if model else {})})
    return result


def label_text(record, names):
    source = record["source"]
    boxes = [(names.index(box["class"]), *box["bbox_px"]) for box in record["final_boxes"]]
    return yolo_text(boxes, source["width_px"], source["height_px"])


def export_dataset(root, output, names, *, class_names_zh=None, records=None):
    """Create an R6-shaped manifest with a consistent split for each source group."""
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    (output / "labels").mkdir()
    if records is None:
        records = [(path.stem, read_json(path)) for path in sorted((root / "reviews").glob("*.json"))]
    registered = {}
    for _, record in records:
        source = record["source"]
        family = source["source_group"]
        split = source.get("split")
        if split == "candidate_selection" or record.get("role") == "candidate_selection":
            registered[family] = "candidate_selection"
        elif (source.get("dataset_role") == "development_plant_p1"
                or split in {"holdout_internal", "internal_val", "val", "test"}):
            if registered.get(family) != "candidate_selection":
                registered[family] = "holdout_internal"
        elif split in {"train", "train_candidate"}:
            # Holdout takes precedence if a registry contains conflicting assignments.
            registered.setdefault(family, "train")
    drawings = []
    for key, record in records:
        source = record["source"]
        family = source["source_group"]
        split = registered.get(family)
        if split is None:
            group_bucket = int(hashlib.sha256(family.encode()).hexdigest()[:8], 16) % 5
            split = "holdout_internal" if group_bucket == 0 else "train"
        plant = source.get("dataset_role") == "development_plant_p1"
        image = output / "images" / f"{key}.png"
        labels = output / "labels" / f"{key}.txt"
        shutil.copyfile(root / "jobs" / record["image_job"] / "analysis" / "original.png", image)
        labels.write_bytes(label_text(record, names).encode("ascii"))
        drawings.append({
            "drawing_id": key, "origin": "webui_review", "source": source["drawing_id"],
            "source_file": source["path"], "source_sha256": source["sha256"], "url": "",
            "page": source["page"], "family": family, "split": split,
            "width": source["width_px"], "height": source["height_px"],
            "counts": dict(Counter(box["class"] for box in record["final_boxes"])),
            "note": "Plant P1 development review. Holdout only." if plant else "",
            "dataset_role": source.get("dataset_role"),
            "image": f"images/{image.name}", "labels": f"labels/{labels.name}",
            "image_sha256": sha256(image), "labels_sha256": sha256(labels),
        })
    manifest = {"schema_version": 1, "round": "webui_review", "training_names": names,
                "source_groups_sha256": None, "annotations_sha256": None,
                "holdout_freeze_sha256": None, "box_convention": "device body; external leads excluded",
                "drawings": drawings}
    if class_names_zh is not None:
        manifest["training_names_zh"] = [class_names_zh[name] for name in names]
    write_json(output / "manifest.json", manifest)
    return manifest
