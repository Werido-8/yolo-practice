"""R8 data governance: one registry of real drawings, source isolation, label gaps and sample shortfalls.

Every real drawing belongs to a drawing family and a source document. A family, a document or a reprinted figure
may serve only one of train, selection and evaluation. The registry, images and labels stay local; only this code
and the method notes are public. Preparing R8 never starts training.
"""

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .catalog_real import perceptual_hash
from .dataset import save_png, sha256
from .r6_data import read_image, yolo_text
from .r7_data import class_names
from .source_exclusions import SourceExclusions
from .webui_review import (
    APPROVED_STATES, HUMAN_APPROVED, OPUS_REVIEW_NOTE, read_json, replay_actions, review_view, write_json,
)

ROOT = Path("data/original_labels/r8")
R5, R6, R7 = (Path("data/original_labels") / name for name in ("gbt_core", "r6", "r7"))
FEATURES = Path("runs/r8_data/features")
ARCHIVE = Path("data/review_archive")

# Roles that must not share a family, document or figure with each other.
ISOLATED = ("train", "selection", "evaluation")
# regression: textbook pages from the same book as training pages; old-class checks only, never cited as evidence.
# duplicate: the same figure as a registered drawing. Candidate roles reserve a future split.
ROLES = (*ISOLATED, "regression", "duplicate", "candidate_train", "candidate_selection")
EVALUATION_FAMILIES = ("KUNYOU", "SEC18C", "GM_SGCC_SD")
SELECTION_FAMILIES = ("GM_LZ_GREATWALL", "DL7_ABB_SECTOS")
# Unlabelled family reserved for checkpoint selection before anyone reviews it.
PLANNED_SELECTION_FAMILIES = ("TUP_CAD",)
PROMOTED_SELECTION = {
    "frako_doc1_p013": "train",
    "circutor_emk_p023": "train",
    "danfoss_mcd500_motor_p025": "train",
    "tup_p026": "candidate_selection",
    "tup_p027": "candidate_selection",
    "deif_agc4_p007": "candidate_selection",
    "ls_susol_rmu_p009": "candidate_selection",
}
REGRESSION_PAGES = ("p025", "p057", "p059")
# gm_yineng_01 reprints the seven-scheme figure of huapu_p020 (found by figure_match; the page hash missed it).
DUPLICATES = {"gm_yineng_01": "huapu_p020"}

PRIORITY_CLASSES = ("current_transformer", "voltage_transformer", "reactor", "surge_arrester")
# Repeated symbols of one family add little, so a family counts for at most FAMILY_CAP boxes of a class.
FAMILY_CAP = 40
TARGET = {"train_effective": 150, "train_families": 8, "selection_boxes": 10, "evaluation_boxes": 30,
          "evaluation_families": 3}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def boxes_of(path, width, height):
    boxes = []
    for line in path.read_text(encoding="ascii").splitlines():
        category, *values = line.split()
        x, y, w, h = map(float, values)
        boxes.append((int(category), round((x-w/2)*width), round((y-h/2)*height),
                      round((x+w/2)*width), round((y+h/2)*height)))
    return boxes


def pixel_digest(image):
    """The Web UI re-encodes a page, so the same drawing is recognised by its pixels and not by its file."""
    return hashlib.sha256(repr(image.shape).encode() + image.tobytes()).hexdigest()


def page_hash(image):
    try:
        return perceptual_hash(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    except ValueError:  # an empty page has no hash
        return None


def role_of(drawing_id, family, labelled=True):
    if drawing_id in DUPLICATES:
        return "duplicate"
    if drawing_id in REGRESSION_PAGES:
        return "regression"
    if family in EVALUATION_FAMILIES:
        return "evaluation"
    if family in SELECTION_FAMILIES:
        return "selection" if labelled else "candidate_selection"
    if family in PLANNED_SELECTION_FAMILIES:
        return "candidate_selection"
    return "train" if labelled else "candidate_train"


def collect(root=ROOT):
    """Every labelled or candidate real drawing. Later rounds replace the labels of earlier ones."""
    names, found = class_names(), {}
    exclusions = SourceExclusions()

    def add(base, row, document):
        manifest_names = base["names"]
        labels = base["root"] / row["labels"]
        image = base["root"] / row["image"]
        if (row.get("split") == "sealed" or exclusions.excludes(row.get("source"), row["source_sha256"])
                or exclusions.excludes(image, row.get("image_sha256")) or exclusions.excludes(labels)):
            return
        boxes = [(names.index(manifest_names[c]), *b)
                 for c, *b in boxes_of(labels, row["width"], row["height"])]
        found[row["drawing_id"]] = {
            "drawing_id": row["drawing_id"], "family": row["family"], "document": document,
            "page": str(row["page"] or ""), "source_sha256": row["source_sha256"],
            "image": image.as_posix(), "width": row["width"], "height": row["height"],
            "boxes": [list(box) for box in boxes], "label_round": base["round"],
            # R5 and R6 pages were labelled before load switch and contactor existed as classes.
            "exhaustive": row.get("exhaustive_classes") or "classes_of_round",
        }

    for folder, version in ((R5, "r5"), (R6, "r6"), (R7, "r7")):
        manifest = read_json(folder / "manifest.json")
        base = {"root": folder, "names": manifest["training_names"], "round": version}
        for row in manifest["drawings"]:
            document = f"file:{row['source_sha256']}" if version == "r5" else f"source:{row['source']}"
            if row.get("source", "") and str(row["source"]).startswith("gemini"):
                document = f"family:{row['family']}"
            add(base, row, document)
    additions = read_json(R7 / "annotations.json").get("legacy_r5_additions", {})
    from .r7_data import parse_annotations
    for key, extra in additions.items():
        if key not in found:
            continue
        gray = cv2.cvtColor(read_image(Path(found[key]["image"])), cv2.COLOR_BGR2GRAY)
        found[key]["boxes"] += [list(b) for b in parse_annotations({key: {"boxes": extra}}, {key: gray},
                                                                  len(names))[key]]
    found.update(textbook_checks(root))
    from .r7_data import candidate_path
    for row in read_csv(R7 / "source_groups.csv"):
        key = row["drawing_id"]
        if key in found or row["disposition"] in {"excluded", "reference_only"} or row.get("split") == "sealed":
            continue
        path = candidate_path(row)
        if (exclusions.excludes(row.get("source"), row.get("source_sha256"))
                or exclusions.excludes(path, row.get("source_sha256"), row.get("image_sha256"))):
            continue
        image = read_image(path)
        found[key] = {"drawing_id": key, "family": row["family"], "document": f"source:{row['source']}",
                      "page": row["page"], "source_sha256": sha256(path), "image": path.as_posix(),
                      "width": image.shape[1], "height": image.shape[0], "boxes": None, "label_round": None,
                      "exhaustive": None}
    local_candidates = root / "additional_candidates.json"
    if local_candidates.is_file():
        for item in read_json(local_candidates)["drawings"]:
            key = item["drawing_id"]
            if key in found:
                raise ValueError(f"Additional candidate already has a registered source: {key}")
            if (exclusions.excludes(item.get("source"))
                    or exclusions.excludes(item["image"], item["image_sha256"], item["source_sha256"])):
                continue
            if sha256(item["image"]) != item["image_sha256"]:
                raise ValueError(f"Additional candidate image changed: {key}")
            found[key] = {**item, "boxes": None, "label_round": None, "exhaustive": None}
    for item in found.values():
        role = role_of(item["drawing_id"], item["family"], item["boxes"] is not None)
        if role == "candidate_train" and item.get("role") == "candidate_selection":
            role = "candidate_selection"
        item["role"] = role
        if item["role"] == "train" and item["exhaustive"] not in {"all_enabled", "classes_of_round"}:
            item["role"] = "candidate_train"  # only some classes were labelled; the rest would train as background
        item["duplicate_of"] = DUPLICATES.get(item["drawing_id"])
        item["image_sha256"] = sha256(item["image"])
        image = read_image(Path(item["image"]))
        item["page_hash"], item["pixels_sha256"] = page_hash(image), pixel_digest(image)
    return found


def textbook_checks(root):
    """Frozen pages P25/P57/P59, stored as local rasters so later matching sees them."""
    from .catalog_real import INTERNAL_VALIDATION_GROUPS
    from .dataset import COMPILATION, save_png
    from .eval_core_classes import REFERENCE, frozen_pages

    document, result = f"file:{sha256(COMPILATION)}", {}
    (root / "frozen").mkdir(parents=True, exist_ok=True)
    for _, key, image, reference in frozen_pages(REFERENCE):
        path = root / "frozen" / f"{key}.png"
        if not path.is_file():
            save_png(path, image)
        group = INTERNAL_VALIDATION_GROUPS.get(int(key[1:]))
        result[key] = {
            "drawing_id": key, "family": group["family"] if group else "p25_page", "document": document,
            "page": str(int(key[1:])), "source_sha256": document[5:], "image": path.as_posix(),
            "width": image.shape[1], "height": image.shape[0], "boxes": [list(map(int, b)) for b in reference],
            "label_round": "r5_frozen", "exhaustive": "classes_of_round"}
    return result


# ---------------------------------------------------------------- isolation
def isolation_errors(drawings):
    """Families, documents or reprinted figures that serve more than one isolated role."""
    errors = []
    by_id = {d["drawing_id"]: d for d in drawings}
    planned = {"candidate_train": "train", "candidate_selection": "selection"}
    for key in ("family", "document", "source_sha256", "image_sha256", "pixels_sha256"):
        roles = defaultdict(set)
        for drawing in drawings:
            role = planned.get(drawing["role"], drawing["role"])
            value = drawing.get(key)
            if role in ISOLATED and value:
                roles[value].add(role)
        errors += [f"{key} {value} serves {', '.join(sorted(found))}"
                   for value, found in sorted(roles.items()) if len(found) > 1]
    for drawing in drawings:
        original = drawing.get("duplicate_of")
        if original and (original not in by_id or drawing["role"] != "duplicate"):
            errors.append(f"{drawing['drawing_id']} reprints {original} but is not registered as its duplicate")
    return errors


def cached_features(digest, path, cache=FEATURES):
    from .figure_match import features

    file = cache / f"{digest}.npz"
    if not file.is_file():
        points, descriptors, shape = features(read_image(Path(path)))
        cache.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file, points=points, shape=shape,
                            descriptors=np.zeros((0, 128), np.float32) if descriptors is None else descriptors)
    with np.load(file) as data:
        descriptors = data["descriptors"]
        return data["points"], descriptors if len(descriptors) else None, tuple(data["shape"])


def reprints(drawings, cache=FEATURES):
    """Same-figure pairs between different families, whatever their role."""
    from .figure_match import same_figure, scan

    drawings = unsealed_drawings(drawings)
    items = {d["drawing_id"]: cached_features(d["image_sha256"], d["image"], cache) for d in drawings}
    family = {d["drawing_id"]: d["family"] for d in drawings}
    protected = {d["drawing_id"]: items[d["drawing_id"]] for d in drawings
                 if d["role"] in {"selection", "evaluation", "regression", "duplicate", "candidate_selection"}}
    seen, pairs = set(), []
    for row in scan(protected, items):
        pair = frozenset((row["a"], row["b"]))
        if family[row["a"]] != family[row["b"]] and pair not in seen and same_figure(row):
            seen.add(pair)
            pairs.append(row)
    return pairs


# ---------------------------------------------------------------- counts
def class_counts(drawings, role):
    counts, families = Counter(), defaultdict(Counter)
    names = class_names()
    for drawing in drawings:
        if drawing["role"] == role and drawing["boxes"] is not None:
            for box in drawing["boxes"]:
                counts[names[box[0]]] += 1
                families[names[box[0]]][drawing["family"]] += 1
    return counts, families


def shortfalls(drawings, deferred=(13, 14, 16, 17)):
    """Per class: boxes, family-capped boxes, and what is missing against TARGET."""
    names, tables = class_names(), {role: class_counts(drawings, role) for role in ISOLATED}
    result = {}
    for i, name in enumerate(names):
        if i in deferred:
            continue
        families = tables["train"][1][name]
        effective = sum(min(count, FAMILY_CAP) for count in families.values())
        row = {"train_boxes": tables["train"][0][name], "train_families": len(families),
               "train_effective": effective, "selection_boxes": tables["selection"][0][name],
               "evaluation_boxes": tables["evaluation"][0][name],
               "evaluation_families": len(tables["evaluation"][1][name])}
        row["missing"] = {key: max(0, target - row[key]) for key, target in TARGET.items()}
        result[name] = row
    return result


# ---------------------------------------------------------------- registry
def label_issues(root=ROOT):
    path = root / "label_issues.csv"
    return read_csv(path) if path.is_file() else []


def adopt_corrections(drawings, archive=ARCHIVE):
    """Replace evaluation answers with approved corrections of the very same image."""
    adopted = set()
    for path in sorted((archive / "evaluation_corrections").glob("*/drawing.json")):
        item = read_json(path)
        for drawing in drawings:
            if drawing["drawing_id"] == item["drawing_id"] and drawing["pixels_sha256"] == item["pixels_sha256"] \
                    and approved_archive_entry(item):
                drawing.update({k: item[k] for k in ("boxes", "ignored", "label_round", "exhaustive", "review")})
                drawing["box_subtypes"] = item.get("box_subtypes", {})
                drawing["review_state"] = item.get("review_state", HUMAN_APPROVED)
                adopted.add(item["drawing_id"])
    return adopted


def build_registry(root=ROOT, adopt=False, archive=ARCHIVE):
    """adopt=True starts a new version of the evaluation answers; every model must then be scored again."""
    if SourceExclusions().excludes(root):
        raise ValueError("R8 registry directory is excluded")
    drawings = sorted(collect(root).values(), key=lambda d: d["drawing_id"])
    adopted = adopt_corrections(drawings, archive) if adopt else set()
    issues = defaultdict(list)
    known = {d["drawing_id"] for d in drawings}
    for row in label_issues(root):
        if row["drawing_id"] not in known:
            raise ValueError(f"Label issue names an unknown drawing: {row['drawing_id']}")
        if row["status"] == "open":
            issues[row["drawing_id"]].append({k: row[k] for k in ("classes", "issue")})
    for drawing in drawings:
        drawing["open_label_issues"] = [] if drawing["drawing_id"] in adopted else issues[drawing["drawing_id"]]
    errors = isolation_errors(drawings)
    found = reprints(drawings)
    errors += [f"{row['a']} and {row['b']} show the same figure" for row in found
               if DUPLICATES.get(row["a"]) != row["b"] and DUPLICATES.get(row["b"]) != row["a"]]
    if errors:
        raise ValueError("Source isolation failed: " + "; ".join(errors))
    registry = {"schema_version": 1, "round": "r8", "class_names": class_names(),
                "adopted_corrections": sorted(adopted), "roles": dict(Counter(d["role"] for d in drawings)), "same_figure_pairs": found,
                "drawings": drawings}
    write_json(root / "registry.json", registry)
    return registry


def active_frozen_answers(drawings, archive):
    """Apply explicitly frozen answers to their original image and role."""
    folder = archive / "frozen_answers"
    index = folder / "current.json"
    if not index.is_file():
        return
    versions = read_json(index)
    by_id = {d["drawing_id"]: d for d in drawings}
    for key, version in versions.items():
        if not re.fullmatch(r"[\w-]+", key) or not re.fullmatch(r"v[1-9]\d*", version):
            raise ValueError("Invalid frozen answer identifier or version")
        if key not in by_id:  # A newly sealed drawing is excluded before applying answers.
            continue
        item = read_json(folder / key / f"{version}.json")
        drawing = by_id[key]
        if (item["drawing_id"] != key or item["version"] != version
                or drawing["role"] not in {"evaluation", "selection"}
                or drawing["role"] != item["role"] or drawing["image_sha256"] != item["image_sha256"]
                or not approved_archive_entry(item)):
            raise ValueError(f"Frozen answer does not match the registered drawing: {key}")
        for field in ("boxes", "ignored", "box_subtypes", "review_state", "answer_version", "answer_date", "review"):
            drawing[field] = item[field]
        drawing["open_label_issues"] = []


def unsealed_drawings(drawings):
    exclusions = SourceExclusions()
    return [d for d in drawings if d.get("split") != "sealed" and d.get("role") != "sealed"
            and not exclusions.excludes(d.get("source") or (d.get("document") or "").removeprefix("source:"))
            and not exclusions.excludes(d["image"], d.get("source_sha256"), d.get("image_sha256"))]


def load_registry(root=ROOT, archive=ARCHIVE, *, active_answers=True):
    exclusions = SourceExclusions()
    if exclusions.excludes(root) or exclusions.excludes(archive):
        raise ValueError("R8 registry or review archive directory is excluded")
    registry = read_json(root / "registry.json")
    if registry["class_names"] != class_names():
        raise ValueError("The registry class list differs from the symbol catalog")
    registry["drawings"] = unsealed_drawings(registry["drawings"])
    if active_answers:
        active_frozen_answers(registry["drawings"], archive)
    errors = isolation_errors(registry["drawings"])
    if errors:
        raise ValueError("Source isolation failed: " + "; ".join(errors))
    return registry


def approved_archive_entry(item):
    # Before review_state, the intake archive required complete for human-approved labels.
    return item.get("complete") is True and item.get("review_state", HUMAN_APPROVED) in APPROVED_STATES


def accepted_reviews(archive=ARCHIVE):
    """Latest accepted review per drawing, written by demo.review_intake."""
    items = (read_json(path) for path in sorted((archive / "accepted").glob("*/drawing.json")))
    return [item for item in items if approved_archive_entry(item)]


def checked_proposal(proposal, drawing, names):
    """Bind the approved action history to the current registered image."""
    key = drawing["drawing_id"]
    status = proposal.get("review_state")
    source = proposal["source"]
    if (status not in APPROVED_STATES or source["sha256"] != drawing["image_sha256"]
            or sha256(drawing["image"]) != drawing["image_sha256"]):
        raise ValueError(f"Approval does not match the registered image: {key}")
    if (source["width_px"], source["height_px"]) != (drawing["width"], drawing["height"]):
        raise ValueError(f"Proposal has different image dimensions: {key}")
    checked = replay_actions(proposal, [*names, "unknown"])
    if (checked["review_state"] != status or checked["final_boxes"] != proposal["final_boxes"]
            or review_view(checked, {})["progress"]["remaining"]):
        raise ValueError(f"Proposal history does not reproduce the approved result: {key}")
    return checked["final_boxes"]


def proposal_labels(boxes, drawing, names):
    labelled = [box for box in boxes if box["class"] != "unknown"]
    result = {
        "boxes": [[names.index(box["class"]), *map(round, box["bbox_px"])] for box in labelled],
        "ignored": [list(map(round, box["bbox_px"])) for box in boxes if box["class"] == "unknown"],
        "box_subtypes": {str(i): box["subtype"] for i, box in enumerate(labelled) if box.get("subtype")},
    }
    rectangles = [box[1:] for box in result["boxes"]] + result["ignored"]
    if any(not valid_region(bounds, drawing) for bounds in rectangles):
        raise ValueError(f"Proposal has invalid box coordinates: {drawing['drawing_id']}")
    if len(result["boxes"]) != len(set(map(tuple, result["boxes"]))):
        raise ValueError(f"Proposal contains duplicate labels: {drawing['drawing_id']}")
    return result


def store_adopted(items, archive):
    targets = {}
    for item in items:
        target = archive / "accepted" / item["drawing_id"] / "drawing.json"
        if target in targets or (target.is_file() and read_json(target) != item):
            raise FileExistsError(f"An accepted correction already exists: {target}")
        targets[target] = item
    for target, item in targets.items():
        if not target.is_file():
            write_json(target, item)
    return list(targets)


def adopt_training_proposal(path, root=ROOT, archive=ARCHIVE):
    """Archive a replayable approved correction of an existing training drawing."""
    proposal = read_json(path)
    key = proposal["drawing_id"]
    if not re.fullmatch(r"[\w-]+", key):
        raise ValueError("Invalid training drawing identifier")
    status = proposal.get("review_state")
    if status not in APPROVED_STATES or proposal.get("role") != "train":
        raise ValueError(f"Training correction needs whole-drawing approval: {key}")
    registry = load_registry(root, archive)
    drawing = next((d for d in registry["drawings"] if d["drawing_id"] == key and d["role"] == "train"), None)
    if drawing is None:
        raise ValueError(f"Training correction does not match a registered training image: {key}")
    base = read_json(path.with_name("v1.json"))
    labels = path.with_name("v1.txt")
    names = registry["class_names"]
    prior = [(names.index(b["class"]), *b["bbox_px"]) for b in proposal["original_predictions"]]
    if (base["drawing_id"] != key or base["image_sha256"] != drawing["image_sha256"]
            or base["boxes"] != drawing["boxes"] or sha256(labels) != proposal["base_labels_sha256"]
            or sorted(map(tuple, base["boxes"])) != sorted(prior)):
        raise ValueError(f"Training correction baseline does not match the registry: {key}")
    labels = proposal_labels(checked_proposal(proposal, drawing, names), drawing, names)
    approval_digest = sha256(path)
    item = {**drawing, **labels, "complete": True, "review_state": status, "label_round": "review",
            "review": {"key": key, "revision": proposal["revision"], "proposal_sha256": approval_digest,
                       "base_labels_sha256": proposal["base_labels_sha256"]},
            "package_sha256": approval_digest}
    return store_adopted([item], archive)[0]


def adopt_candidate_proposals(paths, root=ROOT, archive=ARCHIVE):
    """Accept approved, registered candidates without moving selection candidates into training."""
    registry = load_registry(root, archive)
    by_id = {d["drawing_id"]: d for d in registry["drawings"]}
    names = registry["class_names"]
    items = []
    for path in paths:
        proposal = read_json(path)
        key = proposal["drawing_id"]
        drawing = by_id.get(key, {})
        role = drawing.get("role")
        source = proposal["source"]
        splits = {"candidate_train": {"candidate_train", "train_candidate"},
                  "candidate_selection": {"candidate_selection"}}
        if (not re.fullmatch(r"[\w-]+", key) or role not in splits or proposal["role"] != role
                or source.get("split") not in splits[role]
                or source["drawing_id"] != key or source["source_group"] != drawing["family"]
                or proposal["source_sha256"] != drawing["source_sha256"]
                or proposal["image_sha256"] != drawing["image_sha256"]):
            raise ValueError(f"Proposal conflicts with candidate registration: {key}")
        labels = proposal_labels(checked_proposal(proposal, drawing, names), drawing, names)
        digest = sha256(path)
        resolved = "train" if role == "candidate_train" else role
        items.append({**drawing, **labels, "role": resolved, "split": resolved, "complete": True,
                      "review_state": proposal["review_state"], "label_round": "review", "exhaustive": "all_enabled",
                      "annotation_scope": proposal.get("scope"),
                      "review": {"key": key, "revision": proposal["revision"], "proposal_sha256": digest,
                                 "model": proposal.get("model"), "weights_sha256": proposal.get("weights_sha256")},
                      "package_sha256": digest})
    updated = {**by_id, **{d["drawing_id"]: d for d in items}}
    errors = isolation_errors(updated.values())
    if errors:
        raise ValueError("Source isolation failed: " + "; ".join(errors))
    return store_adopted(items, archive)


def valid_region(bounds, drawing):
    x0, y0, x1, y1 = bounds
    return 0 <= x0 < x1 <= drawing["width"] and 0 <= y0 < y1 <= drawing["height"]


def apply_training_exclusions(drawings, root):
    path = root / "training_exclusions.json"
    if not path.is_file():
        return
    for key, items in read_json(path).items():
        drawing = drawings.get(key)
        if drawing is None:  # A newly sealed drawing has already been excluded.
            continue
        regions = [item["bbox_px"] for item in items]
        if drawing["role"] != "train" or any(
                item["image_sha256"] != drawing["image_sha256"] or not valid_region(item["bbox_px"], drawing)
                for item in items):
            raise ValueError(f"Training exclusion conflicts with registration: {key}")
        drawing["training_exclusions"] = items
        drawing["ignored"] = [*(drawing.get("ignored") or []), *regions]


def merged_drawings(root=ROOT, archive=ARCHIVE, *, promote_selection=False):
    """Registry drawings with approved reviews applied."""
    drawings = {d["drawing_id"]: d for d in load_registry(root, archive)["drawings"]}
    for item in unsealed_drawings(accepted_reviews(archive)):
        previous = drawings.get(item["drawing_id"])
        if previous and previous["role"] == "candidate_selection" and item["role"] != "candidate_selection":
            raise ValueError(f"Accepted review changed the role of a selection candidate: {item['drawing_id']}")
        if previous and previous.get("answer_version"):
            continue
        drawings[item["drawing_id"]] = {**(previous or {}), **item, "open_label_issues": []}
    apply_training_exclusions(drawings, root)
    if promote_selection:
        for key, prior_role in PROMOTED_SELECTION.items():
            drawing = drawings.get(key)
            if (drawing is None or drawing["role"] != prior_role or drawing["boxes"] is None
                    or not approved_archive_entry(drawing)):
                raise ValueError(f"Cannot promote drawing without its approved {prior_role} labels: {key}")
            drawing.update(role="selection", split="selection")
    result = sorted(drawings.values(), key=lambda d: d["drawing_id"])
    errors = isolation_errors(result)
    if errors:
        raise ValueError("Source isolation failed: " + "; ".join(errors))
    return result


def training_regions(drawing):
    def intersects(a, b):
        return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]

    ignored = list(drawing.get("ignored") or [])
    remaining = list(map(tuple, drawing["boxes"]))
    withheld = []
    # A positive touching an excluded region cannot safely be cut in half and trained as background.
    while True:
        affected = [box for box in remaining if any(intersects(box[1:], region) for region in ignored)]
        if not affected:
            break
        withheld.extend(affected)
        ignored.extend(box[1:] for box in affected)
        remaining = [box for box in remaining if box not in affected]
    return remaining, ignored, withheld


def training_tiles(work, drawing, remaining, ignored):
    """Exclude regions from the pixels and the loss by cropping around them."""
    from .r6_training import selected_tiles

    image = read_image(Path(drawing["image"]))
    try:
        plan = selected_tiles(image, remaining, [(None, *region) for region in ignored], include_tight_windows=True)
    except ValueError as error:
        raise ValueError(f"Cannot tile {drawing['drawing_id']}: {error}") from error
    for number, (window, boxes) in enumerate(plan):
        x0, y0, x1, y1 = window
        stem = f"{drawing['drawing_id']}_{number:03}"
        raster = work / "images" / "train" / f"{stem}.png"
        labels = work / "labels" / "train" / f"{stem}.txt"
        for path in (raster, labels):
            path.parent.mkdir(parents=True, exist_ok=True)
        save_png(raster, image[y0:y1, x0:x1])
        labels.write_text(yolo_text([(c, a-x0, b-y0, cc-x0, d-y0) for c, a, b, cc, d in boxes],
                                   x1-x0, y1-y0), encoding="ascii", newline="\n")
        yield {"drawing_id": drawing["drawing_id"], "window_px": window,
               "image": raster.relative_to(work).as_posix(), "labels": labels.relative_to(work).as_posix(),
               "image_sha256": sha256(raster), "labels_sha256": sha256(labels)}


def build_dataset(output, root=ROOT, archive=ARCHIVE, *, promote_selection=False):
    """Archive full reference drawings and training crops. Does not train."""
    if output.exists():
        raise FileExistsError(output)
    drawings = [d for d in merged_drawings(root, archive, promote_selection=promote_selection)
                if d["boxes"] is not None and d["role"] in {*ISOLATED, "regression", "candidate_selection"}]
    if promote_selection:
        drawings = [d for d in drawings if d["role"] in ISOLATED]
        matches = reprints(drawings)
        roles = {d["drawing_id"]: d["role"] for d in drawings}
        leaks = [row for row in matches if roles[row["a"]] != roles[row["b"]]]
        if leaks:
            raise ValueError(f"Reprints cross the R8 splits: {leaks}")
    else:
        matches = []
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, tiles, counted = [], [], []
    with TemporaryDirectory(dir=output.parent, ignore_cleanup_errors=True) as staging:
        work = Path(staging) / output.name
        for drawing in drawings:
            role, key = drawing["role"], drawing["drawing_id"]
            if sha256(drawing["image"]) != drawing["image_sha256"]:
                raise ValueError(f"Image changed since it was registered: {key}")
            base = work / "reference" if role == "train" else work
            image, labels = base / "images" / role / f"{key}.png", base / "labels" / role / f"{key}.txt"
            for path in (image, labels):
                path.parent.mkdir(parents=True, exist_ok=True)
            masked_selection = role in {"selection", "candidate_selection"} and bool(drawing.get("ignored"))
            boxes = drawing["boxes"]
            selection_ignored = []
            if masked_selection:
                raster = read_image(Path(drawing["image"]))
                boxes, selection_ignored, _ = training_regions(drawing)
                for x0, y0, x1, y1 in selection_ignored:
                    raster[y0:y1, x0:x1] = 255
                save_png(image, raster)
            else:
                shutil.copyfile(drawing["image"], image)
            labels.write_text(yolo_text(boxes, drawing["width"], drawing["height"]),
                              encoding="ascii", newline="\n")
            withheld = []
            if role == "train":
                positives, ignored, withheld = training_regions(drawing)
                tiles.extend(training_tiles(work, drawing, positives, ignored))
                counted.append({**drawing, "boxes": positives})
            else:
                counted.append({**drawing, "boxes": boxes})
            rows.append({**{k: drawing.get(k) for k in ("drawing_id", "family", "document", "page", "role", "width",
                                                       "height", "image_sha256", "label_round", "exhaustive",
                                                       "ignored", "review", "open_label_issues", "box_subtypes",
                                                       "review_state", "answer_version", "answer_date",
                                                       "annotation_scope", "training_exclusions", "split",
                                                       "source_sha256")},
                         "image": image.relative_to(work).as_posix(), "labels": labels.relative_to(work).as_posix(),
                         "image_sha256": sha256(image), "source_image_sha256": drawing["image_sha256"],
                         "masked_selection": masked_selection, "selection_ignored": selection_ignored,
                         "labels_sha256": sha256(labels), "withheld_training_boxes": withheld})
        write_json(work / "manifest.json", {
            "schema_version": 2, "class_names": class_names(), "registry_sha256": sha256(root / "registry.json"),
            "review_note": OPUS_REVIEW_NOTE, "drawings": rows, "training_tiles": tiles, "shortfalls": shortfalls(counted),
            "promoted_selection": sorted(PROMOTED_SELECTION) if promote_selection else [], "same_figure_pairs": matches})
        work.rename(output)
    return output


def table(rows):
    lines = ["| 类别 | 训练框 | 图族 | 有效样本 | 还缺有效样本 | 还缺图族 | 选权框 | 测试框 | 测试图族 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in rows.items():
        lines.append(f"| {name} | {r['train_boxes']} | {r['train_families']} | {r['train_effective']} | "
                     f"{r['missing']['train_effective']} | {r['missing']['train_families']} | "
                     f"{r['selection_boxes']} | {r['evaluation_boxes']} | {r['evaluation_families']} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Rebuild the registry and fail on any shared source")
    audit.add_argument("--adopt-corrections", action="store_true",
                       help="Use approved corrections of evaluation drawings as the new answers")
    commands.add_parser("status", help="Print class counts and shortfalls")
    build = commands.add_parser("build", help="Archive a dataset version without training")
    build.add_argument("--name", required=True)
    build.add_argument("--promote-selection", action="store_true")
    adopt = commands.add_parser("adopt-training-proposals", help="Archive approved same-image training corrections")
    adopt.add_argument("proposals", type=Path, nargs="+")
    candidates = commands.add_parser("adopt-candidate-proposals", help="Archive approved proposals of registered candidates")
    candidates.add_argument("proposals", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "audit":
        registry = build_registry(adopt=args.adopt_corrections)
        print(json.dumps({"roles": registry["roles"], "same_figure_pairs": registry["same_figure_pairs"],
                          "open_label_issues": sum(bool(d["open_label_issues"]) for d in registry["drawings"])},
                         ensure_ascii=False, indent=1))
    elif args.command == "status":
        print(table(shortfalls(merged_drawings())))
    elif args.command == "build":
        if not re.fullmatch(r"[\w.-]+", args.name):
            parser.error("--name may contain letters, digits, dots, dashes and underscores")
        print(build_dataset(Path("data/datasets") / args.name, promote_selection=args.promote_selection))
        print(OPUS_REVIEW_NOTE)
    elif args.command == "adopt-training-proposals":
        for proposal in args.proposals:
            print(adopt_training_proposal(proposal))
        print(OPUS_REVIEW_NOTE)
    else:
        for target in adopt_candidate_proposals(args.proposals):
            print(target)
        print(OPUS_REVIEW_NOTE)


if __name__ == "__main__":
    main()
