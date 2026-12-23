import argparse
import json
import os
import platform
import re
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".venv/ultralytics").resolve()))

import cv2
import numpy as np
import pymupdf
import torch
import ultralytics
from torchvision.ops import batched_nms, box_iou
from ultralytics import YOLO

from .dataset import device_plan, embedded, rows, save_png, sha256, windows
from .device_expansion import EXPANDED_NAMES
from .geometry import ink_mask, topology
from .labels import NAMES
from .render import draw_overlays, render_page

DEFAULT_WEIGHTS = Path("runs/baseline/weights/best.pt")
CORE_CLASSES_PROFILE = Path("demo/core_classes_config.json")
TEST_LOCK = Path("data/test_run_lock.json")
TEST_OUTPUT = Path("outputs/test_plant_actual_01")


def runtime_versions():
    return {"python": platform.python_version(), "torch": torch.__version__,
            "ultralytics": ultralytics.__version__, "opencv": cv2.__version__,
            "pymupdf": pymupdf.__version__}


def read_device_profile(path):
    profile = json.loads(path.read_text(encoding="utf-8"))
    classes = profile["classes"]
    names = [item["name"] for item in classes]
    if (not all(isinstance(name, str) and name for name in names)
            or not all(isinstance(item["tag"], str) and item["tag"].isascii() for item in classes)
            or names[:len(EXPANDED_NAMES)] != EXPANDED_NAMES or len(set(names)) != len(names)
            or [item["id"] for item in classes] != list(range(len(classes)))):
        raise ValueError("The device profile must preserve the first five class IDs and use unique names")
    weights = Path(profile["weights"])
    if "weights_sha256" in profile and sha256(weights) != profile["weights_sha256"]:
        raise ValueError("The device profile weights differ from the recorded SHA-256")
    return weights, classes


def profile_detection(path, classes):
    profile = json.loads(path.read_text(encoding="utf-8"))
    names = [item["name"] for item in classes]
    settings = dict(profile.get("detection", {}))
    model_class_ids = profile.get("model_class_ids")
    if model_class_ids is not None:
        if (not all(type(key) is int and 0 <= key < len(names) for key in model_class_ids)
                or sorted(set(model_class_ids)) != model_class_ids
                or model_class_ids[:len(EXPANDED_NAMES)] != list(range(len(EXPANDED_NAMES)))):
            raise ValueError("The device profile contains invalid model class IDs")
        settings["class_ids"] = model_class_ids
        names = [names[key] for key in model_class_ids]
    return names, settings


def detection(image, weights, conf, expected_names=None, *, imgsz=512, tile_size=512, class_ids=None):
    model = YOLO(weights)
    names = [model.names[i] for i in range(len(model.names))]
    allowed = (NAMES, EXPANDED_NAMES) if expected_names is None else (expected_names,)
    if names not in allowed:
        raise ValueError(f"Unexpected model classes: {model.names}")
    ids = range(len(names)) if class_ids is None else class_ids
    if len(ids) != len(names):
        raise ValueError("The model's classes do not match the configured ID mapping")
    h, w = image.shape[:2]
    tiles = list(windows(w, h, size=tile_size, overlap=tile_size // 4))
    patches = [image[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles]
    results = model.predict(patches, stream=True, imgsz=imgsz, conf=conf, iou=0.5,
                            device="cpu", batch=4, verbose=False)
    boxes, scores, classes = [], [], []
    for patch, (x0, y0, x1, y1) in zip(results, tiles, strict=True):
        for bounds, score, class_id in zip(patch.boxes.xyxy.tolist(),
                                          patch.boxes.conf.tolist(), patch.boxes.cls.tolist()):
            a, b, c, d = bounds
            cx, cy = (a+c)/2+x0, (b+d)/2+y0
            if ((x0 > 0 and cx < x0+24) or (y0 > 0 and cy < y0+24)
                    or (x1 < w and cx > x1-24) or (y1 < h and cy > y1-24)):
                continue
            boxes.append([a+x0, b+y0, c+x0, d+y0])
            scores.append(score)
            classes.append(int(class_id))
    if not boxes:
        return [], [], tiles
    kept = batched_nms(torch.tensor(boxes), torch.tensor(scores), torch.tensor(classes), 0.45)
    devices = [{"id": f"d{i+1}", "class_id": ids[classes[k]], "class": names[classes[k]],
                "bbox_px": [round(v, 3) for v in boxes[k]], "confidence": round(scores[k], 5)}
               for i, k in enumerate(kept.tolist())]
    ious = box_iou(torch.tensor([d["bbox_px"] for d in devices]),
                   torch.tensor([d["bbox_px"] for d in devices]))
    conflicts = [
        {"status": "uncertain", "reason": "overlapping_device_classes",
         "device_ids": [d["id"], other["id"]]}
        for i, d in enumerate(devices) for j, other in enumerate(devices[:i])
        if d["class_id"] != other["class_id"] and ious[i, j] >= 0.5
    ]
    return devices, conflicts, tiles


def suppress_unlearned_classes(devices, conflicts, classes):
    suppressed = {item["id"] for item in classes if item.get("status") == "unlearned"}
    if not suppressed:
        return devices, conflicts, []
    excluded = {device["id"] for device in devices if device["class_id"] in suppressed}
    return ([device for device in devices if device["id"] not in excluded],
            [conflict for conflict in conflicts if excluded.isdisjoint(conflict["device_ids"])],
            sorted(suppressed))


def inference_overlays(output, image, result, classes):
    extra = [device for device in result["devices"] if device["class_id"] >= len(EXPANDED_NAMES)]
    if not extra:
        draw_overlays(output, image, result)
        return
    legacy = [device for device in result["devices"] if device["class_id"] < len(EXPANDED_NAMES)]
    draw_overlays(output, image, {**result, "devices": legacy})
    scale = max(1, round(max(image.shape[:2]) / 1000))
    font = max(0.35, min(0.85, max(image.shape[:2]) / 2500))
    for name in ("devices.png", "topology.png"):
        path = output / name
        panel = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        for device in extra:
            x0, y0, x1, y1 = map(round, device["bbox_px"])
            caption = device["id"]
            if name == "devices.png":
                tag = ("TV" if device.get("class_evidence") else classes[device["class_id"]]["tag"])
                caption = f'{caption} {tag} {device["confidence"]:.2f}'
            color = (136, 92, 30)
            cv2.rectangle(panel, (x0, y0), (x1, y1), color, scale)
            (w, h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, font, scale)
            point = (max(0, min(x0, panel.shape[1] - w - 2)), max(h + 2, y0 - 3))
            cv2.putText(panel, caption, point, cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255),
                        3 * scale, cv2.LINE_AA)
            cv2.putText(panel, caption, point, cv2.FONT_HERSHEY_SIMPLEX, font, color, scale, cv2.LINE_AA)
        save_png(path, panel)


def test_row():
    return next(row for row in rows() if row["drawing_id"] == "external_test")


def plant_p1_source():
    """Return the authorized local plant page source checked against the local manifest."""
    row = test_row()
    expected = row.get("sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("The local manifest has no reviewed plant P1 SHA-256")
    source = Path(row["source"]).resolve()
    source_hash = sha256(source)
    if source_hash != expected:
        raise ValueError("The authorized plant P1 source differs from the reviewed source")
    return source, source_hash


SEAL_UNAVAILABLE = "The sealed test registry is unavailable"


def sealed_registration():
    """Return the sealed test row, failing closed when the registry cannot prove the seal."""
    try:
        sealed = next((row for row in rows() if row["drawing_id"] == "external_test"), None)
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(SEAL_UNAVAILABLE) from error
    if sealed is None or not re.fullmatch(r"[0-9a-f]{64}", sealed.get("sha256") or ""):
        raise ValueError(SEAL_UNAVAILABLE)
    return sealed


SEALED_SPLIT = "sealed"
SEALED_MESSAGE = "The confirmed final test PDF is sealed"
PENDING_SEAL_MESSAGE = "This drawing is sealed pending role confirmation"
# Confirmed sealed roles, keyed by the manifest annotation, so a refusal names the role that was hit.
SEALED_ROLE_MESSAGES = {
    "external_val": "This drawing is sealed as the external validation set",
    "test_b": "This drawing is sealed as Test-B",
    "test_s2": "This drawing is sealed as the Test-S2 synthetic stress test",
}


def sealed_registrations():
    """The confirmed final test plus drawings sealed until the user confirms their validation or test role."""
    primary = sealed_registration()
    try:
        pending = [row for row in rows() if row.get("split") == SEALED_SPLIT]
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(SEAL_UNAVAILABLE) from error
    if any(not re.fullmatch(r"[0-9a-f]{64}", row.get("sha256") or "") for row in pending):
        raise ValueError(SEAL_UNAVAILABLE)
    return [primary, *pending]


def sealed_refusal(row):
    if row["drawing_id"] == "external_test":
        return SEALED_MESSAGE
    return SEALED_ROLE_MESSAGES.get(row.get("annotation"), PENDING_SEAL_MESSAGE)


def development_source_hash(source=None, *, digest=None):
    registrations = sealed_registrations()
    if source is not None:
        for row in registrations:
            if not row.get("source"):
                continue
            path = Path(row["source"])
            if source.resolve() == path.resolve() or (path.is_file() and source.is_file() and source.samefile(path)):
                raise ValueError(sealed_refusal(row))
    if digest is None:
        digest = sha256(source)
    for row in registrations:
        if digest == row["sha256"]:
            raise ValueError(sealed_refusal(row))
    return digest


def infer(args):
    vector = None
    angled_vectors = None
    slanted_only = False
    slanted = getattr(args, "slanted", False)
    r6_topology = getattr(args, "r6_topology", False)
    plant_p1 = getattr(args, "plant_p1_development", False)
    tv_text = []
    if getattr(args, "image", None) is not None:
        source = args.image
        source_hash = development_source_hash(source)
        if args.page != 1 or args.clip is not None or args.line_mode == "vector":
            raise ValueError("An image uses page 1, without a PDF clip or vector extraction")
        image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode the source image")
        page_number = page_total = 1
        metadata = {"format": "raster_image"}
        role = "development_image"
    elif args.drawing:
        draw, = [row for row in device_plan(expanded=True)[0] if row["drawing_id"] == args.drawing]
        source = Path(draw["source"])
        page_number = int(draw["page"])
        source_hash = development_source_hash(source)
        if source_hash != draw["sha256"]:
            raise ValueError("The development PDF hash differs from the manifest")
        with pymupdf.open(source) as doc:
            image, affine = embedded(doc, page_number, int(draw["image_xref"]))
            page_total = len(doc)
        metadata = {"format": "native_embedded_image", "original_to_pdf_pt": affine,
                    "pdf_coordinate_space": "PyMuPDF unrotated page, top-left origin",
                    "image_xref": int(draw["image_xref"])}
        role = draw["split"]
    else:
        source = args.pdf
        page_number = args.page
        if plant_p1:
            if args.final or page_number != 1 or args.clip is not None:
                raise ValueError("Plant development comparison requires the full physical page 1")
            source, source_hash = plant_p1_source()
            role = "development_plant_p1"
        else:
            source_hash = sha256(source) if args.final else development_source_hash(source)
            role = getattr(args, "dataset_role", "final_test" if args.final else "development_pdf")
        expected_source_hash = getattr(args, "expected_source_hash", None)
        if expected_source_hash is not None and source_hash != expected_source_hash:
            raise ValueError("The qualitative source differs from the frozen SHA-256")
        if page_number < 1:
            raise ValueError("Physical page numbers start at 1")
        with pymupdf.open(source) as doc:
            page_total = len(doc)
            page = doc[page_number-1]
            image, vector, metadata = render_page(page, args.dpi, args.clip, args.line_mode,
                                                   allow_slanted_only=slanted)
            if r6_topology:
                from .r6_topology import TV_WORD

                to_pixels = ~pymupdf.Matrix(*metadata["original_to_pdf_pt"])
                tv_text = [tuple(pymupdf.Point((x0+x1)/2, (y0+y1)/2) * to_pixels)
                           for x0, y0, x1, y1, word, *_ in page.get_text("words")
                           if TV_WORD.fullmatch(word)]
            if slanted and vector is not None:
                from .slanted import is_slanted, pdf_segments

                angled_vectors = list(pdf_segments(page, metadata["original_to_pdf_pt"], image.shape[:2]))
                slanted_only = not vector.any()
                if slanted_only:
                    scale = max(1, round(min(image.shape[:2]) / 750))
                    if not any(is_slanted(a, b, 27 * scale) for a, b, _ in angled_vectors):
                        raise ValueError("No reliable orthogonal or slanted stroked paths in the requested region")
    progress = getattr(args, "progress", lambda _: None)
    progress("Detecting devices")
    torch.set_num_threads(6)
    height, width = image.shape[:2]
    device_profile = getattr(args, "device_profile", None)
    weights, classes = read_device_profile(device_profile) if device_profile else (args.weights, None)
    class_names, settings = (profile_detection(device_profile, classes) if device_profile else
                             (getattr(args, "expected_class_names", None), {}))
    weights_hash = sha256(weights)
    devices, conflicts, tiles = detection(image, weights, args.conf, class_names, **settings)
    suppressed = []
    if classes is not None:
        devices, conflicts, suppressed = suppress_unlearned_classes(devices, conflicts, classes)
    if r6_topology:
        from .r6_topology import resolve_voltage_transformers

        devices, conflicts = resolve_voltage_transformers(image, devices, conflicts, tv_text)
    wire_weights = getattr(args, "wire_weights", None)
    probability = None
    if wire_weights is not None and vector is None:
        from .wire_model import load_weights, predict_page

        probability = predict_page(load_weights(wire_weights), image)
    relation_weights = getattr(args, "relation_weights", None)
    relation_model = None
    if relation_weights is not None:
        from .line_relations import load_relation_model

        relation_model = load_relation_model(relation_weights)
    progress("Extracting lines and building topology")
    result = topology(image, devices, vector, probability, relation_model, slanted=slanted,
                      slanted_vectors=angled_vectors, r6=r6_topology)
    result["conflicts"].extend(conflicts)
    result.update(schema_version=1, source={
        "path": source.as_posix(), "sha256": source_hash, "page": page_number, "page_count": page_total,
        "width_px": width, "height_px": height, "drawing_id": args.drawing or source.stem,
        "dataset_role": role, **metadata,
    }, inference={
        "weights": weights.as_posix(), "weights_sha256": weights_hash,
        "confidence_threshold": args.conf, "tile_windows_px": tiles,
        "line_method": ("pdf_vector_slanted_only" if slanted_only else
                        "pdf_vector_orthogonal" if vector is not None else "raster_orthogonal"),
        "runtime": runtime_versions(),
    })
    if device_profile is not None:
        result["inference"]["device_profile"] = {
            "path": device_profile.as_posix(), "sha256": sha256(device_profile), "classes": classes,
        }
        if suppressed:
            result["inference"]["device_profile"]["suppressed_class_ids"] = suppressed
    if slanted:
        result["inference"]["slanted"] = {"enabled": True,
                                           "path_evidence": "vector" if angled_vectors is not None else "ink"}
    if settings:
        result["inference"]["detection"] = settings
    if r6_topology:
        result["inference"]["r6_topology"] = {"enabled": True}
    result["scope"] = "static drawing connection candidates; equipment interiors are open in this graph"
    if relation_weights is not None:
        from .line_relations import THRESHOLD

        result["inference"]["line_relations"] = {
            "weights": relation_weights.as_posix(), "weights_sha256": sha256(relation_weights),
            "confidence_threshold": THRESHOLD,
        }
    if wire_weights is not None:
        result["inference"]["wire_segmentation"] = {
            "applied_to_raster_strokes": probability is not None,
            "weights": wire_weights.as_posix(), "weights_sha256": sha256(wire_weights),
            "probability_threshold": 0.50, "stroke_support_threshold": 0.60,
        }
    transcript = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    args.output.mkdir(parents=True, exist_ok=args.final)
    progress("Writing analysis")
    if getattr(args, "save_original", False):
        save_png(args.output / "original.png", image)
    inference_overlays(args.output, image, result, classes)
    if slanted:
        from .slanted import draw_evidence

        draw_evidence(args.output, image, result)
    if probability is not None:
        save_png(args.output / "wire_probability.png", (probability * 255).astype("uint8"))
        save_png(args.output / "wire_mask.png",
                 ((probability >= 0.50) & (ink_mask(image) > 0)).astype("uint8") * 255)
    (args.output / "topology.json").write_text(transcript, encoding="utf-8")
    counts = {key: len(result[key]) for key in
              ("devices", "lines", "ports", "junctions", "nets", "connections", "conflicts")}
    print(json.dumps({"role": role, "output": str(args.output), **counts}))
    return result


def code_hashes():
    return {path.as_posix(): sha256(path) for path in sorted(Path("demo").glob("*.py"))}


def freeze_test(args):
    frozen_source = test_row()
    val = next(row for row in rows() if row["drawing_id"] == "external_val")
    report = json.loads(args.validation_report.read_text(encoding="utf-8"))
    actual_val_hash = report["source"]["sha256"]
    development_groups = {row["document_group"] for row in rows() if row["split"] in {"train", "internal_val"}}
    development_hashes = {row["sha256"] for row in rows() if row["split"] in {"train", "internal_val"}}
    if (not val["sha256"] or not val["document_group"] or not val["drawing_family"]
            or not val["permission"] or val["permission"] == "pending"
            or val["document_group"] in development_groups | {frozen_source["document_group"]}
            or actual_val_hash in development_hashes | {frozen_source["sha256"]}
            or actual_val_hash != val["sha256"]
            or report["inference"]["weights_sha256"] != sha256(args.weights)):
        raise ValueError("Freeze requires a recorded separate validation family and matching run/weights")
    if args.page < 1 or args.dpi < 72 or not 0 < args.conf < 1:
        raise ValueError("Invalid final inference parameters")
    if sha256(frozen_source["source"]) != frozen_source["sha256"]:
        raise ValueError("The final test PDF hash differs from the confirmed source")
    config = {"pdf": frozen_source["source"], "pdf_sha256": frozen_source["sha256"],
              "weights": args.weights.as_posix(), "weights_sha256": sha256(args.weights),
              "conf": args.conf, "dpi": args.dpi, "clip": args.clip, "page": args.page,
              "line_mode": args.line_mode, "manifest_sha256": sha256("data/manifest.csv"),
              "validation_report": args.validation_report.as_posix(),
              "validation_report_sha256": sha256(args.validation_report),
              "runtime": runtime_versions(), "code_sha256": code_hashes()}
    with TEST_LOCK.open("x", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)
    print(f"Frozen final run settings: {TEST_LOCK}")


def run_final():
    config = json.loads(TEST_LOCK.read_text(encoding="utf-8"))
    for key in ("pdf", "weights", "validation_report"):
        if sha256(config[key]) != config[key + "_sha256"]:
            raise ValueError(f"Frozen {key} changed")
    if (sha256("data/manifest.csv") != config["manifest_sha256"]
            or config["code_sha256"] != code_hashes() or config["runtime"] != runtime_versions()):
        raise ValueError("The frozen manifest, implementation or runtime changed")
    TEST_OUTPUT.mkdir(parents=True, exist_ok=False)
    (TEST_OUTPUT / "run_lock.json").write_bytes(TEST_LOCK.read_bytes())
    args = {key: config[key] for key in ("conf", "dpi", "clip", "page", "line_mode")}
    infer(argparse.Namespace(**args, drawing=None, final=True, output=TEST_OUTPUT,
                             pdf=Path(config["pdf"]), weights=Path(config["weights"])))


def inference_options(parser, experimental=False):
    weights = parser.add_mutually_exclusive_group() if experimental else parser
    weights.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    if experimental:
        weights.add_argument("--device-profile", type=Path,
                             help="Use a frozen set of device weights and ordered class names")
        weights.add_argument("--core-classes", dest="device_profile", action="store_const",
                             const=CORE_CLASSES_PROFILE, help="Use the optional eight-class device checkpoint")
        parser.add_argument("--slanted", action="store_true", help="Trace visible non-orthogonal conductors")
        parser.add_argument("--r6-topology", action="store_true", help="Use R6 topology and device conflict evidence")
        parser.add_argument("--wire-weights", type=Path,
                            help="Optionally filter raster strokes with experimental WireNet weights")
        parser.add_argument("--relation-weights", type=Path, help="Enable experimental local line relations")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--clip", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--line-mode", choices=("auto", "raster", "vector"), default="auto")


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    development = actions.add_parser("development")
    sources = development.add_mutually_exclusive_group(required=True)
    sources.add_argument("--drawing", help="Frozen development drawing ID from data/manifest.csv")
    sources.add_argument("--pdf", type=Path)
    sources.add_argument("--image", type=Path, help="Use a local PNG or JPG")
    sources.add_argument("--plant-p1-development", action="store_true",
                         help="Use the explicitly released local plant page 1 for development")
    development.add_argument("--output", type=Path, required=True)
    inference_options(development, experimental=True)
    freeze = actions.add_parser("freeze-test")
    freeze.add_argument("--validation-report", type=Path, required=True)
    inference_options(freeze)
    actions.add_parser("final")
    args = parser.parse_args()
    if args.action == "development":
        args.final = False
        infer(args)
    elif args.action == "freeze-test":
        freeze_test(args)
    else:
        run_final()


if __name__ == "__main__":
    main()
