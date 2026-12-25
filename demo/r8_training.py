"""Train an experimental R8 checkpoint using only audited real train/selection crops."""

import argparse
import csv
import json
import random
import shutil
import time
from pathlib import Path

from .r7_training import MODEL_CLASS_IDS, MODEL_ID, MODEL_NAMES, NAMES, TAGS

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.engine import trainer as ultralytics_trainer
from ultralytics.models.yolo.detect import DetectionTrainer

from .dataset import save_png, sha256
from .infer import read_device_profile, runtime_versions
from .r6_data import read_image, yolo_text
from .r6_training import selected_tiles
from .r8_data import PROMOTED_SELECTION, boxes_of, isolation_errors, training_regions
from .source_exclusions import SourceExclusions
from .webui_review import read_json, write_json

CONFIG = Path("demo/r8_training_config.json")
START_PROFILE = Path("runs/core_classes_r7/device_profile.json")
FREEZE_NOTE = Path("training/15-r8-freeze.md")
FITNESS = "Ultralytics selection-crop box mAP50–95 (largest value, last epoch on exact ties)"


# Half-precision AdamW second moments underflow to zero, and a resumed run then diverges.
# Keep the optimizer state at full precision in every checkpoint.
ultralytics_trainer.convert_optimizer_state_dict_to_fp16 = lambda state: state


def quarter_turn(labels, turns):
    """Rotate image and XYXY instances counterclockwise in the same edge coordinates."""
    if not turns:
        return labels
    image, instances = labels["img"], labels["instances"]
    height, width = image.shape[:2]
    instances.convert_bbox("xyxy")
    instances.denormalize(width, height)
    for _ in range(turns):
        x0, y0, x1, y1 = instances.bboxes.T.copy()
        instances.bboxes[:] = np.column_stack((y0, width - x1, y1, width - x0))
        width, height = height, width
    labels["img"] = np.ascontiguousarray(np.rot90(image, turns))
    return labels


class R8Trainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            dataset.transforms.insert(-1, lambda labels: quarter_turn(labels, random.randrange(4)))
        return dataset


def intersects(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def verified_path(dataset, row, kind, exclusions):
    path = dataset / row[kind]
    digest = row[f"{kind}_sha256"]
    if exclusions.excludes(path, digest) or not path.resolve().is_relative_to(dataset.resolve()):
        raise ValueError(f"Excluded or out-of-tree R8 {kind}: {row['drawing_id']}")
    if sha256(path) != digest:
        raise ValueError(f"Changed R8 {kind}: {row['drawing_id']}")
    return path


def add_crop(root, split, stem, image, boxes, *, source=None):
    target = root / "images" / split / f"{stem}.png"
    if source:
        shutil.copyfile(source, target)
    else:
        save_png(target, image)
    labels = root / "labels" / split / f"{stem}.txt"
    height, width = image.shape[:2]
    labels.write_text(yolo_text([(MODEL_ID[c], *bounds) for c, *bounds in boxes if c in MODEL_ID],
                               width, height), encoding="ascii", newline="\n")
    return {"image": target.relative_to(root).as_posix(), "image_sha256": sha256(target),
            "labels": labels.relative_to(root).as_posix(), "labels_sha256": sha256(labels)}


def prepare_crops(dataset, root):
    exclusions = SourceExclusions()
    if exclusions.excludes(dataset) or exclusions.excludes(root):
        raise ValueError("Excluded R8 input or output directory")
    manifest = read_json(dataset / "manifest.json")
    drawings = manifest["drawings"]
    if (manifest["class_names"] != NAMES or set(manifest["promoted_selection"]) != set(PROMOTED_SELECTION)
            or isolation_errors(drawings) or any(d["role"] not in {"train", "selection", "evaluation"} for d in drawings)):
        raise ValueError("R8 requires the isolated, promoted real dataset")
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True)
    index, checked = [], []
    ignored_by_id = {}
    for drawing in drawings:
        if drawing["role"] != "train":
            continue
        labels = verified_path(dataset, drawing, "labels", exclusions)
        boxes = boxes_of(labels, drawing["width"], drawing["height"])
        _, ignored, _ = training_regions({**drawing, "boxes": boxes})
        page = read_image(verified_path(dataset, drawing, "image", exclusions)) if ignored else None
        ignored_by_id[drawing["drawing_id"]] = ignored, page
    for tile in manifest["training_tiles"]:
        key = tile["drawing_id"]
        ignored, page = ignored_by_id[key]
        window = tile["window_px"]
        if any(intersects(window, bounds) for bounds in ignored):
            raise ValueError(f"Training crop overlaps an ignored region: {key}")
        path = verified_path(dataset, tile, "image", exclusions)
        labels = verified_path(dataset, tile, "labels", exclusions)
        image = read_image(path)
        x0, y0, x1, y1 = window
        if page is not None:
            if not np.array_equal(page[y0:y1, x0:x1], image):
                raise ValueError(f"Image crop differs from its permitted window: {key}")
            checked.append(key)
        index.append(add_crop(root, "train", path.stem, image, boxes_of(labels, x1 - x0, y1 - y0), source=path))
    for drawing in drawings:
        if drawing["role"] != "selection":
            continue
        key = drawing["drawing_id"]
        image = read_image(verified_path(dataset, drawing, "image", exclusions))
        labels = verified_path(dataset, drawing, "labels", exclusions)
        boxes = boxes_of(labels, drawing["width"], drawing["height"])
        for number, (window, members) in enumerate(selected_tiles(
                image, boxes, [(None, *region) for region in drawing.get("ignored") or []],
                include_tight_windows=True)):
            x0, y0, x1, y1 = window
            local = [(c, a-x0, b-y0, d-x0, e-y0) for c, a, b, d, e in members]
            index.append(add_crop(root, "val", f"{key}_{number:03}", image[y0:y1, x0:x1], local))
    config = root / "data.yaml"
    config.write_text(yaml.safe_dump({"path": root.resolve().as_posix(), "train": "images/train",
                                     "val": "images/val", "names": MODEL_NAMES}), encoding="utf-8")
    write_json(root / "index.json", {"files": index, "data_yaml_sha256": sha256(config),
                                     "ignored_crop_checks": checked})
    print(f"R8 crops: {len(index)} total, {len(checked)} pixel checks across {len(set(checked))} ignored-region pages",
          flush=True)
    return config


def resume_checkpoint(dataset, run, record, options):
    root = run / "crops"
    index_path, data = root / "index.json", root / "data.yaml"
    exclusions = SourceExclusions()
    if (record.get("status") != "training" or record["options"] != options
            or Path(record["dataset"]).resolve() != dataset.resolve()
            or exclusions.excludes(dataset) or exclusions.excludes(root)
            or record["dataset_manifest_sha256"] != sha256(dataset / "manifest.json")
            or record["crop_index_sha256"] != sha256(index_path)):
        raise ValueError("Resume requires the original options and dataset fingerprints")
    index = read_json(index_path)
    if index["data_yaml_sha256"] != sha256(data):
        raise ValueError("The training data YAML changed")
    expected = {verified_path(root, row, kind, exclusions).resolve()
                for row in index["files"] for kind in ("image", "labels")}
    actual = {p.resolve() for kind in ("images", "labels") for p in exclusions.files(root / kind, "*")
              if p.suffix != ".cache"}
    if expected != actual:
        raise ValueError("The training crop inventory changed")
    model = YOLO(run / "fit/weights/last.pt")
    checkpoint = model.ckpt
    best_checkpoint = YOLO(run / "fit/weights/best.pt").ckpt
    args = checkpoint["train_args"]
    completed = checkpoint["epoch"] + 1
    if (not checkpoint.get("optimizer") or not checkpoint.get("ema") or checkpoint.get("scaler") is None
            or not 0 < completed < options["epochs"] or not 0 <= best_checkpoint["epoch"] < completed
            or checkpoint["best_fitness"] != best_checkpoint["train_metrics"]["fitness"]
            or any(args.get(k) != value for k, value in options.items())
            or Path(args["data"]).resolve() != data.resolve()
            or Path(args["save_dir"]).resolve() != (run / "fit").resolve()
            or list(model.names.values()) != MODEL_NAMES):
        raise ValueError("The checkpoint cannot resume with the original R8 settings")
    with (run / "fit/results.csv").open(encoding="utf-8", newline="") as stream:
        epochs = list(csv.DictReader(stream))
    if [int(row["epoch"]) for row in epochs] != list(range(1, completed + 1)):
        raise ValueError("Epoch log and resume checkpoint disagree")
    prior_fitness = [float(row["metrics/mAP50-95(B)"]) for row in epochs]
    best = {"selected_epoch": best_checkpoint["epoch"] + 1,
            "selection_fitness": float(checkpoint["best_fitness"])}
    stopping_epoch = prior_fitness.index(max(prior_fitness)) + 1
    return model, best, completed, stopping_epoch, float(epochs[-1]["time"])


def train(dataset, run, phase, *, resume=False, device="cpu"):
    if FREEZE_NOTE.exists() or (run.exists() and not resume):
        raise FileExistsError("R8 run or freeze note already exists")
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    options = {**read_json(CONFIG), "device": device}
    provenance = run / "provenance.json"
    previous_seconds = 0
    if resume:
        record = read_json(provenance)
        model, best, completed, stopping_epoch, previous_seconds = resume_checkpoint(dataset, run, record, options)
        original_best = best.copy()
        record["resume"] = {"after_completed_epoch": completed, "previous_elapsed_seconds": previous_seconds,
                            "last_sha256": sha256(run / "fit/weights/last.pt"), "method": "Ultralytics native resume"}

        def restore_stopping(trainer):
            if trainer.start_epoch != completed or trainer.save_dir.resolve() != (run / "fit").resolve():
                raise RuntimeError("Ultralytics attempted to resume at a different epoch or output path")
            trainer.stopper.best_epoch = stopping_epoch
            trainer.stopper.best_fitness = original_best["selection_fitness"]
            trainer.stopper.possible_stop = completed - stopping_epoch >= trainer.stopper.patience - 1

        model.add_callback("on_pretrain_routine_end", restore_stopping)
        train_args = {"resume": True}
    else:
        weights, _ = read_device_profile(START_PROFILE)
        model = YOLO(weights)
        if list(model.names.values()) != MODEL_NAMES:
            raise ValueError("The R7 start must have the exact R8 output order")
        data = prepare_crops(dataset, run / "crops")
        record = {"status": "training", "options": options, "runtime": runtime_versions(),
                  "dataset": dataset.resolve().as_posix(), "dataset_manifest_sha256": sha256(dataset / "manifest.json"),
                  "crop_index_sha256": sha256(data.with_name("index.json")), "selection_metric": FITNESS,
                  "start_weights": weights.as_posix(), "start_sha256": sha256(weights)}
        best = {}
        train_args = {"data": str(data.resolve()), "project": str(run.resolve()), "name": "fit", **options}
    write_json(provenance, record)

    def record_best(trainer):
        if trainer.fitness == trainer.best_fitness:
            best.update(selected_epoch=trainer.epoch + 1, selection_fitness=float(trainer.fitness))

    model.add_callback("on_model_save", record_best)
    phase.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model.train(trainer=R8Trainer, **train_args)
    weights = run / "fit/weights/best.pt"
    if not best or not weights.is_file():
        raise RuntimeError("Training returned without an identified selection checkpoint")
    record.update(best, status="frozen", best_sha256=sha256(weights),
                  elapsed_seconds=round(previous_seconds + time.monotonic() - start))
    write_json(provenance, record)
    write_json(run / "device_profile.json", {
        "weights": weights.resolve().as_posix(), "weights_sha256": record["best_sha256"],
        "model_class_ids": list(MODEL_CLASS_IDS),
        "classes": [{"id": i, "name": name, "tag": tag,
                     "status": "experimental" if i in MODEL_ID else "unlearned"}
                    for i, (name, tag) in enumerate(zip(NAMES, TAGS, strict=True))],
        "detection": {"imgsz": options["imgsz"], "tile_size": 896}, "status": "experimental_opt_in"})
    note = (
        "# R8 权重冻结\n\n"
        "使用 R7 best.pt 初始化。完整复用已学习的 14 类分类头，输出顺序与 R7 一致。\n"
        "左右翻转和上下翻转独立，各 0.5。逆时针四种方向均匀抽样，每种 0.25。缩放系数 0.65–1.35。\n"
        "训练图块绕开无法确认区和与其相交的标注。选权仅使用正式选权页生成的图块。\n\n"
        f"输出类：{', '.join(MODEL_NAMES)}。R8 相对 R7 无新增类。\n\n"
        f"完整配置与冻结记录（轮次从 1 开始）\n\n```json\n{json.dumps(record, ensure_ascii=False, indent=2)}\n```\n"
    )
    FREEZE_NOTE.write_text(note, encoding="utf-8")
    (phase / "train.md").write_text(note, encoding="utf-8")
    (phase / "report.md").write_text(note + "\n冻结完成，真实图复评待运行。\n", encoding="utf-8")
    print(f"Frozen best.pt, epoch {best['selected_epoch']}, sha256 {record['best_sha256']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--phase", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    train(args.dataset, args.run, args.phase, resume=args.resume, device=args.device)


if __name__ == "__main__":
    main()
