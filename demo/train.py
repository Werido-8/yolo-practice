import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".venv/ultralytics").resolve()))

import torch
import ultralytics
from ultralytics import YOLO

from .dataset import sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--name", default="baseline")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--expanded", action="store_true")
    variants.add_argument("--device-classes", action="store_true")
    variants.add_argument("--core-classes", action="store_true")
    variants.add_argument("--r6-dataset", type=Path, help="Prepared R6 dataset with frozen family holdout")
    variants.add_argument("--r7-dataset", type=Path, help="Prepared R7 dataset, continued from R6 best.pt")
    args = parser.parse_args()
    run = Path("runs") / args.name
    dataset = Path("data/expanded_devices" if args.expanded else "data")
    weights = Path("runs/baseline/weights/best.pt" if args.expanded else "weights/yolo11n.pt")
    if args.device_classes:
        from .device_classes import DEVICE_CLASS_WORKSPACE, EXCLUDED_PAGES, load_holdout

        _, holdout_digest = load_holdout()
        dataset = DEVICE_CLASS_WORKSPACE
        weights = Path("runs/device_expansion/weights/best.pt")
        plan = json.loads((dataset / "plan.json").read_text(encoding="utf-8"))
        tiles = [json.loads(line) for line in (dataset / "tiles.jsonl").read_text(
            encoding="utf-8").splitlines()]
        if any(int(row["page"]) in EXCLUDED_PAGES for row in [*plan, *tiles]):
            raise ValueError("The prepared dataset includes the sealed drawing family")
    if args.core_classes:
        from .core_classes_data import WORKSPACE, validate_prepared
        from .eval_core_classes import WEIGHTS

        dataset = WORKSPACE
        summary = validate_prepared(dataset)
        weights, _, expected_sha256 = WEIGHTS["six_class"]
        if sha256(weights) != expected_sha256:
            raise ValueError("R5 initialization differs from the recorded six-class checkpoint")
    if args.r6_dataset:
        from .r6_training import CONFIG, R5_SHA256, R5_WEIGHTS, R6Trainer, validate_prepared as validate_r6

        dataset = args.r6_dataset
        summary = validate_r6(dataset)
        weights = R5_WEIGHTS
        if sha256(weights) != R5_SHA256:
            raise ValueError("R6 initialization differs from the recorded R5 checkpoint")
    if args.r7_dataset:
        from .r7_training import CONFIG, R6_SHA256, R6_WEIGHTS, R7Trainer, validate_prepared as validate_r7

        dataset = args.r7_dataset
        summary = validate_r7(dataset)
        weights = R6_WEIGHTS
        if sha256(weights) != R6_SHA256:
            raise ValueError("R7 initialization differs from the recorded R6 checkpoint")
    options = dict(data=str((dataset / "data.yaml").resolve()), epochs=24 if args.epochs is None else args.epochs,
                   imgsz=512, batch=4, workers=0, device="cpu", seed=42,
                   project=str(run.parent.resolve()), name=run.name, exist_ok=True,
                   patience=8, optimizer="AdamW", lr0=0.001, mosaic=0, mixup=0,
                   translate=0.08, scale=0.20, degrees=0, fliplr=0,
                   hsv_h=0, hsv_s=0, hsv_v=0.15, plots=False,
                   val=True, save=True, amp=False)
    if args.core_classes:
        options.update(deterministic=True, warmup_epochs=2.0)
    if args.r6_dataset or args.r7_dataset:
        options.update(json.loads(CONFIG.read_text(encoding="utf-8")))
        if args.epochs is not None:
            options["epochs"] = args.epochs
    torch.set_num_threads(args.threads)
    print(f"torch={torch.__version__} ultralytics={ultralytics.__version__} "
          f"cuda={torch.cuda.is_available()} torch_threads={torch.get_num_threads()}", flush=True)
    provenance = {"status": "started", "pretrained": str(weights),
                  "pretrained_sha256": sha256(weights), "manifest_sha256": sha256("data/manifest.csv"),
                  "tile_index_sha256": sha256(dataset / "tiles.jsonl"), "threads": args.threads,
                  "options": options, "validation_role": "same_source_internal_only"}
    if args.expanded:
        provenance.update(dataset_plan_sha256=sha256(dataset / "plan.json"),
                          annotations_sha256=sha256("demo/device_expansion.py"))
    if args.device_classes:
        provenance.update(dataset_plan_sha256=sha256(dataset / "plan.json"),
                          annotations_sha256=sha256("demo/device_classes.py"),
                          holdout_sha256=holdout_digest)
    if args.core_classes:
        provenance.update(dataset_summary_sha256=sha256(dataset / "dataset_summary.json"),
                          data_sha256=summary["data_sha256"], real_manifest_sha256=summary["real_manifest_sha256"],
                          synthetic_scenes_sha256=summary["synthetic_scenes_sha256"],
                          reference_sha256=summary["reference_sha256"])
    if args.r6_dataset:
        provenance.update(validation_role="p057_p059_internal_checkpoint_selection",
                          dataset_summary_sha256=sha256(dataset / "dataset_summary.json"),
                          training_config_sha256=sha256(CONFIG),
                          reference_sha256=summary["reference_sha256"],
                          r6_manifest_sha256=summary["manifest_sha256"],
                          r6_development_holdout_sha256=summary["development_holdout_sha256"],
                          development_role="post_training_only_frozen_source_family",
                          model_class_ids=summary["model_class_ids"],
                          checkpoint_initialization="r5_weights_with_class_rows_0_to_7_preserved")
    if args.r7_dataset:
        provenance.update(validation_role="frozen_r7_selection_checkpoint_selection",
                          dataset_summary_sha256=sha256(dataset / "dataset_summary.json"),
                          training_config_sha256=sha256(CONFIG),
                          r7_manifest_sha256=summary["r7_manifest_sha256"],
                          r7_split_freeze_sha256=summary["r7_split_freeze_sha256"],
                          r6_holdout_sha256=summary["r6_holdout_sha256"],
                          synthetic_tiles=summary["synthetic_tiles"],
                          development_role="post_training_only_frozen_source_families",
                          model_class_ids=summary["model_class_ids"],
                          checkpoint_initialization="r6_weights_with_class_rows_copied_to_r7_indices")
    run.mkdir(parents=True, exist_ok=False)
    record = run / "provenance.json"
    record.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    started = perf_counter()
    if args.r6_dataset or args.r7_dataset:
        if args.r6_dataset:
            from .r6_training import inference_tile_size, validation_metrics, write_profile
            trainer = R6Trainer
        else:
            from .r7_training import inference_tile_size, validation_metrics, write_profile
            trainer = R7Trainer

        model = YOLO(weights)
        metrics = model.train(trainer=trainer, **options)
        provenance["best_selection_by_class"] = validation_metrics(metrics)
        development = model.val(data=options["data"], split="test", imgsz=options["imgsz"],
                                batch=options["batch"], device="cpu", workers=0, plots=False,
                                project=options["project"], name=f"{run.name}_development", exist_ok=False)
        provenance["best_validation_by_class"] = validation_metrics(development)
    else:
        YOLO(weights).train(**options)
    best = run / "weights/best.pt"
    provenance.update(status="completed", elapsed_seconds=round(perf_counter() - started, 2),
                      best_sha256=sha256(best))
    if args.r6_dataset or args.r7_dataset:
        # R7 enables a new class on checkpoint-selection evidence; development stays post-training only.
        evidence = provenance["best_selection_by_class" if args.r7_dataset else "best_validation_by_class"]
        write_profile(run / "device_profile.json", best, provenance["best_sha256"], evidence, options["imgsz"],
                      inference_tile_size(dataset))
    record.write_text(json.dumps(provenance, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
