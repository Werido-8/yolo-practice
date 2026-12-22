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
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--name", default="baseline")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--expanded", action="store_true")
    variants.add_argument("--device-classes", action="store_true")
    variants.add_argument("--core-classes", action="store_true")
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
    options = dict(data=str((dataset / "data.yaml").resolve()), epochs=args.epochs,
                   imgsz=512, batch=4, workers=0, device="cpu", seed=42,
                   project=str(run.parent.resolve()), name=run.name, exist_ok=True,
                   patience=8, optimizer="AdamW", lr0=0.001, mosaic=0, mixup=0,
                   translate=0.08, scale=0.20, degrees=0, fliplr=0,
                   hsv_h=0, hsv_s=0, hsv_v=0.15, plots=False,
                   val=True, save=True, amp=False)
    if args.core_classes:
        options.update(deterministic=True, warmup_epochs=2.0)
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
    run.mkdir(parents=True, exist_ok=False)
    record = run / "provenance.json"
    record.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    started = perf_counter()
    YOLO(weights).train(**options)
    best = run / "weights/best.pt"
    provenance.update(status="completed", elapsed_seconds=round(perf_counter() - started, 2),
                      best_sha256=sha256(best))
    record.write_text(json.dumps(provenance, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
