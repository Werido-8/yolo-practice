import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import save_png, sha256
from .geometry import cut_devices, find_strokes, ink_mask
from .labels import BOXES
from .wire_data import TRACES, real_examples, real_patches, synthetic_patch
from .wire_model import PATCH, WireNet, inputs, load_weights, predict_page

SEED = 137
THRESHOLD = 0.50
SYNTHETIC_TRAIN = 96
SYNTHETIC_VAL = 20


def pixel_metrics(actual, reference):
    predicted = np.asarray(actual, dtype=bool)
    expected = np.asarray(reference, dtype=bool)
    tp = int(np.count_nonzero(predicted & expected))
    fp = int(np.count_nonzero(predicted & ~expected))
    fn = int(np.count_nonzero(~predicted & expected))
    return {"tp": tp, "fp": fp, "fn": fn, "reference_pixels": tp+fn,
            "precision": tp/max(1, tp+fp), "recall": tp/max(1, tp+fn),
            "f1": 2*tp/max(1, 2*tp+fp+fn), "iou": tp/max(1, tp+fp+fn)}


def tensor_data(pairs):
    patches, labels = zip(*pairs, strict=True)
    masks = torch.from_numpy(np.stack(labels)).unsqueeze(1).float() / 255
    return inputs(patches), masks


def evaluate_textbook(run, model, image, target):
    probabilities = predict_page(model, image)
    ink = ink_mask(image)
    predicted = (probabilities >= THRESHOLD) & (ink > 0)
    devices = [{"bbox_px": box[1:]} for box in BOXES[57]]
    masked, _ = cut_devices(ink, devices, 2)
    paths = np.zeros_like(ink)
    for stroke in find_strokes(masked, 11):
        cv2.line(paths, stroke.ends[0], stroke.ends[1], 255, stroke.width)
    test_area = target > 0
    metrics = {"role": "same_source_internal_page_only", "page": 57, "threshold": THRESHOLD,
               "learned_with_ink_gate": pixel_metrics(predicted, test_area),
               "learned_raw": pixel_metrics(probabilities >= THRESHOLD, test_area),
               "thresholded_ink": pixel_metrics(ink, test_area),
               "orthogonal_geometry_with_reference_boxes": pixel_metrics(paths > 0, test_area)}
    review = run / "review_p057"
    review.mkdir()
    save_png(review / "target.png", target)
    save_png(review / "wire_probability.png", (probabilities * 255).astype(np.uint8))
    save_png(review / "wire_mask.png", predicted.astype(np.uint8) * 255)
    backdrop = cv2.addWeighted(image, 0.35, np.full_like(image, 255), 0.65, 0)
    backdrop[predicted & test_area] = (150, 105, 15)
    backdrop[predicted & ~test_area] = (40, 100, 218)
    backdrop[~predicted & test_area] = (40, 155, 55)
    save_png(review / "wire_overlay.png", backdrop)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="wire_baseline")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    started = perf_counter()
    run = Path("runs") / args.name
    run.mkdir(parents=True, exist_ok=False)
    examples = real_examples()
    real = real_patches(examples, PATCH)
    real_rotated = [(np.rot90(image).copy(), np.rot90(mask).copy()) for image, mask in real]
    synth = [synthetic_patch(SEED+i, PATCH) for i in range(SYNTHETIC_TRAIN)]
    val = [synthetic_patch(SEED+10000+i, PATCH) for i in range(SYNTHETIC_VAL)]
    training = DataLoader(TensorDataset(*tensor_data(real+real_rotated+synth)), batch_size=8,
                          shuffle=True, generator=rng)
    val_x, val_y = tensor_data(val)
    model = WireNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0]))
    provenance = {
        "status": "started", "torch": torch.__version__, "architecture": "WireNet",
        "parameters": sum(p.numel() for p in model.parameters()), "seed": SEED, "epochs": args.epochs,
        "patch": PATCH, "batch": 8, "device": "cpu", "threads": torch.get_num_threads(),
        "optimizer": "AdamW", "learning_rate": 0.002, "weight_decay": 0.0001,
        "loss": "weighted_BCE_plus_soft_Dice", "bce_positive_weight": 4,
        "synthetic_train": SYNTHETIC_TRAIN, "synthetic_validation": SYNTHETIC_VAL,
        "real_training_patches": len(real), "real_rotated_derivatives": len(real_rotated),
        "real_training_pages": [32, 44, 47], "internal_review_page": 57,
        "manual_spans_per_page": {page: len(traces) for page, traces in TRACES.items()},
        "manifest_sha256": sha256("data/manifest.csv"),
        "annotation_code_sha256": sha256("demo/wire_data.py"),
        "selection": "maximum synthetic validation pixel F1 at fixed threshold 0.5",
    }
    print(json.dumps(provenance), flush=True)
    provenance_path = run / "provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    best_f1 = -1.0
    best_path = run / "best.pt"
    with (run / "results.csv").open("w", newline="", encoding="utf-8") as file:
        log = csv.writer(file)
        log.writerow(["epoch", "train_loss", "synthetic_precision", "synthetic_recall",
                      "synthetic_f1", "synthetic_iou", "seconds"])
        for epoch in range(1, args.epochs+1):
            epoch_start = perf_counter()
            model.train()
            loss_total = 0
            for images, targets in training:
                optimizer.zero_grad(set_to_none=True)
                scores = model(images)
                probability = scores.sigmoid()
                overlap = (probability * targets).sum()
                dice_loss = 1 - (2*overlap + 1) / (probability.sum() + targets.sum() + 1)
                loss = criterion(scores, targets) + dice_loss
                loss.backward()
                optimizer.step()
                loss_total += loss.item()
            model.eval()
            with torch.inference_mode():
                val_probability = torch.cat([model(batch).sigmoid() for batch in val_x.split(8)])
            score = pixel_metrics(val_probability.numpy() >= THRESHOLD, val_y.numpy())
            loss_avg = loss_total/len(training)
            log.writerow([epoch, loss_avg, score["precision"], score["recall"], score["f1"],
                          score["iou"], round(perf_counter()-epoch_start, 3)])
            file.flush()
            print(f"epoch={epoch} loss={loss_avg:.4f} synthetic_F1={score['f1']:.4f} "
                  f"synthetic_IoU={score['iou']:.4f}", flush=True)
            if score["f1"] > best_f1:
                best_f1 = score["f1"]
                best_epoch = epoch
                torch.save({"architecture": "WireNet", "patch": PATCH,
                            "state_dict": model.state_dict()}, best_path)
    internal = evaluate_textbook(run, load_weights(best_path), *examples[57])
    (run / "internal_p057_metrics.json").write_text(json.dumps(internal, indent=2), encoding="utf-8")
    provenance.update(status="completed", best_epoch=best_epoch, best_synthetic_f1=best_f1,
                      best_sha256=sha256(best_path), elapsed_seconds=round(perf_counter()-started, 2))
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(internal), flush=True)
    print(f"best_epoch={best_epoch} weights={best_path} wall_seconds={provenance['elapsed_seconds']}")


if __name__ == "__main__":
    main()
