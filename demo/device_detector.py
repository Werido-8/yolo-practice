"""Whole-drawing device detection shared by the six-class comparison and inference."""

import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".venv/ultralytics").resolve()))

import torch
from torchvision.ops import batched_nms, box_iou
from ultralytics import YOLO

from .dataset import windows
from .device_classes import DEVICE_CLASS_NAMES
from .device_expansion import EXPANDED_NAMES
from .labels import NAMES


def detection(image, weights, conf):
    model = YOLO(weights)
    names = list(model.names.values())
    if names not in (NAMES, EXPANDED_NAMES, DEVICE_CLASS_NAMES):
        raise ValueError(f"Unexpected model classes: {model.names}")
    h, w = image.shape[:2]
    tiles = list(windows(w, h))
    patches = [image[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles]
    results = model.predict(patches, stream=True, imgsz=512, conf=conf, iou=0.5,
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
    devices = [{"id": f"d{i+1}", "class_id": classes[k], "class": names[classes[k]],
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
