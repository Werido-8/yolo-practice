"""Record the R7 freeze (weights, commit, parameters) before any sealed set is opened."""

import argparse
import json
import subprocess
from pathlib import Path

from .dataset import sha256
from .infer import code_hashes, profile_detection, read_device_profile, runtime_versions

FREEZE = Path("runs/r7_freeze.json")
CONFIDENCE = 0.25
TILE_SIZE = 896
POST_PROCESSING = ("896 px source windows with 1/4 overlap; detections whose centre lies within 24 px of an inner "
                   "window edge are dropped; class-wise NMS IoU 0.45 per window (Ultralytics iou=0.5) and across "
                   "windows (batched_nms 0.45); classes marked unlearned in the profile are suppressed; "
                   "slanted tracing and R6 topology enabled")


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def freeze(profile, output=FREEZE):
    if git("status", "--porcelain", "--", "demo", "tests"):
        raise ValueError("Commit demo/ and tests/ before freezing R7")
    weights, classes = read_device_profile(profile)
    _, settings = profile_detection(profile, classes)
    if settings.get("tile_size") != TILE_SIZE:
        raise ValueError("The R7 profile must keep the 896 px inference window")
    record = {"commit": git("rev-parse", "HEAD"), "weights": weights.as_posix(), "weights_sha256": sha256(weights),
              "profile": profile.as_posix(), "profile_sha256": sha256(profile), "confidence": CONFIDENCE,
              "imgsz": settings["imgsz"], "tile_size": TILE_SIZE, "model_class_ids": settings.get("class_ids"),
              "statuses": {item["name"]: item["status"] for item in classes},
              "post_processing": POST_PROCESSING, "code_sha256": code_hashes(), "runtime": runtime_versions()}
    with output.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    output.with_suffix(".sha256").write_text(sha256(output) + "\n", encoding="ascii")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=Path("runs/core_classes_r7/device_profile.json"))
    parser.add_argument("--output", type=Path, default=FREEZE)
    args = parser.parse_args()
    record = freeze(args.profile, args.output)
    print(json.dumps({k: v for k, v in record.items() if k not in {"code_sha256", "statuses"}}, indent=2))


if __name__ == "__main__":
    main()
