"""Local archive of every model round: weights, training config, data manifest and evaluation reports.

Each round is copied once into runs/model_registry/<round>/ with the SHA-256 of every file, so a regression can be
traced and an earlier model restored. The archive is local; weights and manifests are never committed.
"""

import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from .dataset import sha256
from .webui_review import read_json, write_json

REGISTRY = Path("runs/model_registry")
LABELS = Path("data/original_labels")
REVIEW = Path("runs/core_classes_review")
# Round -> {name in the archive: source file}. "weights.pt" is required for every round.
ROUNDS = {
    "five_class": {
        "weights.pt": Path("runs/device_expansion/weights/best.pt"),
        "args.yaml": Path("runs/device_expansion/args.yaml"),
        "results.csv": Path("runs/device_expansion/results.csv"),
        "data_summary.json": Path("data/expanded_devices/dataset_summary.json"),
    },
    "r5": {
        "weights.pt": Path("runs/core_classes_r5/weights/best.pt"),
        "args.yaml": Path("runs/core_classes_r5/args.yaml"),
        "results.csv": Path("runs/core_classes_r5/results.csv"),
        "provenance.json": Path("runs/core_classes_r5/provenance.json"),
        "data_summary.json": Path("runs/core_classes_data/dataset_summary.json"),
        "data_manifest_gbt_core.json": LABELS / "gbt_core/manifest.json",
        "evaluation.json": REVIEW / "comparison_r5.json",
    },
    "r6": {
        "weights.pt": Path("runs/core_classes_r6/weights/best.pt"),
        "args.yaml": Path("runs/core_classes_r6/args.yaml"),
        "config.json": Path("demo/r6_training_config.json"),
        "device_profile.json": Path("runs/core_classes_r6/device_profile.json"),
        "results.csv": Path("runs/core_classes_r6/results.csv"),
        "provenance.json": Path("runs/core_classes_r6/provenance.json"),
        "data_summary.json": Path("runs/core_classes_r6_data/dataset_summary.json"),
        "data_manifest_gbt_core.json": LABELS / "gbt_core/manifest.json",
        "data_manifest_r6.json": LABELS / "r6/manifest.json",
        "evaluation.json": REVIEW / "comparison_r6.json",
    },
    "r7": {
        "weights.pt": Path("runs/core_classes_r7/weights/best.pt"),
        "args.yaml": Path("runs/core_classes_r7/args.yaml"),
        "config.json": Path("demo/r7_training_config.json"),
        "device_profile.json": Path("runs/core_classes_r7/device_profile.json"),
        "results.csv": Path("runs/core_classes_r7/results.csv"),
        "provenance.json": Path("runs/core_classes_r7/provenance.json"),
        "data_summary.json": Path("runs/r7_dataset_main/dataset_summary.json"),
        "data_manifest_gbt_core.json": LABELS / "gbt_core/manifest.json",
        "data_manifest_r6.json": LABELS / "r6/manifest.json",
        "data_manifest_r7.json": LABELS / "r7/manifest.json",
        "evaluation.json": Path("runs/r7_data/eval_r7_final.json"),
    },
}


def archive_round(name, files, registry=REGISTRY):
    """Copy one round. An archived round is never overwritten."""
    target = registry / name
    if target.exists():
        return read_json(target / "index.json")
    missing = [key for key, source in files.items() if not source.is_file()]
    if "weights.pt" in missing or "weights.pt" not in files:
        raise FileNotFoundError(f"{name} has no weights to archive")
    registry.mkdir(parents=True, exist_ok=True)
    index = {"round": name, "archived_at": datetime.now(timezone.utc).isoformat(), "missing": missing, "files": {}}
    with TemporaryDirectory(dir=registry, ignore_cleanup_errors=True) as staging:
        work = Path(staging) / name
        work.mkdir()
        for key, source in files.items():
            if key in missing:
                continue
            shutil.copyfile(source, work / key)
            index["files"][key] = {"source": source.as_posix(), "sha256": sha256(work / key)}
        write_json(work / "index.json", index)
        work.rename(target)
    return index


def verify(registry=REGISTRY):
    """Archived rounds with files that are gone or changed."""
    problems = {}
    for index in sorted(registry.glob("*/index.json")):
        data = read_json(index)
        bad = [key for key, row in data["files"].items()
               if not (index.parent / key).is_file() or sha256(index.parent / key) != row["sha256"]]
        problems[data["round"]] = bad
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("archive", "verify"))
    args = parser.parse_args()
    if args.command == "archive":
        for name, files in ROUNDS.items():
            index = archive_round(name, files)
            print(f"{name}: {len(index['files'])} files, missing: {', '.join(index['missing']) or 'none'}")
    problems = verify()
    for name, bad in problems.items():
        print(f"{name}: {'changed ' + ', '.join(bad) if bad else 'verified'}")
    if any(problems.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
