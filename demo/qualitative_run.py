"""Locally freeze and run a single predeclared qualitative review of physical P1."""

import argparse
import json
import re
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256 as sha256_bytes
from pathlib import Path

from .dataset import MANIFEST, rows, sha256
from .infer import code_hashes, infer, inference_options, read_device_profile, runtime_versions

LOCK = Path("runs/qualitative_plant_p1.json")
OUTPUT = Path("outputs/qualitative_plant_p1")
PURPOSE = "pre-frozen qualitative run on physical P1"


def frozen_row():
    row, = [row for row in rows() if row["drawing_id"] == "external_test"]
    if (row["split"] != "test" or row["page"] not in ("", "1") or not row["source"]
            or len(row["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in row["sha256"])):
        raise ValueError("The manifest must identify the frozen external_test input and permit physical P1")
    return row


def file_record(path):
    return {"path": Path(path).resolve().as_posix(), "sha256": sha256(path)}


def reviewed_record(path, expected_sha256):
    path = Path(path).resolve()
    raw = path.read_bytes()
    digest = sha256_bytes(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("The independent review differs from the expected SHA-256")
    findings = re.findall(r"^\s*[-*]\s+(Blocker|Major)\s*[:：]\s*(\d+)\b",
                          raw.decode("utf-8-sig"), re.MULTILINE | re.IGNORECASE)
    if sorted((severity.lower(), int(count)) for severity, count in findings) != [("blocker", 0), ("major", 0)]:
        raise ValueError("The independent review must state zero Blocker and zero Major findings")
    return {"path": path.as_posix(), "sha256": digest}


def reject_source_as_auxiliary(source, paths):
    source = Path(source).resolve()
    for path in paths:
        target = Path(path).resolve()
        if target == source or (source.is_file() and target.is_file() and source.samefile(target)):
            raise ValueError("The external_test source cannot be read as an auxiliary input")


def freeze(args):
    if OUTPUT.exists() or LOCK.exists():
        raise FileExistsError("Qualitative settings or output already exist")
    if args.page != 1 or args.clip is not None or args.dpi < 72 or not 0 < args.conf < 1:
        raise ValueError("The qualitative run requires full physical P1, DPI >= 72, and 0 < conf < 1")
    row = frozen_row()
    auxiliary = (args.development_baseline, args.development_selected, args.independent_review,
                 args.device_profile, args.weights, args.wire_weights, args.relation_weights)
    reject_source_as_auxiliary(row["source"], (path for path in auxiliary if path is not None))
    if not Path(row["source"]).is_file():
        raise FileNotFoundError("The frozen external_test input is missing")
    review = reviewed_record(args.independent_review, args.independent_review_sha256)
    baseline, selected = [json.loads(path.read_text(encoding="utf-8"))
                          for path in (args.development_baseline, args.development_selected)]
    keys = ("sha256", "page", "drawing_id")
    if (any(report["source"]["dataset_role"] not in {"train", "internal_val", "development_pdf"}
            or report["source"]["sha256"] == row["sha256"] for report in (baseline, selected))
            or any(baseline["source"][key] != selected["source"][key] for key in keys)):
        raise ValueError("The compared reports must use the same development drawing and physical page")
    if args.device_profile:
        profile = json.loads(args.device_profile.read_text(encoding="utf-8"))
        reject_source_as_auxiliary(row["source"], [profile["weights"]])
        weights, _ = read_device_profile(args.device_profile)
    else:
        weights = args.weights
    inputs = {"weights": file_record(weights), "manifest": file_record(MANIFEST),
              "development_baseline": file_record(args.development_baseline),
              "development_selected": file_record(args.development_selected),
              "independent_review": review}
    for key in ("device_profile", "wire_weights", "relation_weights"):
        file = getattr(args, key)
        if file is not None:
            inputs[key] = file_record(file)
    evidence = selected["inference"]
    if (evidence["weights_sha256"] != inputs["weights"]["sha256"]
            or bool(evidence.get("slanted", {}).get("enabled")) != args.slanted):
        raise ValueError("The selected development run must use the chosen weights and slanted setting")
    for option, key in (("wire_weights", "wire_segmentation"), ("relation_weights", "line_relations"),
                        ("device_profile", "device_profile")):
        expected = inputs.get(option, {}).get("sha256")
        actual = evidence.get(key, {}).get("sha256" if option == "device_profile" else "weights_sha256")
        if expected != actual:
            raise ValueError(f"The selected development run does not match {option}")
    config = {
        "purpose": PURPOSE, "dataset_role": "qualitative_external_test", "external_val_available": False,
        "source": {"path": Path(row["source"]).resolve().as_posix(), "sha256": row["sha256"]},
        "inputs": inputs, "runtime": runtime_versions(), "code_sha256": code_hashes(),
        "parameters": {"page": 1, "clip": None, "dpi": args.dpi, "conf": args.conf,
                       "line_mode": args.line_mode, "slanted": args.slanted},
    }
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("x", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)
    print(f"Frozen qualitative settings: {LOCK}")
    print(f"Independent review SHA-256: {review['sha256']}")


def write_report(output, code):
    text = ["# Pre-frozen qualitative run", "", "Scope covers full physical P1.",
            f"Process exit code is {code}. Configuration and versions are in `run_lock.json`.",
            "External validation is unavailable. Counts describe predictions for manual inspection.", ""]
    if code == 0:
        result = json.loads((output / "topology.json").read_text(encoding="utf-8"))
        for key in ("devices", "lines", "ports", "junctions", "nets", "connections", "conflicts"):
            text.append(f"- {key.capitalize()} predicted ({len(result[key])})")
    text.extend(["", "## Manual review", "", "- Correct examples pending review.",
                 "- False positives pending review.", "- Missed items pending review.",
                 "- Uncertain items pending review.", "- Optional model disposition pending review.", ""])
    (output / "report.md").write_text("\n".join(text), encoding="utf-8")


def run():
    if OUTPUT.exists():
        raise FileExistsError("Qualitative output already exists")
    receipt = LOCK.read_bytes()
    config = json.loads(receipt)
    row = frozen_row()
    if (config["purpose"] != PURPOSE or config["parameters"]["page"] != 1
            or config["parameters"]["clip"] is not None or config["dataset_role"] != "qualitative_external_test"
            or config["source"] != {"path": Path(row["source"]).resolve().as_posix(), "sha256": row["sha256"]}):
        raise ValueError("The lock does not authorize this qualitative input or purpose")
    if config["runtime"] != runtime_versions() or config["code_sha256"] != code_hashes():
        raise ValueError("The frozen code or runtime changed")
    inputs = config["inputs"]
    if not {"manifest", "weights", "development_baseline", "development_selected", "independent_review"} <= inputs.keys():
        raise ValueError("The frozen inputs are incomplete")
    reject_source_as_auxiliary(row["source"], (item["path"] for item in inputs.values()))
    if inputs["manifest"] != file_record(MANIFEST):
        raise ValueError("The frozen manifest changed")
    if not Path(config["source"]["path"]).is_file():
        raise FileNotFoundError("The frozen external_test input is missing")
    for key, frozen in inputs.items():
        actual = (reviewed_record(frozen["path"], frozen["sha256"]) if key == "independent_review"
                  else file_record(frozen["path"]))
        if actual != frozen:
            raise ValueError(f"Frozen {key} changed")
    options = {key: Path(inputs[key]["path"]) for key in
               ("weights", "device_profile", "wire_weights", "relation_weights") if key in inputs}
    if "device_profile" in options:
        profile = json.loads(options["device_profile"].read_text(encoding="utf-8"))
        if options["weights"] != Path(profile["weights"]).resolve():
            raise ValueError("The device profile resolves to different weights")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / "run_lock.json").write_bytes(receipt)
    args = argparse.Namespace(**config["parameters"], **options, drawing=None, final=True, output=OUTPUT,
                              pdf=Path(config["source"]["path"]), dataset_role=config["dataset_role"],
                              expected_source_hash=config["source"]["sha256"])
    with (OUTPUT / "run.log").open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            infer(args)
        except BaseException as error:
            traceback.print_exc(file=log)
            code = 130 if isinstance(error, KeyboardInterrupt) else 1
            record_result(code, primary_error=error)
            raise
        else:
            record_result(0)
    print(f"Qualitative output: {OUTPUT}")


def record_result(code, primary_error=None):
    try:
        (OUTPUT / "exit.txt").write_text(f"{code}\n", encoding="ascii")
        write_report(OUTPUT, code)
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        if primary_error is None:
            (OUTPUT / "exit.txt").write_text("1\n", encoding="ascii")
            raise
        primary_error.add_note(f"Could not finish recording the qualitative result: {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    settings = actions.add_parser("freeze")
    settings.add_argument("--development-baseline", type=Path, required=True)
    settings.add_argument("--development-selected", type=Path, required=True)
    settings.add_argument("--independent-review", type=Path, required=True)
    settings.add_argument("--independent-review-sha256", required=True)
    inference_options(settings, experimental=True)
    actions.add_parser("run")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args)
    else:
        run()


if __name__ == "__main__":
    main()
