import argparse
import csv
import json
import platform
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pymupdf
import torch
from torch import nn

from .dataset import sha256
from .geometry import cut_devices, ink_mask, topology
from .line_relations import CONNECTED, DISCONNECTED, THRESHOLD, UNKNOWN, features, relation_network
from .relation_data import synthetic_examples, textbook_examples

SPLIT = Path("training/03-line-relations-split.json")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def match_cases(labels, candidates, radius):
    """Unambiguous one-to-one match within a Chebyshev distance in native pixels."""
    matches = [
        [c for c in candidates if max(abs(a-b) for a, b in zip(c["xy_px"], label["xy_px"])) <= radius]
        for label in labels
    ]
    occurrences = Counter(c["id"] for group in matches for c in group)
    return [
        (label, group[0] if len(group) == 1 and occurrences[group[0]["id"]] == 1 else None,
         "matched" if len(group) == 1 and occurrences[group[0]["id"]] == 1
         else "missing" if not group else "ambiguous")
        for label, group in zip(labels, matches, strict=True)
    ]


def examples(sources, model, radius):
    for source, image, devices, labels in sources:
        graph = topology(image, devices, relation_model=model)
        candidates = graph["line_relations"]
        yield source, image, devices, graph, match_cases(labels, candidates, radius)


def evaluate(sources, model, radius):
    records, graphs, geometry = [], {}, {}
    for source, image, devices, graph, matches in examples(sources, model, radius):
        graphs[source] = graph
        geometry[source] = topology(image, devices)
        for label, candidate, match in matches:
            records.append({
                "source": source, **label, "match": match, "candidate_id": candidate["id"] if candidate else None,
                "short_line_ids": candidate["short_line_ids"] if candidate else [],
                "geometry": candidate["geometry_relation"] if candidate else UNKNOWN,
                "learned": candidate["predicted_relation"] if candidate else UNKNOWN,
                "confidence": candidate["confidence"] if candidate else None,
            })
    return records, graphs, geometry


def metrics(records, method):
    count = dict.fromkeys(("correct_known", "false_connect", "missed_connect", "abstain_known",
                           "unknown_preserved", "unknown_decided", "missing", "ambiguous"), 0)
    for record in records:
        truth, pred = record["truth"], record[method]
        if record["match"] in {"missing", "ambiguous"}:
            count[record["match"]] += 1
        if truth == UNKNOWN:
            key = "unknown_preserved" if pred == UNKNOWN else "unknown_decided"
        elif pred == UNKNOWN:
            key = "abstain_known"
        elif pred == truth:
            key = "correct_known"
        else:
            key = "false_connect" if pred == CONNECTED else "missed_connect"
        count[key] += 1
    return {
        "total": len(records), "positive": sum(r["truth"] == CONNECTED for r in records),
        "negative": sum(r["truth"] == DISCONNECTED for r in records), **count,
    }


def tensors(sources, model, radius):
    inputs, targets = [], []
    for _, image, devices, _, matches in examples(sources, model, radius):
        scale = max(1, round(min(image.shape[:2]) / 750))
        visible, _ = cut_devices(ink_mask(image), devices, 2*scale)
        for label, candidate, _ in matches:
            if candidate and label["truth"] != UNKNOWN and candidate["evidence"] != "unmarked_crossing":
                inputs.append(features(visible, candidate["xy_px"], scale))
                targets.append(float(label["truth"] == CONNECTED))
    return torch.from_numpy(np.stack(inputs)), torch.tensor(targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="line_relations")
    args = parser.parse_args()
    run = Path("runs") / args.name
    run.mkdir(parents=True)
    config = json.loads(SPLIT.read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    rng = torch.Generator().manual_seed(config["seed"])
    model = relation_network()
    radius = config["match_radius_px"]
    real = list(textbook_examples(config["textbook"]["train"]))
    synth = list(synthetic_examples(config["synthetic"]["train"]))
    real_x, real_y = tensors(real, model, radius)
    synth_x, synth_y = tensors(synth, model, radius)
    inputs = torch.cat((real_x, synth_x))
    targets = torch.cat((real_y, synth_y))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    loss_fn = nn.BCEWithLogitsLoss()
    provenance = {
        "config": config, "threshold": THRESHOLD, "device": "cpu", "threads": 1,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "opencv": cv2.__version__, "pymupdf": pymupdf.__version__, "numpy": np.__version__},
        "train_examples": {"textbook_matched": len(real_y), "synthetic_matched": len(synth_y),
                           "positive": int(targets.sum()), "negative": len(targets)-int(targets.sum())},
        "input_sha256": {str(path): sha256(path) for path in (
            SPLIT, Path("data/manifest.csv"), *sorted(Path("demo").glob("*.py"))
        )},
        "selection": "fixed final epoch",
    }
    print(json.dumps(provenance), flush=True)
    write_json(run / "provenance.json", provenance)
    started = perf_counter()
    with (run / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_bce", "seconds"])
        for epoch in range(1, config["epochs"]+1):
            epoch_started = perf_counter()
            total = 0
            model.train()
            for ids in torch.randperm(len(targets), generator=rng).split(config["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(inputs[ids]).flatten(), targets[ids])
                loss.backward()
                optimizer.step()
                total += loss.item() * len(ids)
            loss = total / len(targets)
            writer.writerow([epoch, round(loss, 6), round(perf_counter()-epoch_started, 4)])
            file.flush()
            print(f"epoch={epoch} train_bce={loss:.6f}", flush=True)
    weights = run / "final.pt"
    torch.save(model.state_dict(), weights)
    model.eval()
    print(f"Training seconds={perf_counter()-started:.3f} weights_sha256={sha256(weights)}", flush=True)
    for split, sources in (
        ("same_source", textbook_examples(config["textbook"]["same_source"])),
        ("synthetic_held_out", synthetic_examples(config["synthetic"]["held_out"])),
    ):
        records, graphs, geometry = evaluate(sources, model, radius)
        summary = {method: metrics(records, method) for method in ("geometry", "learned")}
        write_json(run / f"{split}-candidates.json", {"cases": records, "graphs": graphs, "metrics": summary})
        write_json(run / f"{split}-geometry.json", geometry)
        print(split, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
