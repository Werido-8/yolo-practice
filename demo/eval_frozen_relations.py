"""Score the independent reviewer's frozen cases without modifying their files."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256 as bytes_sha256
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import torch

from .dataset import embedded, rows, sha256
from .geometry import topology
from .labels import BOXES
from .line_relations import CONNECTED, DISCONNECTED, UNKNOWN, load_relation_model
from .train_relations import SPLIT, evaluate, metrics, write_json

STRUCTURAL = {"cross_device_guard", "port_near_no_connection", "near_parallel_no_contact"}


def cases_by_source(cases, scratch):
    lookup = {row["drawing_id"]: row for row in rows() if row["split"] in {"train", "internal_val"}}
    groups = defaultdict(list)
    for case in cases:
        source = case["source"]
        groups[source.get("drawing_id", case["id"])].append(case)
    for name, group in groups.items():
        case = group[0]
        source = case["source"]
        if case["origin"] == "real_textbook":
            row = lookup[name]
            digest = sha256(row["source"])
            if any(c["source"]["compilation_sha256"] != digest for c in group):
                raise ValueError(f"Frozen PDF differs for {name}")
            with pymupdf.open(row["source"]) as pdf:
                page, xref = int(row["page"]), int(row["image_xref"])
                encoded = pdf.extract_image(xref)["image"]
                image, _ = embedded(pdf, page, xref)
            if any(c["source"]["extracted_image_sha256"] != bytes_sha256(encoded).hexdigest() for c in group):
                raise ValueError(f"Frozen source differs for {name}")
            devices = [{"id": f"d{i}", "bbox_px": box[1:]} for i, box in enumerate(BOXES[page])]
        else:
            path = scratch / "syn" / f"{name}.png"
            if sha256(path) != source["image_sha256"]:
                raise ValueError(f"Frozen synthetic image differs for {name}")
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            devices = [{"id": f"d{i}", "bbox_px": box} for i, box in
                       enumerate(case["local_geometry"]["devices_bbox_px"])]
        labels = [{
            "case_id": c["id"], "xy_px": c["center_px"], "annotation": c["annotation_type"],
            "short_lead": c["short_lead"], "kind": c["join_kind"],
            "truth": DISCONNECTED if c["truth_relation"] == "not_connected" else c["truth_relation"],
            "basis": c["truth_basis"],
        } for c in group]
        yield name, image, devices, labels


def structural_relation(graph, kind):
    if kind == "port_near_no_connection":
        return CONNECTED if graph["connections"] else DISCONNECTED
    if kind == "cross_device_guard":
        outer_ports = ("d0_left", f'd{len(graph["devices"])-1}_right')
        net_for_port = {c["port_id"]: c["net_id"] for c in graph["connections"]}
        if any(port not in net_for_port for port in outer_ports):
            return UNKNOWN
        return CONNECTED if net_for_port[outer_ports[0]] == net_for_port[outer_ports[1]] else DISCONNECTED
    if len(graph["lines"]) < 2:
        return UNKNOWN
    if len(graph["nets"]) == 1:
        return CONNECTED
    return DISCONNECTED


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True, help="Independent reviewer's extracted synthetic PNGs")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected = args.cases.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
    if sha256(args.cases) != expected:
        raise ValueError("Frozen case digest mismatch")
    config = json.loads(SPLIT.read_text(encoding="utf-8"))
    case_file = json.loads(args.cases.read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    model = load_relation_model(args.weights)
    records, graphs, control = evaluate(
        cases_by_source(case_file["cases"], args.scratch), model, config["match_radius_px"]
    )
    summary = defaultdict(list)
    train = {f"p{int(page):03}" for page in config["textbook"]["train"]}
    for r in records:
        source, kind = r["source"], r["kind"]
        if kind in STRUCTURAL:
            r["geometry"] = structural_relation(control[source], kind)
            r["learned"] = structural_relation(graphs[source], kind)
            r["match"] = "graph_check"
        if r["case_id"] in {"R25", "R26"}:
            r["annotation_confidence"] = "medium"
        if source == "p057":
            group = "reviewer_held_out_textbook_family"
        elif source in train:
            group = "reviewer_textbook_training_families"
        elif source.startswith("p"):
            group = "reviewer_other_textbook_families_same_document"
        else:
            group = "reviewer_synthetic"
        summary[group].append(r)
        if r["short_lead"]:
            summary["short_leads"].append(r)
        if kind in STRUCTURAL:
            summary["structural_guards"].append(r)
    totals = {group: {method: metrics(group_records, method) for method in ("geometry", "learned")}
              for group, group_records in summary.items()}
    args.output.mkdir(parents=True)
    write_json(args.output / "candidates.json", {"frozen_sha256": expected,
               "weights_sha256": sha256(args.weights), "cases": records, "metrics": totals, "graphs": graphs})
    write_json(args.output / "geometry.json", control)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
