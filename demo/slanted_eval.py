"""Compare P59 slanted topology to the eight existing development annotations."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .dataset import sha256
from .geometry import ink_mask
from .wire_expansion import PATHS, SOURCE_SHA


def evaluate(baseline_dir, enabled_dir):
    baseline_path = baseline_dir / "topology.json"
    enabled_path = enabled_dir / "topology.json"
    baseline, enabled = [json.loads(p.read_text(encoding="utf-8")) for p in (baseline_path, enabled_path)]
    if (any((r["source"]["sha256"], r["source"]["page"]) != (SOURCE_SHA, 59) for r in (baseline, enabled))
            or baseline["devices"] != enabled["devices"]
            or baseline["inference"].get("slanted") or not enabled["inference"].get("slanted")
            or sha256(baseline_dir / "source.png") != sha256(enabled_dir / "source.png")):
        raise ValueError("Use matched native P59 runs with the same detections and opposite slanted settings")
    source = cv2.imdecode(np.fromfile(enabled_dir / "source.png", dtype=np.uint8), cv2.IMREAD_COLOR)
    ink = ink_mask(source) > 0
    angled = [line for line in enabled["lines"] if line["method"].endswith("_slanted")]
    joins = [j for j in enabled["junctions"] if "evidence" in j]
    rasterized = {}
    for line in angled:
        band = np.zeros_like(ink, dtype=np.uint8)
        a, b = map(tuple, line["points_px"])
        cv2.line(band, a, b, 1, 6)
        rasterized[line["id"]] = band > 0
    empty = np.zeros_like(ink)
    prediction = np.logical_or.reduce(list(rasterized.values())) if rasterized else empty
    reference = empty.copy()
    per_segment = []
    for x0, y0, x1, y1 in PATHS[59]:
        if x0 == x1 or y0 == y1:
            continue
        band = np.zeros_like(ink, dtype=np.uint8)
        cv2.line(band, (x0, y0), (x1, y1), 1, 6)
        expected = (band > 0) & ink
        reference |= expected
        matched = [key for key, pixels in rasterized.items() if (expected & pixels).sum() >= 0.30 * expected.sum()]
        outer = (x0, y0) if y0 > y1 else (x1, y1)
        outer_joins = [j for j in joins if any(key in j["line_ids"] for key in matched)
                       and np.linalg.norm(np.subtract(j["xy_px"], outer)) <= 7]
        per_segment.append({"reference_pixels": int(expected.sum()), "covered_pixels": int((expected & prediction).sum()),
                            "matched_line_ids": matched,
                            "outer_bend": "candidate" if any(j["status"] == "candidate" for j in outer_joins)
                            else "uncertain" if outer_joins else "missed"})
    count_keys = ("devices", "lines", "ports", "junctions", "nets", "connections", "conflicts")
    original_ports = {c["port_id"] for c in baseline["connections"]}
    new_ports = {c["port_id"] for c in enabled["connections"]}
    return {
        "baseline_topology_sha256": sha256(baseline_path), "enabled_topology_sha256": sha256(enabled_path),
        "baseline": {key: len(baseline[key]) for key in count_keys},
        "enabled": {key: len(enabled[key]) for key in count_keys},
        "reference_pixels": int(reference.sum()), "covered_pixels": int((reference & prediction).sum()),
        "slanted_candidates": len(angled), "segments": per_segment,
        "new_port_ids": sorted(new_ports - original_ports), "lost_port_ids": sorted(original_ports - new_ports),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("enabled", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.baseline, args.enabled), indent=2))
