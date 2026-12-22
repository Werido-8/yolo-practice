"""Frozen, local development cases. Coordinates use the native embedded image."""

import cv2
import numpy as np
import pymupdf

from .dataset import embedded, rows, sha256
from .labels import BOXES
from .line_relations import CONNECTED, DISCONNECTED, UNKNOWN

# Agent visual labels. The negative candidates come from text or symbol ink.
# Unmarked four-way crossings retain unknown truth and are excluded from fitting.
TEXTBOOK = {
    32: {
        CONNECTED: [(288, 88), (93, 88), (288, 413), (549, 413), (818, 413),
                    (1078, 413), (432, 413), (968, 413)],
        DISCONNECTED: [(293, 27), (337, 27), (554, 27), (171, 116), (171, 126),
                       (454, 209), (454, 219), (529, 557), (529, 568), (542, 461),
                       (469, 107), (498, 107), (544, 568), (189, 126)],
    },
    44: {
        CONNECTED: [(48, 17), (393, 17), (582, 17), (581, 309)],
        DISCONNECTED: [(928, 6), (928, 27), (437, 134), (625, 134), (100, 165),
                       (921, 195), (102, 306), (915, 317), (370, 334), (469, 534),
                       (469, 555), (117, 481), (669, 53), (425, 721), (870, 733)],
    },
    57: {
        CONNECTED: [(150, 282), (480, 283), (608, 283), (131, 368), (174, 368),
                    (95, 368), (250, 368), (50, 398), (205, 398), (50, 481),
                    (94, 481), (74, 481), (205, 481), (250, 481), (229, 481)],
        UNKNOWN: [(95, 398), (250, 398)],
        DISCONNECTED: [(480, 541), (74, 590), (466, 541), (467, 568),
                       (45, 605), (511, 803), (156, 810), (520, 811)],
    },
}
SYNTHETIC = {
    "tee": CONNECTED, "bend": CONNECTED, "dot": CONNECTED, "short": CONNECTED,
    "gap": DISCONNECTED, "unmarked": UNKNOWN,
}


def textbook_examples(groups):
    lookup = {int(row["page"]): row for row in rows() if row["split"] in {"train", "internal_val"}}
    for page, family in groups.items():
        number = int(page)
        row = lookup[number]
        if (row["drawing_family"] != family or row["permission"] != "user_provided_local_demo"
                or sha256(row["source"]) != row["sha256"]):
            raise ValueError("Textbook page differs from the frozen development manifest")
        with pymupdf.open(row["source"]) as pdf:
            image, _ = embedded(pdf, number, int(row["image_xref"]))
        devices = [{"id": f"d{i}", "bbox_px": box[1:]} for i, box in enumerate(BOXES[number])]
        labels = [
            {"xy_px": xy, "truth": truth, "annotation": "agent_visual",
             "basis": {"connected": "conductor trace", "disconnected": "text or symbol ink",
                       "uncertain": "unmarked crossing"}[truth]}
            for truth, points in TEXTBOOK[number].items() for xy in points
        ]
        yield f"p{number:03}", image, devices, labels


def synthetic_example(kind, variant, seed):
    rng = np.random.default_rng(seed)
    image = np.full((112, 112, 3), int(rng.integers(225, 256)), np.uint8)
    x, y = rng.integers(40, 72, size=2).tolist()
    color = (int(rng.integers(0, 50)),) * 3
    width = 1 if kind == "short" else int(rng.choice([1, 1, 2]))
    held_out = variant == "compact_rotated"
    length = int(rng.integers(18, 28) if held_out else rng.integers(30, 38))

    def line(a, b):
        cv2.line(image, a, b, color, width)

    line((x if kind == "bend" else x-length, y), (x+length, y))
    if kind == "gap":
        gap = int(rng.integers(4, 7))
        line((x, y-length), (x, y-gap))
        line((x, y+gap), (x, y+length))
    else:
        tip = y + (int(rng.integers(6, 10)) if kind == "short" else length)
        line((x, y-length if kind in {"dot", "unmarked"} else y), (x, tip))
    if kind == "dot":
        cv2.circle(image, (x, y), int(rng.integers(5, 8)), color, -1)
    if held_out:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        x, y = 111-y, x
        cv2.putText(image, "Q", (x+10, y+12), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
    elif seed % 2:
        image = cv2.flip(image, -1)
        x, y = 111-x, 111-y
    label = {"xy_px": (x, y), "truth": SYNTHETIC[kind], "annotation": "synthetic",
             "basis": kind, "template": variant, "seed": seed}
    return f"{variant}/{kind}/{seed}", image, [], [label]


def synthetic_examples(group):
    for i, kind in enumerate(SYNTHETIC):
        for offset in range(group["count_per_kind"]):
            seed = group["first_seed"] + 100*i + offset
            yield synthetic_example(kind, group["variant"], seed)
