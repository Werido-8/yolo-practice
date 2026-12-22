"""Conductor labels for additional diagrams and controlled drawing scenarios."""

from pathlib import Path

import cv2
import numpy as np
import pymupdf

from .dataset import COMPILATION, embedded, sha256
from .geometry import ink_mask
from .wire_data import vertical

SOURCE_SHA = "73f7a98c361b71423d4af86629117f8a43fabbc0221ad991e3768291bfb4255d"
TRAIN_PAGES = {23: 372, 45: 586}
REVIEW_PAGES = {59: 723}
SCENES = ("switch_leads", "mixed_crossings", "angled_feeders", "dense_bays")

PATHS = {
    23: [
        (32, 229, 536, 229), (32, 255, 536, 255),
        (132, 609, 582, 609), (132, 626, 331, 626), (376, 626, 583, 626),
        (53, 325, 97, 325), (223, 325, 253, 325), (458, 325, 488, 325),
        (223, 158, 253, 158), (458, 158, 488, 158),
        (223, 550, 253, 550), (285, 550, 314, 550), (392, 550, 421, 550),
        (459, 550, 488, 550), (223, 686, 254, 686), (285, 686, 315, 686),
        (391, 686, 423, 686), (459, 686, 488, 686), (299, 750, 325, 750), (355, 750, 406, 750),
        *vertical([75, 238, 474], [(325, 343), (376, 400)]),
        *vertical([239, 474], [(15, 36), (64, 78), (110, 157), (468, 505), (539, 549)]),
        *vertical([52, 97, 223, 253, 458, 488], [(209, 264), (294, 325)]),
        *vertical([223, 253, 458, 488], [(158, 179)]),
        *vertical([223, 253, 285, 314, 392, 421, 459, 488], [(549, 570), (599, 645), (675, 686)]),
        *vertical([75], [(468, 773)]), *vertical([237, 472], [(686, 712), (744, 773)]),
        *vertical([299], [(686, 750)]), *vertical([406], [(730, 750)]),
    ],
    45: [
        (137, 2, 240, 2), (676, 34, 778, 34), (29, 408, 342, 408),
        (615, 408, 681, 347), (772, 346, 829, 408),
        *vertical([188], [(3, 37), (89, 146), (204, 270), (350, 408)]),
        *vertical([726], [(34, 72), (124, 155), (215, 288)]),
        *vertical([29, 342, 615, 829], [(409, 444), (499, 549), (605, 669)]),
    ],
    59: [
        (40, 397, 749, 397), (478, 419, 749, 419),
        (0, 555, 205, 555), (303, 555, 508, 555),
        (822, 461, 1028, 461), (1125, 461, 1284, 461),
        (1358, 461, 1496, 461), (1576, 461, 1715, 461),
        (898, 596, 1657, 596), (1235, 584, 1407, 584),
        (258, 130, 387, 130), (1081, 49, 1210, 49),
        (170, 344, 213, 303), (302, 303, 346, 344), (564, 354, 603, 305),
        (688, 306, 729, 344), (994, 262, 1038, 221), (1126, 222, 1169, 262),
        (1451, 273, 1494, 220), (1575, 222, 1616, 262),
        *vertical([40, 170, 346], [(398, 425), (543, 555)]),
        *vertical([170, 346], [(344, 397)]), *vertical([478], [(419, 425), (543, 555)]),
        *vertical([564], [(354, 396)]), *vertical([729], [(344, 419)]),
        *vertical([258], [(130, 208)]), *vertical([387], [(80, 231)]),
        *vertical([646], [(145, 210)]), *vertical([1080], [(49, 129)]),
        *vertical([1209], [(0, 151)]), *vertical([1532], [(63, 128)]),
        *vertical([994, 1169, 1616], [(263, 345)]), *vertical([1451], [(273, 345)]),
        *vertical([898, 1657], [(586, 596)]), *vertical([1235, 1407], [(574, 584)]),
    ],
}


def extra_real(review=False):
    if sha256(Path(COMPILATION)) != SOURCE_SHA:
        raise ValueError("Expanded wire annotations require the original textbook PDF")
    recorded = {}
    with pymupdf.open(COMPILATION) as pdf:
        for page, xref in (REVIEW_PAGES if review else TRAIN_PAGES).items():
            image, _ = embedded(pdf, page, xref)
            band = np.zeros(image.shape[:2], dtype=np.uint8)
            for x0, y0, x1, y1 in PATHS[page]:
                cv2.line(band, (x0, y0), (x1, y1), 255, 6)
            recorded[page] = image, cv2.bitwise_and(band, ink_mask(image))
    return recorded


def scenario_patch(scene, seed, size, review=False):
    rng = np.random.default_rng(seed)
    image = np.full((size, size), int(rng.integers(212, 256)), np.uint8)
    target = np.zeros_like(image)
    color = int(rng.integers(5, 111))
    width = int(rng.integers(1, 3 if not review else 4))
    mid = size//2 + int(rng.integers(-11, 12))

    def conductor(points, weight=width):
        cv2.polylines(image, [np.asarray(points, np.int32)], False, color, weight)
        cv2.polylines(target, [np.asarray(points, np.int32)], False, 255, weight)

    def mark(a, b, weight=width):
        cv2.line(image, a, b, color, weight)

    if scene == "switch_leads":
        bus = 24 if not review else 33
        conductor([(4, bus), (size-5, bus)], width+2)
        for index, x in enumerate(range(25, size-14, 37)):
            top = bus + int(rng.integers(7, 19))
            arm = int(rng.integers(7, 17))
            bottom = top + int(rng.integers(16, 32))
            conductor([(x, bus), (x, top)])
            mark((x-arm, top+3), (x, bottom))
            if index % 3 == 0:
                mark((x-2, top-3), (x+3, top+3))
                mark((x+2, top-3), (x-3, top+3))
            else:
                mark((x-5, top), (x+5, top))
            lead = int(rng.integers(6, 17))
            conductor([(x, bottom), (x, bottom+lead)])
            if index % 3 == 2:
                for row, half in enumerate((7, 5, 2)):
                    mark((x-half, bottom+lead+3*row), (x+half, bottom+lead+3*row))
            else:
                conductor([(x, bottom+lead), (x, size-21)])
    elif scene == "mixed_crossings":
        conductor([(5, mid), (size-6, mid)], width+2)
        for index, x in enumerate((31, 69, 112, 152)):
            if index == 2:  # disconnected stub pair, with an explicit visible gap
                conductor([(x, 11), (x, mid-11)])
                conductor([(x, mid+11), (x, size-18)])
            elif index == 3:
                conductor([(x, mid), (x, size-18)])
            else:
                conductor([(x, 11), (x, size-18)])
                if index == 0:
                    cv2.circle(image, (x, mid), width+3, color, -1)
                    cv2.circle(target, (x, mid), width+3, 255, -1)
        if review:
            conductor([(5, mid-38), (size-6, mid-38)], width)
    elif scene == "angled_feeders":
        for i, x in enumerate((37, 83, 133)):
            dy = int(rng.integers(26, 51))
            dx = int(rng.integers(10, 32))
            shift = -dx if i % 2 else dx
            points = [(x, 12), (x, 38), (x+shift, 38+dy), (x+shift, size-17)]
            if review:
                points[-1:] = [(x+shift, 119), (x, 144), (x, size-17)]
            conductor(points)
            cv2.circle(image, (x+shift//2, size-8), int(rng.integers(4, 8)), color, width)
    elif scene == "dense_bays":
        upper, lower = mid-41, mid+41
        conductor([(6, upper), (size-8, upper)], width+1)
        conductor([(6, lower), (size-8, lower)], width+1)
        for x in range(27, size-17, 34 if review else 30):
            conductor([(x, upper), (x, lower)])
            cv2.circle(image, (x+8, mid-6), 5, color, 1)
            cv2.circle(image, (x+8, mid+5), 5, color, 1)
            for off in range(0, 30, 6):
                mark((x-8, lower+8+off), (x-8, lower+11+off), 1)
    else:
        raise ValueError(f"Unknown drawing scenario: {scene}")

    for i in range(5 if review else 4):
        x, y = rng.integers(6, size-32, size=2)
        cv2.putText(image, f"Q{i+1}", (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.28, color, 1)
    if rng.random() < 0.65:
        image = cv2.GaussianBlur(image, (3, 3), float(rng.uniform(0.32, 0.67)))
    if rng.random() < 0.65:
        image = np.clip(image + rng.normal(0, 4.0, image.shape), 0, 255).astype(np.uint8)
    turns = int(rng.integers(0, 4))
    return np.rot90(image, turns).copy(), np.rot90(target, turns).copy()
