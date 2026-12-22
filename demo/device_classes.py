"""Textbook-only annotations for the six-class device experiment."""

import json
from pathlib import Path

from .device_expansion import EXPANDED_BOXES, EXPANDED_NAMES
from .labels import vertical

DEVICE_CLASS_NAMES = [*EXPANDED_NAMES, "surge_arrester"]
DEVICE_CLASS_WORKSPACE = Path("runs/device_classes_data")
HOLDOUT = Path("runs/device_class_review/frozen_holdout.json")
TEXTBOOK_SHA256 = "73f7a98c361b71423d4af86629117f8a43fabbc0221ad991e3768291bfb4255d"
TRAINING_ADDITIONS = {
    24: (381, "thermal_300mw_main"),
    28: (429, "substation_500kv_main"),
}
# P26 is a companion page for the P25 case. Neither can enter the prepared dataset.
HOLDOUT_PAGES = {25: 398}
EXCLUDED_PAGES = {*HOLDOUT_PAGES, 26}
ROTATE_TRAINING_PAGES = {24, 32, 42}

DEVICE_CLASS_BOXES = {
    **EXPANDED_BOXES,
    24: [
        (2, 246, 40, 301, 134), (2, 409, 324, 541, 408),
        (3, 254, 424, 294, 465), (4, 413, 65, 443, 130),
        (5, 39, 155, 141, 180), (5, 381, 92, 406, 150),
    ],
    27: [
        *EXPANDED_BOXES[27],
        (1, 242, 148, 268, 183), (2, 22, 519, 70, 560),
        (2, 139, 519, 187, 562), (2, 32, 418, 64, 466),
        (5, 195, 294, 221, 364), (5, 275, 495, 300, 561),
    ],
    28: [
        *vertical(0, [190, 396], [(128, 165), (242, 279), (374, 412)], 13, 10),
        *vertical(1, [190, 396], [(94, 130), (168, 205), (208, 244),
                                 (282, 319), (334, 375), (415, 454)], 13, 10),
        (1, 139, 197, 191, 218), (1, 403, 194, 457, 218),
        (1, 199, 315, 247, 339), (1, 405, 315, 457, 340),
        *vertical(2, [118, 470], [(492, 564)], 21, 21),
        (2, 0, 641, 66, 705), (2, 171, 641, 239, 705),
        (2, 353, 641, 425, 705), (2, 525, 641, 588, 705),
        *vertical(3, [118, 470], [(688, 728)], 20, 20),
        (5, 161, 22, 237, 48), (5, 376, 22, 452, 48),
        (5, 136, 462, 213, 490), (5, 486, 462, 562, 490),
    ],
}


def load_holdout():
    """Require the local reference to match its pre-training SHA-256 receipt."""
    from .dataset import sha256

    digest = sha256(HOLDOUT)
    recorded = HOLDOUT.with_suffix(".sha256").read_text(encoding="ascii").strip()
    if digest != recorded:
        raise ValueError("The grounding-switch holdout differs from its freeze receipt")
    data = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    if (data["source_sha256"] != TEXTBOOK_SHA256
            or {case["page"]: case["xref"] for case in data["cases"]} != HOLDOUT_PAGES):
        raise ValueError("Unexpected grounding-switch holdout source or page set")
    return data, digest


def rotate_clockwise(image, boxes):
    import cv2

    height = image.shape[0]
    return (cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
            [(category, height-d, a, height-b, c) for category, a, b, c, d in boxes])
