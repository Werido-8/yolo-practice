import json
import unittest
from pathlib import Path

import numpy as np

from demo.device_classes import DEVICE_CLASS_NAMES, rotate_clockwise
from demo.device_expansion import EXPANDED_NAMES
from demo.eval_device_expansion import score_devices


class DeviceClassesTest(unittest.TestCase):
    def test_inference_config_preserves_previous_device_ids(self):
        config_path = Path(__file__).resolve().parents[1] / "demo/device_classes_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual([(item["id"], item["name"]) for item in config["classes"]],
                         list(enumerate(DEVICE_CLASS_NAMES)))
        self.assertEqual(DEVICE_CLASS_NAMES[:5], EXPANDED_NAMES)

    def test_rotated_boxes_enclose_the_same_pixels_on_non_square_tiles(self):
        image = np.zeros((7, 11, 3), dtype=np.uint8)
        image[1:4, 2:9] = 255
        rotated, boxes = rotate_clockwise(image, [(4, 2, 1, 9, 4)])
        self.assertEqual(boxes, [(4, 3, 2, 6, 9)])
        self.assertEqual(rotated.shape, (11, 7, 3))
        self.assertTrue(np.all(rotated[2:9, 3:6] == 255))
        self.assertEqual(int(np.count_nonzero(rotated)), 7 * 3 * 3)

    def test_report_counts_class_confusions_and_duplicate_detections(self):
        detections = [
            {"class_id": 4, "class": "earthing_switch", "confidence": 0.9, "bbox_px": [0, 0, 60, 30]},
            {"class_id": 4, "class": "earthing_switch", "confidence": 0.8, "bbox_px": [0, 0, 60, 30]},
            {"class_id": 0, "class": "circuit_breaker", "confidence": 0.7, "bbox_px": [0, 0, 60, 30]},
        ]
        result = score_devices(detections, [(4, 0, 0, 60, 30)], DEVICE_CLASS_NAMES, diagnostics=True)
        self.assertEqual(result["totals"]["earthing_switch"], {"reference": 1, "tp": 1, "fp": 1, "fn": 0})
        self.assertEqual(result["totals"]["circuit_breaker"]["fp"], 1)
        self.assertEqual(result["class_confusions"], [
            {"reference": "earthing_switch", "predicted": "circuit_breaker", "count": 1},
        ])
