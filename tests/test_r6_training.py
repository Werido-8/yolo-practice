import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from ultralytics.nn.tasks import DetectionModel

from demo.infer import detection, profile_detection, read_device_profile
from demo.r6_training import (MODEL_CLASS_IDS, MODEL_NAMES, NAMES, R5_NAMES, TAGS, R6Trainer,
                              inference_tile_size, normalize_current_transformers, selected_tiles)


class R6TrainingTest(unittest.TestCase):
    def test_class_head_copies_all_r5_logits_and_keeps_catalog_indices(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            original = DetectionModel("yolo11n.yaml", nc=len(R5_NAMES), verbose=False)
            original.names = dict(enumerate(R5_NAMES))
            trainer = object.__new__(R6Trainer)
            trainer.data = {"nc": len(MODEL_NAMES), "channels": 3}
            expanded = trainer.get_model(original.yaml, original, verbose=False)
        finally:
            torch.set_num_threads(old_threads)
        self.assertEqual(NAMES[8:], ["load_switch", "motor", "voltage_transformer", "reactor", "capacitor"])
        self.assertEqual(MODEL_CLASS_IDS, (*range(8), 10, 11, 12))
        self.assertEqual(expanded.model[-1].nc, len(MODEL_NAMES))
        for old, new in zip(original.model[-1].cv3, expanded.model[-1].cv3, strict=True):
            torch.testing.assert_close(old[-1].weight, new[-1].weight[:len(R5_NAMES)])
            torch.testing.assert_close(old[-1].bias, new[-1].bias[:len(R5_NAMES)])

    def test_tile_selection_covers_all_labels_including_edges(self):
        image = np.zeros((890, 1020, 3), np.uint8)
        boxes = [(5, 1, 1, 21, 19), (6, 360, 388, 367, 411), (10, 1001, 862, 1019, 889)]
        chosen = selected_tiles(image, boxes)
        self.assertEqual({box for _, members in chosen for box in members}, set(boxes))
        for (x0, y0, x1, y1), members in chosen:
            self.assertTrue(all(x0 <= a < c <= x1 and y0 <= b < d <= y1 for _, a, b, c, d in members))

    def test_motor_pixels_stay_out_of_training_tiles_with_a_nearby_ct(self):
        image = np.zeros((600, 440, 3), np.uint8)
        ct = (7, 180, 400, 230, 460)
        motor = (9, 174, 163, 246, 239)
        tiles = selected_tiles(image, [ct], [motor])
        self.assertTrue(tiles)
        for (x0, y0, x1, y1), members in tiles:
            self.assertEqual(members, [ct])
            self.assertTrue(x1 <= motor[1] or x0 >= motor[3] or y1 <= motor[2] or y0 >= motor[4])

    def test_ct_cores_are_grouped_only_on_the_same_phase_conductor(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        cv2.line(image, (24, 8), (24, 74), (0, 0, 0), 1)
        first, second = (7, 12, 10, 36, 28), (7, 12, 32, 36, 50)
        neighbor, gap = (7, 58, 32, 82, 50), (7, 58, 55, 82, 73)
        result, count = normalize_current_transformers(image, [first, second, neighbor, gap])
        self.assertEqual(count, 1)
        self.assertEqual(set(result), {(7, 12, 10, 36, 50), neighbor, gap})

    def test_inference_tiles_follow_the_median_unrepeated_training_window(self):
        rows = [{"split": "train", "window_px": [0, 0, 700, 500]},
                {"split": "train", "window_px": [0, 0, 400, 900]},
                {"split": "train", "window_px": [0, 0, 1100, 300]},
                {"split": "train", "window_px": [0, 0, 2000, 2000], "repeated_from": "x"},
                {"split": "selection", "window_px": [0, 0, 3000, 3000]}]
        with TemporaryDirectory() as root:
            (Path(root) / "tiles.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(inference_tile_size(Path(root)), 896)

    def test_dense_model_index_is_exported_as_its_sparse_catalog_id(self):
        specs = [{"id": i, "name": name, "tag": TAGS[i]} for i, name in enumerate(NAMES)]
        with TemporaryDirectory() as root:
            profile = Path(root) / "profile.json"
            profile.write_text(json.dumps({"weights": "candidate.pt", "classes": specs,
                                           "model_class_ids": MODEL_CLASS_IDS, "detection": {"imgsz": 640}}))
            weights, classes = read_device_profile(profile)
            names, options = profile_detection(profile, classes)
        boxes = SimpleNamespace(xyxy=torch.tensor([[2.0, 2.0, 12.0, 12.0]]),
                                conf=torch.tensor([0.8]), cls=torch.tensor([8.0]))
        model = SimpleNamespace(names=dict(enumerate(MODEL_NAMES)),
                                predict=lambda *args, **kwargs: iter([SimpleNamespace(boxes=boxes)]))
        with patch("demo.infer.YOLO", return_value=model):
            found, _, _ = detection(np.zeros((16, 16, 3), np.uint8), weights, 0.25, names, **options)
        self.assertEqual([(item["class_id"], item["class"]) for item in found], [(10, "voltage_transformer")])


if __name__ == "__main__":
    unittest.main()
