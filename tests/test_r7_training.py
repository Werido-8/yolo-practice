import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
import torch
from ultralytics.nn.tasks import DetectionModel

from demo import r6_training as r6
from demo.dataset import sha256
from demo.eval_r7 import scored_classes
from demo.infer import profile_detection, read_device_profile
from demo.r7_data import SELECTION_SAME_FAMILY, class_names, disposition
from demo.r7_training import (background_tiles, check_family_splits, DEFERRED_CLASS_IDS, MODEL_CLASS_IDS, MODEL_ID, MODEL_NAMES, NAMES, NEW_CLASS_IDS,
                              SYNTHETIC_NAME_MAP, R7Trainer, align_synthetic, cap_synthetic, trim_leads,
                              write_profile)


class R7TrainingTest(unittest.TestCase):
    def test_class_layout_follows_the_catalog(self):
        self.assertEqual(class_names(), NAMES)
        self.assertEqual(MODEL_CLASS_IDS, (*range(13), 15))
        self.assertEqual(NEW_CLASS_IDS, (8, 9, 15))
        self.assertTrue(set(DEFERRED_CLASS_IDS).isdisjoint(MODEL_CLASS_IDS))
        self.assertEqual(set(SYNTHETIC_NAME_MAP.values()), set(NAMES))

    def test_head_copies_every_r6_row_to_its_catalog_index(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            original = DetectionModel("yolo11n.yaml", nc=len(r6.MODEL_NAMES), verbose=False)
            original.names = dict(enumerate(r6.MODEL_NAMES))
            trainer = object.__new__(R7Trainer)
            trainer.data = {"nc": len(MODEL_NAMES), "channels": 3}
            expanded = trainer.get_model(original.yaml, original, verbose=False)
        finally:
            torch.set_num_threads(old_threads)
        self.assertEqual(expanded.model[-1].nc, 14)
        for old, new in zip(original.model[-1].cv3, expanded.model[-1].cv3, strict=True):
            for i, key in enumerate(r6.MODEL_CLASS_IDS):
                torch.testing.assert_close(old[-1].weight[i], new[-1].weight[MODEL_ID[key]])
                torch.testing.assert_close(old[-1].bias[i], new[-1].bias[MODEL_ID[key]])

    def test_head_expansion_refuses_a_model_without_r6_names(self):
        model = DetectionModel("yolo11n.yaml", nc=5, verbose=False)
        model.names = dict(enumerate(["a", "b", "c", "d", "e"]))
        trainer = object.__new__(R7Trainer)
        trainer.data = {"nc": len(MODEL_NAMES), "channels": 3}
        with self.assertRaises(ValueError):
            trainer.get_model(model.yaml, model, verbose=False)

    def test_straight_leads_are_trimmed_but_diagonal_blades_kept(self):
        ink = np.zeros((120, 60), bool)
        ink[0:30, 30] = True            # upper lead
        ink[30:70, 15:46] = True        # body
        ink[70:120, 30] = True          # lower lead
        self.assertEqual(trim_leads(ink, (10, 0, 50, 120)), (15, 30, 46, 70))
        blade = np.zeros((60, 40), bool)
        blade[0:10, 30] = True
        for y in range(10, 30):
            blade[y, 30 - (y - 10)] = True
        blade[30:60, 10] = True
        x0, y0, x1, y1 = trim_leads(blade, (0, 0, 40, 60))
        self.assertLessEqual(x0, 13)
        self.assertGreaterEqual(x1, 28)
        self.assertLessEqual(y1 - y0, 20)

    def test_alignment_drops_deferred_and_masks_nonconforming_arresters(self):
        image = np.full((200, 200, 3), 255, np.uint8)
        cv2.rectangle(image, (20, 20), (40, 50), (0, 0, 0), 2)
        names = {0: "breaker", 8: "surge_arrester", 13: "ground", 16: "cable_termination"}
        boxes = [(0, 15, 10, 45, 60), (8, 100, 20, 120, 60), (13, 100, 80, 120, 95), (16, 150, 20, 170, 40)]
        aligned, ignored, changes = align_synthetic(image, boxes, names)
        self.assertEqual([box[0] for box in aligned], [0])
        self.assertEqual(aligned[0][1:], (19, 19, 42, 52))
        self.assertEqual(ignored, [(5, 100, 20, 120, 60)])
        self.assertEqual(changes["dropped_deferred_earth"], 1)
        self.assertEqual(changes["dropped_deferred_cable_termination"], 1)

    def test_synthetic_cap_is_a_share_of_real_training_boxes(self):
        tiles = [(f"t{i}", None, None, [(9, 0, 0, 1, 1)] * 2) for i in range(10)]
        kept, used, caps = cap_synthetic(tiles, {9: 20}, share=0.25)
        self.assertEqual(caps[9], 5)
        self.assertEqual(used, {9: 4})
        self.assertEqual(len(kept), 2)
        kept, used, _ = cap_synthetic(tiles, {}, share=0.25)
        self.assertEqual((kept, used), ([], {}))

    def test_profile_marks_deferred_and_unlearned_classes(self):
        with TemporaryDirectory() as directory:
            weights = Path(directory) / "best.pt"
            weights.write_bytes(b"synthetic weights")
            metrics = {name: {"ap50": 0.0} for name in NAMES}
            metrics["motor"] = {"ap50": 0.4}
            path = Path(directory) / "device_profile.json"
            write_profile(path, weights, sha256(weights), metrics, 640, 896)
            loaded, classes = read_device_profile(path)
            names, settings = profile_detection(path, classes)
        status = {item["name"]: item["status"] for item in classes}
        self.assertEqual(names, MODEL_NAMES)
        self.assertEqual(settings, {"imgsz": 640, "tile_size": 896, "class_ids": list(MODEL_CLASS_IDS)})
        self.assertEqual(status["motor"], "experimental")
        self.assertEqual(status["load_switch"], "unlearned")
        self.assertEqual(status["reactor"], "experimental")
        for key in DEFERRED_CLASS_IDS:
            self.assertEqual(status[NAMES[key]], "unlearned")

    def test_background_tiles_touch_no_box_and_need_ink(self):
        image = np.full((2000, 2000, 3), 255, np.uint8)
        image[1200:1900, 1200:1900:6] = 0          # dense "text" far from the box
        boxes = [(0, 100, 100, 130, 130)]
        tiles = background_tiles(image, boxes, count=2)
        self.assertTrue(tiles)
        for x0, y0, x1, y1 in tiles:
            self.assertFalse(x0 < 130 and x1 > 100 and y0 < 130 and y1 > 100)
            self.assertGreater(image[y0:y1, x0:x1].min(axis=2).__lt__(160).mean(), 0.03)
        self.assertEqual(background_tiles(np.full((2000, 2000, 3), 255, np.uint8), boxes), [])
        self.assertEqual(background_tiles(image, []), [])

    def test_selection_families_must_be_disjoint_from_training(self):
        drawings = [("train", "a1", "FAM_A", None, [], "r7_train"),
                    ("selection", "b1", "FAM_B", None, [], "r7_selection"),
                    ("development", "c1", "FAM_C", None, [], "r7_holdout_r7")]
        check_family_splits(drawings)
        same_family = [*drawings, ("selection", "a2", "FAM_A", None, [], "r7_selection_same_family")]
        with self.assertRaisesRegex(ValueError, "Checkpoint-selection families also occur in training: FAM_A"):
            check_family_splits(same_family)
        check_family_splits(same_family, legacy_same_family_selection=True)
        independent = [*drawings, ("selection", "a3", "FAM_A", None, [], "r7_selection")]
        with self.assertRaisesRegex(ValueError, "FAM_A"):
            check_family_splits(independent, legacy_same_family_selection=True)
        with self.assertRaisesRegex(ValueError, "Development families also occur in training: FAM_A"):
            check_family_splits([*drawings, ("development", "a4", "FAM_A", None, [], "r6_holdout")],
                                legacy_same_family_selection=True)

    def test_scored_classes_respect_partial_pages_and_deferred_ids(self):
        self.assertEqual(scored_classes({"exhaustive_classes": "motor,contactor"}), {9, 15})
        self.assertEqual(scored_classes({"exhaustive_classes": "all_enabled"}),
                         set(range(18)) - set(DEFERRED_CLASS_IDS))

    def test_same_family_selection_pages_are_separate_from_independent_selection(self):
        for page in SELECTION_SAME_FAMILY:
            self.assertEqual(disposition("ANY_TRAIN_FAMILY", page), "selection_same_family")
        self.assertEqual(disposition("ANY_TRAIN_FAMILY", "other"), "train")


if __name__ == "__main__":
    unittest.main()
