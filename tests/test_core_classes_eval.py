import argparse
import json
import unittest
from unittest.mock import patch

import numpy as np

from demo.catalog_real import source_groups
from demo.device_classes import DEVICE_CLASS_NAMES
from demo.eval_core_classes import CONFIDENCE, WEIGHTS, compare, score_page
from demo.infer import CORE_CLASSES_PROFILE, DEFAULT_WEIGHTS, inference_options, suppress_unlearned_classes


class CoreClassesEvaluationTest(unittest.TestCase):
    def test_shared_family_validation_remains_excluded_by_page(self):
        original = [{"page": page, "family": family, "disposition": "exclude_protected"}
                    for page, family in ((25, "thermal_600mw"), (26, "thermal_600mw"),
                                         (57, "auxiliary_200mw_frozen"), (59, "auxiliary_200mw_frozen"))]
        groups, excluded, families = source_groups(original)
        self.assertEqual(groups[59]["family"], "thermal_300mw")
        self.assertEqual(groups[59]["disposition"], "internal_val_shared_family")
        self.assertEqual(excluded, {25, 26, 57, 59})
        self.assertEqual(families, {"thermal_600mw"})
        with self.assertRaisesRegex(ValueError, "P59 must be assigned to internal validation"):
            source_groups([*original[:-1], {**original[-1], "disposition": "train_native"}])

    def test_core_profile_suppresses_unlearned_devices_and_their_conflicts(self):
        classes = json.loads(CORE_CLASSES_PROFILE.read_text(encoding="utf-8"))["classes"]
        devices = [{"id": f"d{i}", "class_id": i} for i in range(len(classes))]
        stable = {"device_ids": ["d0", "d2"]}
        suppressed = {"device_ids": ["d0", "d7"]}
        self.assertEqual(suppress_unlearned_classes(devices, [stable, suppressed], classes),
                         (devices[:5], [stable], [5, 6, 7]))

    def test_inference_core_profile_is_explicit_and_exclusive(self):
        parser = argparse.ArgumentParser()
        inference_options(parser, experimental=True)
        default = parser.parse_args([])
        self.assertEqual(default.weights, DEFAULT_WEIGHTS)
        self.assertIsNone(default.device_profile)
        self.assertEqual(parser.parse_args(["--core-classes"]).device_profile, CORE_CLASSES_PROFILE)
        self.assertNotEqual(parser.parse_args(["--device-profile", "other.json"]).device_profile,
                            CORE_CLASSES_PROFILE)

    def test_confusion_pairs_only_the_unmatched_references_and_predictions(self):
        names = DEVICE_CLASS_NAMES

        def device(class_id, confidence, box):
            return {"class_id": class_id, "class": names[class_id], "confidence": confidence, "bbox_px": box}

        matched = [0, 0, 20, 20]
        confusion = [40, 0, 60, 20]
        missed = [80, 0, 100, 20]
        detections = [device(0, 0.9, matched), device(1, 0.8, matched), device(0, 0.7, confusion),
                      device(2, 0.6, confusion)]
        scored = score_page(detections, [(0, *matched), (4, *confusion), (5, *missed)], names)
        matrix = scored["confusion_matrix"]
        self.assertEqual(matrix[0][0], 1)
        self.assertEqual(matrix[4][0], 1)
        self.assertEqual(matrix[-1][1], 1)
        self.assertEqual(matrix[-1][2], 1)
        self.assertEqual(matrix[5][-1], 1)
        self.assertEqual(sum(map(sum, matrix)), 5)
        self.assertEqual(scored["totals"][names[0]], {"tp": 1, "fp": 1, "fn": 0, "reference": 1})
        self.assertEqual(scored["totals"][names[4]]["fn"], 1)
        self.assertEqual(len(scored["false_detections"]), 3)

    def test_compares_both_models_on_same_images_and_retains_split_roles(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        cases = [("frozen_holdout", "p025", image, [(5, 0, 0, 8, 8)]),
                 ("internal_val", "p057", image, [])]
        with patch("demo.eval_core_classes.detection", return_value=([], [], [])) as detect:
            result = compare(cases, WEIGHTS, DEVICE_CLASS_NAMES)
        for call, (path, expected, _) in zip(detect.call_args_list, [*WEIGHTS.values()] * 2, strict=True):
            self.assertIs(call.args[0], image)
            self.assertEqual(call.args[1:], (path, CONFIDENCE))
            self.assertEqual(call.kwargs, {"expected_names": expected})
        for version in WEIGHTS:
            reports = result["frozen_holdout"]
            self.assertEqual(reports["overall"][version]["surge_arrester"]["fn"], 1)
            self.assertEqual(reports["confusion_matrices"][version][5][-1], 1)
            self.assertEqual(result["internal_val"]["overall"][version]["surge_arrester"]["fn"], 0)
