from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from demo.dataset import sha256
from demo.eval_test_s2 import answer_tables, core_box, merge_arrester_earth, references, visual_names
from demo.r7_training import NAMES

SA, E, CB = NAMES.index("surge_arrester"), NAMES.index("earth"), NAMES.index("circuit_breaker")
MAPPING = [{"provisional_visual_id": "0", "visual_en": "breaker"},
           {"provisional_visual_id": "8", "visual_en": "surge_arrester"},
           {"provisional_visual_id": "13", "visual_en": "ground"},
           {"provisional_visual_id": "14", "visual_en": "resistor"},
           {"provisional_visual_id": "14", "visual_en": "resistor"}]


class TestS2ConversionTest(unittest.TestCase):
    def test_visual_ids_map_by_name(self):
        self.assertEqual(visual_names(MAPPING), {0: CB, 8: SA, 13: E, 14: NAMES.index("resistor")})
        with self.assertRaises(ValueError):
            visual_names([*MAPPING, {"provisional_visual_id": "0", "visual_en": "fuse"}])

    def test_core_box_accepts_declared_forms_only(self):
        self.assertEqual(core_box({"alt_core_cx": "0.5", "alt_core_cy": "0.5", "alt_core_width": "0.1",
                                   "alt_core_height": "0.2"}, 100, 100), [45, 40, 55, 60])
        self.assertEqual(core_box({"alt_core_x0": "10", "alt_core_y0": "20", "alt_core_x1": "30",
                                   "alt_core_y1": "40"}, 100, 100), [10, 20, 30, 40])
        self.assertIsNone(core_box({"alt_core_cx": "0.5", "alt_core_cy": ""}, 100, 100))
        self.assertIsNone(core_box({"alt_core_left": "0.5"}, 100, 100))

    def test_arrester_takes_the_nearest_earth_on_its_axis_once(self):
        boxes = [(SA, 100, 100, 120, 150), (E, 98, 180, 122, 195), (E, 98, 300, 122, 315),
                 (SA, 300, 100, 320, 150), (E, 400, 160, 420, 175)]
        log = Counter()
        out, used, merged = merge_arrester_earth(list(boxes), SA, E, log)
        self.assertEqual(used, {1})
        self.assertIn((SA, 98, 100, 122, 195), out)
        self.assertIn((SA, 300, 100, 320, 150), out)
        self.assertEqual(log, Counter(c2_arrester_merged_with_earth=1, c2_arrester_without_earth=1))

    def test_instance_rows_may_use_short_size_columns(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        instances = [{"image": "page.png", "visual_id": "0", "cx": "0.5", "cy": "0.5", "w": "0.4", "h": "0.6",
                      "alt_core_cx": "0.5", "alt_core_cy": "0.5", "alt_core_w": "0.2", "alt_core_h": "0.2"}]
        log = Counter()
        _, converted, _ = references(image, "0 0.5 0.5 0.4 0.6\n", instances, visual_names(MAPPING), log)
        self.assertEqual(converted[0], (CB, 40, 40, 60, 60))
        self.assertEqual(log["c1_breaker_replaced_by_core"], 1)

    def test_breaker_group_is_replaced_by_its_core_box(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        labels = "0 0.5 0.5 0.4 0.6\n8 0.2 0.2 0.1 0.2\n"
        instances = [{"image": "page.png", "visual_id": "0", "cx": "0.5", "cy": "0.5", "width": "0.4",
                      "height": "0.6", "alt_core_cx": "0.5", "alt_core_cy": "0.5", "alt_core_width": "0.2",
                      "alt_core_height": "0.2"}]
        log = Counter()
        raw, converted, _ = references(image, labels, instances, visual_names(MAPPING), log)
        self.assertEqual(raw[0], (CB, 30, 20, 70, 80))
        self.assertEqual(converted[0], (CB, 40, 40, 60, 60))
        self.assertEqual(log["c1_breaker_replaced_by_core"], 1)
        self.assertEqual(log["c2_arrester_without_earth"], 1)

    def test_answer_tables_come_from_the_sealed_registry_by_id(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "a.bin", root / "b.bin"
            first.write_bytes(b"synthetic class table")
            second.write_bytes(b"synthetic instance table")
            registry = [{"drawing_id": f"sealed_fixture_{i}", "split": "sealed", "annotation": "test_s2",
                         "source": str(path), "sha256": sha256(path)} for i, path in enumerate((first, second))]
            config = root / "tables.json"
            config.write_text(json.dumps({"class_table": {"drawing_id": "sealed_fixture_0", "freeze_key": "k0"},
                                          "instance_table": {"drawing_id": "sealed_fixture_1", "freeze_key": "k1"}}))
            record = {"k0": sha256(first), "k1": sha256(second)}
            with patch("demo.eval_test_s2.rows", return_value=registry):
                self.assertEqual(answer_tables(record, config), [first, second])
                with self.assertRaises(ValueError):
                    answer_tables({**record, "k1": "0" * 64}, config)


if __name__ == "__main__":
    unittest.main()
