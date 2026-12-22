import unittest

import numpy as np

from demo.catalog import load_catalog, training_names
from demo.catalog_real import PROTECTED, perceptual_hash, validate_boxes
from demo.device_classes import DEVICE_CLASS_NAMES


class CatalogTests(unittest.TestCase):
    def test_preserves_weight_order_and_contiguous_training_classes(self):
        entries = load_catalog()
        names = training_names(entries)
        self.assertEqual(names[:6], DEVICE_CLASS_NAMES)
        self.assertEqual(names[6:], ["fuse", "current_transformer"])
        self.assertFalse(next(entry for entry in entries if entry.symbol_id == "S01848").train)
        self.assertEqual(next(entry for entry in entries if entry.symbol_id == "S00832").class_name,
                         "motor")

    def test_supplied_transformer_table_uses_dlt_physical_pages(self):
        table = [entry for entry in load_catalog() if entry.source_kind == "user_figure"]
        self.assertEqual(len(table), 23)
        self.assertEqual({entry.standard for entry in table}, {"DL/T 5028.3-2015"})
        self.assertEqual({entry.figure: entry.physical_page for entry in table},
                         {35: 114, 36: 111, 37: 112, 38: 113})

    def test_hash_is_stable_across_whitespace_and_uniform_resize(self):
        gray = np.full((15, 21), 255, dtype=np.uint8)
        gray[2:13, 3:8] = 0
        gray[8:12, 7:17] = 0
        scaled = np.pad(gray.repeat(4, axis=0).repeat(4, axis=1), ((7, 4), (16, 19)),
                        constant_values=255)
        distance = (int(perceptual_hash(gray), 16) ^ int(perceptual_hash(scaled), 16)).bit_count()
        self.assertLessEqual(distance, 4)

    def test_label_validation_guards_out_of_bounds_and_repeat_boxes(self):
        box = [7, 2, 3, 8, 9]
        validate_boxes([box], 10, 10, 8)
        with self.assertRaisesRegex(ValueError, "Invalid class"):
            validate_boxes([box], 10, 10, 7)
        with self.assertRaisesRegex(ValueError, "pixel extent"):
            validate_boxes([box], 10, 8, 8)
        with self.assertRaisesRegex(ValueError, "Duplicate box"):
            validate_boxes([box, box], 10, 10, 8)
        self.assertTrue({25, 26, 57, 59} <= PROTECTED)


if __name__ == "__main__":
    unittest.main()
