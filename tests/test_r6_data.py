import tempfile
import unittest
from pathlib import Path

import numpy as np

from demo import r6_data


def package_row(file, family, split="train_candidate", source="SRC"):
    return {"file": file, "source_family": family, "split": split, "source": source,
            "source_pdf_page": "1", "sha256": "0" * 64}


def download_row(drawing_id, family):
    return {"drawing_id": drawing_id, "family": family, "source": "DL", "pdf_page": "2", "png_sha256": "1" * 64}


class GroupTests(unittest.TestCase):
    def test_whole_families_are_held_out(self):
        rows = r6_data.assign_groups(
            [package_row("01/KUNYOU_P050_a.png", "KUNYOU"), package_row("01/ABB_P017_b_1.png", "ABB"),
             package_row("05/TUP_P025_legend.png", "TUP", split="reference_only")],
            [download_row("cn08_18", "DL_FJXF")], holdout=("KUNYOU",))
        disposition = {r["file"]: r["disposition"] for r in rows}
        self.assertEqual(disposition["01/KUNYOU_P050_a.png"], "holdout_internal")
        self.assertEqual(disposition["01/ABB_P017_b_1.png"], "train_candidate")
        self.assertEqual(disposition["05/TUP_P025_legend.png"], "reference_only")
        self.assertEqual(disposition["png/cn08_18.png"], "train_candidate")

    def test_downloads_cannot_be_holdout(self):
        with self.assertRaises(ValueError):
            r6_data.assign_groups([package_row("01/KUNYOU_P050_a.png", "KUNYOU")],
                                  [download_row("x_1", "KUNYOU")], holdout=("KUNYOU",))

    def test_missing_holdout_family_is_rejected(self):
        with self.assertRaises(ValueError):
            r6_data.assign_groups([package_row("01/ABB_P017_b_1.png", "ABB")], [], holdout=("KUNYOU",))

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            r6_data.assign_groups([package_row("01/KUNYOU_P050_a.png", "KUNYOU")],
                                  [download_row("cn08_18", "A"), download_row("cn08_18", "B")],
                                  holdout=("KUNYOU",))

    def test_drawing_ids(self):
        self.assertEqual(r6_data.package_drawing_id("x/ABB_P017_一次方案_1.png"), "abb_p017_1")
        self.assertEqual(r6_data.package_drawing_id("x/TBB_EXTRA_P003_方案.png"), "tbbx_p003")
        self.assertEqual(r6_data.package_drawing_id("x/KUNYOU_P050_方案.png"), "kunyou_p050")

    def test_configured_holdout_is_package_only(self):
        self.assertTrue(r6_data.HOLDOUT_FAMILIES)
        self.assertFalse(set(r6_data.HOLDOUT_FAMILIES) & set(r6_data.DOWNLOAD_FAMILY.values()))


class DedupTests(unittest.TestCase):
    def test_hash_distance_and_nearest(self):
        self.assertEqual(r6_data.hash_distance("ff", "0f"), 4)
        found = r6_data.nearest({"a": "00ff"}, {"a": "00ff", "b": "00fe", "c": "ff00"})
        self.assertEqual(found["a"], {"distance": 1, "match": "b"})


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((100, 120), 255, np.uint8)
        self.gray[30:60, 40:70] = 0          # outlined symbol body, 2 px stroke
        self.gray[32:58, 42:68] = 255
        self.gray[0:30, 54:56] = 0           # thin external lead above it

    def test_stroke_width(self):
        mask = np.zeros((40, 40), np.uint8)
        mask[5:35, 10:13] = 1
        mask[20:23, 5:35] = 1
        self.assertEqual(r6_data.stroke_width(mask), 3)

    def test_tighten_shrinks_to_ink(self):
        self.assertEqual(r6_data.tighten(self.gray, (35, 25, 80, 70), trim=False), (39, 24, 71, 61))

    def test_trim_removes_thin_lead(self):
        self.assertEqual(r6_data.tighten(self.gray, (35, 10, 80, 70), trim=True), (39, 29, 71, 61))

    def test_blank_box_is_kept(self):
        self.assertEqual(r6_data.tighten(self.gray, (90, 70, 110, 90)), (90, 70, 110, 90))

    def test_parse_modes_and_validation(self):
        spec = {"d": {"boxes": [[6, 35, 10, 80, 70], [6, 35, 10, 80, 70, "trim"], [5, 1, 1, 9, 9, "raw"]]}}
        boxes = r6_data.parse_annotations(spec, {"d": self.gray}, 13)["d"]
        self.assertEqual(boxes, [(6, 39, 9, 71, 61), (6, 39, 29, 71, 61), (5, 1, 1, 9, 9)])
        with self.assertRaises(ValueError):
            r6_data.parse_annotations({"d": {"boxes": [[13, 35, 10, 80, 70]]}}, {"d": self.gray}, 13)

    def test_yolo_text(self):
        self.assertEqual(r6_data.yolo_text([(7, 10, 20, 30, 60)], 100, 200),
                         "7 0.2000000 0.2000000 0.2000000 0.2000000\n")


class ReceiptTests(unittest.TestCase):
    def test_receipt_detects_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "freeze.json"
            path.write_text("{}", encoding="utf-8")
            path.with_suffix(".sha256").write_text(r6_data.sha256(path) + "\n", encoding="ascii")
            r6_data.verify_receipt(path)
            path.write_text("{ }", encoding="utf-8")
            with self.assertRaises(ValueError):
                r6_data.verify_receipt(path)


if __name__ == "__main__":
    unittest.main()
