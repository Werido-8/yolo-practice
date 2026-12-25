import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from demo import eval_rounds, figure_match, model_registry, r8_data
from demo.source_exclusions import SourceExclusions
from demo.r7_data import class_names
from test_review_intake import drawing_image


def drawing(key, family, role, document=None, boxes=(), **extra):
    return {"drawing_id": key, "family": family, "document": document or f"doc:{key}", "role": role,
            "boxes": [list(b) for b in boxes], **extra}


class Isolation(unittest.TestCase):
    def test_restricted_plant_directory_is_pruned_before_enumeration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            forbidden = root / "DOCS" / "电厂真实图纸"
            forbidden.mkdir(parents=True)
            walked = Path.walk

            def safe_walk(path, *args, **kwargs):
                for directory, folders, files in walked(path, *args, **kwargs):
                    self.assertFalse(directory.is_relative_to(forbidden))
                    yield directory, folders, files

            with (patch("demo.dataset.rows", return_value=[]), patch.object(Path, "walk", safe_walk)):
                exclusions = SourceExclusions()
                self.assertTrue(exclusions.excludes(forbidden / "something.png"))
                self.assertEqual(list(exclusions.files(forbidden, "*.png")), [])
                self.assertEqual(list(exclusions.files(root, "*.png")), [])
                alias = drawing("alias", "public", "train", document=f"source:{forbidden / 'page.png'}",
                                image=str(root / "cached.png"))
                self.assertEqual(r8_data.unsealed_drawings([alias]), [])

    def test_bulk_scan_does_not_decode_registered_or_restricted_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            private = root / "materials_gemini" / "05_private"
            private.mkdir(parents=True)
            allowed = root / "eligible.png"
            registered = root / "registered.png"
            for path in (private / "drawing.png", allowed, registered):
                path.touch()
            rows = [{"source": str(registered), "split": "sealed", "sha256": "a" * 64},
                    {"source": str(root / "pending.png"), "split": "test", "annotation": "sealed_gold_pending",
                     "sha256": "b" * 64}]
            with (patch("demo.dataset.rows", return_value=rows),
                  patch("demo.r6_data.read_image", return_value=drawing_image(2)) as decode):
                self.assertTrue(SourceExclusions().excludes(None, "a" * 64))
                self.assertTrue(SourceExclusions().excludes(None, "b" * 64))
                self.assertEqual(set(figure_match.directory_features(root)), {"eligible.png"})
                decode.assert_called_once_with(allowed)

    def test_shared_family_document_or_unregistered_reprint_is_an_error(self):
        good = [drawing("a", "x", "train"), drawing("b", "y", "evaluation"), drawing("c", "z", "selection"),
                drawing("d", "x", "regression")]
        self.assertEqual(r8_data.isolation_errors(good), [])
        for bad in (drawing("e", "y", "train"), drawing("e", "x", "candidate_selection"),
                    drawing("e", "w", "selection", document="doc:a"),
                    drawing("e", "w", "selection", duplicate_of="a")):
            with self.subTest(bad):
                self.assertEqual(len(r8_data.isolation_errors([*good, bad])), 1)

    def test_reprinted_figure_is_found_despite_shift_and_line_weight(self):
        first, reprint, other = (figure_match.features(image) for image in (
            drawing_image(1), drawing_image(1, shift=20, thickness=3), drawing_image(5)))
        self.assertTrue(figure_match.same_figure(figure_match.compare(first, reprint)))
        self.assertFalse(figure_match.same_figure(figure_match.compare(first, other)))

    def test_one_family_counts_for_a_capped_number_of_samples(self):
        fuse = class_names().index("fuse")
        many = [(fuse, 0, 0, 10, 10)] * 100
        row = r8_data.shortfalls([drawing("a", "x", "train", boxes=many),
                                  drawing("b", "y", "train", boxes=many[:5])])["fuse"]
        self.assertEqual((row["train_boxes"], row["train_effective"], row["train_families"]), (105, 45, 2))
        self.assertEqual(row["missing"]["train_effective"], 105)


class RoundEvaluation(unittest.TestCase):
    def test_average_precision(self):
        def found(x, confidence):
            return {"class": "fuse", "bbox_px": [x, 0, x + 10, 10], "confidence": confidence}

        truth = [("fuse", (0, 0, 10, 10)), ("fuse", (50, 0, 60, 10))]
        ap = eval_rounds.average_precision
        self.assertEqual(ap([([found(0, .9), found(50, .8)], truth)], "fuse", .5), 1)
        self.assertEqual(ap([([found(0, .9)], truth)], "fuse", .5), .5)
        # One false box ranked between the two correct ones: 0.5 * 1 + 0.5 * 2/3.
        self.assertAlmostEqual(ap([([found(0, .9), found(200, .85), found(50, .8)], truth)], "fuse", .5), 5 / 6)
        self.assertEqual(ap([([found(0, .9), found(1, .8)], truth[:1])], "fuse", .5), 1)
        self.assertIsNone(ap([([], [])], "fuse", .5))

    def test_default_is_replaced_only_without_a_clear_regression(self):
        def report(tp, fp, reference, ap):
            fn = reference - tp
            return {"groups": {"all": {"classes": {"fuse": {"tp": tp, "fp": fp, "reference": reference, "ap50": ap,
                                                            "ap50_95": ap}},
                                       "total": {"tp": tp, "fp": fp, "f1": 2 * tp / (2 * tp + fp + fn)}}}}

        old = report(10, 5, 20, .5)
        self.assertTrue(eval_rounds.replacement(old, report(14, 4, 20, .6), ["fuse"])["replace_default"])
        for worse in (report(14, 8, 20, .6), report(7, 0, 20, .6), report(14, 4, 20, .4)):
            self.assertFalse(eval_rounds.replacement(old, worse, ["fuse"])["replace_default"])


class ModelArchive(unittest.TestCase):
    def test_round_is_kept_once_and_changes_are_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root / "best.pt"
            weights.write_bytes(b"one")
            files = {"weights.pt": weights, "report.json": root / "absent.json"}
            index = model_registry.archive_round("r1", files, root / "registry")
            self.assertEqual(index["missing"], ["report.json"])
            weights.write_bytes(b"two")
            model_registry.archive_round("r1", files, root / "registry")
            self.assertEqual((root / "registry/r1/weights.pt").read_bytes(), b"one")
            self.assertEqual(model_registry.verify(root / "registry"), {"r1": []})
            (root / "registry/r1/weights.pt").write_bytes(b"three")
            self.assertEqual(model_registry.verify(root / "registry"), {"r1": ["weights.pt"]})
            with self.assertRaises(FileNotFoundError):
                model_registry.archive_round("r2", {"weights.pt": root / "none.pt"}, root / "registry")


if __name__ == "__main__":
    unittest.main()
