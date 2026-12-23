import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf

from demo import dataset, qualitative_run
from demo.device_expansion import EXPANDED_NAMES
from demo.infer import development_source_hash, inference_overlays, read_device_profile


class QualitativeRunTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source = root / "synthetic.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page(width=200, height=150)
            page.draw_line((15, 40), (47, 40))
            page.draw_line((47, 40), (110, 100))
            page.draw_line((110, 100), (162, 100))
            doc.save(source)
        self.source = source
        self.output = root / "output"
        manifest = root / "manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as file:
            fields = ["drawing_id", "split", "page", "source", "sha256"]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerow(dict(drawing_id="external_test", split="test", page="1",
                                 source=str(source), sha256=dataset.sha256(source)))
        self.lock = root / "run_lock.json"
        self.enterContext(patch.multiple(qualitative_run, LOCK=self.lock, OUTPUT=self.output, MANIFEST=manifest))
        self.enterContext(patch.object(dataset, "MANIFEST", manifest))
        weights = root / "test_weights.pt"
        weights.write_bytes(b"synthetic placeholder for mocked device detection")
        baseline, selected = root / "baseline.json", root / "selected.json"
        report = {"source": {"sha256": "development digest", "drawing_id": "synthetic-dev", "page": 1,
                             "dataset_role": "development_pdf"},
                  "inference": {"weights_sha256": dataset.sha256(weights)}}
        baseline.write_text(json.dumps(report), encoding="utf-8")
        report["inference"]["slanted"] = {"enabled": True}
        selected.write_text(json.dumps(report), encoding="utf-8")
        review = root / "review.md"
        review.write_text("# Synthetic review\n\n- Blocker：0\n- Major: 0\n", encoding="utf-8")
        self.args = argparse.Namespace(page=1, clip=None, dpi=144, conf=0.25, line_mode="vector",
                                       slanted=True, weights=weights, device_profile=None,
                                       wire_weights=None, relation_weights=None, independent_review=review,
                                       independent_review_sha256=dataset.sha256(review),
                                       development_baseline=baseline, development_selected=selected)

    def test_synthetic_run_keeps_overlay_and_refuses_repeat(self):
        real_sha = dataset.sha256

        def no_source_hash(path):
            self.assertNotEqual(Path(path).resolve(), self.source.resolve())
            return real_sha(path)

        with patch.object(qualitative_run, "sha256", side_effect=no_source_hash):
            qualitative_run.freeze(self.args)
        with patch("demo.infer.detection", return_value=([], [], [])):
            qualitative_run.run()
        for name in ("source.png", "devices.png", "lines.png", "topology.png", "slanted_evidence.png",
                     "run_lock.json", "topology.json", "report.md", "run.log", "exit.txt"):
            self.assertTrue((self.output / name).is_file(), name)
        self.assertEqual((self.output / "exit.txt").read_text(encoding="ascii").strip(), "0")
        result = json.loads((self.output / "topology.json").read_text(encoding="utf-8"))
        self.assertEqual(result["source"]["dataset_role"], "qualitative_external_test")
        self.assertEqual(len(result["nets"]), 1)
        with self.assertRaises(FileExistsError):
            qualitative_run.run()

    def test_failure_preserves_run_and_disallows_retry(self):
        qualitative_run.freeze(self.args)
        self.source.write_bytes(b"changed after freeze")
        with self.assertRaisesRegex(ValueError, "differs from the frozen SHA-256"):
            qualitative_run.run()
        self.assertEqual((self.output / "exit.txt").read_text(encoding="ascii").strip(), "1")
        self.assertIn("differs from the frozen SHA-256", (self.output / "run.log").read_text(encoding="utf-8"))
        with self.assertRaises(FileExistsError):
            qualitative_run.run()

    def test_rejects_source_used_as_auxiliary(self):
        self.args.development_selected = self.source
        with self.assertRaisesRegex(ValueError, "cannot be read as an auxiliary input"):
            qualitative_run.freeze(self.args)
        self.assertFalse(self.lock.exists())

    def test_freeze_rejects_wrong_review_hash_and_blocking_findings(self):
        self.args.independent_review.write_text("- Blocker: 1\n- Major: 0\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "review differs from the expected SHA-256"):
            qualitative_run.freeze(self.args)
        self.args.independent_review_sha256 = dataset.sha256(self.args.independent_review)
        with self.assertRaisesRegex(ValueError, "zero Blocker and zero Major"):
            qualitative_run.freeze(self.args)
        self.assertFalse(self.lock.exists())

    def test_run_rejects_changed_review_before_creating_output(self):
        qualitative_run.freeze(self.args)
        self.args.independent_review.write_text("- Blocker: 0\n- Major: 0\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "review differs from the expected SHA-256"):
            qualitative_run.run()
        self.assertFalse(self.output.exists())

    def test_failed_report_does_not_replace_inference_error(self):
        qualitative_run.freeze(self.args)
        with (patch.object(qualitative_run, "infer", side_effect=ValueError("original inference failure")),
              patch.object(qualitative_run, "write_report", side_effect=OSError("report write failed"))):
            with self.assertRaisesRegex(ValueError, "original inference failure"):
                qualitative_run.run()
        self.assertEqual((self.output / "exit.txt").read_text(encoding="ascii").strip(), "1")
        self.assertIn("report write failed", (self.output / "run.log").read_text(encoding="utf-8"))

    def test_development_rejects_known_file_and_hardlink_before_hash(self):
        alias = self.source.with_name("alias.pdf")
        alias.hardlink_to(self.source)
        with patch("demo.infer.sha256", side_effect=AssertionError("must not read sealed file")):
            for target in (self.source, alias):
                with self.assertRaisesRegex(ValueError, "final test PDF is sealed"):
                    development_source_hash(target)

    def test_development_rejects_drawings_sealed_pending_role(self):
        sealed = self.source.with_name("sealed.png")
        sealed.write_bytes(b"synthetic sealed drawing bytes")
        other = self.source.with_name("copy.png")
        other.write_bytes(sealed.read_bytes())
        with dataset.MANIFEST.open("a", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=["drawing_id", "split", "page", "source", "sha256"]).writerow(
                dict(drawing_id="sealed_fixture", split="sealed", page="", source=str(sealed),
                     sha256=dataset.sha256(sealed)))
        with patch("demo.infer.sha256", side_effect=AssertionError("must not read sealed file")):
            with self.assertRaisesRegex(ValueError, "sealed pending role confirmation"):
                development_source_hash(sealed)
        with self.assertRaisesRegex(ValueError, "sealed pending role confirmation"):
            development_source_hash(other)

    def test_vector_only_slanted_inference_records_method(self):
        from demo.infer import infer

        development = self.source.with_name("slanted.pdf")
        with pymupdf.open() as doc:
            page = doc.new_page(width=200, height=150)
            page.draw_line((47, 40), (110, 100))
            doc.save(development)
        args = argparse.Namespace(**{**vars(self.args), "drawing": None, "pdf": development,
                                     "output": self.output, "final": False})
        with patch("demo.infer.detection", return_value=([], [], [])):
            infer(args)
        result = json.loads((self.output / "topology.json").read_text(encoding="utf-8"))
        self.assertEqual(result["inference"]["line_method"], "pdf_vector_slanted_only")
        self.assertEqual([line["method"] for line in result["lines"]], ["vector_slanted"])

    def test_six_class_profile_and_new_device_overlay(self):
        profile = self.lock.parent / "device_profile.json"
        names = [*EXPANDED_NAMES, "surge_arrester"]
        classes = [{"id": i, "name": name, "tag": tag} for i, (name, tag) in
                   enumerate(zip(names, ["CB", "DS", "TR", "GEN", "ES", "SA"], strict=True))]
        profile.write_text(json.dumps({"weights": str(self.args.weights), "classes": classes,
                                       "weights_sha256": dataset.sha256(self.args.weights)}), encoding="utf-8")
        weights, selected = read_device_profile(profile)
        self.assertEqual(weights, self.args.weights)
        self.assertEqual(selected, classes)
        self.output.mkdir()
        image = np.full((70, 100, 3), 255, np.uint8)
        device = {"id": "d1", "bbox_px": [18, 25, 40, 48], "confidence": 0.9, "class_id": 5}
        result = {"devices": [device], "lines": [], "nets": [], "ports": [], "junctions": []}
        inference_overlays(self.output, image, result, selected)
        for filename in ("devices.png", "topology.png"):
            panel = cv2.imdecode(np.fromfile(self.output / filename, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(panel[25, 18].tolist(), [136, 92, 30])


if __name__ == "__main__":
    unittest.main()
