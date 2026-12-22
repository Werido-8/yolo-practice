import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from demo.dataset import save_png, sha256
from demo.eval_core_classes import standard_checks
from demo.synthetic_scenes import generate, rotate_box


class SyntheticScenesTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "symbols.json"
        rows = []
        for symbol_id, class_id in (("breaker", 0), ("breaker_alt", 0), ("transformer", 2)):
            image = np.full((67, 47), 255, np.uint8)
            if class_id == 0:
                cv2.rectangle(image, (14, 18), (32, 48), 0, 3)
                cv2.line(image, (23, 8), (23, 18), 0, 3)
                cv2.line(image, (23, 48), (23, 58), 0, 3)
                if symbol_id == "breaker_alt":
                    cv2.line(image, (16, 46), (30, 20), 0, 2)
            else:
                cv2.circle(image, (23, 26), 12, 0, 3)
                cv2.circle(image, (23, 43), 12, 0, 3)
                image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            path = self.root / f"{symbol_id}.png"
            save_png(path, image)
            rows.append({"symbol_id": symbol_id, "class_id": class_id, "path": path.name,
                         "sha256": sha256(path), "axis": "vertical" if class_id == 0 else "horizontal"})
        self.manifest.write_text(json.dumps(rows), encoding="utf-8")

    def test_training_is_reproducible_and_pixel_boxes_match_yolo(self):
        first = generate(self.manifest, self.root / "first", "train", 8)
        second = generate(self.manifest, self.root / "second", "train", 8)
        for path in first.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (second / path.relative_to(first)).read_bytes())
        scenes = [json.loads(line) for line in (first / "scenes.jsonl").read_text().splitlines()]
        self.assertEqual(len(scenes), 8)
        self.assertGreater(len({scene["rotation_ccw"] for scene in scenes}), 1)
        self.assertGreater(len({tuple(scene["size"]) for scene in scenes}), 1)
        self.assertGreater(len({scene["wire_width"] for scene in scenes}), 1)
        for scene in scenes:
            self.assertEqual(scene["origin"], "synthetic")
            size, _ = scene["size"]
            lines = (first / "labels" / f'{scene["id"]}.txt').read_text().splitlines()
            for line, obj in zip(lines, scene["objects"], strict=True):
                x0, y0, x1, y1 = obj["bbox_px"]
                self.assertTrue(0 < x0 < x1 < size and 0 < y0 < y1 < size)
                class_id, cx, cy, w, h = map(float, line.split())
                self.assertEqual(class_id, obj["class_id"])
                for value, expected in zip((cx * size, cy * size, w * size, h * size),
                                           ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)):
                    self.assertAlmostEqual(value, expected, places=4)
        with self.assertRaises(FileExistsError):
            generate(self.manifest, self.root / "first", "train", 8)

    def test_check_set_has_its_own_seed_layout_and_per_class_samples(self):
        output = self.root / "scenes"
        train = generate(self.manifest, output, "train", 5)
        check = generate(self.manifest, output, "standard_check", 3)
        training, coverage = [json.loads((root / "summary.json").read_text()) for root in (train, check)]
        self.assertNotEqual(training["seed"], coverage["seed"])
        self.assertFalse(set(training["templates"]) & set(coverage["templates"]))
        self.assertEqual(coverage["instances_by_class_id"], {"0": 3, "2": 3})
        self.assertEqual(len(list(standard_checks(check))), 6)
        with self.assertRaisesRegex(ValueError, "standard symbol check"):
            list(standard_checks(train))
        (check / "images" / "standard_check_00000.png").write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "differs from its index"):
            list(standard_checks(check))

    def test_rotation_tracks_ink_at_all_quarter_turns(self):
        image = np.zeros((16, 16), np.uint8)
        image[3:8, 2:6] = 255
        for n in range(4):
            rotated = np.rot90(image, n)
            x, y, w, h = cv2.boundingRect(rotated)
            self.assertEqual(rotate_box((2, 3, 6, 8), 16, n), [x, y, x + w, y + h])
