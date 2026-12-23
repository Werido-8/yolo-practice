import csv
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from demo import infer
from demo.dataset import save_png
from demo.webui import EXPANDED_WEIGHTS, PROFILE, catalog, create_app
from demo.webui_review import export_dataset, read_json, write_json


class WebUICatalog(unittest.TestCase):
    def test_class_names_are_class_level(self):
        self.assertEqual({key: entry["zh"] for key, entry in catalog().items()}, {
            "circuit_breaker": "断路器", "disconnector": "隔离开关", "transformer": "变压器",
            "generator": "发电机", "earthing_switch": "接地开关", "surge_arrester": "避雷器",
            "fuse": "熔断器", "current_transformer": "电流互感器", "voltage_transformer": "电压互感器",
            "reactor": "电抗器", "capacitor": "电容器", "motor": "电动机", "load_switch": "负荷开关",
            "unknown": "未知类别",
        })

    def test_references_include_only_training_rows(self):
        expected = {}
        with Path("data/symbol_catalog.csv").open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["train"] == "yes" and row["symbol_id"]:
                    expected.setdefault(row["class_name"], set()).add(f'{row["standard"]} {row["symbol_id"]}')
        classes = catalog()
        for key, entry in classes.items():
            with self.subTest(key=key):
                self.assertEqual(set(entry["references"]), expected.get(key, set()))
        self.assertIn("GB/T 4728.7-2022 S00287", classes["circuit_breaker"]["references"])
        self.assertFalse(any("S01848" in ref for ref in classes["earthing_switch"]["references"]))

    @unittest.skipUnless(PROFILE.is_file() and infer.DEFAULT_WEIGHTS.is_file() and EXPANDED_WEIGHTS.is_file(),
                         "Local model snapshots are not installed")
    def test_display_order_matches_the_three_checkpoints(self):
        r6_weights = Path(read_json(PROFILE)["weights"])
        if not r6_weights.is_file():
            self.skipTest("Local R6 weights are not installed")
        client = TestClient(create_app(), base_url="http://127.0.0.1")
        models = client.get("/api/catalog").json()["models"]
        for key, weights in (("cli", infer.DEFAULT_WEIGHTS), ("baseline", EXPANDED_WEIGHTS), ("r6", r6_weights)):
            with self.subTest(model=key):
                checkpoint_names = infer.YOLO(weights).names
                self.assertEqual(models[key]["classes"], [checkpoint_names[i] for i in sorted(checkpoint_names)])


class WebUI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.png = self.root / "fixture.png"
        save_png(self.png, np.full((100, 120, 3), 255, dtype=np.uint8))
        self.client = self.enterContext(TestClient(create_app(self.root / "storage"),
                                                  base_url="http://127.0.0.1"))
        self.enterContext(patch.object(infer, "rows", return_value=[
            {"drawing_id": "external_test", "sha256": "a" * 64, "source": ""},
        ]))

    def recognize(self, args, weights=Path("runs/device_expansion/weights/best.pt")):
        self.assertEqual(args.weights, weights)
        self.assertEqual((args.conf, args.dpi, args.page), (.25, 200, 1))
        devices = [
            {"id": "d1", "class_id": 0, "class": "circuit_breaker", "bbox_px": [5, 5, 15, 20],
             "confidence": .91},
            {"id": "d2", "class_id": 1, "class": "disconnector", "bbox_px": [20, 5, 30, 20],
             "confidence": .57},
            {"id": "d3", "class_id": 1, "class": "disconnector", "bbox_px": [35, 5, 45, 20],
             "confidence": .41},
        ]
        result = {"devices": devices, "source": {
            "path": str(args.image), "drawing_id": "fixture", "sha256": infer.sha256(args.image),
            "page": 1, "page_count": 1, "width_px": 120, "height_px": 100,
        }}
        args.output.mkdir()
        save_png(args.output / "original.png", np.full((100, 120, 3), 255, dtype=np.uint8))
        write_json(args.output / "topology.json", result)
        return result

    def upload(self, model=None):
        data = {"model": model} if model else {}
        response = self.client.post("/api/upload", data=data, files={"file": ("fixture.png", self.png.read_bytes())})
        self.assertEqual(response.status_code, 202, response.text)
        path = "/api/jobs/" + response.json()["id"]
        cutoff = time.monotonic() + 5
        while time.monotonic() < cutoff:
            job = self.client.get(path).json()
            if job["status"] not in {"queued", "running"}:
                return path, job
            time.sleep(.02)
        self.fail("Analysis did not finish")

    def test_analysis_review_undo_and_export(self):
        with patch.object(infer, "infer", side_effect=self.recognize):
            path, job = self.upload()
            self.assertEqual(job["status"], "done", job)
            catalog_response = self.client.get("/api/catalog").json()
            self.assertEqual(job["model"], catalog_response["default_model"])
            self.assertEqual(job["model"], "baseline")
            self.assertEqual(catalog_response["models"][job["model"]]["classes"],
                             ["circuit_breaker", "disconnector", "transformer", "generator", "earthing_switch"])
            analysis = self.client.get(path + "/analysis").json()
            topology = self.client.get(path + "/files/topology.json").json()
            self.assertEqual(analysis["topology"], topology)
            self.assertEqual(self.client.get(path + "/files/labels.txt").status_code, 409)
            actions = [
                {"kind": "confirm", "id": "d1"},
                {"kind": "change_class", "id": "d2", "class": "reactor"},
                {"kind": "delete", "id": "d3"},
                {"kind": "add", "id": "manual-a", "class": "unknown", "bbox_px": [0, 0, 12, 10]},
                {"kind": "undo"},
                {"kind": "add", "id": "manual-b", "class": "unknown", "bbox_px": [12, 10, 24, 20]},
            ]
            edits = {"revision": 0, "actions": actions}
            saved = self.client.put(path + "/review", json=edits)
            self.assertEqual(saved.status_code, 200, saved.text)
            reviewed = saved.json()
            self.assertEqual(reviewed["original_predictions"], topology["devices"])
            self.assertEqual([box["id"] for box in reviewed["final_boxes"]], ["d1", "d2", "manual-b"])
            self.assertTrue(all(action["timestamp"].endswith("+00:00") for action in reviewed["actions"]))
            self.assertEqual(self.client.put(path + "/review", json=edits).status_code, 409)
            classes = catalog()
            names = list(classes)
            expected = [
                f"{names.index('circuit_breaker')} 0.0833333 0.1250000 0.0833333 0.1500000",
                f"{names.index('reactor')} 0.2083333 0.1250000 0.0833333 0.1500000",
                f"{names.index('unknown')} 0.1500000 0.1500000 0.1000000 0.1000000",
            ]
            self.assertEqual(self.client.get(path + "/files/labels.txt").text.splitlines(), expected)
            label_classes = self.client.get(path + "/files/label-classes.json").json()
            self.assertEqual([row["en"] for row in label_classes], names)
            self.assertEqual(label_classes[names.index("reactor")]["zh"], "电抗器")
            self.assertEqual([label_classes[int(line.split()[0])]["en"] for line in expected],
                             ["circuit_breaker", "reactor", "unknown"])
            retry, retry_status = self.upload()
            self.assertEqual(retry_status["status"], "done")
            self.assertEqual(self.client.get(retry + "/analysis").json()["review"], reviewed)
            destination = self.root / "export"
            class_names_zh = {key: entry["zh"] for key, entry in classes.items()}
            manifest = export_dataset(self.root / "storage", destination, names, class_names_zh=class_names_zh)
            self.assertEqual(manifest["training_names"], names)
            self.assertEqual(manifest["training_names_zh"][names.index("disconnector")], "隔离开关")
            drawing, = manifest["drawings"]
            self.assertEqual((destination / drawing["labels"]).read_text().splitlines(), expected)
            self.assertEqual(drawing["family"], reviewed["source"]["source_group"])
            self.assertEqual(drawing["source_sha256"], reviewed["source"]["sha256"])

    def test_three_class_cli_checkpoint_can_be_selected(self):
        with patch.object(infer, "infer", side_effect=lambda args: self.recognize(args, infer.DEFAULT_WEIGHTS)):
            _, job = self.upload(model="cli")
        self.assertEqual((job["status"], job["model"]), ("done", "cli"))

    def test_failed_analysis_reports_reason(self):
        with (
            patch.object(infer, "infer", side_effect=ValueError("Could not decode the source image")),
            self.assertLogs("demo.webui", level="ERROR"),
        ):
            _, job = self.upload()
            self.assertEqual((job["status"], job["progress"]), ("failed", "无法读取图片，请检查文件格式或文件是否损坏。"))

    def test_upload_reaches_shared_image_pipeline(self):
        recognize = infer.infer
        weights = self.root / "fixture.pt"
        weights.write_bytes(b"synthetic model metadata")

        def with_fixture_weights(args):
            args.weights = weights
            return recognize(args)

        with patch.object(infer, "infer", side_effect=with_fixture_weights), patch.object(
            infer, "detection", return_value=([], [], []),
        ) as detection:
            path, job = self.upload()
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(detection.call_args.args[0].shape, (100, 120, 3))
        topology = self.client.get(path + "/files/topology.json").json()
        self.assertEqual(topology["source"]["format"], "raster_image")
        self.assertEqual(topology["devices"], [])
        self.assertEqual(self.client.get(path + "/files/original.png").status_code, 200)

    def test_dataset_preserves_family_assignment(self):
        storage = self.root / "storage"
        with patch.object(infer, "infer", side_effect=self.recognize), patch(
            "demo.webui.source_group", side_effect=[("same-family", "train"), ("same-family", "internal_val")],
        ):
            for width in (120, 121):
                save_png(self.png, np.full((100, width, 3), 255, dtype=np.uint8))
                path, job = self.upload()
                self.assertEqual(job["status"], "done", job)
                self.assertEqual(self.client.put(path + "/review", json={
                    "revision": 0, "actions": [],
                }).status_code, 200)
        destination = self.root / "grouped-export"
        export_dataset(storage, destination, list(catalog()))
        drawings = read_json(destination / "manifest.json")["drawings"]
        self.assertEqual(len(drawings), 2)
        self.assertEqual({(row["family"], row["split"]) for row in drawings},
                         {("same-family", "holdout_internal")})

    def test_registered_training_family_bypasses_holdout_bucket(self):
        storage = self.root / "storage"
        # This family hashes into the holdout bucket when it has no registration.
        family = "fixture-family-3"
        with patch.object(infer, "infer", side_effect=self.recognize), patch(
            "demo.webui.source_group", return_value=(family, ""),
        ):
            path, job = self.upload()
            self.assertEqual(job["status"], "done", job)
            self.assertEqual(self.client.put(path + "/review", json={
                "revision": 0, "actions": [],
            }).status_code, 200)
        review_path, = (storage / "reviews").glob("*.json")
        record = read_json(review_path)
        for source_split, expected in (("", "holdout_internal"), ("train", "train"),
                                       ("train_candidate", "train")):
            with self.subTest(source_split=source_split):
                record["source"]["split"] = source_split
                write_json(review_path, record)
                result = export_dataset(storage, self.root / f"export-{source_split}", list(catalog()))
                self.assertEqual(result["drawings"][0]["split"], expected)

    def test_plant_review_export_is_marked_and_held_out(self):
        def recognize_plant(args):
            self.assertTrue(args.plant_p1_development)
            args.image = self.png
            result = self.recognize(args)
            result["source"]["dataset_role"] = "development_plant_p1"
            return result

        with patch.object(infer, "infer", side_effect=recognize_plant), patch(
            "demo.webui.source_group", return_value=("synthetic-plant-family", "train"),
        ):
            response = self.client.post("/api/plant-p1")
            path = "/api/jobs/" + response.json()["id"]
            cutoff = time.monotonic() + 5
            while time.monotonic() < cutoff and self.client.get(path).json()["status"] != "done":
                time.sleep(.02)
            saved = self.client.put(path + "/review", json={"revision": 0, "actions": []})
            self.assertEqual(saved.status_code, 200, saved.text)
        manifest = export_dataset(self.root / "storage", self.root / "plant-export", list(catalog()))
        drawing, = manifest["drawings"]
        self.assertEqual(drawing["split"], "holdout_internal")
        self.assertIn("Plant P1 development", drawing["note"])

    def test_sealed_upload_is_refused_before_job_creation(self):
        with patch.object(infer, "rows", return_value=[{
            "drawing_id": "external_test", "sha256": infer.sha256(self.png), "source": "",
        }]), patch.object(infer, "infer") as recognize:
            response = self.client.post("/api/upload", files={"file": ("renamed.pdf", self.png.read_bytes())})
        self.assertEqual(response.status_code, 403)
        self.assertIn("封存", response.json()["detail"])
        self.assertFalse((self.root / "storage" / "jobs").exists())
        recognize.assert_not_called()

    def test_pending_listing_and_unresolved_review(self):
        item = {"id": 1, "drawing_id": "pending", "candidate_class": "reactor",
                "element": "Fixture", "reason": "Uncertain"}
        info = {"family": "fixture-group", "split": "train"}
        with patch("demo.webui.pending_items", return_value=[item]), patch(
            "demo.webui.pending_source", return_value=(self.png, info),
        ), patch.object(infer, "infer", side_effect=self.recognize):
            self.assertEqual(self.client.get("/api/pending").json()[0]["status"], "pending")
            response = self.client.post("/api/pending/1")
            path = "/api/jobs/" + response.json()["id"]
            cutoff = time.monotonic() + 5
            while time.monotonic() < cutoff and self.client.get(path).json()["status"] != "done":
                time.sleep(.02)
            saved = self.client.put(path + "/review", json={
                "revision": 0, "actions": [{"kind": "unresolved", "pending_id": 1}],
            })
            self.assertEqual(saved.status_code, 200, saved.text)
            self.assertEqual(self.client.get("/api/pending").json()[0]["status"], "unresolved")


if __name__ == "__main__":
    unittest.main()
