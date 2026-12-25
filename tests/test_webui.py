import csv
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from fastapi.testclient import TestClient

from demo import infer, webui
from demo.dataset import save_png
from demo.r7_data import class_names
from demo.review_intake import inspect
from demo.webui import EXPANDED_WEIGHTS, PROFILE, catalog, create_app
from demo.webui_package import learning_records, pending_sealed_digests
from demo.webui_review import export_dataset, initial_review, read_json, review_view, write_json


class ReviewQueue(unittest.TestCase):
    def test_priority_reasons_and_review_progress(self):
        def box(key, name, x, confidence):
            return {"id": key, "class": name, "bbox_px": [x, 0, x + 10, 10], "confidence": confidence}

        boxes = [
            box("normal", "fuse", 40, .53),
            box("deferred", "motor", 55, .95),
            box("neighbour", "fuse", 103, .55),
            box("conflict", "reactor", 100, .90),
            box("overlap", "fuse", 108, .60),
            box("low", "fuse", 0, .40),
            box("removed", "fuse", 20, .25),
            {**box("reviewed", "fuse", 70, .25), "review_status": "confirmed"},
        ]
        record = initial_review({}, boxes, "fixture")
        record["final_boxes"] = [box for box in boxes if box["id"] != "removed"]
        review = review_view(record, {})
        self.assertEqual([item["id"] for item in review["queue"]],
                         ["low", "neighbour", "conflict", "overlap", "deferred", "normal"])
        self.assertEqual(review["queue"][1]["reasons"], ["class_conflict", "overlap"])
        self.assertEqual(review["queue"][3]["reasons"], ["overlap"])
        self.assertEqual(review["queue"][4]["reasons"], ["deferred_class_candidate"])
        self.assertEqual(review["progress"], {"reviewed": 2, "remaining": 6, "total": 8})

    def test_learning_uses_trained_revisions_and_compares_holdout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runs = root / "runs"
            write_json(root / "reviews" / "current.json", {"revision": 2})
            write_json(root / "reviews" / "completed.json", {"revision": 1})
            for version, count, used in (("R7", 1, {"current": 1}), ("R8", 2, {"completed": 1})):
                write_json(runs / "review_rounds" / f"{version}.json", {
                    "round": version, "used_review_revisions": used,
                    "instances": {"fuse": count},
                    "holdout": {"development": {"fuse": {"tp": count, "fp": 0, "fn": 2-count}}},
                })
            result = learning_records(root, runs)
        self.assertEqual(result["reviews_waiting"], 1)
        self.assertEqual([row["round"] for row in result["rounds"]], ["R5", "R6", "R7", "R8"])
        last = result["rounds"][-1]
        self.assertEqual(last["reviews_used"], 1)
        self.assertEqual(last["instance_changes"], {"fuse": 1})
        self.assertEqual(last["holdout_changes"], {"development": {"fuse": {"tp": 1, "fp": 0, "fn": -1}}})


class WebUICatalog(unittest.TestCase):
    def test_class_names_are_class_level(self):
        self.assertEqual({key: entry["zh"] for key, entry in catalog().items()}, {
            "circuit_breaker": "断路器", "disconnector": "隔离开关", "transformer": "变压器",
            "generator": "发电机", "earthing_switch": "接地开关", "surge_arrester": "避雷器",
            "fuse": "熔断器", "current_transformer": "电流互感器", "voltage_transformer": "电压互感器",
            "reactor": "电抗器", "capacitor": "电容器", "motor": "电动机", "load_switch": "负荷开关",
            "earth": "接地符号", "resistor": "电阻器", "contactor": "接触器",
            "cable_termination": "电缆终端头", "outgoing_feeder_end": "出线端",
            "unknown": "无法确认",
        })

    def test_registered_page_keeps_its_own_split(self):
        from demo import webui

        with (
            patch.object(webui, "r6_drawings", return_value=[]),
            patch.object(webui, "BASE_MANIFESTS", ()),
            patch.object(webui, "textbook_group", return_value=("synthetic-family", "holdout_internal")),
        ):
            self.assertEqual(webui.source_group("c" * 64, 3), ("synthetic-family", "holdout_internal"))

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
        # Most tests exercise the page without the local R6 snapshot, so the five-class fallback applies.
        self.enterContext(patch.object(webui, "PROFILE", self.root / "missing_profile.json"))
        self.enterContext(patch.object(webui, "R7_PROFILE", self.root / "missing_r7_profile.json"))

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

    def install_r6_profile(self):
        profile = self.root / "device_profile.json"
        classes = [{"id": index, "name": name, "tag": name[:2].upper(), "status": "experimental"}
                   for index, name in enumerate(catalog())]
        write_json(profile, {"weights": "r6.pt", "weights_sha256": "0" * 64, "classes": classes,
                             "model_class_ids": list(range(len(infer.EXPANDED_NAMES))),
                             "detection": {"imgsz": 640, "tile_size": 896}})
        self.enterContext(patch.object(webui, "PROFILE", profile))
        self.enterContext(patch.object(webui, "R7_PROFILE", self.root / "no_local_r7_profile.json"))
        return profile

    def test_r6_is_the_page_default_and_baselines_stay_selectable(self):
        profile = self.install_r6_profile()
        meta = self.client.get("/api/catalog").json()
        self.assertEqual(meta["default_model"], "r6")
        self.assertEqual(list(meta["models"]), ["r6", "baseline", "cli"])
        self.assertIn("实验", meta["models"]["r6"]["label"])
        self.assertTrue(meta["models"]["r6"]["available"])
        self.assertEqual(meta["models"]["baseline"]["classes"], list(infer.EXPANDED_NAMES))

        def r6(args):
            self.assertEqual(args.device_profile, profile)
            self.assertTrue(args.slanted and args.r6_topology)
            return self.recognize(args, infer.DEFAULT_WEIGHTS)

        with patch.object(infer, "infer", side_effect=r6):
            _, job = self.upload()
        self.assertEqual((job["status"], job["model"]), ("done", "r6"))
        with patch.object(infer, "infer", side_effect=self.recognize):
            _, job = self.upload(model="baseline")
        self.assertEqual((job["status"], job["model"]), ("done", "baseline"))

    def test_r7_is_opt_in_and_only_listed_with_its_profile(self):
        self.install_r6_profile()
        self.enterContext(patch.object(webui, "R7_PROFILE", self.root / "missing_r7.json"))
        self.assertNotIn("r7", self.client.get("/api/catalog").json()["models"])
        response = self.client.post("/api/upload", data={"model": "r7"},
                                    files={"file": ("fixture.png", self.png.read_bytes())})
        self.assertEqual(response.status_code, 409)
        profile = self.root / "r7_profile.json"
        classes = [{"id": index, "name": name, "tag": name[:2].upper(), "status": "experimental"}
                   for index, name in enumerate(catalog())]
        write_json(profile, {"weights": "r7.pt", "weights_sha256": "0" * 64, "classes": classes,
                             "model_class_ids": list(range(len(infer.EXPANDED_NAMES))),
                             "detection": {"imgsz": 640, "tile_size": 896}})
        self.enterContext(patch.object(webui, "R7_PROFILE", profile))
        meta = self.client.get("/api/catalog").json()
        self.assertEqual(meta["default_model"], "r6")
        self.assertEqual(list(meta["models"]), ["r6", "r7", "baseline", "cli"])
        self.assertIn("实验", meta["models"]["r7"]["label"])

        def r7(args):
            self.assertEqual(args.device_profile, profile)
            self.assertTrue(args.slanted and args.r6_topology)
            return self.recognize(args, infer.DEFAULT_WEIGHTS)

        with patch.object(infer, "infer", side_effect=r7):
            _, job = self.upload(model="r7")
        self.assertEqual((job["status"], job["model"]), ("done", "r7"))

    def test_page_falls_back_to_the_five_class_baseline_without_r6(self):
        meta = self.client.get("/api/catalog").json()
        self.assertEqual(meta["default_model"], "baseline")
        self.assertFalse(meta["models"]["r6"]["available"])

    def test_cli_default_weights_are_unchanged(self):
        self.assertEqual(infer.DEFAULT_WEIGHTS, Path("runs/baseline/weights/best.pt"))

    def test_three_class_cli_checkpoint_can_be_selected(self):
        with patch.object(infer, "infer", side_effect=lambda args: self.recognize(args, infer.DEFAULT_WEIGHTS)):
            _, job = self.upload(model="cli")
        self.assertEqual((job["status"], job["model"]), ("done", "cli"))

    def test_batch_confirm_is_revision_checked_and_saves_all_matching_actions(self):
        with patch.object(infer, "infer", side_effect=self.recognize):
            path, _ = self.upload()
        url = path + "/batch-confirm"
        request = {"revision": 0, "class": "disconnector", "min_confidence": .57,
                   "actions": [{"kind": "delete", "id": "d1"}]}
        response = self.client.post(url, json=request)
        self.assertEqual(response.status_code, 200, response.text)
        saved = response.json()
        self.assertEqual(saved["confirmed_ids"], ["d2"])
        self.assertEqual(saved["review"]["progress"], {"reviewed": 2, "remaining": 1, "total": 3})
        self.assertEqual([entry["id"] for entry in saved["review"]["queue"]], ["d3"])
        self.assertEqual([a["model"] for a in saved["review"]["actions"]], ["baseline", "baseline"])
        self.assertEqual(self.client.post(url, json=request).status_code, 409)
        no_match = self.client.post(url, json={"revision": 1, "class": "disconnector", "min_confidence": .9})
        self.assertEqual(no_match.json()["confirmed_ids"], [])
        self.assertEqual(no_match.json()["review"]["revision"], 1)

    def test_package_exports_saved_review_and_stats(self):
        self.assertEqual(self.client.post("/api/exports").status_code, 409)
        with patch.object(infer, "infer", side_effect=self.recognize):
            path, _ = self.upload()
        saved = self.client.put(path + "/review", json={"revision": 0, "actions": [
            {"kind": "confirm", "id": "d1"},
            {"kind": "change_class", "id": "d2", "class": "motor"},
            {"kind": "delete", "id": "d2"},
            {"kind": "undo"},
            {"kind": "add", "id": "manual", "class": "unknown", "bbox_px": [0, 0, 10, 10]},
            {"kind": "confirm", "id": "d3"},
        ]})
        self.assertEqual(saved.status_code, 200)
        reply = self.client.post("/api/exports")
        self.assertEqual(reply.status_code, 201, reply.text)
        result = reply.json()
        self.assertEqual(result["drawings"], 1)
        self.assertEqual(result["by_class"]["motor"]["change_class"], 1)
        self.assertEqual(result["by_class"]["motor"]["delete"], 1)
        self.assertEqual(result["by_class"]["unknown"]["add"], 1)
        with ZipFile(result["path"]) as package:
            drawing, = json.loads(package.read("manifest.json"))["drawings"]
            record = json.loads(package.read(drawing["review"]))
            self.assertEqual(record["source"]["sha256"], drawing["source_sha256"])
            self.assertEqual(record["source"]["source_group"], drawing["family"])
            self.assertEqual(record["model"], "baseline")
            self.assertEqual(len(record["actions"]), 6)
            self.assertTrue(all(action["timestamp"] for action in record["actions"]))
            self.assertEqual(package.read(drawing["image"]), self.png.read_bytes())
            self.assertEqual(package.read(drawing["labels"]).decode(), self.client.get(path + "/files/labels.txt").text)
            self.assertEqual(json.loads(package.read("stats.json"))["by_class"], result["by_class"])
        self.assertEqual(self.client.get("/api/learning-records").json()["reviews_waiting"], 1)

        self.assertEqual(result["skipped"], [])

    def test_export_skips_and_reports_malformed_record(self):
        with patch.object(infer, "infer", side_effect=self.recognize):
            good, _ = self.upload()
            self.png = self.root / "second.png"
            save_png(self.png, np.zeros((100, 120, 3), dtype=np.uint8))
            bad, _ = self.upload()
        for path in (good, bad):
            self.assertEqual(self.client.put(path + "/review", json={"revision": 0, "actions": []}).status_code, 200)
        reviews = sorted((self.root / "storage" / "reviews").glob("*.json"))
        self.assertEqual(len(reviews), 2)
        damaged = read_json(reviews[1])
        damaged["actions"] = [{"kind": "undo"}, {"kind": "delete", "id": "missing"}]
        write_json(reviews[1], damaged)
        reply = self.client.post("/api/exports")
        self.assertEqual(reply.status_code, 201, reply.text)
        result = reply.json()
        self.assertEqual(result["drawings"], 1)
        self.assertEqual([item["review"] for item in result["skipped"]], [reviews[1].stem])
        self.assertIn("Malformed review record", result["skipped"][0]["reason"])
        with ZipFile(result["path"]) as package:
            self.assertEqual(json.loads(package.read("stats.json"))["skipped"], result["skipped"])
        damaged["actions"] = [{"kind": "confirm", "id": "missing"}]
        write_json(reviews[1], damaged)
        reviews[0].unlink()
        reply = self.client.post("/api/exports")
        self.assertEqual(reply.status_code, 409, reply.text)

    def test_missing_seal_registry_fails_closed_for_upload_export_and_import(self):
        with patch.object(infer, "infer", side_effect=self.recognize):
            path, _ = self.upload()
        self.assertEqual(self.client.put(path + "/review", json={"revision": 0, "actions": [{"kind": "confirm", "id": key} for key in ("d1", "d2", "d3")]}).status_code, 200)
        package = Path(self.client.post("/api/exports").json()["path"])
        jobs = len(list((self.root / "storage" / "jobs").iterdir()))
        for registry in ([], [{"drawing_id": "other", "sha256": "c" * 64}],
                         [{"drawing_id": "external_test", "sha256": ""}], FileNotFoundError("manifest")):
            mocked = {"side_effect": registry} if isinstance(registry, Exception) else {"return_value": registry}
            with self.subTest(registry=registry), patch.object(infer, "rows", **mocked):
                response = self.client.post("/api/upload", files={"file": ("fixture.png", self.png.read_bytes())})
                self.assertEqual(response.status_code, 403, response.text)
                self.assertIn("封存测试集登记", response.json()["detail"])
                self.assertEqual(self.client.post("/api/exports").status_code, 409)
                with self.assertRaisesRegex(ValueError, "sealed test registry is unavailable"):
                    inspect(package)
        self.assertEqual(len(list((self.root / "storage" / "jobs").iterdir())), jobs)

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

    def test_drawings_sealed_pending_role_are_refused_before_job_creation(self):
        digest = infer.sha256(self.png)
        registry = [{"drawing_id": "external_test", "sha256": "a" * 64, "source": ""},
                    {"drawing_id": "sealed_fixture", "split": "sealed", "sha256": digest, "source": ""}]
        with patch.object(infer, "rows", return_value=registry), patch.object(infer, "infer") as recognize:
            response = self.client.post("/api/upload", files={"file": ("renamed.png", self.png.read_bytes())})
        self.assertEqual(response.status_code, 403)
        self.assertIn("等待用户确认", response.json()["detail"])
        self.assertFalse((self.root / "storage" / "jobs").exists())
        recognize.assert_not_called()
        broken = [registry[0], {"drawing_id": "sealed_fixture", "split": "sealed", "sha256": "", "source": ""}]
        with patch.object(infer, "rows", return_value=broken):
            response = self.client.post("/api/upload", files={"file": ("fixture.png", self.png.read_bytes())})
        self.assertEqual(response.status_code, 403)
        self.assertIn("封存测试集登记", response.json()["detail"])

    def test_sealed_role_refusals_name_the_role(self):
        digest = infer.sha256(self.png)
        expected = {"external_val": "外部验证集", "test_b": "Test-B", "test_s2": "Test-S2"}
        for role, text in expected.items():
            registry = [{"drawing_id": "external_test", "sha256": "a" * 64, "source": ""},
                        {"drawing_id": "sealed_fixture", "split": "sealed", "annotation": role,
                         "sha256": digest, "source": ""}]
            with patch.object(infer, "rows", return_value=registry), patch.object(infer, "infer") as recognize:
                response = self.client.post("/api/upload", files={"file": ("renamed.png", self.png.read_bytes())})
            self.assertEqual(response.status_code, 403)
            self.assertIn(text, response.json()["detail"])
            recognize.assert_not_called()
            with patch.object(infer, "rows", return_value=registry):
                self.assertEqual(pending_sealed_digests(), {digest: infer.SEALED_ROLE_MESSAGES[role]})

    def test_import_refuses_drawings_sealed_pending_role(self):
        with patch.object(infer, "infer", side_effect=self.recognize):
            path, _ = self.upload()
        self.assertEqual(self.client.put(path + "/review", json={"revision": 0, "actions": [
            {"kind": "confirm", "id": key} for key in ("d1", "d2", "d3")]}).status_code, 200)
        package = Path(self.client.post("/api/exports").json()["path"])
        digest = infer.sha256(self.png)
        registry = self.root / "registry"
        write_json(registry / "registry.json", {"class_names": class_names(), "drawings": []})
        with patch("demo.review_intake.pending_sealed_digests", return_value=frozenset({digest})), \
                patch("demo.webui_package.pending_sealed_digests", return_value=frozenset({digest})):
            result, = inspect(package, root=registry, archive=self.root / "archive")[0]
            self.assertEqual(result["state"], "refused")
            self.assertIn("sealed pending role confirmation", result["reasons"][0])
            self.assertEqual(self.client.post("/api/exports").status_code, 409)

    def test_whole_drawing_check_needs_every_box_and_ends_with_an_edit(self):
        with patch.object(infer, "infer", side_effect=self.recognize):
            path, _ = self.upload()
        approval = path + "/review/human-approval"
        headers = {"origin": "http://127.0.0.1", "sec-fetch-site": "same-origin"}
        approve = {"revision": 0, "actions": [{"kind": "approve"}]}
        self.assertEqual(self.client.put(approval, json=approve).status_code, 403)
        self.assertEqual(self.client.put(path + "/review", json=approve).status_code, 422)
        early = self.client.put(approval, json=approve, headers=headers)
        self.assertEqual(early.status_code, 422)
        checked = self.client.put(path + "/review", json={"revision": 0, "actions": [
            *({"kind": "confirm", "id": key} for key in ("d1", "d2", "d3")), {"kind": "ai_check"}]})
        self.assertEqual(checked.json()["review_state"], "ai_checked")
        self.assertEqual(self.client.post("/api/exports").json()["complete_drawings"], 0)
        done = self.client.put(approval, json={**approve, "revision": 1}, headers=headers)
        self.assertEqual(done.json()["review_state"], "human_approved")
        self.assertEqual(self.client.post("/api/exports").json()["complete_drawings"], 1)
        edited = self.client.put(path + "/review", json={"revision": 2, "actions": [{"kind": "delete", "id": "d3"}]})
        self.assertEqual(edited.json()["review_state"], "unreviewed")
        undo = {"revision": 3, "actions": [{"kind": "undo"}]}
        self.assertEqual(self.client.put(path + "/review", json=undo).status_code, 422)
        undone = self.client.put(approval, json=undo, headers=headers)
        self.assertEqual(undone.json()["review_state"], "human_approved")

    def test_task_brings_existing_labels_and_queues_only_new_model_boxes(self):
        task = {"drawing_id": "known", "priority": 1, "classes": ["fuse"], "reason": "fixture", "family": "f",
                "role": "train", "labels": [("circuit_breaker", 5, 5, 15, 20), ("fuse", 60, 60, 70, 80)],
                "image": str(self.png), "image_sha256": infer.sha256(self.png)}
        with patch("demo.webui.review_tasks", return_value=[task]), \
                patch.object(infer, "infer", side_effect=self.recognize):
            self.assertEqual(self.client.get("/api/tasks").json()[0]["status"], "unreviewed")
            job = "/api/jobs/" + self.client.post("/api/tasks/known").json()["id"]
            cutoff = time.monotonic() + 5
            while time.monotonic() < cutoff and self.client.get(job).json()["status"] != "done":
                time.sleep(.02)
            review = self.client.get(job + "/analysis").json()["review"]
            self.assertEqual([box["id"] for box in review["final_boxes"]], ["label-1", "label-2", "d2", "d3"])
            self.assertEqual({item["id"] for item in review["queue"]}, {"d2", "d3"})
            self.client.put(job + "/review", json={"revision": 0, "actions": [
                {"kind": "delete", "id": "d2"}, {"kind": "confirm", "id": "d3"}, {"kind": "ai_check"}]})
            self.assertEqual(self.client.get("/api/tasks").json()[0]["status"], "ai_checked")

    def test_model_comparison_pairs_boxes_of_the_same_class(self):
        def box(name, x, confidence=.9):
            return {"id": f"{name}{x}", "class": name, "bbox_px": [x, 0, x + 10, 10], "confidence": confidence}

        result = webui.pair_models([box("fuse", 0), box("fuse", 50)], [box("fuse", 1), box("motor", 50)])
        self.assertEqual(result["both"], 1)
        self.assertEqual([b["id"] for b in result["only_base"]], ["fuse50"])
        self.assertEqual([b["id"] for b in result["only_other"]], ["motor50"])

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
