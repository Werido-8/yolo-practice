import json
import tempfile
import unittest
from hashlib import sha256 as digest_of
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from demo import r8_data, review_intake
from demo.dataset import save_png, sha256
from demo.r6_data import yolo_text
from demo.r7_data import class_names
from demo.webui_review import OPUS_APPROVED, OPUS_REVIEW_NOTE, apply_actions, initial_review, read_json, write_json

NAMES = [*class_names(), "unknown"]


def drawing_image(seed, shift=0, thickness=2):
    """A line drawing with enough distinct corners for figure matching."""
    rng = np.random.default_rng(seed)
    image = np.full((600, 800, 3), 255, np.uint8)
    for _ in range(90):
        x, y = rng.integers(20, 700), rng.integers(20, 520)
        w, h = rng.integers(8, 60, 2)
        point = (int(x) + shift, int(y))
        if rng.random() < .5:
            cv2.rectangle(image, point, (int(x + w) + shift, int(y + h)), (0, 0, 0), thickness)
        else:
            cv2.line(image, point, (int(x + w) + shift, int(y - h)), (0, 0, 0), thickness)
    return image


class ReviewIntake(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.paths = {"root": self.root / "r8", "archive": self.root / "archive", "cache": self.root / "features"}
        for name, value in (("sealed_digest", "a" * 64), ("pending_sealed_digests", {"b" * 64: "sealed as Test-B"})):
            self.enterContext(patch.object(review_intake, name, return_value=value))
        self.registry([self.registered("train_a", 1, "family_a", "train"),
                       self.registered("test_a", 2, "family_t", "evaluation")])

    def registered(self, key, seed, family, role, boxes=((0, 10, 10, 40, 40),)):
        path = self.root / f"{key}.png"
        image = drawing_image(seed)
        save_png(path, image)
        return {"drawing_id": key, "family": family, "document": f"file:{key}", "page": "1",
                "source_sha256": sha256(path), "image": path.as_posix(), "width": 800, "height": 600,
                "boxes": None if boxes is None else [list(b) for b in boxes], "label_round": "r7",
                "exhaustive": "all_enabled", "role": role, "duplicate_of": None, "image_sha256": sha256(path),
                "page_hash": r8_data.page_hash(image), "pixels_sha256": r8_data.pixel_digest(image), "open_label_issues": []}

    def registry(self, drawings):
        write_json(self.paths["root"] / "registry.json", {"class_names": class_names(), "drawings": drawings})

    def package(self, image, *, key="review1", source=None, actions=None, name="pkg.zip", edit=None, legacy=False):
        # Another compression level gives other bytes for the same pixels, as the Web UI re-encoding does.
        success, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        self.assertTrue(success)
        data = encoded.tobytes()
        predictions = [
            {"id": "d1", "class": "fuse", "class_id": 6, "bbox_px": [100, 100, 130, 160], "confidence": .8},
            {"id": "d2", "class": "reactor", "class_id": 11, "bbox_px": [300, 200, 340, 240], "confidence": .4}]
        origin = {"sha256": digest_of(data).hexdigest(), "page": 1, "width_px": 800, "height_px": 600,
                  "source_name": "某厂 手册", **(source or {})}
        if actions is None:
            actions = [{"kind": "confirm", "id": "d1"}, {"kind": "confirm", "id": "d2"}, {"kind": "approve"}]
        record = apply_actions(initial_review(origin, predictions, "job"), actions, NAMES, human=True, opus=True)
        record.update(model="r7", weights_sha256="c" * 64)
        boxes = [(NAMES.index(b["class"]), *b["bbox_px"]) for b in record["final_boxes"]]
        labels = yolo_text(boxes, 800, 600).encode("ascii")
        row = {"drawing_id": key, "image": f"images/{key}.png", "labels": f"labels/{key}.txt",
               "review": f"reviews/{key}.json", "review_revision": record["revision"], "page": 1,
               "source_sha256": origin["sha256"], "width": 800, "height": 600, "dataset_role": None,
               "image_sha256": digest_of(data).hexdigest(), "labels_sha256": digest_of(labels).hexdigest()}
        if legacy:
            row["page_complete"] = record["page_complete"] = record.pop("review_state") == "human_approved"
            for action in record["actions"]:
                if action["kind"] == "approve":
                    action["kind"] = "complete"
        else:
            row["review_state"] = record["review_state"]
        files = {"record": record, "row": row, "labels": labels}
        if edit:
            edit(files)
        path = self.root / name
        with ZipFile(path, "w") as package:
            package.writestr("manifest.json", json.dumps(
                {"package_version": 2 if legacy else 3, "training_names": NAMES, "drawings": [files["row"]]}))
            package.writestr(row["image"], data)
            package.writestr(row["labels"], files["labels"])
            package.writestr(row["review"], json.dumps(files["record"]))
        return path

    def check(self, *args, **kwargs):
        result, = review_intake.inspect(self.package(*args, **kwargs), **self.paths)[0]
        return result

    def test_complete_new_drawing_is_archived_once(self):
        path = self.package(drawing_image(3))
        report = review_intake.store(path, **self.paths)
        self.assertEqual(report["states"], {"accepted": 1})
        saved = read_json(next((self.paths["archive"] / "accepted").glob("*/drawing.json")))
        self.assertEqual((saved["role"], saved["family"], len(saved["boxes"])), ("train", "user:某厂_手册", 2))
        self.assertTrue(review_intake.store(path, **self.paths)["already_imported"])
        merged = r8_data.merged_drawings(self.paths["root"], self.paths["archive"])
        self.assertEqual(len(merged), 3)

    def test_incomplete_reviews_are_held(self):
        cases = {
            "人工审核通过": {"actions": [{"kind": "confirm", "id": "d1"}, {"kind": "confirm", "id": "d2"}]},
            "没有核对": {"actions": [{"kind": "confirm", "id": "d1"}]},
            "图纸来源": {"source": {"source_name": " "}},
        }
        for text, options in cases.items():
            with self.subTest(text):
                result = self.check(drawing_image(3), **options)
                self.assertEqual(result["state"], "held")
                self.assertIn(text, "".join(result["reasons"]))

    def test_legacy_completion_needs_matching_history(self):
        self.assertEqual(self.check(drawing_image(3), legacy=True)["state"], "accepted")
        self.assertEqual(self.check(drawing_image(3), legacy=True, actions=[],
                                    edit=lambda f: f["record"].update(page_complete=True))["state"], "held")

    def test_ai_reviews_wait_for_approval_even_if_manifest_claims_approval(self):
        actions = [{"kind": "confirm", "id": "d1"}, {"kind": "confirm", "id": "d2"}, {"kind": "ai_check"}]
        for seed in (2, 3):
            with self.subTest(seed=seed):
                path = self.package(drawing_image(seed), actions=actions,
                                    edit=lambda f: f["row"].update(review_state="human_approved"))
                report = review_intake.store(path, **self.paths)
                self.assertEqual(report["states"], {"held": 1})
                self.assertEqual(report["drawings"][0]["review_state"], "ai_checked")
        self.assertFalse((self.paths["archive"] / "accepted").exists())
        self.assertFalse((self.paths["archive"] / "evaluation_corrections").exists())

    def test_build_uses_only_approved_archived_reviews(self):
        review_intake.store(self.package(drawing_image(3)), **self.paths)
        path, = (self.paths["archive"] / "accepted").glob("*/drawing.json")
        saved = read_json(path)
        write_json(path, {**saved, "review_state": "ai_checked"})
        built = r8_data.build_dataset(self.root / "built", self.paths["root"], self.paths["archive"])
        self.assertEqual({d["drawing_id"] for d in read_json(built / "manifest.json")["drawings"]},
                         {"test_a", "train_a"})

    def test_reprint_of_a_test_drawing_never_trains(self):
        result = self.check(drawing_image(2, shift=15, thickness=3))
        self.assertEqual((result["state"], result["match"]["drawing_id"]), ("evaluation", "test_a"))
        report = review_intake.store(self.root / "pkg.zip", **self.paths)
        self.assertEqual(report["states"], {"evaluation": 1})
        self.assertFalse((self.paths["archive"] / "accepted").exists())
        self.assertTrue((self.paths["archive"] / "evaluation_corrections" / "test_a" / "drawing.json").is_file())
        test_drawing = self.registered("test_a", 2, "family_t", "evaluation")
        # A different print of the figure cannot replace the answers of the registered image.
        self.assertEqual(r8_data.adopt_corrections([test_drawing], self.paths["archive"]), set())

    def test_complete_correction_of_the_same_test_image_can_be_adopted(self):
        for complete, adopted in ((False, set()), (True, {"test_a"})):
            actions = [{"kind": "confirm", "id": "d1"}, {"kind": "confirm", "id": "d2"}]
            path = self.package(drawing_image(2), name=f"{complete}.zip",
                                actions=actions + [{"kind": "approve"}] * complete,
                                edit=lambda f: f["row"].update(review_revision=1 + complete))
            self.assertEqual(review_intake.store(path, **self.paths)["states"],
                             {"evaluation" if complete else "held": 1})
            drawing = self.registered("test_a", 2, "family_t", "evaluation")
            self.assertEqual(r8_data.adopt_corrections([drawing], self.paths["archive"]), adopted)
        self.assertEqual(len(drawing["boxes"]), 2)

    def test_reprint_of_a_labelled_training_drawing_is_not_counted_twice(self):
        self.assertEqual(self.check(drawing_image(1, shift=15, thickness=3))["state"], "duplicate")

    def test_same_image_replaces_its_labels_and_newer_revisions_win(self):
        first = self.package(drawing_image(1), name="one.zip")
        self.assertEqual(review_intake.store(first, **self.paths)["states"], {"accepted": 1})
        self.assertEqual(len(r8_data.merged_drawings(self.paths["root"], self.paths["archive"])[1]["boxes"]), 2)
        newer = self.package(drawing_image(1), name="two.zip", actions=[
            {"kind": "confirm", "id": "d1"}, {"kind": "delete", "id": "d2"}, {"kind": "approve"}],
            edit=lambda f: f["row"].update(review_revision=2))
        self.assertEqual(review_intake.store(newer, **self.paths)["states"], {"accepted": 1})
        older = self.package(drawing_image(1), name="three.zip", source={"note": "re-export"})
        self.assertEqual(review_intake.store(older, **self.paths)["states"], {"duplicate": 1})
        drawing = r8_data.merged_drawings(self.paths["root"], self.paths["archive"])[1]
        self.assertEqual((drawing["drawing_id"], len(drawing["boxes"])), ("train_a", 1))
        self.assertEqual(len(list((self.paths["archive"] / "superseded").iterdir())), 1)

    def test_unknown_boxes_become_ignored_regions(self):
        result = self.check(drawing_image(3), actions=[
            {"kind": "confirm", "id": "d1"}, {"kind": "change_class", "id": "d2", "class": "unknown"},
            {"kind": "approve"}])
        self.assertEqual(result["state"], "accepted")
        self.assertEqual((len(result["drawing"]["boxes"]), result["drawing"]["ignored"]), (1, [[300, 200, 340, 240]]))

    def test_opus_review_crops_training_pixels_outside_ignored_regions(self):
        image = drawing_image(3)
        image[200:240, 300:340] = (0, 0, 255)
        actions = [{"kind": "confirm", "id": "d1"}, {"kind": "change_class", "id": "d2", "class": "unknown"},
                   {"kind": "opus_approve"}]
        report = review_intake.store(self.package(image, actions=actions), **self.paths)
        drawing, = report["drawings"]
        self.assertEqual(drawing["review_state"], OPUS_APPROVED)
        built = r8_data.build_dataset(self.root / "built", self.paths["root"], self.paths["archive"])
        manifest = read_json(built / "manifest.json")
        self.assertEqual(manifest["review_note"], OPUS_REVIEW_NOTE)
        tiles = [t for t in manifest["training_tiles"] if t["drawing_id"] == drawing["drawing_id"]]
        self.assertTrue(tiles)
        for tile in tiles:
            x0, y0, x1, y1 = tile["window_px"]
            self.assertTrue(x1 <= 300 or x0 >= 340 or y1 <= 200 or y0 >= 240)
            raster = cv2.imread(str(built / tile["image"]))
            np.testing.assert_array_equal(raster, image[y0:y1, x0:x1])
            labels = (built / tile["labels"]).read_text().splitlines()
            self.assertEqual(len(labels), 1)
            self.assertEqual(int(labels[0].split()[0]), NAMES.index("fuse"))

    def test_review_tied_left_coordinates_replay_in_either_label_order(self):
        actions = [{"kind": "resize", "id": "d1", "bbox_px": [388, 79, 400, 100]},
                   {"kind": "change_class", "id": "d2", "class": "fuse"},
                   {"kind": "resize", "id": "d2", "bbox_px": [388, 138, 399, 153]},
                   {"kind": "opus_approve"}]
        self.assertEqual(self.check(drawing_image(3), actions=actions)["state"], "accepted")

    def test_training_proposal_requires_replayed_approval_and_carries_unknown(self):
        d = r8_data.load_registry(self.paths["root"], self.paths["archive"])["drawings"][0]
        self.assertEqual(d["drawing_id"], "train_a")
        path = self.root / "proposal.json"
        write_json(path.with_name("v1.json"), d)
        labels = path.with_name("v1.txt")
        labels.write_text(yolo_text(d["boxes"], d["width"], d["height"]), encoding="ascii")
        seeds = [{"id": "old", "class": NAMES[0], "class_id": 0, "bbox_px": d["boxes"][0][1:],
                  "confidence": None}]
        record = initial_review({"sha256": d["image_sha256"], "width_px": d["width"],
                                 "height_px": d["height"]}, seeds, None)
        record.update(drawing_id=d["drawing_id"], role="train", base_labels_sha256=sha256(labels))
        draft = apply_actions(record, [{"kind": "add", "id": "unknown", "class": "unknown",
                                        "bbox_px": [80, 50, 110, 85]}, {"kind": "ai_check"}], NAMES)
        for rejected in (draft, {**draft, "review_state": OPUS_APPROVED}):
            write_json(path, rejected)
            with self.assertRaises(ValueError):
                r8_data.adopt_training_proposal(path, self.paths["root"], self.paths["archive"])
        approved = apply_actions(draft, [{"kind": "opus_approve"}], NAMES, opus=True)
        write_json(path, approved)
        target = r8_data.adopt_training_proposal(path, self.paths["root"], self.paths["archive"])
        self.assertEqual(target, r8_data.adopt_training_proposal(path, self.paths["root"], self.paths["archive"]))
        self.assertEqual({k: read_json(target)[k] for k in ("role", "review_state", "boxes", "ignored")},
                         {"role": "train", "review_state": OPUS_APPROVED, "boxes": d["boxes"],
                          "ignored": [[80, 50, 110, 85]]})
        self.assertEqual(review_intake.readiness(self.paths["root"], self.paths["archive"])["new_drawings"], 0)

    def test_selection_candidate_stays_out_of_training_through_adoption_and_intake(self):
        candidate = self.registered("reserve", 5, "reserve_family", "candidate_selection", boxes=None)
        self.registry([candidate])
        root, archive = self.paths["root"], self.paths["archive"]
        source = {"drawing_id": "reserve", "source_group": candidate["family"],
                  "sha256": candidate["image_sha256"], "split": "candidate_selection",
                  "width_px": 800, "height_px": 600}
        proposal = apply_actions(initial_review(source, [], "job"), [
            {"kind": "add", "id": "fuse", "class": "fuse", "bbox_px": [100, 100, 140, 140]},
            {"kind": "add", "id": "unknown", "class": "unknown", "bbox_px": [250, 50, 450, 250]},
            {"kind": "opus_approve"},
        ], NAMES, opus=True)
        proposal.update(drawing_id="reserve", role="candidate_selection",
                        source_sha256=candidate["source_sha256"], image_sha256=candidate["image_sha256"])
        path = self.root / "candidate.json"
        write_json(path, {**proposal, "source": {**source, "split": "train_candidate"}})
        with self.assertRaises(ValueError):
            r8_data.adopt_candidate_proposals([path], root, archive)
        write_json(path, proposal)
        target, = r8_data.adopt_candidate_proposals([path], root, archive)
        result = self.check(drawing_image(5), source={"split": "train_candidate"})
        self.assertEqual((result["state"], result["drawing"]["role"]), ("accepted", "candidate_selection"))
        built = r8_data.build_dataset(self.root / "built", root, archive)
        manifest = read_json(built / "manifest.json")
        row, = manifest["drawings"]
        self.assertEqual((row["role"], row["split"], manifest["training_tiles"]),
                         ("candidate_selection", "candidate_selection", []))
        raster = cv2.imread(str(built / row["image"]))
        self.assertTrue(np.all(raster[50:250, 250:450] == 255))
        self.assertEqual(sha256(built / row["image"]), row["image_sha256"])
        write_json(target, {**read_json(target), "role": "train"})
        with self.assertRaisesRegex(ValueError, "role of a selection candidate"):
            r8_data.merged_drawings(root, archive)

    def test_opus_status_replays_then_can_be_human_approved(self):
        record = initial_review({}, [], "job")
        with self.assertRaises(ValueError):
            apply_actions(record, [{"kind": "opus_approve"}], NAMES)
        reviewed = apply_actions(record, [{"kind": "opus_approve"}], NAMES, opus=True)
        self.assertEqual(reviewed["review_state"], OPUS_APPROVED)
        approved = apply_actions(reviewed, [{"kind": "approve"}], NAMES, human=True)
        self.assertEqual(approved["review_state"], "human_approved")

    def test_intake_skips_excluded_source_before_reading_image_or_labels(self):
        path = self.package(drawing_image(3), source={"path": "material_gemini/05_private/source.png"})
        read_member = review_intake.member
        with patch.object(review_intake, "member", wraps=read_member) as read:
            result, = review_intake.inspect(path, **self.paths)[0]
        self.assertEqual(result["state"], "refused")
        self.assertEqual([call.args[1] for call in read.call_args_list], ["manifest.json", "reviews/review1.json"])

    def test_altered_or_inconsistent_content_is_not_accepted(self):
        def wrong_digest(files):
            files["row"]["labels_sha256"] = "0" * 64

        def moved_box(files):
            files["record"]["final_boxes"][0]["bbox_px"] = [1, 1, 50, 50]

        def no_model(files):
            files["record"]["weights_sha256"] = None

        for state, edit in (("refused", wrong_digest), ("held", moved_box), ("held", no_model)):
            with self.subTest(edit.__name__):
                self.assertEqual(self.check(drawing_image(3), edit=edit)["state"], state)

    def test_label_geometry_problems_are_reported(self):
        box = ("fuse", 10, 10, 40, 40)
        self.assertEqual(review_intake.label_problems([box, ("reactor", 100, 100, 140, 140)], 200, 200), [])
        self.assertIn("重复", review_intake.label_problems([box, box], 200, 200)[0])
        self.assertIn("两个类别", review_intake.label_problems([box, ("reactor", 10, 10, 40, 41)], 200, 200)[0])
        self.assertIn("小于", review_intake.label_problems([("fuse", 10, 10, 13, 40)], 200, 200)[0])
        self.assertIn("超出", review_intake.label_problems([("fuse", 190, 10, 230, 40)], 200, 200)[0])

    def test_sealed_drawing_and_unsafe_path_are_refused(self):
        sealed = self.check(drawing_image(3), edit=lambda f: f["row"].update(source_sha256="b" * 64))
        self.assertEqual(sealed["state"], "refused")
        with self.assertRaises(review_intake.PackageError):
            self.check(drawing_image(3), edit=lambda f: f["row"].update(labels="../outside.txt"))

    def test_test_family_name_keeps_new_drawings_out_of_training(self):
        self.registry([self.registered("test_a", 2, "user:某厂_手册", "evaluation")])
        self.assertEqual(self.check(drawing_image(3))["state"], "evaluation")

    def test_readiness_lists_unmet_conditions(self):
        review_intake.store(self.package(drawing_image(3)), **self.paths)
        result = review_intake.readiness(self.paths["root"], self.paths["archive"])
        self.assertFalse(result["ready"])
        self.assertEqual((result["new_drawings"], result["new_boxes"]), (1, {"fuse": 1, "reactor": 1}))


if __name__ == "__main__":
    unittest.main()
