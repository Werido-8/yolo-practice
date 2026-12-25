import unittest

import numpy as np
import torch
from ultralytics.data.augment import RandomFlip
from ultralytics.utils.instance import Instances

from demo.r8_training import quarter_turn, ultralytics_trainer


class R8CheckpointTest(unittest.TestCase):
    def test_optimizer_state_keeps_full_precision(self):
        state = {"state": {0: {"exp_avg_sq": torch.tensor([1e-12])}}}
        saved = ultralytics_trainer.convert_optimizer_state_dict_to_fp16(state)["state"][0]["exp_avg_sq"]
        self.assertEqual(saved.dtype, torch.float32)
        self.assertGreater(saved.item(), 0)


class R8AugmentationTest(unittest.TestCase):
    def test_combined_flips_and_each_rotation_track_pixels_and_classes(self):
        for horizontal in (False, True):
            for vertical in (False, True):
                for turns in range(4):
                    with self.subTest(horizontal=horizontal, vertical=vertical, turns=turns):
                        image = np.zeros((8, 12, 3), dtype=np.uint8)
                        image[1:4, 2:5] = 100
                        image[4:7, 7:11] = 200
                        instances = Instances(np.array([[2, 1, 5, 4], [7, 4, 11, 7]], dtype=np.float32),
                                              segments=np.empty((0, 0, 2)), bbox_format="xyxy",
                                              normalized=False)
                        instances.normalize(12, 8)
                        labels = {"img": image, "instances": instances, "cls": np.array([[1], [2]])}
                        labels = RandomFlip(p=float(horizontal), direction="horizontal")(labels)
                        labels = RandomFlip(p=float(vertical), direction="vertical")(labels)
                        labels = quarter_turn(labels, turns)
                        height, width = labels["img"].shape[:2]
                        labels["instances"].convert_bbox("xyxy")
                        labels["instances"].denormalize(width, height)
                        expected = []
                        for color in (100, 200):
                            y, x = np.where(labels["img"][:, :, 0] == color)
                            expected.append((x.min(), y.min(), x.max() + 1, y.max() + 1))
                        np.testing.assert_allclose(labels["instances"].bboxes, expected, atol=1e-5)
                        np.testing.assert_array_equal(labels["cls"], [[1], [2]])
