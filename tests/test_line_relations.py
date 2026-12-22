import unittest

import cv2
import torch

from demo.geometry import topology
from demo.relation_data import synthetic_example
from test_geometry import drawing


def confident_join(batch):
    return torch.full((len(batch), 1), 10.0)


def confident_disconnect(batch):
    return torch.full((len(batch), 1), -10.0)


class LineRelationsTest(unittest.TestCase):
    def test_unmarked_crossing_never_merges_even_with_positive_model(self):
        _, image, devices, _ = synthetic_example("unmarked", "orthogonal_local", 2000)
        data = topology(image, devices, relation_model=confident_join)
        self.assertEqual(len(data["nets"]), 2)
        relation, = data["line_relations"]
        self.assertEqual(relation["predicted_relation"], "uncertain")
        self.assertIsNone(relation["connected_probability"])

    def test_explicit_gap_cannot_merge_even_with_positive_model(self):
        image = drawing(((10, 42), (140, 42)), ((80, 10), (80, 38)),
                        ((80, 46), (80, 120)))
        gated = topology(image, [], relation_model=confident_join)
        self.assertEqual(len(gated["nets"]), 3)
        relation, = gated["line_relations"]
        self.assertEqual(relation["kind"], "interrupted_crossing")
        self.assertEqual(relation["predicted_relation"], "uncertain")
        safe = topology(image, [], relation_model=confident_disconnect)
        self.assertEqual(safe["line_relations"][0]["predicted_relation"], "disconnected")

    def test_subthreshold_short_lead_has_ink_and_trunk(self):
        image = drawing(((10, 42), (140, 42)), ((80, 42), (80, 49)))
        self.assertEqual(len(topology(image, [])["lines"]), 1)
        data = topology(image, [], relation_model=confident_join)
        relation, = data["line_relations"]
        self.assertEqual(relation["short_line_ids"], ["s1"])
        self.assertEqual(relation["geometry_relation"], "uncertain")
        self.assertEqual(relation["predicted_relation"], "connected")
        self.assertEqual(len(data["nets"]), 1)

    def test_ink_cannot_join_opposite_device_ports(self):
        image = drawing(((10, 62), (145, 62)), ((80, 20), (80, 115)))
        devices = [{"id": "d1", "bbox_px": [65, 57, 88, 69]}]
        data = topology(image, devices, relation_model=confident_join)
        self.assertEqual(data["line_relations"], [])
        links = {c["port_id"]: c["net_id"] for c in data["connections"]}
        self.assertEqual(len(set(links.values())), 4)

    def test_adjacent_devices_without_ink_have_no_edges(self):
        image = drawing()
        devices = [{"id": "d1", "bbox_px": [15, 15, 35, 35]},
                   {"id": "d2", "bbox_px": [36, 15, 60, 35]}]
        for box in devices:
            x0, y0, x1, y1 = box["bbox_px"]
            cv2.rectangle(image, (x0, y0), (x1, y1), (0, 0, 0), 1)
        data = topology(image, devices, relation_model=confident_join)
        for key in ("lines", "connections", "line_relations"):
            self.assertEqual(data[key], [])


if __name__ == "__main__":
    unittest.main()
