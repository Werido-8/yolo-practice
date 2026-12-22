import unittest

import cv2
import numpy as np
import pymupdf

from demo.geometry import topology
from demo.render import render_page


def drawing(*segments):
    canvas = np.full((144, 160, 3), 255, np.uint8)
    for a, b in segments:
        cv2.line(canvas, a, b, (0, 0, 0), 1)
    return canvas


class GeometryTest(unittest.TestCase):
    def test_t_junction_connects(self):
        data = topology(drawing(((10, 42), (140, 42)), ((80, 42), (80, 120))), [])
        self.assertEqual(len(data["nets"]), 1)
        self.assertEqual(data["junctions"][0]["kind"], "t_junction")

    def test_unmarked_crossing_preserves_separate_nets(self):
        data = topology(drawing(((10, 42), (140, 42)), ((80, 10), (80, 120))), [])
        self.assertEqual(len(data["nets"]), 2)
        self.assertEqual(data["junctions"][0]["status"], "uncertain")

    def test_interrupted_crossing_does_not_create_t(self):
        data = topology(drawing(((10, 42), (140, 42)),
                                ((80, 10), (80, 40)), ((80, 44), (80, 120))), [])
        self.assertEqual(len(data["nets"]), 3)
        self.assertEqual(data["junctions"], [])

    def test_marked_crossing_joins_nets(self):
        canvas = drawing(((10, 42), (140, 42)), ((80, 10), (80, 120)))
        cv2.circle(canvas, (80, 42), 4, (0, 0, 0), -1)
        data = topology(canvas, [])
        self.assertEqual(len(data["nets"]), 1)
        self.assertEqual(data["junctions"][0]["kind"], "marked_crossing")

    def test_trace_between_devices_uses_connected_line_evidence(self):
        canvas = drawing(((20, 20), (20, 80)), ((20, 80), (115, 80)),
                         ((115, 80), (115, 125)))
        devices = [{"id": "d1", "bbox_px": [15, 8, 25, 20]},
                   {"id": "d2", "bbox_px": [109, 125, 122, 140]}]
        data = topology(canvas, devices)
        self.assertEqual(len(data["nets"]), 1)
        net = data["nets"][0]
        self.assertEqual(len(net["line_ids"]), 3)
        self.assertEqual(set(net["port_ids"]), {"d1_bottom", "d2_top"})
        self.assertEqual(len(net["junction_ids"]), 2)

    def test_device_body_cannot_connect_its_own_ports(self):
        canvas = drawing(((10, 62), (145, 62)), ((10, 63), (145, 63)))
        data = topology(canvas, [{"id": "d1", "bbox_px": [65, 57, 88, 69]}])
        self.assertEqual(len(data["nets"]), 2)
        self.assertEqual(len(data["connections"]), 2)
        self.assertNotEqual(*[link["net_id"] for link in data["connections"]])

    def test_vector_path_and_rotated_clip_transform(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=180, height=130)
            page.draw_line((20, 60), (155, 60))
            page.draw_line((90, 60), (90, 110))
            page.set_rotation(90)
            canvas, mask, metadata = render_page(page, 144, [10, 10, 115, 170], "vector")
        data = topology(canvas, [], mask)
        self.assertEqual(len(data["nets"]), 1)
        pixel = data["junctions"][0]["xy_px"]
        point = pymupdf.Point(pixel) * pymupdf.Matrix(*metadata["original_to_pdf_pt"])
        self.assertAlmostEqual(point.x, 90, delta=1)
        self.assertAlmostEqual(point.y, 60, delta=1)

    def test_wire_model_can_only_filter_existing_strokes(self):
        canvas = drawing(((10, 42), (140, 42)), ((10, 77), (140, 77)))
        probabilities = np.zeros(canvas.shape[:2], dtype=np.float32)
        probabilities[77, :] = 1
        probabilities[120, :] = 1
        data = topology(canvas, [], wire_probability=probabilities)
        self.assertEqual(len(data["lines"]), 1)
        self.assertEqual(data["lines"][0]["points_px"], ((10, 77), (140, 77)))
        self.assertEqual(len(data["rejected_raster_strokes"]), 1)


if __name__ == "__main__":
    unittest.main()
