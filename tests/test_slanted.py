import unittest

import cv2
import numpy as np
import pymupdf

from demo.geometry import topology
from demo.render import render_page
from demo.slanted import pdf_segments


def drawing(*segments):
    image = np.full((205, 240, 3), 255, np.uint8)
    for a, b in segments:
        cv2.line(image, a, b, (0, 0, 0), 1)
    return image


def angled(result):
    return [line for line in result["lines"] if line["id"].startswith("a")]


def angled_joins(result):
    return [join for join in result["junctions"] if "evidence" in join]


class SlantedTopologyTest(unittest.TestCase):
    def test_mixed_polyline_and_default_rollback(self):
        image = drawing(((12, 35), (60, 35)), ((60, 35), (110, 80)),
                        ((110, 80), (130, 135)), ((130, 135), (130, 187)))
        baseline = topology(image, [])
        self.assertEqual(len(baseline["nets"]), 2)
        result = topology(image, [], slanted=True)
        self.assertEqual(len(angled(result)), 2)
        self.assertEqual(len(result["nets"]), 1)
        self.assertEqual([j["status"] for j in angled_joins(result)], ["candidate"] * 3)

    def test_visible_gap_and_probability_cannot_bridge(self):
        image = drawing(((12, 35), (56, 35)), ((60, 35), (114, 89)),
                        ((114, 89), (114, 160)))
        result = topology(image, [], wire_probability=np.ones(image.shape[:2]), slanted=True)
        self.assertEqual(len(angled(result)), 1)
        self.assertFalse(any(j["status"] == "candidate" for j in angled_joins(result)))
        evidence = angled(result)[0]["evidence"]
        self.assertEqual(evidence["type"], "ink")
        self.assertEqual(evidence["model_probability"]["role"], "corroboration")
        empty = topology(drawing(), [], wire_probability=np.ones(image.shape[:2]), slanted=True)
        self.assertEqual(empty["lines"], [])

    def test_unmarked_x_preserves_separate_components(self):
        image = drawing(((33, 28), (150, 145)), ((33, 145), (150, 28)))
        result = topology(image, [], slanted=True)
        self.assertEqual(len(result["nets"]), 2)
        self.assertEqual([j["status"] for j in angled_joins(result)], ["uncertain"])

    def test_box_blocks_cross_device_continuity(self):
        image = drawing(((12, 30), (48, 30)), ((48, 30), (169, 151)),
                        ((169, 151), (221, 151)))
        device = {"id": "d1", "bbox_px": [92, 67, 121, 111]}
        result = topology(image, [device], slanted=True)
        self.assertEqual(len(result["nets"]), 2)
        self.assertEqual(len(result["connections"]), 2)
        self.assertNotEqual(*[c["net_id"] for c in result["connections"]])
        self.assertTrue(all(c["evidence"]["kind"] == "device_face_tangent" for c in result["connections"]))

    def test_switch_blade_arc_and_dashed_linkage(self):
        image = drawing(((110, 18), (110, 42)), ((85, 51), (110, 89)),
                        ((110, 89), (110, 130)), ((172, 132), (222, 132)))
        cv2.ellipse(image, (49, 82), (27, 32), 0, 20, 290, (0, 0, 0), 1)
        for x in range(116, 168, 10):
            cv2.line(image, (x, x - 37), (x+4, x - 33), (0, 0, 0), 1)
        result = topology(image, [], slanted=True)
        self.assertTrue(angled_joins(result))
        self.assertTrue(all(j["status"] == "uncertain" for j in angled_joins(result)))
        self.assertFalse(result["connections"])

    def test_vector_rotation_and_dashed_vector_exclusion(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=200, height=180)
            page.draw_line((18, 22), (60, 22))
            page.draw_line((60, 22), (115, 83))
            page.draw_line((115, 83), (183, 83))
            page.draw_line((24, 101), (76, 153), dashes="[4 4] 0")
            page.set_rotation(90)
            image, mask, metadata = render_page(page, 144, (12, 12, 173, 190), "vector")
            vectors = list(pdf_segments(page, metadata["original_to_pdf_pt"], image.shape[:2]))
        self.assertEqual(len(vectors), 3)
        result = topology(image, [], mask, slanted=True, slanted_vectors=vectors)
        self.assertEqual(len(result["nets"]), 1)
        segment, = angled(result)
        self.assertEqual(segment["evidence"]["type"], "vector")
        self.assertTrue(all(j["status"] == "candidate" for j in angled_joins(result)))
        affine = pymupdf.Matrix(*metadata["original_to_pdf_pt"])
        mapped = [pymupdf.Point(point) * affine for point in segment["points_px"]]
        for point in ((60, 22), (115, 83)):
            self.assertLess(min(abs(p - pymupdf.Point(point)) for p in mapped), 2)


if __name__ == "__main__":
    unittest.main()
