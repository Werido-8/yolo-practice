import unittest

import cv2
import numpy as np

from demo.geometry import topology
from demo.r6_topology import drawout_contact, resolve_voltage_transformers


def canvas(width=240, height=220):
    return np.full((height, width, 3), 255, np.uint8)


class R6TopologyTest(unittest.TestCase):
    def test_frame_and_bottom_right_title_cell_leave_interior_busbar(self):
        image = canvas()
        cv2.rectangle(image, (12, 12), (226, 200), (0, 0, 0), 1)
        cv2.rectangle(image, (166, 168), (226, 200), (0, 0, 0), 1)
        cv2.line(image, (29, 84), (211, 84), (0, 0, 0), 1)
        result = topology(image, [], r6=True)
        self.assertEqual(result["page_layout"], {"frame_px": [12, 12, 226, 200],
                                                 "title_block_px": [166, 168, 226, 200]})
        self.assertEqual([line["points_px"] for line in result["lines"]], [((29, 84), (211, 84))])

    def test_faint_drop_follows_ink_and_does_not_attach_across_clearance(self):
        image = canvas()
        cv2.line(image, (20, 30), (200, 30), (0, 0, 0), 1)
        cv2.line(image, (60, 31), (60, 69), (140, 140, 140), 1)
        cv2.line(image, (105, 31), (105, 60), (140, 140, 140), 1)
        cv2.line(image, (60, 70), (60, 82), (0, 0, 0), 1)
        devices = [{"id": "joined", "bbox_px": [53, 70, 67, 82]},
                   {"id": "gap", "bbox_px": [98, 65, 112, 82]}]
        prior = topology(image, devices)
        result = topology(image, devices, r6=True)
        self.assertEqual(len(prior["lines"]), 1)
        self.assertEqual(len([line for line in result["lines"] if "evidence" in line]), 2)
        self.assertEqual([port["port_id"] for port in result["connections"]], ["joined_top"])

    def test_ink_contacts_do_not_join_the_two_sides_of_a_device(self):
        image = canvas()
        cv2.line(image, (20, 70), (200, 70), (0, 0, 0), 1)
        result = topology(image, [{"id": "d", "bbox_px": [90, 63, 115, 77]}], r6=True, slanted=True)
        self.assertEqual({item["port_id"] for item in result["connections"]}, {"d_left", "d_right"})
        self.assertEqual(len({item["net_id"] for item in result["connections"]}), 2)

    def test_drawout_chevrons_bridge_the_gap_but_blank_or_one_sided_marks_do_not(self):
        def scene(mark):
            image = canvas(160, 200)
            cv2.line(image, (80, 10), (80, 60), (0, 0, 0), 1)
            if mark == "chevrons":
                for apex in (61, 65):
                    cv2.line(image, (80, apex), (75, apex + 5), (0, 0, 0), 1)
                    cv2.line(image, (80, apex), (85, apex + 5), (0, 0, 0), 1)
            elif mark == "one_sided":
                cv2.line(image, (80, 61), (75, 70), (0, 0, 0), 1)
            elif mark == "floating":
                cv2.line(image, (75, 65), (85, 65), (0, 0, 0), 1)
            cv2.rectangle(image, (66, 71), (94, 120), (0, 0, 0), 1)
            return image

        device = {"id": "d1", "class_id": 0, "class": "circuit_breaker", "bbox_px": [66, 71, 94, 120],
                  "confidence": 0.9}
        for mark, expected in (("chevrons", True), ("blank", False), ("one_sided", False), ("floating", False)):
            image = scene(mark)
            ink = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 128).astype(np.uint8) * 255
            self.assertEqual(drawout_contact(ink, 1, (80, 60), 71, 1), expected, mark)
            result = topology(image, [dict(device)], r6=True)
            kinds = [item["evidence"]["kind"] for item in result["connections"] if item["port_id"] == "d1_top"]
            self.assertEqual(kinds, ["drawout_contact"] if expected else [], mark)

    def test_double_v_resolves_conflict_and_empty_rings_do_not(self):
        image = canvas()
        bounds = [25, 20, 73, 104]
        devices = [{"id": "t", "class_id": 2, "class": "transformer", "bbox_px": bounds},
                   {"id": "g", "class_id": 3, "class": "generator", "bbox_px": bounds}]
        conflict = [{"device_ids": ["g", "t"]}]
        for y in (42, 82):
            cv2.ellipse(image, (49, y), (20, 18), 0, 0, 360, (0, 0, 0), 2)
        self.assertEqual(resolve_voltage_transformers(image, devices, conflict), (devices, conflict))
        for y in (42, 82):
            cv2.line(image, (40, y-5), (49, y+5), (0, 0, 0), 2)
            cv2.line(image, (57, y-5), (49, y+5), (0, 0, 0), 2)
        corrected, remaining = resolve_voltage_transformers(image, devices, conflict)
        self.assertEqual(remaining, [])
        self.assertEqual([(item["id"], item["class_id"]) for item in corrected], [("t", 10)])
        self.assertEqual(corrected[0]["class_evidence"]["type"], "double_v_symbol")


if __name__ == "__main__":
    unittest.main()
