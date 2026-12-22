from math import hypot

import cv2
import numpy as np
import pymupdf

from .dataset import save_png

COLORS = [(55, 80, 207), (178, 105, 12), (120, 53, 132), (46, 126, 26), (30, 105, 182)]
NETS = [(40, 131, 25), (197, 110, 22), (143, 56, 144), (42, 119, 190),
        (116, 117, 19), (42, 57, 175)]


def render_page(page, dpi, clip, mode, *, allow_slanted_only=False):
    area = page.rect & pymupdf.Rect(clip) if clip else page.rect
    if area.is_empty:
        raise ValueError("The requested region does not overlap the page")
    scale = dpi / 72
    if area.width * area.height * scale**2 > 45_000_000:
        raise ValueError("Rendered page exceeds 45 MP. Use a region or lower DPI.")
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=area, alpha=False)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    inverse = page.derotation_matrix
    pixel_to_rotated = pymupdf.Matrix(1/scale, 0, 0, 1/scale, pix.x/scale, pix.y/scale)
    pixel_to_page = pixel_to_rotated * inverse
    matrix = page.rotation_matrix * pymupdf.Matrix(scale, scale)
    matrix = matrix * pymupdf.Matrix(1, 0, 0, 1, -pix.x, -pix.y)
    vector = vector_mask(page, area, matrix, image.shape[:2], mode, allow_slanted_only)
    metadata = {"format": "pdf_page_render", "dpi": dpi, "clip_rotated_page_pt": list(area),
                "page_rotation": page.rotation, "original_to_pdf_pt": list(pixel_to_page),
                "pdf_coordinate_space": "PyMuPDF unrotated page, top-left origin"}
    return image, vector, metadata


def vector_mask(page, area, matrix, shape, mode, allow_slanted_only=False):
    if mode == "raster":
        return None
    if mode == "auto":
        for info in page.get_image_info():
            bbox = pymupdf.Rect(info["bbox"]) * page.rotation_matrix
            if (area & bbox).get_area() > area.get_area() * 0.35:
                return None
    mask = np.zeros(shape, np.uint8)
    count = 0
    for path in page.get_drawings():
        color = path.get("color")
        if color is None or min(color) >= 0.92 or path.get("dashes") not in (None, "[] 0"):
            continue
        stroke = max(1, min(16, round((path["width"] or 0) * hypot(matrix.a, matrix.b))))
        for item in path["items"]:
            if item[0] != "l":
                continue
            p, q = [point * matrix for point in item[1:]]
            dx, dy = abs(q.x-p.x), abs(q.y-p.y)
            if max(dx, dy) < 10 or min(dx, dy) > max(0.8, 0.013 * max(dx, dy)):
                continue
            a, b = point_px(p), point_px(q)
            if dx > dy:
                b = (b[0], a[1])
            else:
                b = (a[0], b[1])
            if not cv2.clipLine((0, 0, shape[1], shape[0]), a, b)[0]:
                continue
            cv2.line(mask, a, b, 255, stroke)
            count += 1
    if count < (1 if mode == "vector" else 8):
        if mode == "vector":
            if allow_slanted_only:
                return mask
            raise ValueError("No reliable orthogonal stroked paths in the requested region")
        return None
    return mask


def point_px(point):
    return tuple(round(v) for v in point)


def draw_overlays(path, image, result):
    devices = image.copy()
    line_overlay = cv2.addWeighted(image, 0.40, np.full_like(image, 255), 0.60, 0)
    diagram = np.full_like(image, 250)
    h, w = image.shape[:2]
    thickness = max(1, round(max(w, h)/1000))
    font = max(0.35, min(0.85, max(w, h)/2500))

    attached = {line: NETS[i % len(NETS)] for i, net in enumerate(result["nets"])
                if net["port_ids"] for line in net["line_ids"]}
    for line in result["lines"]:
        a, b = [point_px(end) for end in line["points_px"]]
        weight = 2*thickness if line["candidate_busbar"] else thickness
        cv2.line(line_overlay, a, b, (192, 107, 20), weight, cv2.LINE_AA)
        cv2.line(diagram, a, b, attached.get(line["id"], (205, 205, 205)), weight, cv2.LINE_AA)
    for junction in result["junctions"]:
        if junction["kind"] == "bend":
            continue
        point = point_px(junction["xy_px"])
        for panel in (line_overlay, diagram):
            if junction["status"] == "disconnected":
                cv2.drawMarker(panel, point, (40, 40, 180), cv2.MARKER_TILTED_CROSS,
                               6*thickness, thickness, cv2.LINE_AA)
            elif junction["status"] == "uncertain":
                cv2.circle(panel, point, 4*thickness, (0, 139, 235), thickness, cv2.LINE_AA)
            else:
                cv2.circle(panel, point, 2*thickness, (42, 155, 40), -1, cv2.LINE_AA)
    tags = ["CB", "DS", "TR", "GEN", "ES"]
    label_regions = []
    for device in result["devices"]:
        x0, y0, x1, y1 = point_px(device["bbox_px"])
        color = COLORS[device["class_id"]]
        label = f'{device["id"]} {tags[device["class_id"]]} {device["confidence"]:.2f}'
        for panel in (devices, diagram):
            cv2.rectangle(panel, (x0, y0), (x1, y1), color, thickness)
            caption = label if panel is devices else device["id"]
            (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, font, thickness)
            lx = max(1, min(x0, w-tw-2))
            ly = min(h-baseline-2, max(th+2, y0-3))
            if panel is devices:
                for candidate in (ly, ly-th-baseline-3, y1+th+4):
                    if not th+2 <= candidate < h-baseline-1:
                        continue
                    region = (lx, candidate-th, lx+tw, candidate+baseline)
                    if any(region[0] < a2 and region[2] > a0 and region[1] < b2 and region[3] > b0
                           for a0, b0, a2, b2 in label_regions):
                        continue
                    ly = candidate
                    break
                label_regions.append((lx, ly-th, lx+tw, ly+baseline))
            cv2.putText(panel, caption, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, font,
                        (255, 255, 255), 3*thickness, cv2.LINE_AA)
            cv2.putText(panel, caption, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, font,
                        color, thickness, cv2.LINE_AA)
    for port in result["ports"]:
        point = point_px(port["xy_px"])
        if port["status"] == "candidate":
            cv2.line(diagram, point_px(port["line_endpoint_px"]), point,
                     attached[port["line_id"]], thickness, cv2.LINE_AA)
            color, fill = (95, 126, 30), -1
        elif port["status"] == "uncertain":
            color, fill = (0, 139, 235), thickness
        else:
            color, fill = (135, 135, 135), thickness
        cv2.circle(diagram, point, 3*thickness, color, fill, cv2.LINE_AA)
    save_png(path / "source.png", image)
    save_png(path / "devices.png", devices)
    save_png(path / "lines.png", line_overlay)
    save_png(path / "topology.png", diagram)
