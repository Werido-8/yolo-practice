"""Centerline annotations for the orthogonal conductors in four textbook drawings."""

import cv2
import numpy as np
import pymupdf

from .dataset import embedded, rows, sha256, windows
from .geometry import ink_mask


def vertical(xs, ranges):
    return [(x, a, x, b) for x in xs for a, b in ranges]


# Native image pixels. Excludes conductor-like symbol strokes, dashed mechanical
# linkage, arrows and text. Gaps and non-orthogonal paths are outside this baseline.
TRACES = {
    32: [
        (93, 88, 288, 88), (59, 413, 1231, 413),
        *vertical([93], [(88, 111)]), *vertical([91], [(161, 212)]),
        *vertical([288, 549, 818, 1078], [(56, 115)]),
        *vertical([286, 547, 816, 1076], [(165, 209), (265, 307), (358, 413)]),
        *vertical([432, 968], [(413, 436)]),
        *vertical([431, 966], [(485, 532), (587, 662)]),
    ],
    44: [
        (0, 17, 99, 17), (345, 17, 444, 17), (533, 17, 633, 17),
        (453, 309, 582, 309),
        *vertical([48], [(17, 63)]), *vertical([876], [(19, 63)]),
        *vertical([393, 582], [(17, 41)]),
        *vertical([392, 581], [(94, 131), (185, 213)]),
        *vertical([47, 876], [(114, 162), (218, 285), (358, 443), (495, 628)]),
        *vertical([392], [(265, 290)]), *vertical([581], [(265, 309)]),
        *vertical([421], [(358, 404)]), *vertical([420], [(457, 515), (570, 628)]),
    ],
    47: [
        (742, 273, 765, 273), (818, 273, 859, 273), (921, 273, 961, 273),
        (1015, 273, 1042, 273), (105, 358, 146, 358), (200, 359, 234, 359),
        (293, 359, 329, 359), (381, 359, 406, 359),
        (742, 480, 765, 480), (1026, 480, 1042, 480),
        *vertical([106, 405], [(57, 83), (137, 171), (233, 274), (329, 410),
                               (464, 514), (591, 655)]),
        *vertical([742, 1042], [(57, 164), (220, 311), (366, 395),
                               (455, 536), (615, 671)]),
    ],
    57: [
        (130, 282, 175, 282), (480, 283, 512, 283), (564, 283, 608, 283),
        (0, 368, 290, 368), (0, 398, 290, 398), (49, 481, 95, 481), (204, 481, 250, 481),
        *vertical([152], [(0, 62)]), *vertical([151], [(163, 205)]),
        *vertical([149], [(249, 282)]), *vertical([131, 174], [(282, 293)]),
        *vertical([130, 174], [(330, 368)]), *vertical([95, 250], [(368, 410)]),
        *vertical([50, 205], [(398, 410)]), *vertical([49, 94, 204, 249], [(466, 481)]),
        *vertical([74, 229], [(481, 507)]), *vertical([73], [(567, 589)]),
        *vertical([228], [(567, 603)]), *vertical([230], [(706, 764)]),
        *vertical([482], [(16, 130)]), *vertical([480], [(232, 298), (350, 387), (447, 541)]),
        *vertical([609], [(283, 349)]), *vertical([607], [(402, 512)]),
        *vertical([608], [(613, 671)]),
    ],
}


def real_examples():
    selected = {int(row["page"]): row for row in rows()
                if row["split"] in {"train", "internal_val"} and int(row["page"]) in TRACES}
    if selected.keys() != TRACES.keys():
        raise ValueError("Line training requires the four annotated textbook pages")
    examples = {}
    for page, row in selected.items():
        if (row["split"] != ("internal_val" if page == 57 else "train")
                or row["permission"] != "user_provided_local_demo"
                or sha256(row["source"]) != row["sha256"]):
            raise ValueError("Line annotation source differs from the frozen manifest")
        with pymupdf.open(row["source"]) as pdf:
            image, _ = embedded(pdf, page, int(row["image_xref"]))
        bands = np.zeros(image.shape[:2], np.uint8)
        for x0, y0, x1, y1 in TRACES[page]:
            cv2.line(bands, (x0, y0), (x1, y1), 255, 6, cv2.LINE_8)
        target = cv2.bitwise_and(bands, ink_mask(image))
        examples[page] = (image, target)
    return examples


def real_patches(examples, size):
    patches = []
    for page, (bgr, target) in examples.items():
        if page == 57:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        for x0, y0, x1, y1 in windows(gray.shape[1], gray.shape[0], size, size//5):
            if np.count_nonzero(gray[y0:y1, x0:x1] < 200) < 24:
                continue
            patches.append((gray[y0:y1, x0:x1].copy(), target[y0:y1, x0:x1].copy()))
    return patches


def synthetic_patch(seed, size):
    rng = np.random.default_rng(seed)
    canvas = np.full((size, size), int(rng.integers(223, 256)), np.uint8)
    target = np.zeros_like(canvas)
    color = int(rng.integers(0, 95))
    pitch = int(rng.integers(22, 43))
    x_positions = np.arange(int(rng.integers(10, pitch)), size-6, pitch)
    y_positions = sorted(rng.choice(np.arange(26, size-25, 25), size=2, replace=False))

    def conductor(a, b, width):
        cv2.line(canvas, a, b, color, width)
        cv2.line(target, a, b, 255, width)

    for y in y_positions:
        conductor((3, y), (size-4, y), int(rng.integers(1, 4)))
    for x in x_positions.tolist():
        y = int(rng.choice(y_positions))
        sign = int(rng.choice([-1, 1]))
        hit = y + 11*sign
        other_end = int(rng.integers(3, 16)) if sign == -1 else size-int(rng.integers(3, 16))
        if abs(hit-other_end) < 18:
            continue
        end = (hit+other_end)//2
        conductor((x, y), (x, end-6*sign), 1)
        conductor((x, end+8*sign), (x, other_end), int(rng.integers(1, 3)))
        symbol = int(rng.integers(0, 3))
        if symbol == 0:
            cv2.line(canvas, (x-6, end-5*sign), (x+6, end-5*sign), color, 1)
            cv2.line(canvas, (x-6, end-3*sign), (x, end+8*sign), color, 2)
        elif symbol == 1:
            cv2.circle(canvas, (x, end-1), 6, color, 1)
            cv2.circle(canvas, (x, end+5), 6, color, 1)
        else:
            cv2.rectangle(canvas, (x-5, end-5), (x+5, end+6), color, 1)
        cv2.putText(canvas, f"Q{rng.integers(1, 99)}", (x+4, end-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.25, color, 1, cv2.LINE_AA)
    if rng.random() < 0.45:
        canvas = cv2.GaussianBlur(canvas, (3, 3), float(rng.uniform(0.3, 0.65)))
    if rng.random() < 0.5:
        canvas = np.clip(canvas.astype(np.float32) + rng.normal(0, 3, canvas.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        canvas, target = np.rot90(canvas), np.rot90(target)
    return canvas.copy(), target.copy()
