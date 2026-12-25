"""Find the same figure reprinted in two sources: SIFT matches that agree on one similarity transform.

A perceptual hash of the whole page misses a reprinted figure when the crop, title or line weight differs.
"""

import itertools
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

LONG_SIDE = 1100
FEATURES = 1500
RATIO = 0.8
REPROJECTION_PX = 8
# A reprint needs many agreeing points that also cover a real part of both pages; repeated symbols and
# table text agree only inside a small area.
MIN_INLIERS = 40
MIN_AREA = 0.15


def features(image):
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = LONG_SIDE / max(gray.shape)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    points, descriptors = cv2.SIFT_create(FEATURES).detectAndCompute(cv2.GaussianBlur(gray, (0, 0), 1.5), None)
    return np.float32([p.pt for p in points]).reshape(-1, 2), descriptors, gray.shape


def directory_features(root, pattern="*.png"):
    """Extract features only from files admitted by the source registry."""
    from .r6_data import read_image
    from .source_exclusions import SourceExclusions

    return {path.relative_to(root).as_posix(): features(read_image(path))
            for path in SourceExclusions().files(root, pattern)}


def compare(a, b):
    """Inlier count and the smaller share of a page covered by the agreeing points."""
    (pa, da, sa), (pb, db, sb) = a, b
    none = {"inliers": 0, "area": 0.0}
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return none
    pairs = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < RATIO * n.distance]
    if len(pairs) < 8:
        return none
    left = pa[[m.queryIdx for m in pairs]]
    right = pb[[m.trainIdx for m in pairs]]
    cv2.setRNGSeed(42)
    transform, mask = cv2.estimateAffinePartial2D(left, right, method=cv2.RANSAC,
                                                  ransacReprojThreshold=REPROJECTION_PX, maxIters=2000)
    if transform is None:
        return none
    inside = mask.ravel() > 0
    # Many points mapping onto one spot are not a page match.
    count = min(len(np.unique(left[inside].round(), axis=0)), len(np.unique(right[inside].round(), axis=0)))
    if count < 3:
        return none
    area = min(float(cv2.contourArea(cv2.convexHull(points[inside]))) / (shape[0] * shape[1])
               for points, shape in ((left, sa), (right, sb)))
    return {"inliers": count, "area": round(area, 3)}


def same_figure(result):
    return result["inliers"] >= MIN_INLIERS and result["area"] >= MIN_AREA


def scan(left, right=None):
    """Compare every left item with every right item (or all left pairs). Items map a name to features()."""
    pairs = list(itertools.combinations(left, 2)) if right is None else \
        [(a, b) for a in left for b in right if a != b]
    other = left if right is None else right
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
            results = list(pool.map(lambda pair: compare(left[pair[0]], other[pair[1]]), pairs))
    finally:
        cv2.setNumThreads(threads)
    rows = [{"a": a, "b": b, **result} for (a, b), result in zip(pairs, results, strict=True)]
    return sorted(rows, key=lambda row: (-row["inliers"], row["a"], row["b"]))
