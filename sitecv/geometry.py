"""Box and zone geometry used by the rule layer.

Boxes are (x1, y1, x2, y2) in pixels. Distances stay in pixels or are
normalised by a box size: a single camera image cannot tell metres, so the
rule layer never pretends to (calibrate per camera if you need real units).
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

Box = Tuple[float, float, float, float]
Point = Tuple[float, float]


def area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def iou(a: Box, b: Box) -> float:
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def overlap_ratio(inner: Box, outer: Box) -> float:
    """Share of `inner` that lies inside `outer` (0..1)."""
    a = area(inner)
    return intersection(inner, outer) / a if a > 0 else 0.0


def band(box: Box, top: float, bottom: float) -> Box:
    """Horizontal slice of a box by relative height.

    band(person, 0.0, 0.25) is the head region, band(person, 0.2, 0.7) the torso.
    """
    x1, y1, x2, y2 = box
    h = y2 - y1
    return (x1, y1 + top * h, x2, y1 + bottom * h)


def center(box: Box) -> Point:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def foot_point(box: Box) -> Point:
    """Where a person stands: the bottom-centre of the box."""
    return ((box[0] + box[2]) / 2.0, box[3])


def contains_point(box: Box, pt: Point) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def point_in_polygon(pt: Point, polygon: Sequence[Point]) -> bool:
    """Ray casting; points on an edge count as inside."""
    x, y = pt
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        # on-edge check
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) < 1e-9 and min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 \
                and min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9:
            return True
        if (y1 > y) != (y2 > y):
            x_at = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_at:
                inside = not inside
    return inside


def gap(a: Box, b: Box) -> float:
    """Edge-to-edge distance between two boxes; 0 when they touch or overlap."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def relative_gap(person: Box, other: Box) -> float:
    """Gap measured in person heights (a rough, camera-independent yardstick)."""
    h = person[3] - person[1]
    return gap(person, other) / h if h > 0 else math.inf


def is_below(person: Box, load: Box, side_margin: float = 0.0) -> bool:
    """True when the person stands under the load's footprint.

    The load's horizontal span is widened by `side_margin` x load width on each
    side (things swing), and the person must be lower in the image than the load.
    """
    lw = load[2] - load[0]
    left, right = load[0] - side_margin * lw, load[2] + side_margin * lw
    fx, _ = foot_point(person)
    return left <= fx <= right and person[1] >= load[1]
