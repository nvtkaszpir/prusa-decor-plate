"""Hilbert curve pattern: one continuous black path filling the inner area.

The inner rectangle is split into a ``2^k x 2^k`` grid; the order-``k`` Hilbert curve
visits every cell centre once, starting at the bottom-left cell and ending at the
bottom-right one. Both ends are extended straight down into the frame so the path
is anchored to it. Everything else inside the frame becomes white holes, opened so every
gap is wide enough (strips too narrow to cut, e.g. along the frame, stay black).

Styles (artistic renderings after L. K. Mitchell, "Techniques for Artistically Rendering
Space-Filling Curves", Bridges 2002, https://archive.bridgesmathart.org/2002/bridges2002-277.pdf):

- ``square``: the path buffered with square caps and mitre joins (crisp right angles);
- ``rounded``: every turn replaced by a quarter arc (U-turns become semicircles);
- ``double``: the outline of a wide path - two parallel black lines with a white channel
  between them; the channel is as wide as the gap between neighbouring path loops;
- ``diagonal``: the curve rotated 45 degrees, scaled to the smallest square covering the
  inner area and clipped by it; every clipped piece runs into the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from shapely import LineString
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

MAX_ORDER = 10
ARC_SEGS = 8
"""Segments per quarter arc of the ``rounded`` style."""

Style = Literal["square", "rounded", "double", "diagonal"]
Point2 = tuple[float, float]


@dataclass(frozen=True)
class HilbertParams:
    # curve order; 0 = auto: the valid order whose white gap is closest to gap_mm
    order: int = 0
    # path look: square | rounded | double | diagonal
    style: Style = "square"
    # black path width
    line_mm: float = 2.0
    # target white gap between path segments (and inside the channel of the double style)
    gap_mm: float = 1.8
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def d2xy(order: int, d: int) -> tuple[int, int]:
    """Cell ``(x, y)`` of index ``d`` on the order-``order`` Hilbert curve (from (0, 0) to (n - 1, 0))."""
    x = y = 0
    s = 1
    t = d
    while s < 1 << order:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1:
                x, y = s - 1 - x, s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        t //= 4
        s *= 2
    return x, y


def _span(style: Style, inner_w: float, inner_h: float) -> float:
    """Side of the square the curve fills: the inner area's short side, or the 45-degree covering square."""
    return (inner_w + inner_h) / math.sqrt(2) if style == "diagonal" else min(inner_w, inner_h)


def _lines(style: Style) -> int:
    """Black lines per path: the double style splits one pitch into two lines and two equal gaps."""
    return 2 if style == "double" else 1


def _gap(span: float, order: int, line_mm: float, lines: int) -> float:
    return (span / (1 << order) - lines * line_mm) / lines


def _max_order(span: float, line_mm: float, min_gap_mm: float, lines: int) -> int:
    return max((k for k in range(1, MAX_ORDER + 1) if _gap(span, k, line_mm, lines) >= min_gap_mm), default=0)


def _order(params: HilbertParams, inner_w: float, inner_h: float) -> int:
    span, lines = _span(params.style, inner_w, inner_h), _lines(params.style)
    top = _max_order(span, params.line_mm, params.min_gap_mm, lines)
    if top == 0:
        raise ValueError(
            f"inner area {inner_w:g} x {inner_h:g} mm is too small for line {params.line_mm:g} mm "
            f"plus gap {params.min_gap_mm:g} mm even at order 1"
        )
    if params.order == 0:
        return min(range(1, top + 1), key=lambda k: abs(_gap(span, k, params.line_mm, lines) - params.gap_mm))
    if params.order < 0 or params.order > top:
        raise ValueError(
            f"order {params.order} leaves a gap below min gap {params.min_gap_mm:g} mm; use order 1..{top}"
        )
    return params.order


def _direction(a: Point2, b: Point2) -> tuple[int, int]:
    """Unit step of an axis-aligned segment."""
    return (b[0] > a[0]) - (b[0] < a[0]), (b[1] > a[1]) - (b[1] < a[1])


def rounded_corners(points: list[Point2], radius: float) -> list[Point2]:
    """Axis-aligned polyline with every right-angle turn replaced by a quarter arc of ``radius``.

    ``radius`` must not exceed half of any segment so neighbouring arcs do not overlap.
    """
    angles = [math.pi / 2 * i / ARC_SEGS for i in range(ARC_SEGS + 1)]
    out = [points[0]]
    for prev, corner, nxt in zip(points, points[1:], points[2:]):
        (ax, ay), (bx, by) = _direction(prev, corner), _direction(corner, nxt)
        if (ax, ay) == (bx, by):
            continue
        # the arc centre sits inside the turn; the arc runs from radius before the corner to radius after it
        ox, oy = corner[0] + (bx - ax) * radius, corner[1] + (by - ay) * radius
        out.extend(
            (ox + radius * (ax * math.sin(t) - bx * math.cos(t)), oy + radius * (ay * math.sin(t) - by * math.cos(t)))
            for t in angles
        )
    out.append(points[-1])
    return out


def diagonal_path(order: int, span: float, centre: Point2) -> LineString:
    """Order-``order`` Hilbert curve on a ``span`` square rotated 45 degrees about ``centre``."""
    n = 1 << order
    pitch = span / n
    cx, cy = centre
    pts = []
    for i, j in (d2xy(order, d) for d in range(n * n)):
        u, v = (i + 0.5) * pitch - span / 2, (j + 0.5) * pitch - span / 2
        pts.append((cx + (u - v) / math.sqrt(2), cy + (u + v) / math.sqrt(2)))
    return LineString(pts)


def _stroke(path: LineString, style: Style, line_mm: float, gap_mm: float) -> BaseGeometry:
    """Black area of the buffered path; ``gap_mm`` is the channel width of the double style."""
    if style == "rounded":
        return path.buffer(line_mm / 2, cap_style="square", join_style="round")
    if style == "double":
        outline = path.buffer(gap_mm / 2 + line_mm, cap_style="square", join_style="mitre")
        return outline.difference(path.buffer(gap_mm / 2, cap_style="square", join_style="mitre"))
    return path.buffer(line_mm / 2, cap_style="square", join_style="mitre")


def generate(params: HilbertParams) -> Pattern:
    if params.line_mm < params.min_feature_mm:
        raise ValueError(f"line_mm {params.line_mm:g} is below min feature {params.min_feature_mm:g} mm")
    if params.gap_mm < params.min_gap_mm:
        raise ValueError(f"gap_mm {params.gap_mm:g} is below min gap {params.min_gap_mm:g} mm")
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    order = _order(params, x1 - x0, y1 - y0)
    n = 1 << order
    span = _span(params.style, x1 - x0, y1 - y0)
    if params.style == "diagonal":
        px = py = span / n
        path = diagonal_path(order, span, ((x0 + x1) / 2, (y0 + y1) / 2))
    else:
        px, py = (x1 - x0) / n, (y1 - y0) / n
        centres = [(x0 + (cx + 0.5) * px, y1 - (cy + 0.5) * py) for cx, cy in (d2xy(order, d) for d in range(n * n))]
        points = [(centres[0][0], y1), *centres, (centres[-1][0], y1)]
        path = LineString(rounded_corners(points, min(px, py) / 2) if params.style == "rounded" else points)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    gap = _gap(span, order, params.line_mm, _lines(params.style))
    stroke = _stroke(path, params.style, params.line_mm, gap).intersection(inner)
    holes = strokes_to_holes(stroke, inner, radius_mm=fillet_radius(0, params.min_gap_mm), min_feature_mm=params.min_feature_mm)
    meta: dict[str, object] = {
        "order": order,
        "style": params.style,
        "pitch_x_mm": round(px, 4),
        "pitch_y_mm": round(py, 4),
        "line_mm": round(params.line_mm, 4),
        "gap_mm": round(params.gap_mm, 4),
    }
    return hole_pattern(params.width_mm, params.height_mm, params.frame_mm, holes, "hilbert", meta)
