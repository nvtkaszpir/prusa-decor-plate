"""Hilbert curve pattern: one continuous black path filling the inner area.

The inner rectangle is split into a ``2^k x 2^k`` grid; the order-``k`` Hilbert curve
visits every cell centre once, starting at the bottom-left cell and ending at the
bottom-right one. Both ends are extended straight down into the frame so the path
is anchored to it. The path is buffered with square caps and mitre joins (crisp right
angles); everything else inside the frame becomes white holes, opened so every gap
is wide enough (strips too narrow to cut, e.g. along the frame, stay black).
"""

from __future__ import annotations

from dataclasses import dataclass

from shapely import LineString

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

MAX_ORDER = 10


@dataclass(frozen=True)
class HilbertParams:
    # curve order; 0 = auto: the valid order whose white gap is closest to gap_mm
    order: int = 0
    # black path width
    line_mm: float = 2.0
    # target white gap between path segments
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


def _gap(inner_w: float, inner_h: float, order: int, line_mm: float) -> float:
    return min(inner_w, inner_h) / (1 << order) - line_mm


def _max_order(inner_w: float, inner_h: float, line_mm: float, min_gap_mm: float) -> int:
    return max((k for k in range(1, MAX_ORDER + 1) if _gap(inner_w, inner_h, k, line_mm) >= min_gap_mm), default=0)


def _order(params: HilbertParams, inner_w: float, inner_h: float) -> int:
    top = _max_order(inner_w, inner_h, params.line_mm, params.min_gap_mm)
    if top == 0:
        raise ValueError(
            f"inner area {inner_w:g} x {inner_h:g} mm is too small for line {params.line_mm:g} mm "
            f"plus gap {params.min_gap_mm:g} mm even at order 1"
        )
    if params.order == 0:
        return min(range(1, top + 1), key=lambda k: abs(_gap(inner_w, inner_h, k, params.line_mm) - params.gap_mm))
    if params.order < 0 or params.order > top:
        raise ValueError(
            f"order {params.order} leaves a gap below min gap {params.min_gap_mm:g} mm; use order 1..{top}"
        )
    return params.order


def generate(params: HilbertParams) -> Pattern:
    if params.line_mm < params.min_feature_mm:
        raise ValueError(f"line_mm {params.line_mm:g} is below min feature {params.min_feature_mm:g} mm")
    if params.gap_mm < params.min_gap_mm:
        raise ValueError(f"gap_mm {params.gap_mm:g} is below min gap {params.min_gap_mm:g} mm")
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    order = _order(params, x1 - x0, y1 - y0)
    n = 1 << order
    px, py = (x1 - x0) / n, (y1 - y0) / n
    centres = [(x0 + (cx + 0.5) * px, y1 - (cy + 0.5) * py) for cx, cy in (d2xy(order, d) for d in range(n * n))]
    path = LineString([(centres[0][0], y1), *centres, (centres[-1][0], y1)])
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    stroke = path.buffer(params.line_mm / 2, cap_style="square", join_style="mitre").intersection(inner)
    holes = strokes_to_holes(stroke, inner, radius_mm=fillet_radius(0, params.min_gap_mm), min_feature_mm=params.min_feature_mm)
    meta: dict[str, object] = {
        "order": order,
        "pitch_x_mm": round(px, 4),
        "pitch_y_mm": round(py, 4),
        "line_mm": round(params.line_mm, 4),
        "gap_mm": round(params.gap_mm, 4),
    }
    return hole_pattern(params.width_mm, params.height_mm, params.frame_mm, holes, "hilbert", meta)
