"""Bricks pattern: classic brick bonds as rounded white bricks in black mortar.

Courses are fitted so a whole number of them spans the inner height exactly; along x the bond is
laid out beyond the inner area and clipped. Every brick cell (brick plus half the mortar around it)
becomes a hole through ``cells_to_holes``, so neighbouring bricks stay ``line_mm`` apart and the
contest rules hold by construction. A header cell is half a stretcher cell, i.e. a header brick is
``(brick_mm - line_mm) / 2`` long.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from shapely import box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

Bond = Literal["running", "stack", "flemish", "english", "basketweave"]


@dataclass(frozen=True)
class BricksParams:
    bond: Bond = "flemish"  # running (half offset), stack (grid), flemish (alternating headers/stretchers per course), english (alternating header and stretcher courses), basketweave (pairs of bricks alternating orientation)
    brick_mm: float = 16.0  # stretcher length including mortar
    course_mm: float = 6.0  # brick height including mortar (fitted down to divide the inner height)
    line_mm: float = 1.8  # mortar width between bricks
    corner_mm: float = 0.6  # fillet radius of the brick corners
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _fit_course(p: BricksParams) -> float:
    """Largest course height <= ``course_mm`` (at least one course) that divides the inner height."""
    _, y0, _, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return (y1 - y0) / max(1, math.floor((y1 - y0) / p.course_mm))


def _validate(p: BricksParams, course: float) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    hole = 2 * fillet_radius(p.corner_mm, p.min_gap_mm)
    need = p.line_mm + hole
    if course < need:
        raise ValueError(
            f"course {course:g} mm leaves bricks narrower than min_gap {p.min_gap_mm:g} mm / corner {p.corner_mm:g} mm"
            f" inside {p.line_mm:g} mm mortar; use course_mm >= {math.ceil(need * 10) / 10:g}"
        )
    # smallest brick dimension along x is a header cell (half a stretcher cell)
    need_brick = 2 * need
    if p.brick_mm < need_brick:
        raise ValueError(
            f"brick_mm {p.brick_mm:g} leaves headers narrower than min_gap {p.min_gap_mm:g} mm / corner {p.corner_mm:g} mm;"
            f" use brick_mm >= {math.ceil(need_brick * 10) / 10:g}"
        )


def _row(widths: list[float], offset: float, x0: float, x1: float, y0: float, y1: float) -> list[ShapelyPolygon]:
    """Boxes of the repeating ``widths`` sequence starting at ``x0 - offset`` until past ``x1``."""
    cells: list[ShapelyPolygon] = []
    x, k = x0 - offset, 0
    while x < x1:
        w = widths[k % len(widths)]
        cells.append(box(x, y0, x + w, y1))
        x, k = x + w, k + 1
    return cells


def _course(p: BricksParams, j: int, course: float, x0: float, x1: float, y: float) -> list[ShapelyPolygon]:
    s, h = p.brick_mm, p.brick_mm / 2
    odd = j % 2 == 1
    if p.bond == "running":
        return _row([s], h if odd else 0.0, x0, x1, y, y + course)
    if p.bond == "stack":
        return _row([s], 0.0, x0, x1, y, y + course)
    if p.bond == "flemish":
        return _row([s, h], (s + h) / 2 if odd else 0.0, x0, x1, y, y + course)
    if p.bond == "english":
        return _row([h], h / 2, x0, x1, y, y + course) if odd else _row([s], 0.0, x0, x1, y, y + course)
    raise AssertionError(p.bond)


def _basketweave(p: BricksParams, course: float, x0: float, x1: float, y0: float, y1: float) -> list[ShapelyPolygon]:
    """Blocks ``brick_mm`` wide and two courses high in a checkerboard of lying and standing brick pairs."""
    s, block_h = p.brick_mm, 2 * course
    cells: list[ShapelyPolygon] = []
    for j in range(math.ceil((y1 - y0) / block_h)):
        y = y0 + j * block_h
        for i in range(math.ceil((x1 - x0) / s)):
            x = x0 + i * s
            if (i + j) % 2 == 0:
                cells += [box(x, y, x + s, y + course), box(x, y + course, x + s, y + block_h)]
            else:
                cells += [box(x, y, x + s / 2, y + block_h), box(x + s / 2, y, x + s, y + block_h)]
    return cells


def _cells(p: BricksParams, course: float) -> list[ShapelyPolygon]:
    """Brick cells (brick plus half the surrounding mortar) clipped to the inner area; they tile it exactly."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if p.bond == "basketweave":
        raw = _basketweave(p, course, x0, x1, y0, y1)
    else:
        n = round((y1 - y0) / course)
        raw = [c for j in range(n) for c in _course(p, j, course, x0, x1, y0 + j * course)]
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = (c.intersection(inner) for c in raw)
    return [c for c in clipped if isinstance(c, ShapelyPolygon) and c.area > 0]


def generate(params: BricksParams) -> Pattern:
    """Build the brick bond pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    course = _fit_course(p)
    _validate(p, course)
    holes = cells_to_holes(
        _cells(p, course),
        line_mm=p.line_mm,
        radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    meta: dict[str, object] = {
        "bond": p.bond,
        "brick_mm": round(p.brick_mm, 4),
        "course_mm": round(course, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "bricks": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "bricks", meta)
