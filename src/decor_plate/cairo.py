"""Cairo pentagonal tiling: rounded pentagonal white holes in black borders.

The tiling is the dual of the snub square tiling (angles 120/120/90/120/90, four long sides and one
short side in ratio ``sqrt(3) - 1``). It is built on a square grid of side ``size_mm``: every grid
square holds the short edge of one pentagon pair, horizontal and vertical in checkerboard order, and
each end of the short edge joins the two nearest square corners. Each pentagon is the trapezoid on
one side of a short edge plus the triangle of the neighbouring square, so every square contributes
two whole pentagons (area ``size_mm**2 / 2`` each). A grid corner sits on the sheet centre, a centre
of 4-fold rotational symmetry. Pentagons are clipped to the inner area and turned into holes with
``cells_to_holes``, which makes the contest rules hold by construction.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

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

INRADIUS_RATIO = (math.sqrt(3) - 1) / 2
"""Inradius of a Cairo pentagon per unit ``size_mm``."""

HOLE_MARGIN_MM = 0.1
"""Extra pentagon in-diameter beyond border and fillet so full cells keep a visible hole."""


@dataclass(frozen=True)
class CairoParams:
    size_mm: float = 14.0  # lattice period: grid square side = width of a pentagon pair sharing a short edge
    line_mm: float = 2.0  # width of the black border between neighbouring holes
    corner_mm: float = 1.0  # fillet radius of the hole corners
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: CairoParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    required = (p.line_mm + 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM) / (2 * INRADIUS_RATIO)
    if p.size_mm < required:
        raise ValueError(
            f"size_mm {p.size_mm:g} is too small: the hole left inside the {p.line_mm:g} mm border must be at least"
            f" min_gap {p.min_gap_mm:g} mm and fit corner {p.corner_mm:g} mm; use size_mm >= {math.ceil(required * 10) / 10:g}"
        )


def _pair(size_mm: float) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
    """The two pentagons of a grid square ``[0, size]^2`` whose short edge is horizontal, in local coordinates."""
    a, h = size_mm, size_mm / 2
    u = a / (2 * math.sqrt(3))  # x offset of the short edge's ends from the square's sides
    top = ((u, h), (0.0, 0.0), (h, -u), (a, 0.0), (a - u, h))
    bottom = ((u, h), (a - u, h), (a, a), (h, a + u), (0.0, a))
    return top, bottom


def pentagons(
    size_mm: float, centre: tuple[float, float], bounds: tuple[float, float, float, float]
) -> Iterator[ShapelyPolygon]:
    """Unclipped Cairo pentagons, with a grid corner at ``centre``, covering ``bounds`` ``(x0, y0, x1, y1)``.

    Squares with ``i + j`` even hold a horizontal short edge, odd ones a vertical one (the horizontal
    pair transposed about the square's diagonal). Only pentagons whose bounding box meets ``bounds``
    are yielded.
    """
    cx, cy = centre
    x0, y0, x1, y1 = bounds
    pair = _pair(size_mm)
    for j in range(math.floor((y0 - cy) / size_mm) - 1, math.ceil((y1 - cy) / size_mm) + 1):
        for i in range(math.floor((x0 - cx) / size_mm) - 1, math.ceil((x1 - cx) / size_mm) + 1):
            ox, oy = cx + i * size_mm, cy + j * size_mm
            vertical = (i + j) % 2 == 1
            for local in pair:
                pts = [(ox + y, oy + x) if vertical else (ox + x, oy + y) for x, y in local]
                xs, ys = [x for x, _ in pts], [y for _, y in pts]
                if min(xs) < x1 and max(xs) > x0 and min(ys) < y1 and max(ys) > y0:
                    yield ShapelyPolygon(pts)


def _cells(p: CairoParams, inner: ShapelyPolygon) -> list[ShapelyPolygon]:
    """Pentagons centred on the sheet centre and clipped to ``inner``; empty clips are dropped."""
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    clipped = (cell.intersection(inner) for cell in pentagons(p.size_mm, (p.width_mm / 2, p.height_mm / 2), bounds))
    return [cell for cell in clipped if not cell.is_empty]


def generate(params: CairoParams) -> Pattern:
    """Build the Cairo pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = cells_to_holes(
        _cells(p, inner),
        line_mm=p.line_mm,
        radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    meta: dict[str, object] = {
        "size_mm": round(p.size_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "cells": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "cairo", meta)
