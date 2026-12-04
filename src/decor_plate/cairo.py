"""Cairo pentagonal tiling: rounded pentagonal white holes in black borders.

The classic tiling is the dual of the snub square tiling (angles 120/120/90/120/90, four long sides and
one short side in ratio ``sqrt(3) - 1``). It is built on a square grid of side ``size_mm``: every grid
square holds the short edge of one pentagon pair, horizontal and vertical in checkerboard order, and
each end of the short edge joins the two nearest square corners. Each pentagon is the trapezoid on
one side of a short edge plus the triangle of the neighbouring square, so every square contributes
two whole pentagons (area ``size_mm**2 / 2`` each). A grid corner sits on the sheet centre, a centre
of 4-fold rotational symmetry. Tiles are clipped to the inner area and turned into holes with
``cells_to_holes``, which makes the contest rules hold by construction.

Shapes (https://en.wikipedia.org/wiki/Cairo_pentagonal_tiling): moving the short edge's ends along it
keeps two right angles with equal legs, so every placement is a type 4 Cairo tiling. ``classic`` is the
Catalan (Laves) form; ``equilateral`` the unique type 4 pentagon with five equal sides; ``elongated``
the collinear form paved in Cairo's streets, vertices ``(±2, 0), (±3, 3), (0, 4)``, whose long fifth
side lines up into two perpendicular tilings by flattened hexagons. ``dual`` draws the snub square
tiling 3.3.4.3.4 itself: squares on the grid corners and triangles on the short-edge ends, with
vertices at the incentres of the classic pentagons.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from typing import Literal

import shapely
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

Shape = Literal["classic", "equilateral", "elongated", "dual"]
Tile = tuple[tuple[float, float], ...]

INRADIUS_RATIO = (math.sqrt(3) - 1) / 2
"""Inradius of a classic Cairo pentagon per unit ``size_mm``."""

SHORT_EDGE_OFFSET: dict[str, float] = {
    "classic": 1 / (2 * math.sqrt(3)),
    "equilateral": (4 - math.sqrt(7)) / 6,
    "elongated": 1 / 6,
}
"""x offset of a short edge's ends from the grid square's sides, per unit ``size_mm``, for the pentagon shapes."""

HOLE_MARGIN_MM = 0.1
"""Extra tile in-diameter beyond border and fillet so full cells keep a visible hole."""


@dataclass(frozen=True)
class CairoParams:
    size_mm: float = 14.0  # lattice period: grid square side = width of a pentagon pair sharing a short edge
    line_mm: float = 2.0  # width of the black border between neighbouring holes
    corner_mm: float = 1.0  # fillet radius of the hole corners
    shape: Shape = "classic"  # classic (snub square dual) | equilateral | elongated (Cairo streets) | dual (snub square)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _pair(size_mm: float, offset_mm: float) -> tuple[Tile, Tile]:
    """The two pentagons of a grid square whose short edge is horizontal, its ends ``offset_mm`` from the sides."""
    a, h, u = size_mm, size_mm / 2, offset_mm
    top = ((u, h), (0.0, 0.0), (h, -u), (a, 0.0), (a - u, h))
    bottom = ((u, h), (a - u, h), (a, a), (h, a + u), (0.0, a))
    return top, bottom


def _snub(size_mm: float) -> tuple[Tile, Tile, Tile]:
    """The square on grid corner ``(0, 0)`` and the triangles on the short-edge ends of a horizontal grid square.

    Every vertex is the incentre of a classic pentagon, ``c`` beside its grid square's mid-line; the side
    is twice the inradius, ``(sqrt(3) - 1) * size_mm``.
    """
    a, h = size_mm, size_mm / 2
    c = h - INRADIUS_RATIO * a
    square = ((h, c), (-c, h), (-h, -c), (c, -h))
    left = ((h, c), (h, a - c), (-c, h))
    right = ((h, c), (a + c, h), (h, a - c))
    return square, left, right


def motif(shape: Shape, size_mm: float) -> tuple[Tile, ...]:
    """Tiles of the grid square ``[0, size]^2`` whose short edge is horizontal, in local coordinates."""
    if shape == "dual":
        return _snub(size_mm)
    return _pair(size_mm, SHORT_EDGE_OFFSET[shape] * size_mm)


@cache
def inradius_ratio(shape: Shape) -> float:
    """Radius of the largest circle inside the smallest tile of ``shape`` per unit ``size_mm``."""
    return min(
        shapely.maximum_inscribed_circle(ShapelyPolygon(tile), tolerance=1e-6).length for tile in motif(shape, 1.0)
    )


def _validate(p: CairoParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    required = (p.line_mm + 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM) / (2 * inradius_ratio(p.shape))
    if p.size_mm < required:
        raise ValueError(
            f"size_mm {p.size_mm:g} is too small for the {p.shape} tiles: the hole left inside the {p.line_mm:g} mm"
            f" border must be at least min_gap {p.min_gap_mm:g} mm and fit corner {p.corner_mm:g} mm;"
            f" use size_mm >= {math.ceil(required * 10) / 10:g}"
        )


def tiles(
    shape: Shape, size_mm: float, centre: tuple[float, float], bounds: tuple[float, float, float, float]
) -> Iterator[ShapelyPolygon]:
    """Unclipped tiles of ``shape``, with a grid corner at ``centre``, covering ``bounds`` ``(x0, y0, x1, y1)``.

    Squares with ``i + j`` even hold a horizontal short edge, odd ones a vertical one (the horizontal
    motif transposed about the square's diagonal). Only tiles whose bounding box meets ``bounds``
    are yielded.
    """
    cx, cy = centre
    x0, y0, x1, y1 = bounds
    local_tiles = motif(shape, size_mm)
    for j in range(math.floor((y0 - cy) / size_mm) - 1, math.ceil((y1 - cy) / size_mm) + 1):
        for i in range(math.floor((x0 - cx) / size_mm) - 1, math.ceil((x1 - cx) / size_mm) + 1):
            ox, oy = cx + i * size_mm, cy + j * size_mm
            vertical = (i + j) % 2 == 1
            for local in local_tiles:
                pts = [(ox + y, oy + x) if vertical else (ox + x, oy + y) for x, y in local]
                xs, ys = [x for x, _ in pts], [y for _, y in pts]
                if min(xs) < x1 and max(xs) > x0 and min(ys) < y1 and max(ys) > y0:
                    yield ShapelyPolygon(pts)


def _cells(p: CairoParams, inner: ShapelyPolygon) -> list[ShapelyPolygon]:
    """Tiles centred on the sheet centre and clipped to ``inner``; empty clips are dropped."""
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    centre = (p.width_mm / 2, p.height_mm / 2)
    clipped = (cell.intersection(inner) for cell in tiles(p.shape, p.size_mm, centre, bounds))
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
        "shape": p.shape,
        "size_mm": round(p.size_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "cells": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "cairo", meta)
