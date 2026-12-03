"""Floret pentagonal pattern: rosettes of six rounded pentagonal holes in black borders.

The floret pentagonal tiling is the dual of the snub hexagonal (snub trihexagonal) tiling. The
snub tiling's vertices are a unit triangular lattice with one point in seven removed: the removed
points, where ``(3 m + n) % 7 == 0`` in lattice coordinates ``m e1 + n e2``, are hexagon centres.
Every remaining lattice point ``v`` becomes one pentagon: its single hexagon-centre neighbour ``c``
(the rosette centre, a 60 degree corner shared by six pentagons) plus the centroids of the four
lattice triangles around ``v`` that do not touch ``c``. Each pentagon has an incircle of diameter
equal to the lattice step, centred on ``v``.

A rosette centre sits on the sheet centre. Pentagons are clipped to the inner area and turned into
holes with ``cells_to_holes`` (inset by half the border, opened with the fillet radius), which makes
the contest rules hold by construction; edge cells too small to keep a hole stay solid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_box, inner_bounds
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

ROSETTE_RADIUS = math.sqrt(7 / 3)
"""Distance from a rosette centre to its farthest outline vertex, in lattice steps."""

HOLE_MARGIN_MM = 0.1
"""Extra pentagon incircle diameter beyond border and fillet so full cells keep a visible hole."""

NEIGHBOURS = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
"""Lattice-coordinate steps to the six neighbours at 0, 60, ..., 300 degrees."""


@dataclass(frozen=True)
class FloretParams:
    size_mm: float = 24.0  # flower (6-pentagon rosette) diameter, vertex to opposite vertex
    line_mm: float = 2.0  # width of the black border between neighbouring holes
    corner_mm: float = 1.0  # fillet radius of the hole corners
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def lattice_step(size_mm: float) -> float:
    """Triangular lattice step (snub tiling edge, pentagon incircle diameter) for a rosette diameter."""
    return size_mm / (2 * ROSETTE_RADIUS)


def _validate(p: FloretParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    required = (p.line_mm + 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM) * 2 * ROSETTE_RADIUS
    if p.size_mm < required:
        raise ValueError(
            f"size_mm {p.size_mm:g} is too small: the hole left inside each pentagon's {p.line_mm:g} mm border must be"
            f" at least min_gap {p.min_gap_mm:g} mm and fit corner {p.corner_mm:g} mm; use size_mm >= {math.ceil(required * 10) / 10:g}"
        )


def _pentagon(m: int, n: int, x: float, y: float, step: float) -> ShapelyPolygon:
    """The floret pentagon of lattice point ``(m, n)`` at ``(x, y)``, walking its corners by angle.

    Odd multiples of 30 degrees point at lattice-triangle centroids; the neighbour direction
    ``60 j`` is the rosette centre, which replaces the two centroids of the triangles it touches.
    """
    j = next(k for k, (dm, dn) in enumerate(NEIGHBOURS) if (3 * (m + dm) + (n + dn)) % 7 == 0)
    corners: list[tuple[float, float]] = []
    for t in range(12):
        if t == 2 * j:
            dist = step
        elif t % 2 == 1 and t not in ((2 * j - 1) % 12, (2 * j + 1) % 12):
            dist = step / math.sqrt(3)
        else:
            continue
        a = math.radians(30 * t)
        corners.append((x + dist * math.cos(a), y + dist * math.sin(a)))
    return ShapelyPolygon(corners)


def tile(params: FloretParams) -> list[ShapelyPolygon]:
    """Unclipped floret pentagons covering the inner area, with a rosette centre on the sheet centre."""
    p = params
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    step = lattice_step(p.size_mm)
    cx, cy = p.width_mm / 2, p.height_mm / 2
    row = step * math.sqrt(3) / 2
    reach = step * ROSETTE_RADIUS  # a pentagon never extends farther than this from its lattice point
    n_lo, n_hi = math.floor((y0 - cy - reach) / row), math.ceil((y1 - cy + reach) / row)
    cells: list[ShapelyPolygon] = []
    for n in range(n_lo, n_hi + 1):
        y = cy + n * row
        m_lo, m_hi = math.floor((x0 - cx - reach) / step - n / 2), math.ceil((x1 - cx + reach) / step - n / 2)
        for m in range(m_lo, m_hi + 1):
            if (3 * m + n) % 7 == 0:
                continue  # hexagon centre of the snub tiling: a rosette centre, not a pentagon
            cell = _pentagon(m, n, cx + (m + n / 2) * step, y, step)
            bx0, by0, bx1, by1 = cell.bounds
            if bx1 > x0 and bx0 < x1 and by1 > y0 and by0 < y1:
                cells.append(cell)
    return cells


def generate(params: FloretParams) -> Pattern:
    """Build the floret pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    cells = [c for c in (cell.intersection(inner) for cell in tile(p)) if not c.is_empty]
    holes = cells_to_holes(
        cells, line_mm=p.line_mm, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    meta: dict[str, object] = {
        "size_mm": round(p.size_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "cells": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "floret", meta)
