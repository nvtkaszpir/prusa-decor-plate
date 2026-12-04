"""Honeycomb pattern: a regular hexagonal lattice of rounded white holes in black borders.

Cells are regular hexagons of flat-to-flat size ``cell_mm`` centred on the sheet centre, so the
pattern is symmetric about it. Each cell yields a hole-source shape, which is clipped to the inner
area and turned into a hole with ``cells_to_holes`` (inset by half the border, opened with the fillet
radius). Every inset source lies within its cell inset by half the border, so neighbouring holes stay
>= ``line_mm`` apart and the contest rules hold by construction (stars instead reach towards the cell
vertices just as far as their rounded tips allow); edge cells too small to keep a hole stay solid.

Styles follow standard and decorative perforated-sheet layouts (hexagonal and 60-degree staggered
round holes, graded "fade" perforation, star punches; see
https://www.marcospecialtysteel.com/perforated-hole-patterns/ and
https://www.graepels.com/wp-content/uploads/2024/10/Decorative-perforated-metal.pdf):
``plain`` hexagons, ``graded`` hexagons whose size fades from the centre to the edges at a fixed pitch,
``circles`` round holes on the hex lattice and ``stars`` six-point star (hexagram) holes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_box
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

HOLE_MARGIN_MM = 0.1
"""Extra hex inradius beyond border and fillet so full cells keep a visible hole."""

GRADED_MIN_FRACTION = 0.25
"""Smallest ``graded`` hole as a fraction of the full hole size (raised to the rule minimum if needed)."""

CIRCLE_QUAD_SEGS = 16
"""Segments per quarter circle for ``circles`` hole sources."""


@dataclass(frozen=True)
class HoneycombParams:
    # flat-to-flat hexagon size including its border (lattice pitch)
    cell_mm: float = 10.0
    # width of the black border between neighbouring holes
    line_mm: float = 2.0
    # fillet radius of the hole corners
    corner_mm: float = 1.0
    # 'pointy': vertices point up/down (rows horizontal); 'flat': flat sides on top/bottom
    orientation: Literal["pointy", "flat"] = "pointy"
    style: Literal["plain", "graded", "circles", "stars"] = "plain"  # hexagons | fading hexagons | round | hexagram stars
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: HoneycombParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    required = _required_cell_mm(p)
    if p.cell_mm < required:
        raise ValueError(
            f"cell_mm {p.cell_mm:g} is too small for style {p.style!r}: the hole left inside the {p.line_mm:g} mm border"
            f" must be at least min_gap {p.min_gap_mm:g} mm and fit corner {p.corner_mm:g} mm;"
            f" use cell_mm >= {math.ceil(required * 10) / 10:g}"
        )


def _required_cell_mm(p: HoneycombParams) -> float:
    """Smallest pitch whose full cell keeps a hole; a star needs its arms to survive the opening.

    A star hole is a hexagram of circumradius ``cell_mm / sqrt(3) - tip gap`` opened with ``radius``;
    its arms vanish once ``radius`` reaches its triangles' inradius, half that circumradius.
    """
    radius = fillet_radius(p.corner_mm, p.min_gap_mm)
    if p.style == "stars":
        return math.sqrt(3) * (2 * radius + _star_tip_gap_mm(p)) + HOLE_MARGIN_MM
    return p.line_mm + 2 * radius + HOLE_MARGIN_MM


def _star_tip_gap_mm(p: HoneycombParams) -> float:
    """How far a star hole's sharp tips stop short of the cell vertices they point at.

    The opening rounds each 60-degree tip into an arc of ``radius`` centred ``2 * radius`` behind the
    sharp tip. Three stars aim tips at each cell vertex from 120 degrees apart, so neighbouring arcs are
    ``sqrt(3) * (gap + 2 * radius) - 2 * radius`` apart; the gap makes that ``line_mm``. It is clamped
    at 0 (tips touching the vertex) when even touching tips round off further apart than ``line_mm``;
    star edges diverge from the vertex, so the arcs are the closest points of neighbouring stars.
    """
    radius = fillet_radius(p.corner_mm, p.min_gap_mm)
    return max(0.0, (p.line_mm + 2 * radius) / math.sqrt(3) - 2 * radius)


def _ring(cx: float, cy: float, radii: tuple[float, ...], start_deg: float) -> ShapelyPolygon:
    """Polygon whose vertices cycle through ``radii`` at equal angular steps, starting at ``start_deg``."""
    n = 6 * len(radii)
    points = []
    for k in range(n):
        a, r = math.radians(start_deg + 360.0 / n * k), radii[k % len(radii)]
        points.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return ShapelyPolygon(points)


def _centres(p: HoneycombParams) -> list[tuple[float, float]]:
    """Lattice cell centres, symmetric about the sheet centre and covering the whole sheet."""
    pitch, row_pitch = p.cell_mm, p.cell_mm * math.sqrt(3) / 2
    pointy = p.orientation == "pointy"
    # "along" is the axis rows run along; "across" is the axis rows are stacked on.
    along_len, across_len = (p.width_mm, p.height_mm) if pointy else (p.height_mm, p.width_mm)
    along_c, across_c = along_len / 2, across_len / 2
    n_along, n_across = math.ceil(along_len / (2 * pitch)) + 1, math.ceil(across_len / (2 * row_pitch)) + 1
    centres: list[tuple[float, float]] = []
    for j in range(-n_across, n_across + 1):
        shift = pitch / 2 if j % 2 else 0.0
        for i in range(-n_along, n_along + 1):
            a, b = along_c + i * pitch + shift, across_c + j * row_pitch
            centres.append((a, b) if pointy else (b, a))
    return centres


def _graded_hole_mm(p: HoneycombParams, x: float, y: float) -> float:
    """Flat-to-flat hole size at ``(x, y)``: full at the centre, easing (smoothstep) to the minimum at the frame."""
    full = p.cell_mm - p.line_mm
    smallest = max(GRADED_MIN_FRACTION * full, 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM)
    half_w, half_h = p.width_mm / 2 - p.frame_mm, p.height_mm / 2 - p.frame_mm
    t = min(1.0, math.hypot((x - p.width_mm / 2) / half_w, (y - p.height_mm / 2) / half_h))
    return full - (full - smallest) * t * t * (3 - 2 * t)


def _source(p: HoneycombParams, x: float, y: float) -> ShapelyPolygon:
    """The shape the hole of the cell centred at ``(x, y)`` is cut from, before the ``line_mm / 2`` inset."""
    circumradius, start_deg = p.cell_mm / math.sqrt(3), (90.0 if p.orientation == "pointy" else 0.0)
    match p.style:
        case "plain":
            return _ring(x, y, (circumradius,), start_deg)
        case "graded":
            return _ring(x, y, ((_graded_hole_mm(p, x, y) + p.line_mm) / math.sqrt(3),), start_deg)
        case "circles":
            return Point(x, y).buffer(p.cell_mm / 2, quad_segs=CIRCLE_QUAD_SEGS)
        case "stars":
            # Tips point at the cell vertices. The inset shrinks each triangle's circumradius by line_mm,
            # leaving a hexagram whose sharp tips stop the tip gap short of the vertices.
            outer = circumradius - _star_tip_gap_mm(p) + p.line_mm
            return _ring(x, y, (outer, outer / math.sqrt(3)), start_deg)


def _cells(p: HoneycombParams, inner: ShapelyPolygon) -> list[ShapelyPolygon]:
    """Hole sources of every cell clipped to ``inner``; empty clips are dropped."""
    clipped = (_source(p, x, y).intersection(inner) for x, y in _centres(p))
    return [cell for cell in clipped if not cell.is_empty]


def generate(params: HoneycombParams) -> Pattern:
    """Build the honeycomb pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = cells_to_holes(_cells(p, inner), line_mm=p.line_mm, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "cell_mm": round(p.cell_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "orientation": p.orientation,
        "style": p.style,
        "cells": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "honeycomb", meta)
