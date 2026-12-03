"""Honeycomb pattern: a regular hexagonal lattice of rounded white holes in black borders.

Cells are regular hexagons of flat-to-flat size ``cell_mm`` centred on the sheet centre, so the
pattern is symmetric about it. Each cell is clipped to the inner area and turned into a hole with
``cells_to_holes`` (inset by half the border, opened with the fillet radius), which makes the
contest rules hold by construction; edge cells too small to keep a hole stay solid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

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
    required = p.line_mm + 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM
    if p.cell_mm < required:
        raise ValueError(
            f"cell_mm {p.cell_mm:g} is too small: the hole left inside the {p.line_mm:g} mm border must be at least"
            f" min_gap {p.min_gap_mm:g} mm and fit corner {p.corner_mm:g} mm; use cell_mm >= {math.ceil(required * 10) / 10:g}"
        )


def _hexagon(cx: float, cy: float, circumradius: float, start_deg: float) -> ShapelyPolygon:
    angles = (math.radians(start_deg + 60 * k) for k in range(6))
    return ShapelyPolygon([(cx + circumradius * math.cos(a), cy + circumradius * math.sin(a)) for a in angles])


def _cells(p: HoneycombParams, inner: ShapelyPolygon) -> list[ShapelyPolygon]:
    """Hexagons centred on the sheet centre and clipped to ``inner``; empty clips are dropped."""
    pitch, row_pitch = p.cell_mm, p.cell_mm * math.sqrt(3) / 2
    pointy = p.orientation == "pointy"
    # "along" is the axis rows run along; "across" is the axis rows are stacked on.
    along_len, across_len = (p.width_mm, p.height_mm) if pointy else (p.height_mm, p.width_mm)
    along_c, across_c = along_len / 2, across_len / 2
    n_along, n_across = math.ceil(along_len / (2 * pitch)) + 1, math.ceil(across_len / (2 * row_pitch)) + 1
    circumradius, start_deg = p.cell_mm / math.sqrt(3), (90.0 if pointy else 0.0)
    cells: list[ShapelyPolygon] = []
    for j in range(-n_across, n_across + 1):
        shift = pitch / 2 if j % 2 else 0.0
        for i in range(-n_along, n_along + 1):
            a, b = along_c + i * pitch + shift, across_c + j * row_pitch
            x, y = (a, b) if pointy else (b, a)
            cell = _hexagon(x, y, circumradius, start_deg).intersection(inner)
            if not cell.is_empty:
                cells.append(cell)
    return cells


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
        "cells": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "honeycomb", meta)
