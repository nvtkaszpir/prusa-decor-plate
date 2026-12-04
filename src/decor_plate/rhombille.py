"""Rhombille (tumbling blocks) pattern: hexagons split into three rhombs, reading as stacked cubes.

Pointy-top hexagons of width ``cube_mm`` are centred on the sheet centre; each is split from its
centre into three rhombs (60/120 degree angles). Every rhomb is clipped to the inner area and turned
into a hole with ``cells_to_holes`` (inset by half the line, opened with the fillet radius), so the
contest rules hold by construction. ``shade`` keeps faces solid black to strengthen the 3D illusion,
following the light/dark fabric placements of the "Tumbling Blocks" quilt
(https://en.wikipedia.org/wiki/Rhombille_tiling, https://quiltdom.com/tumbling-blocks): one face
(``top``/``left``/``right``), both side faces (``sides``, only the lit top stays open), or
``tumbling``, where every other row holds upside-down cubes (seen from below) with their bottom
face shaded.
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
"""Extra rhomb width beyond line and fillet so full rhombs keep a visible hole."""

Face = Literal["top", "left", "right", "bottom"]
Shade = Literal["none", "top", "left", "right", "sides", "tumbling"]

SHADED_FACES: dict[Shade, frozenset[Face]] = {
    "none": frozenset(),
    "top": frozenset({"top"}),
    "left": frozenset({"left"}),
    "right": frozenset({"right"}),
    "sides": frozenset({"left", "right"}),
    "tumbling": frozenset({"top", "bottom"}),
}
"""Faces kept black per shade; an upright cube has no bottom face, an inverted one no top face."""


@dataclass(frozen=True)
class RhombilleParams:
    cube_mm: float = 16.0  # hexagon (cube) width, flat side to flat side
    line_mm: float = 2.0  # width of the black line between rhombs
    corner_mm: float = 1.0  # fillet radius of the hole corners
    shade: Shade = "none"  # black faces: none | top | left | right | sides (left+right) | tumbling (rows of upside-down cubes)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: RhombilleParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    # a rhomb's width between opposite sides is cube_mm / 2
    required = 2 * (p.line_mm + 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM)
    if p.cube_mm < required:
        raise ValueError(
            f"cube_mm {p.cube_mm:g} is too small: each rhomb hole inside the {p.line_mm:g} mm line must be at least"
            f" min_gap {p.min_gap_mm:g} mm and fit corner {p.corner_mm:g} mm; use cube_mm >= {math.ceil(required * 10) / 10:g}"
        )


def cube_faces(cx: float, cy: float, cube_mm: float, *, inverted: bool = False) -> dict[Face, ShapelyPolygon]:
    """The three rhombs of the pointy-top hexagon of width ``cube_mm`` centred at ``(cx, cy)`` (y down).

    Upright cubes (seen from above) have top/left/right faces; ``inverted`` cubes (seen from below)
    have bottom/left/right faces.
    """
    h, r = cube_mm / 2, cube_mm / math.sqrt(3)
    c, top, bottom = (cx, cy), (cx, cy - r), (cx, cy + r)
    ul, ur, ll, lr = (cx - h, cy - r / 2), (cx + h, cy - r / 2), (cx - h, cy + r / 2), (cx + h, cy + r / 2)
    if inverted:
        return {
            "bottom": ShapelyPolygon([c, ll, bottom, lr]),
            "left": ShapelyPolygon([c, top, ul, ll]),
            "right": ShapelyPolygon([c, lr, ur, top]),
        }
    return {
        "top": ShapelyPolygon([c, ul, top, ur]),
        "left": ShapelyPolygon([c, bottom, ll, ul]),
        "right": ShapelyPolygon([c, ur, lr, bottom]),
    }


def _cells(p: RhombilleParams, inner: ShapelyPolygon) -> list[ShapelyPolygon]:
    """Rhombs of all cubes centred on the sheet centre, minus the shaded faces, clipped to ``inner``."""
    pitch, row_pitch = p.cube_mm, p.cube_mm * math.sqrt(3) / 2
    n_x, n_y = math.ceil(p.width_mm / (2 * pitch)) + 1, math.ceil(p.height_mm / (2 * row_pitch)) + 1
    cells: list[ShapelyPolygon] = []
    shaded = SHADED_FACES[p.shade]
    for j in range(-n_y, n_y + 1):
        shift = pitch / 2 if j % 2 else 0.0
        inverted = p.shade == "tumbling" and j % 2 == 1
        for i in range(-n_x, n_x + 1):
            faces = cube_faces(p.width_mm / 2 + i * pitch + shift, p.height_mm / 2 + j * row_pitch, p.cube_mm, inverted=inverted)
            for face, rhomb in faces.items():
                if face in shaded:
                    continue
                cell = rhomb.intersection(inner)
                if not cell.is_empty:
                    cells.append(cell)
    return cells


def generate(params: RhombilleParams) -> Pattern:
    """Build the rhombille pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = cells_to_holes(_cells(p, inner), line_mm=p.line_mm, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "cube_mm": round(p.cube_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "shade": p.shade,
        "rhombs": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "rhombille", meta)
