"""Hatched cubes: an isometric cube (rhombille) tiling with every face hatched by parallel stripes.

Pointy-top hexagons of width ``cube_mm`` are centred on the sheet centre and split into their three
rhombs with ``rhombille.cube_faces``. Each rhomb is sliced into ``stripes`` parallelograms parallel to
one of its edges from the cube centre (``hatch`` picks which edge per face); the slices tile the rhomb
exactly. Every slice is clipped to the inner area and turned into a hole with ``cells_to_holes`` (inset
by half the line, opened with the fillet radius), so neighbouring holes are always one line apart and
the contest rules hold by construction, as in ``rhombille``. ``top`` keeps the top face hatched, opens
it as one rhomb hole, or keeps it solid black.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_box
from decor_plate.rhombille import HOLE_MARGIN_MM, Face, cube_faces
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

Hatch = Literal["spin", "pillars", "planks"]
Top = Literal["hatched", "open", "solid"]

HATCH_EDGE: dict[Hatch, dict[Face, int]] = {
    "spin": {"top": 3, "left": 3, "right": 3},  # three stripe directions, one per face (the reference look)
    "pillars": {"top": 3, "left": 1, "right": 3},  # both side faces striped vertically
    "planks": {"top": 3, "left": 3, "right": 1},  # side faces striped parallel to the top edges
}
"""Per face, the vertex index (1 or 3) of the rhomb from ``cube_faces`` whose edge from the cube centre (vertex 0) the stripes run parallel to."""


@dataclass(frozen=True)
class HatchcubesParams:
    cube_mm: float = 26.0  # hexagon (cube) width, flat side to flat side
    stripes: int = 4  # white stripes per hatched face
    line_mm: float = 1.5  # black line between stripes and between faces
    corner_mm: float = 0.0  # fillet radius of the stripe corners
    hatch: Hatch = "spin"  # stripe directions: spin (one per face) | pillars (vertical sides) | planks (sides along the top edges)
    top: Top = "hatched"  # top face: hatched like the sides | open (one rhomb hole) | solid (black)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def face_stripes(rhomb: ShapelyPolygon, edge: int, stripes: int) -> list[ShapelyPolygon]:
    """Slice ``rhomb`` (vertex 0 at the cube centre) into ``stripes`` parallelograms parallel to its edge to vertex ``edge``."""
    c, p1, _, p3 = (np.array(q) for q in rhomb.exterior.coords[:4])
    u, v = (p3 - c, p1 - c) if edge == 3 else (p1 - c, p3 - c)
    n = stripes
    return [
        ShapelyPolygon([c + v * k / n, c + u + v * k / n, c + u + v * (k + 1) / n, c + v * (k + 1) / n])
        for k in range(n)
    ]


def _validate(p: HatchcubesParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    if p.stripes < 1:
        raise ValueError(f"stripes must be >= 1, got {p.stripes}")
    # each slice is cube_mm / (2 * stripes) wide between its long sides
    required = 2 * p.stripes * (p.line_mm + 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM)
    if p.cube_mm < required:
        raise ValueError(
            f"cube_mm {p.cube_mm:g} is too small for {p.stripes} stripes per face inside the {p.line_mm:g} mm line;"
            f" use cube_mm >= {math.ceil(required * 10) / 10:g} or fewer stripes"
        )


def _cells(p: HatchcubesParams, inner: ShapelyPolygon) -> list[ShapelyPolygon]:
    """Stripes (or open/solid top faces) of all cubes centred on the sheet centre, clipped to ``inner``."""
    pitch, row_pitch = p.cube_mm, p.cube_mm * math.sqrt(3) / 2
    n_x, n_y = math.ceil(p.width_mm / (2 * pitch)) + 1, math.ceil(p.height_mm / (2 * row_pitch)) + 1
    edges = HATCH_EDGE[p.hatch]
    cells: list[ShapelyPolygon] = []
    for j in range(-n_y, n_y + 1):
        shift = pitch / 2 if j % 2 else 0.0
        for i in range(-n_x, n_x + 1):
            faces = cube_faces(p.width_mm / 2 + i * pitch + shift, p.height_mm / 2 + j * row_pitch, p.cube_mm)
            for face, rhomb in faces.items():
                if face == "top" and p.top == "solid":
                    continue
                parts = [rhomb] if face == "top" and p.top == "open" else face_stripes(rhomb, edges[face], p.stripes)
                for part in parts:
                    cell = part.intersection(inner)
                    if not cell.is_empty:
                        cells.append(cell)
    return cells


def generate(params: HatchcubesParams) -> Pattern:
    """Build the hatched cubes pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = cells_to_holes(_cells(p, inner), line_mm=p.line_mm, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "cube_mm": round(p.cube_mm, 4),
        "stripes": p.stripes,
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "hatch": p.hatch,
        "top": p.top,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "hatchcubes", meta)
