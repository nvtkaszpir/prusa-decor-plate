"""Parquet herringbone pattern: rounded white planks separated by a black grout network.

Planks are ``L x W`` rectangles (``L = ratio * W``).  One zig-zag strip pairs a horizontal plank
``[0, L] x [W, 2W]`` with a vertical plank ``[0, W] x [W - L, W]`` hanging from its left end,
repeated along ``(W, -W)``; strips repeat along ``(L, L)``.  The lattice cell has area ``2 L W``,
exactly the two planks, and the planks never overlap, so they tile the plane exactly.

The layout is centred on the sheet, optionally rotated 45 degrees about the sheet centre, clipped
to the inner rectangle and turned into holes with ``cells_to_holes``: each plank is inset by half
the grout line and opened with the fillet radius, so the rules hold by construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)


@dataclass(frozen=True)
class HerringboneParams:
    # plank short side including its share of the grout line
    plank_width_mm: float = 7.0
    # plank length = ratio * plank width
    ratio: int = 3
    # grout line (material) width between planks
    line_mm: float = 1.8
    # fillet radius of the plank hole corners
    corner_mm: float = 0.8
    # rotate the whole layout 45 degrees for the classic diagonal look
    angle: Literal["0", "45"] = "45"
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: HerringboneParams) -> None:
    if p.ratio < 2:
        raise ValueError(f"ratio must be >= 2 for a herringbone layout, got {p.ratio}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm}")
    inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    hole_mm = 2 * fillet_radius(p.corner_mm, p.min_gap_mm)
    if p.plank_width_mm - p.line_mm <= hole_mm:
        suggested = math.floor((p.line_mm + hole_mm) * 10 + 1) / 10
        raise ValueError(
            f"plank_width_mm {p.plank_width_mm:g} is too narrow: after the {p.line_mm:g} mm grout line a plank"
            f" hole must be wider than {hole_mm:g} mm to meet min_gap {p.min_gap_mm:g} mm and corner"
            f" {p.corner_mm:g} mm; use plank_width_mm >= {suggested:g}"
        )


def _planks(width: float, length: float, centre: tuple[float, float], radius: float) -> np.ndarray:
    """Herringbone planks (shapely boxes) whose lattice anchors cover the square ``centre +- radius``."""
    lattice = np.array([[width, length], [-width, length]])  # columns: strip step (W, -W), strip shift (L, L)
    cx, cy = centre
    corners = np.array([[dx, dy] for dx in (-radius, radius) for dy in (-radius, radius)]).T
    coeffs = np.linalg.solve(lattice, corners)
    lo = np.floor(coeffs.min(axis=1)).astype(int) - 1
    hi = np.ceil(coeffs.max(axis=1)).astype(int) + 1
    k, j = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    ox, oy = (lattice @ np.vstack([k.ravel(), j.ravel()])) + np.array([[cx], [cy]])
    horizontal = shapely.box(ox, oy + width, ox + length, oy + 2 * width)
    vertical = shapely.box(ox, oy + width - length, ox + width, oy + width)
    return np.concatenate([horizontal, vertical])


def _rotate(geoms: np.ndarray, degrees: float, centre: tuple[float, float]) -> np.ndarray:
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    centre_arr = np.array(centre)
    return shapely.transform(geoms, lambda pts: (pts - centre_arr) @ np.array([[c, s], [-s, c]]) + centre_arr)


def generate(params: HerringboneParams) -> Pattern:
    """Build the herringbone pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    width, length = p.plank_width_mm, p.ratio * p.plank_width_mm
    centre = (p.width_mm / 2, p.height_mm / 2)
    radius = math.hypot(p.width_mm, p.height_mm) / 2 + length

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    planks = _rotate(_planks(width, length, centre, radius), float(p.angle), centre)
    planks = planks[shapely.intersects(planks, inner)]
    cells = shapely.intersection(planks, inner)
    holes = cells_to_holes(cells, line_mm=p.line_mm, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)

    meta: dict[str, object] = {
        "plank_width_mm": round(width, 4),
        "plank_length_mm": round(length, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "angle": p.angle,
        "planks": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "herringbone", meta)
