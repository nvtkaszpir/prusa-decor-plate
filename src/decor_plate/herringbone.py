"""Parquet pattern: rounded white planks separated by a black grout network.

Styles follow the classic parquet layouts (see https://www.designingbuildings.co.uk/wiki/Parquet):

- ``herringbone``: ``L x W`` rectangles (``L = ratio * W``).  One zig-zag strip pairs a horizontal
  plank ``[0, L] x [W, 2W]`` with a vertical plank ``[0, W] x [W - L, W]`` hanging from its left end,
  repeated along ``(W, -W)``; strips repeat along ``(L, L)``.  The lattice cell has area ``2 L W``,
  exactly the two planks, and the planks never overlap, so they tile the plane exactly.
- ``double``: the same lattice built from ``L x 2W`` blocks, each split lengthwise into two planks.
- ``chevron`` (French herringbone): parallelograms with long edges ``L`` at 45 degrees and ends cut
  along straight centre lines; columns of width ``L / sqrt 2`` alternate the slope so the ends meet
  in a V.  Each column is tiled by translating one plank along the centre line by ``W sqrt 2``.
- ``versailles``: square panels framed by four mitred boards of width ``W``; inside, a 45-degree
  lattice of ``W``-wide strips with pitch ``L`` (both diagonals plus the diamond joining the edge
  midpoints) with square blocks at the crossings and diamond / triangle fields between them.

Every layout is built so that ``angle="45"`` gives the classic look (straight herringbone and chevron
axes, diagonally laid Versailles panels).  The layout is centred on the sheet, rotated about the
sheet centre, clipped to the inner rectangle and turned into holes with ``cells_to_holes``: each
plank is inset by half the grout line and opened with the fillet radius, so the rules hold by
construction.
"""

from __future__ import annotations

import math
from collections.abc import Callable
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
    # herringbone | chevron (angled ends on straight centre lines) | double (paired planks) | versailles (panels)
    style: Literal["herringbone", "chevron", "double", "versailles"] = "herringbone"
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: HerringboneParams) -> None:
    if p.ratio < 2:
        raise ValueError(f"ratio must be >= 2 for a herringbone layout, got {p.ratio}")
    if p.style == "double" and p.ratio < 3:
        raise ValueError(f"ratio must be >= 3 for the double style (paired planks longer than wide), got {p.ratio}")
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


def _lattice_origins(width: float, length: float, centre: tuple[float, float], radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Herringbone lattice anchors (for ``length x width`` planks) covering the square ``centre +- radius``."""
    lattice = np.array([[width, length], [-width, length]])  # columns: strip step (W, -W), strip shift (L, L)
    cx, cy = centre
    corners = np.array([[dx, dy] for dx in (-radius, radius) for dy in (-radius, radius)]).T
    coeffs = np.linalg.solve(lattice, corners)
    lo = np.floor(coeffs.min(axis=1)).astype(int) - 1
    hi = np.ceil(coeffs.max(axis=1)).astype(int) + 1
    k, j = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    ox, oy = (lattice @ np.vstack([k.ravel(), j.ravel()])) + np.array([[cx], [cy]])
    return ox, oy


def _planks(width: float, length: float, centre: tuple[float, float], radius: float) -> np.ndarray:
    """Herringbone planks (shapely boxes) whose lattice anchors cover the square ``centre +- radius``."""
    ox, oy = _lattice_origins(width, length, centre, radius)
    horizontal = shapely.box(ox, oy + width, ox + length, oy + 2 * width)
    vertical = shapely.box(ox, oy + width - length, ox + width, oy + width)
    return np.concatenate([horizontal, vertical])


def _double_planks(width: float, length: float, centre: tuple[float, float], radius: float) -> np.ndarray:
    """Double herringbone: the lattice of ``length x 2 width`` blocks, each split lengthwise into two planks."""
    block = 2 * width
    ox, oy = _lattice_origins(block, length, centre, radius)
    top = oy + block
    return np.concatenate([
        shapely.box(ox, top, ox + length, top + width),
        shapely.box(ox, top + width, ox + length, top + block),
        shapely.box(ox, top - length, ox + width, top),
        shapely.box(ox + width, top - length, ox + block, top),
    ])


def _chevron(width: float, length: float, centre: tuple[float, float], radius: float) -> np.ndarray:
    """Chevron parallelograms covering ``centre +- radius``, pre-rotated -45 degrees so ``angle=45`` is classic.

    Unrotated, centre lines are vertical at ``cx + k C`` (``C = length / sqrt 2``); a plank in column ``k``
    has vertical ends on two centre lines and long edges of slope ``+1`` (even ``k``) or ``-1`` (odd ``k``),
    stacked along the column with pitch ``width * sqrt 2`` so the perpendicular plank width is ``width``.
    """
    cx, cy = centre
    column, pitch = length / math.sqrt(2), width * math.sqrt(2)
    ks = np.arange(math.floor(-radius / column) - 1, math.ceil(radius / column) + 1)
    ns = np.arange(math.floor((-radius - column) / pitch) - 1, math.ceil(radius / pitch) + 1)
    k, n = (a.ravel() for a in np.meshgrid(ks, ns))
    x0, x1, y = cx + k * column, cx + (k + 1) * column, cy + n * pitch
    left = np.where(k % 2 == 0, y, y + column)  # top-left corner, mirrored in odd columns
    right = np.where(k % 2 == 0, y + column, y)
    rings = np.stack([
        np.stack([x0, left], axis=-1),
        np.stack([x1, right], axis=-1),
        np.stack([x1, right + pitch], axis=-1),
        np.stack([x0, left + pitch], axis=-1),
    ], axis=1)
    return _rotate(shapely.polygons(rings), -45.0, centre)


def _versailles_panel(width: float, length: float) -> tuple[np.ndarray, float]:
    """Pieces of one Versailles panel centred on the origin, and the panel size.

    The inner square has half side ``sqrt 2 * length``; in coordinates rotated 45 degrees it is the diamond
    ``|u| + |v| <= 2 length``, cut by the grid of ``width``-wide strips at ``u, v = m * length``.
    """
    h, half_inner = width / 2, math.sqrt(2) * length
    half = half_inner + width
    steps = np.arange(-2, 3) * length
    cu, cv = (a.ravel() for a in np.meshgrid(steps, steps))
    su, sv = (a.ravel() for a in np.meshgrid(steps[:-1], steps))
    fu, fv = (a.ravel() for a in np.meshgrid(steps[:-1], steps[:-1]))
    grid = np.concatenate([
        shapely.box(cu - h, cv - h, cu + h, cv + h),  # crossing blocks
        shapely.box(su + h, sv - h, su + length - h, sv + h),  # strips along u
        shapely.box(sv - h, su + h, sv + h, su + length - h),  # strips along v
        shapely.box(fu + h, fv + h, fu + length - h, fv + length - h),  # fields
    ])
    inner = shapely.intersection(_rotate(grid, 45.0, (0.0, 0.0)), shapely.box(-half_inner, -half_inner, half_inner, half_inner))
    top = shapely.Polygon([(-half, -half), (half, -half), (half_inner, -half_inner), (-half_inner, -half_inner)])
    border = np.concatenate([_rotate(np.array([top]), 90.0 * i, (0.0, 0.0)) for i in range(4)])
    return np.concatenate([border, inner[shapely.area(inner) > 0]]), 2 * half


def _versailles(width: float, length: float, centre: tuple[float, float], radius: float) -> np.ndarray:
    """Versailles panels on a square grid centred on ``centre``, covering ``centre +- radius``."""
    panel, size = _versailles_panel(width, length)
    n = math.ceil(radius / size)
    offsets = [(centre[0] + i * size, centre[1] + j * size) for i in range(-n, n + 1) for j in range(-n, n + 1)]
    return np.concatenate([shapely.transform(panel, lambda pts, o=np.array(o): pts + o) for o in offsets])


_Layout = Callable[[float, float, tuple[float, float], float], np.ndarray]
_LAYOUTS: dict[str, _Layout] = {
    "herringbone": _planks,
    "chevron": _chevron,
    "double": _double_planks,
    "versailles": _versailles,
}


def _rotate(geoms: np.ndarray, degrees: float, centre: tuple[float, float]) -> np.ndarray:
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    centre_arr = np.array(centre)
    return shapely.transform(geoms, lambda pts: (pts - centre_arr) @ np.array([[c, s], [-s, c]]) + centre_arr)


def generate(params: HerringboneParams) -> Pattern:
    """Build the parquet pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    width, length = p.plank_width_mm, p.ratio * p.plank_width_mm
    centre = (p.width_mm / 2, p.height_mm / 2)
    radius = math.hypot(p.width_mm, p.height_mm) / 2 + length

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    planks = _rotate(_LAYOUTS[p.style](width, length, centre, radius), float(p.angle), centre)
    planks = planks[shapely.intersects(planks, inner)]
    cells = shapely.intersection(planks, inner)
    holes = cells_to_holes(
        cells,
        line_mm=p.line_mm,
        radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
        min_gap_mm=p.min_gap_mm,
    )

    meta: dict[str, object] = {
        "plank_width_mm": round(width, 4),
        "plank_length_mm": round(length, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "angle": p.angle,
        "style": p.style,
        "planks": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "herringbone", meta)
