"""Leaded glass: white glass panes held in a network of black lead cames.

Every layout builds a tiling of pane cells (clipped to the inner area) and turns it into holes with
``cells_to_holes``: each cell is inset by half the came, so neighbouring panes stay ``came_mm`` apart and
the came network, which reaches the frame everywhere, stays one connected black region. Panes too thin
to keep a rule-abiding hole after the inset and opening stay solid lead.

Layouts follow traditional leadlight glazing (https://en.wikipedia.org/wiki/Leadlight,
https://www.bronzecasements.com/articles/a-guide-to-traditional-leadlights/):

- ``quarries``: the lattice window of diamond "quarrels", taller than wide, set diagonally in the lead
  (the diaper pattern, cheapest to cut from a crown of glass).
- ``rondels``: spun bullseye roundels in hexagonal packing; the in-between spaces are filled with small
  curved-triangle pieces, split by the lead joining neighbouring roundels
  (https://ikostudio.it/en/spun-rondels-stained-glass/, http://www.lamberts.de/en/products/genuine-rondels/).
- ``margin``: Regency/Victorian margin lights - each sash light is a large clear centre framed by narrow
  border strips with small corner squares
  (https://chameleon-restoration.co.uk/blog/types-of-sash-windows/,
  https://www.hull.gov.uk/downloads/file/2419/conservation-and-renewal-of-timber-windows).
- ``geometric_panel``: an Arts & Crafts / Prairie School panel repeated as modules: a central square
  inside an overlapping circle, cross bands running out to the module edges and small squares where
  the modules meet (https://www.finehomebuilding.com/2025/05/29/windows-common-to-the-arts-crafts-era).
- ``tiffany_shards``: irregular straight-cut shards as in copper-foil (Tiffany) work: a jittered-grid
  Voronoi tessellation with random straight cuts through some of its cells
  (https://paperpuppets.co.uk/leaded-windows/).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, split, unary_union

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

Layout = Literal["quarries", "rondels", "margin", "geometric_panel", "tiffany_shards"]

HOLE_MARGIN_MM = 0.1
"""Extra pane width beyond came and fillet so the smallest designed pane keeps a visible hole."""

QUARRY_ASPECT = 1.6
"""Height / width of a quarry diamond."""

CIRCLE_QUAD_SEGS = 16
"""Segments per quarter circle of roundels and panel circles."""

MARGIN_PANEL_PANES = (4.0, 5.0)
"""Nominal sash-light width and height in panes; the lights are stretched to fill the inner area."""

MARGIN_STRIP_PANES = 1 / 3
"""Margin strip width (and corner square side) in panes."""

MODULE_PANES = 3.0
"""Nominal ``geometric_panel`` module side in panes; modules are stretched to fill the inner area."""

PANEL_SQUARE = 1 / 6
"""Half side of a module's central square, as a fraction of the module side."""

PANEL_CIRCLE = 1.7
"""Radius of a module's circle relative to the central square's half side (it crosses the cross bands)."""

PANEL_CORNER = 1 / 8
"""Half side of the squares on the module corners, as a fraction of the module side."""

SHARD_JITTER = 0.35
"""Maximum jitter of the shard seed points, as a fraction of the pane size."""

SHARD_CUT_PROBABILITY = 0.5
"""Chance that a Voronoi shard is split by a random straight cut."""

SMALLEST_PANE: dict[str, float] = {
    "quarries": QUARRY_ASPECT / math.hypot(1.0, QUARRY_ASPECT),
    "rondels": 1.0,
    "margin": MARGIN_STRIP_PANES,
    "geometric_panel": 2 * PANEL_CORNER * MODULE_PANES,
    "tiffany_shards": 0.5,
}
"""Width of each layout's smallest designed pane per unit ``pane_mm`` (quarry in-diameter, margin strip, ...)."""

PANES_ACROSS_MIN = 2.0
"""The inner area must be at least this many panes across in both directions."""


@dataclass(frozen=True)
class LeadedParams:
    layout: Layout = "quarries"  # quarries (diamond lattice) | rondels | margin (sash lights) | geometric_panel | tiffany_shards
    pane_mm: float = 24.0  # nominal pane size: diamond width, roundel diameter, shard spacing, ...
    came_mm: float = 2.0  # width of the black lead came between neighbouring panes
    seed: int = 0  # random seed of the tiffany_shards layout
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _radius(p: LeadedParams) -> float:
    return fillet_radius(0.0, p.min_gap_mm)


def _validate(p: LeadedParams) -> None:
    if p.came_mm < p.min_feature_mm:
        raise ValueError(
            f"came_mm {p.came_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use came_mm >= {p.min_feature_mm:g}"
        )
    smallest = (p.came_mm + 2 * _radius(p) + HOLE_MARGIN_MM) / SMALLEST_PANE[p.layout]
    if p.pane_mm < smallest:
        raise ValueError(
            f"pane_mm {p.pane_mm:g} is too small for layout {p.layout!r} with came {p.came_mm:g} mm: its smallest panes"
            f" would close up; use pane_mm >= {math.ceil(smallest * 10) / 10:g} or a thinner came"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    largest = min(x1 - x0, y1 - y0) / PANES_ACROSS_MIN
    if p.pane_mm > largest:
        raise ValueError(
            f"pane_mm {p.pane_mm:g} is too large for the {x1 - x0:g} x {y1 - y0:g} mm inner area;"
            f" use pane_mm <= {math.floor(largest * 10) / 10:g}"
        )


def _span(lo: float, hi: float, centre: float, step: float) -> range:
    """Lattice indices ``k`` whose positions ``centre + k * step`` cover ``[lo, hi]`` with one step to spare."""
    return range(math.floor((lo - centre) / step) - 1, math.ceil((hi - centre) / step) + 2)


def _quarries(p: LeadedParams, inner: ShapelyPolygon) -> list[BaseGeometry]:
    """Diamonds of width ``pane_mm`` and height ``QUARRY_ASPECT * pane_mm``, one centred on the sheet centre."""
    x0, y0, x1, y1 = inner.bounds
    cx, cy = p.width_mm / 2, p.height_mm / 2
    hw, hh = p.pane_mm / 2, QUARRY_ASPECT * p.pane_mm / 2
    cells = []
    for j in _span(y0, y1, cy, hh):
        for i in _span(x0, x1, cx, p.pane_mm):
            x, y = cx + i * p.pane_mm + (hw if j % 2 else 0.0), cy + j * hh
            cells.append(ShapelyPolygon([(x - hw, y), (x, y - hh), (x + hw, y), (x, y + hh)]))
    return cells


def _rondels(p: LeadedParams, inner: ShapelyPolygon) -> list[BaseGeometry]:
    """Roundels of diameter ``pane_mm`` on a triangular lattice of pitch ``pane_mm + came_mm``.

    Each lattice triangle minus its three roundels is one in-between piece; the triangle edges cross the
    narrow necks between neighbouring roundels, so the pieces are separate cells.
    """
    x0, y0, x1, y1 = inner.bounds
    cx, cy = p.width_mm / 2, p.height_mm / 2
    pitch, r = p.pane_mm + p.came_mm, p.pane_mm / 2
    row = pitch * math.sqrt(3) / 2

    def centre(i: int, j: int) -> tuple[float, float]:
        return cx + (i + j / 2) * pitch, cy + j * row

    cells: list[BaseGeometry] = []
    for j in _span(y0, y1, cy, row):
        shift = math.floor(j / 2)
        for i in _span(x0, x1, cx, pitch):
            i -= shift
            a, b, c, d = centre(i, j), centre(i + 1, j), centre(i, j + 1), centre(i - 1, j + 1)
            discs = [Point(q).buffer(r, quad_segs=CIRCLE_QUAD_SEGS) for q in (a, b, c, d)]
            cells.append(discs[0])
            cells.append(ShapelyPolygon([a, b, c]).difference(unary_union(discs[:3])))
            cells.append(ShapelyPolygon([a, c, d]).difference(unary_union([discs[0], discs[2], discs[3]])))
    return cells


def _divisions(length: float, nominal: float) -> list[float]:
    """Evenly spaced cuts of ``length`` into the whole number of parts closest to ``nominal`` (at least one)."""
    n = max(1, round(length / nominal))
    return [length * k / n for k in range(n + 1)]


def _margin(p: LeadedParams, inner: ShapelyPolygon) -> list[BaseGeometry]:
    """Sash lights filling the inner area, each a centre pane framed by margin strips and corner squares."""
    x0, y0, x1, y1 = inner.bounds
    m = MARGIN_STRIP_PANES * p.pane_mm
    xs = [x0 + t for t in _divisions(x1 - x0, MARGIN_PANEL_PANES[0] * p.pane_mm)]
    ys = [y0 + t for t in _divisions(y1 - y0, MARGIN_PANEL_PANES[1] * p.pane_mm)]
    cells: list[BaseGeometry] = []
    for ax, bx in zip(xs, xs[1:]):
        for ay, by in zip(ys, ys[1:]):
            gx, gy = (ax, ax + m, bx - m, bx), (ay, ay + m, by - m, by)
            cells.extend(shapely.box(gx[i], gy[j], gx[i + 1], gy[j + 1]) for i in range(3) for j in range(3))
    return cells


def _geometric_panel(p: LeadedParams, inner: ShapelyPolygon) -> list[BaseGeometry]:
    """Faces of the panel's lead linework: module grid, cross bands, central squares, circles, corner squares."""
    x0, y0, x1, y1 = inner.bounds
    xs = [x0 + t for t in _divisions(x1 - x0, MODULE_PANES * p.pane_mm)]
    ys = [y0 + t for t in _divisions(y1 - y0, MODULE_PANES * p.pane_mm)]
    side = min(xs[1] - xs[0], ys[1] - ys[0])
    a, c = PANEL_SQUARE * side, PANEL_CORNER * side
    lines: list[BaseGeometry] = [inner.exterior]
    lines += [LineString([(x, y0), (x, y1)]) for x in xs] + [LineString([(x0, y), (x1, y)]) for y in ys]
    for ax, bx in zip(xs, xs[1:]):
        for ay, by in zip(ys, ys[1:]):
            mx, my = (ax + bx) / 2, (ay + by) / 2
            lines += [LineString([(mx + s, ay), (mx + s, by)]) for s in (-a, a)]
            lines += [LineString([(ax, my + s), (bx, my + s)]) for s in (-a, a)]
            lines.append(Point(mx, my).buffer(PANEL_CIRCLE * a, quad_segs=CIRCLE_QUAD_SEGS).exterior)
    lines += [shapely.box(x - c, y - c, x + c, y + c).exterior.intersection(inner) for x in xs for y in ys]
    faces = polygonize(unary_union(lines))
    return [f for f in faces if inner.contains(f.representative_point())]


def _keeps_pane(piece: BaseGeometry, p: LeadedParams) -> bool:
    return not piece.buffer(-(p.came_mm / 2 + _radius(p) + HOLE_MARGIN_MM / 2)).is_empty


def _cut(cell: ShapelyPolygon, angle: float, p: LeadedParams) -> list[BaseGeometry]:
    """``cell`` split by a straight cut through its centroid at ``angle``, unless a piece would be too thin."""
    c = cell.centroid
    reach = math.dist(cell.bounds[:2], cell.bounds[2:])
    dx, dy = reach * math.cos(angle), reach * math.sin(angle)
    pieces = list(split(cell, LineString([(c.x - dx, c.y - dy), (c.x + dx, c.y + dy)])).geoms)
    return pieces if all(_keeps_pane(piece, p) for piece in pieces) else [cell]


def _tiffany_shards(p: LeadedParams, inner: ShapelyPolygon) -> list[BaseGeometry]:
    """Voronoi cells of jittered grid points, about half of them split by a random straight cut."""
    rng = np.random.default_rng(p.seed)
    x0, y0, x1, y1 = inner.bounds
    s = p.pane_mm
    gx, gy = np.meshgrid(np.arange(x0 - s / 2, x1 + s, s), np.arange(y0 - s / 2, y1 + s, s))
    points = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(-SHARD_JITTER, SHARD_JITTER, (gx.size, 2)) * s
    regions = shapely.voronoi_polygons(MultiPoint(points), extend_to=inner.buffer(2 * s), ordered=True)
    cells: list[BaseGeometry] = []
    for region in regions.geoms:
        cell = region.intersection(inner)
        cut, angle = rng.random() < SHARD_CUT_PROBABILITY, rng.uniform(0.0, math.pi)
        if cell.is_empty:
            continue
        cells.extend(_cut(cell, angle, p) if cut and isinstance(cell, ShapelyPolygon) else [cell])
    return cells


LAYOUTS = {
    "quarries": _quarries,
    "rondels": _rondels,
    "margin": _margin,
    "geometric_panel": _geometric_panel,
    "tiffany_shards": _tiffany_shards,
}


def generate(params: LeadedParams) -> Pattern:
    """Build the leaded-glass pattern; raises ``ValueError`` if the feature/gap or coverage rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    cells = (cell.intersection(inner) for cell in LAYOUTS[p.layout](p, inner))
    holes = cells_to_holes(
        [cell for cell in cells if not cell.is_empty],
        line_mm=p.came_mm,
        radius_mm=_radius(p),
        min_feature_mm=p.min_feature_mm,
    )
    material = 1.0 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"came_mm {p.came_mm:g} with pane_mm {p.pane_mm:g} leaves {material:.0%} lead, outside"
            f" {low:.0%}..{high:.0%}; use {'a thicker came or smaller panes' if material < low else 'a thinner came or larger panes'}"
        )
    meta: dict[str, object] = {
        "layout": p.layout,
        "pane_mm": round(p.pane_mm, 4),
        "came_mm": round(p.came_mm, 4),
        "seed": p.seed,
        "panes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "leaded", meta)
