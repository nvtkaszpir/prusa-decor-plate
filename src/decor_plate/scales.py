"""Fish scales: overlapping rows of circles (or roof shingles), each row covering the visible part of the row behind it.

Circles of radius ``radius_mm`` sit in rows ``ROW_PITCH * radius`` apart, ``2 * radius`` apart within a
row, every other row shifted by half a period; the middle circle is centred on the sheet centre. Rows
further down the sheet lie in front, so the visible scale of a circle is the circle minus every circle
of the rows in front of it. Visible scales tile the plane: each point belongs to the front-most circle
covering it, and circles of one row only touch.

* ``scallop``: each visible scale, clipped to the inner area, is a cell turned into a hole by
  ``cells_to_holes`` (inset by half the black outline, opened with the fillet radius).
* ``seigaiha`` (Japanese wave): each visible scale holds concentric white arc bands of width ``band_mm``
  around its circle centre, separated by ``line_mm`` black rings and clipped to the scale inset by
  ``line_mm / 2``, so the scale outline stays black. Every band piece is a hole opened by ``open_holes``.
* ``pointed`` (dragon scale): the top half of every circle is replaced by a pointed (ogival) arch, the
  lens of two circles of radius ``OGIVE_RADIUS * radius`` through the circle's left and right points; the
  shape still contains the circle, so the visible scales tile the plane. Cells become holes as in ``scallop``.
* ``shingle`` (beaver-tail roof shingles): ``2 * radius`` x ``radius`` rectangles in rows offset by half a
  shingle, the lower corners rounded with ``SHINGLE_CORNER * radius``; cells become holes as in ``scallop``.
* ``nested``: every scallop scale holds one inner scale outline, the scale inset by
  ``line_mm / 2 + band_mm``, ``line_mm`` wide. A ``line_mm`` wide black bridge at the bottom of the
  scale crosses the white band between the two outlines, so the band is a C (no material island) and
  the inner outline joins the outer one; the core inside the inner outline is a second hole.

Shapes follow the fish-scale, dragon-scale and beaver-tail shingle styles of decorative roofing
(https://spenglerindustries.com/diamond-shingles-fish-scale-shingles-dragon-scale-shingles-beaver-tail-shingles).

Why the contest rules hold: holes of neighbouring scales lie in disjoint cells inset by ``line_mm / 2``,
so they are >= ``line_mm`` apart; bands of one scale are ``line_mm`` apart radially (outer arcs are
inscribed and inner arcs circumscribed polygons, so the polygons stay inside the true annuli); the nested
band and core are the scale inset by distances ``line_mm`` apart; pieces
of one band are separated by ``open_holes``; a final STRtree pass drops the smaller of any two holes
closer than ``min_feature_mm``. Holes are opened with radius >= ``min_gap / 2`` and disjoint inside the
inner rectangle; ``open_holes`` fills interior rings (a nested band left closed by clipping swallows its
inner outline, and its core is then dropped), so the material stays one region with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely import Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_box, open_holes, separated
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

ROW_PITCH = 0.5
"""Distance between scale rows as a fraction of the radius (the classic seigaiha proportion)."""

SCALE_INRADIUS = 0.45
"""Radius of the largest disk inside a visible scale, as a fraction of the scale radius.

The disk centred ``t * radius`` above the circle centre touching the circle top (radius ``1 - t``) and the
two circles of the next row (centres at ``(+-1, 1/2)``) satisfies ``1 + (t + 1/2)^2 = (2 - t)^2``: ``t = 0.55``.

The same value holds for ``pointed`` scales (``0.451``, measured with ``shapely.maximum_inscribed_circle``)
and is below the ``0.5`` of a shingle, so one size check serves every style.
"""

OGIVE_RADIUS = 2.0
"""Radius of the arcs of a pointed scale as a fraction of the scale radius; the tip is ``sqrt(3)`` radii high."""

SHINGLE_CORNER = 0.4
"""Radius of the rounded lower shingle corners as a fraction of the scale radius (the shingle height)."""

SNAP_GRID_MM = 1e-6
"""Grid that shingle outlines are snapped to before insetting."""

CIRCLE_QUAD_SEGS = 32
"""Segments per quarter circle for scale outlines and arc bands."""

HOLE_MARGIN_MM = 0.1
"""Extra width beyond the outline and fillet so every scale and band keeps a visible hole."""

SEPARATION_TOL_MM = 1e-3
"""Slack for the final separation check: hole coordinates are rounded to 1e-4 mm."""


@dataclass(frozen=True)
class ScalesParams:
    # scallop: one hole per scale; seigaiha: concentric arc bands; pointed: dragon scales with ogival tips;
    # shingle: rounded-corner roof shingles in offset rows; nested: scallop with one inner scale outline
    style: Literal["scallop", "seigaiha", "pointed", "shingle", "nested"] = "seigaiha"
    radius_mm: float = 12.0  # scale (circle) radius
    line_mm: float = 1.8  # black scale outline and ring width
    band_mm: float = 1.8  # seigaiha arc band / nested white band width
    corner_mm: float = 0.8  # fillet radius of the hole corners (raised to min_gap / 2 if smaller)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _validate(p: ScalesParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    radius = fillet_radius(p.corner_mm, p.min_gap_mm)
    required = (p.line_mm / 2 + radius + HOLE_MARGIN_MM) / SCALE_INRADIUS
    if p.radius_mm < required:
        raise ValueError(
            f"radius_mm {p.radius_mm:g} is too small: a visible scale is only {2 * SCALE_INRADIUS * p.radius_mm:.3g} mm"
            f" across, too little for the {p.line_mm:g} mm outline and a min_gap {p.min_gap_mm:g} mm hole with"
            f" corner {p.corner_mm:g} mm; use radius_mm >= {_round_up(required):g}"
        )
    min_band = 2 * radius + HOLE_MARGIN_MM
    if p.style in ("seigaiha", "nested") and p.band_mm < min_band:
        raise ValueError(
            f"band_mm {p.band_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm with corner {p.corner_mm:g} mm;"
            f" use band_mm >= {_round_up(min_band):g}"
        )


def _ogive(centre: Point, r: float) -> BaseGeometry:
    """Circle of radius ``r`` whose top half is a pointed arch of radius ``OGIVE_RADIUS * r`` (y points down)."""
    big, offset = OGIVE_RADIUS * r, (OGIVE_RADIUS - 1) * r
    lens = Point(centre.x - offset, centre.y).buffer(big, quad_segs=CIRCLE_QUAD_SEGS).intersection(
        Point(centre.x + offset, centre.y).buffer(big, quad_segs=CIRCLE_QUAD_SEGS)
    )
    top = lens.intersection(shapely.box(centre.x - r, centre.y - big, centre.x + r, centre.y))
    return top.union(centre.buffer(r, quad_segs=CIRCLE_QUAD_SEGS))


def _scales(p: ScalesParams, inner: ShapelyPolygon) -> list[tuple[Point, BaseGeometry]]:
    """``(centre, visible scale clipped to inner)`` for every scale reaching the inner area."""
    r, dy = p.radius_mm, ROW_PITCH * p.radius_mm
    cx, cy = p.width_mm / 2, p.height_mm / 2
    pointed = p.style == "pointed"
    reach = math.sqrt(OGIVE_RADIUS**2 - (OGIVE_RADIUS - 1) ** 2) * r if pointed else r
    # Pad by two radii beyond the reach: scales reach ``reach`` up and are covered by shapes two radii away.
    n_cols = math.ceil((p.width_mm / 2 + 3 * r) / (2 * r))
    n_rows = math.ceil((p.height_mm / 2 + 2 * r + reach) / dy)
    centres = [
        Point(cx + 2 * r * i + (r if j % 2 else 0.0), cy + j * dy)
        for j in range(-n_rows, n_rows + 1)
        for i in range(-n_cols, n_cols + 1)
    ]
    shapes = (
        np.array([_ogive(c, r) for c in centres])
        if pointed
        else shapely.buffer(np.array(centres), r, quad_segs=CIRCLE_QUAD_SEGS)
    )
    rows = np.repeat(np.arange(-n_rows, n_rows + 1), 2 * n_cols + 1)
    behind, front = shapely.STRtree(shapes).query(shapes, predicate="intersects")
    in_front = rows[front] > rows[behind]
    covers: list[list[int]] = [[] for _ in centres]
    for a, b in zip(behind[in_front].tolist(), front[in_front].tolist(), strict=True):
        covers[a].append(b)
    scales: list[tuple[Point, BaseGeometry]] = []
    for k, centre in enumerate(centres):
        if not shapes[k].intersects(inner):
            continue
        visible = shapes[k].difference(shapely.union_all(shapes[covers[k]])).intersection(inner)
        if not visible.is_empty:
            scales.append((centre, visible))
    return scales


def _shingles(p: ScalesParams, inner: ShapelyPolygon) -> list[BaseGeometry]:
    """Shingle cells clipped to inner: ``2 * radius`` x ``radius`` with rounded lower corners, rows offset."""
    r, rho = p.radius_mm, SHINGLE_CORNER * p.radius_mm
    cx, cy = p.width_mm / 2, p.height_mm / 2
    n_cols = math.ceil((p.width_mm / 2 + 2 * r) / (2 * r))
    n_rows = math.ceil((p.height_mm / 2 + r) / r)
    cells: list[BaseGeometry] = []
    for j in range(-n_rows, n_rows + 1):
        y0 = cy + (j - 0.5) * r
        for i in range(-n_cols, n_cols + 1):
            x0 = cx + (2 * i - 1 + (j % 2)) * r
            x1, y1 = x0 + 2 * r, y0 + r
            rounded = shapely.box(x0 + rho, y0 + rho, x1 - rho, y1 - rho).buffer(rho, quad_segs=CIRCLE_QUAD_SEGS)
            # Snapping merges the float-noise vertex pairs where the arcs meet the straight sides.
            shingle = shapely.set_precision(rounded.union(shapely.box(x0, y0, x1, y0 + r / 2)), SNAP_GRID_MM)
            cell = shingle.intersection(inner)
            if not cell.is_empty:
                cells.append(cell)
    return cells


def _disk(centre: Point, radius: float, *, circumscribed: bool) -> BaseGeometry:
    """Polygonal disk; inscribed (vertices on the circle) or circumscribed (edges touch the circle)."""
    scale = 1 / math.cos(math.pi / (4 * CIRCLE_QUAD_SEGS)) if circumscribed else 1.0
    return centre.buffer(radius * scale, quad_segs=CIRCLE_QUAD_SEGS)


def _bands(centre: Point, scale: BaseGeometry, p: ScalesParams) -> list[BaseGeometry]:
    """Concentric white bands around ``centre`` clipped to the scale inset by half the outline."""
    inset = scale.buffer(-p.line_mm / 2, join_style="mitre")
    bands: list[BaseGeometry] = []
    outer = p.radius_mm - p.line_mm / 2
    while outer > 0:
        band = _disk(centre, outer, circumscribed=False)
        if outer > p.band_mm:
            band = band.difference(_disk(centre, outer - p.band_mm, circumscribed=True))
        piece = band.intersection(inset)
        if not piece.is_empty:
            bands.append(piece)
        outer -= p.band_mm + p.line_mm
    return bands


def _nested(centre: Point, scale: BaseGeometry, p: ScalesParams) -> list[BaseGeometry]:
    """White band between the scale outline and the inner outline, cut by the bottom bridge, and the core."""
    outer = scale.buffer(-p.line_mm / 2, join_style="mitre")
    # Inset by line/2 + band, opened by line/2: the acute side tips are rounded, so the inner black and
    # the ring between band and core stay >= line_mm wide.
    inner_black = scale.buffer(-(p.line_mm + p.band_mm), join_style="mitre").buffer(
        p.line_mm / 2, quad_segs=CIRCLE_QUAD_SEGS
    )
    core = inner_black.buffer(-p.line_mm, quad_segs=CIRCLE_QUAD_SEGS)
    # The scale's lowest point below its centre is the top of the circle two rows in front, at centre.y.
    bridge = shapely.box(
        centre.x - p.line_mm / 2, centre.y - (p.line_mm + p.band_mm), centre.x + p.line_mm / 2, centre.y + p.line_mm
    )
    return [outer.difference(inner_black).difference(bridge), core]


def generate(params: ScalesParams) -> Pattern:
    """Build the fish-scale pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    radius = fillet_radius(p.corner_mm, p.min_gap_mm)
    if p.style == "shingle":
        cells = _shingles(p, inner)
        holes = cells_to_holes(cells, line_mm=p.line_mm, radius_mm=radius, min_feature_mm=p.min_feature_mm)
        n_scales = len(cells)
    else:
        scales = _scales(p, inner)
        n_scales = len(scales)
        if p.style in ("scallop", "pointed"):
            holes = cells_to_holes(
                [scale for _, scale in scales], line_mm=p.line_mm, radius_mm=radius, min_feature_mm=p.min_feature_mm
            )
        else:
            pieces = _bands if p.style == "seigaiha" else _nested
            regions = [piece for centre, scale in scales for piece in pieces(centre, scale, p)]
            cut = open_holes(regions, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
            shapes = [ShapelyPolygon(h) for h in cut]
            holes = [cut[i] for i in separated(shapes, p.min_feature_mm, tolerance_mm=SEPARATION_TOL_MM)]
    meta: dict[str, object] = {
        "style": p.style,
        "radius_mm": round(p.radius_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "band_mm": round(p.band_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "scales": n_scales,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "scales", meta)
