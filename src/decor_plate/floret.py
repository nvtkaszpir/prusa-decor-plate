"""Floret pentagonal pattern: rosettes of six rounded pentagonal holes in black borders.

The floret pentagonal tiling is the dual of the snub hexagonal (snub trihexagonal) tiling. The
snub tiling's vertices are a unit triangular lattice with one point in seven removed: the removed
points, where ``(3 m + n) % 7 == 0`` in lattice coordinates ``m e1 + n e2``, are hexagon centres.
Every remaining lattice point ``v`` becomes one pentagon: its single hexagon-centre neighbour ``c``
(the rosette centre, a 60 degree corner shared by six pentagons) plus the centroids of the four
lattice triangles around ``v`` that do not touch ``c``. Each pentagon has an incircle of diameter
equal to the lattice step, centred on ``v``.

Styles (see https://en.wikipedia.org/wiki/Snub_trihexagonal_tiling and
https://en.wikipedia.org/wiki/Deltoidal_trihexagonal_tiling):

- ``floret``: the floret pentagonal tiling, one hole per pentagon.
- ``flower``: each six-pentagon rosette is one six-petal flower hole; the petals are parted by
  short black spokes along the rosette's inner edges that stop short of the centre.
- ``snub``: the snub trihexagonal tiling 3.3.3.3.6 itself (the floret's dual) on the same lattice,
  one hole per triangle and per hexagon.
- ``kite``: the deltoidal trihexagonal tiling, the other classic six-petal flower tiling (dual of
  3.4.6.4): hexagonal flowers of six 60-90-120-90 kites on a triangular lattice.

A flower (rosette, hexagon) centre sits on the sheet centre. Cells are clipped to the inner area and
turned into holes with ``cells_to_holes`` (inset by half the border, opened with the fillet radius),
which makes the contest rules hold by construction; edge cells too small to keep a hole stay solid.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from shapely.geometry import LineString, MultiLineString
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import (
    cells_to_holes,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    open_holes,
)
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Style = Literal["floret", "flower", "snub", "kite"]

ROSETTE_RADIUS = math.sqrt(7 / 3)
"""Distance from a rosette centre to its farthest outline vertex, in lattice steps."""

NARROWEST: dict[str, float] = {
    "floret": 1 / (2 * ROSETTE_RADIUS),  # pentagon incircle = lattice step
    "flower": 1 / (2 * ROSETTE_RADIUS * math.sqrt(3)),  # neck between spoke tips = step / sqrt(3)
    "snub": 1 / (2 * ROSETTE_RADIUS * math.sqrt(3)),  # triangle incircle = step / sqrt(3)
    "kite": math.sqrt(3) / (2 * (1 + math.sqrt(3))),  # kite incircle = spacing / (1 + sqrt(3))
}
"""Narrowest white width of each style's cells (incircle or flower neck) per mm of ``size_mm``."""

HOLE_MARGIN_MM = 0.1
"""Extra width of the narrowest cell part beyond border and fillet so full cells keep a visible hole."""

NEIGHBOURS = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
"""Lattice-coordinate steps to the six neighbours at 0, 60, ..., 300 degrees."""


@dataclass(frozen=True)
class FloretParams:
    size_mm: float = 24.0  # flower (6-pentagon rosette / 6-kite hexagon) diameter, vertex to opposite vertex
    line_mm: float = 2.0  # width of the black border between neighbouring holes
    corner_mm: float = 1.0  # fillet radius of the hole corners
    style: Style = "floret"  # floret pentagons | flower rosette holes | snub 3.3.3.3.6 | kite deltoidal flowers
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def lattice_step(size_mm: float) -> float:
    """Triangular lattice step (snub tiling edge, pentagon incircle diameter) for a rosette diameter."""
    return size_mm / (2 * ROSETTE_RADIUS)


def kite_spacing(size_mm: float) -> float:
    """Distance between neighbouring kite-flower centres for a flower (hexagon) diameter."""
    return size_mm * math.sqrt(3) / 2


def _validate(p: FloretParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    required = (p.line_mm + 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM) / NARROWEST[p.style]
    if p.size_mm < required:
        raise ValueError(
            f"size_mm {p.size_mm:g} is too small for style {p.style}: the hole left inside each cell's {p.line_mm:g} mm"
            f" border must be at least min_gap {p.min_gap_mm:g} mm and fit corner {p.corner_mm:g} mm;"
            f" use size_mm >= {math.ceil(required * 10) / 10:g}"
        )


def _lattice(p: FloretParams, step: float, reach: float) -> Iterator[tuple[int, int, float, float]]:
    """Triangular lattice points ``(m, n, x, y)`` within ``reach`` of the inner area, ``(0, 0)`` on the sheet centre."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    cx, cy = p.width_mm / 2, p.height_mm / 2
    row = step * math.sqrt(3) / 2
    n_lo, n_hi = math.floor((y0 - cy - reach) / row), math.ceil((y1 - cy + reach) / row)
    for n in range(n_lo, n_hi + 1):
        m_lo, m_hi = math.floor((x0 - cx - reach) / step - n / 2), math.ceil((x1 - cx + reach) / step - n / 2)
        for m in range(m_lo, m_hi + 1):
            yield m, n, cx + (m + n / 2) * step, cy + n * row


def _offset(dm: int, dn: int, step: float) -> tuple[float, float]:
    """Position of the lattice-coordinate step ``(dm, dn)`` relative to its start."""
    return (dm + dn / 2) * step, dn * step * math.sqrt(3) / 2


def _is_centre(m: int, n: int) -> bool:
    """Whether ``(m, n)`` is a hexagon centre of the snub tiling (a rosette centre of the floret)."""
    return (3 * m + n) % 7 == 0


def _pentagon(m: int, n: int, x: float, y: float, step: float) -> ShapelyPolygon:
    """The floret pentagon of lattice point ``(m, n)`` at ``(x, y)``, walking its corners by angle.

    Odd multiples of 30 degrees point at lattice-triangle centroids; the neighbour direction
    ``60 j`` is the rosette centre, which replaces the two centroids of the triangles it touches.
    """
    j = next(k for k, (dm, dn) in enumerate(NEIGHBOURS) if _is_centre(m + dm, n + dn))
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


def _rosette(m: int, n: int, x: float, y: float, step: float) -> tuple[ShapelyPolygon, list[LineString]]:
    """Outline of the six pentagons around rosette centre ``(m, n)`` and its six petal-parting spokes.

    The rosette is star-shaped around its centre, so its outline is its pentagons' outer corners
    sorted by angle. Each inner edge runs from the centre to a corner ``step / sqrt(3)`` from a
    pentagon's lattice point, 90 degrees off the centre direction; its spoke keeps the outer half.
    """
    corners: dict[tuple[float, float], float] = {}
    spokes: list[LineString] = []
    for dm, dn in NEIGHBOURS:
        ox, oy = _offset(dm, dn, step)
        for px, py in _pentagon(m + dm, n + dn, x + ox, y + oy, step).exterior.coords[:-1]:
            if math.hypot(px - x, py - y) > step / 2:  # skip the shared centre corner
                corners[(round(px, 9), round(py, 9))] = math.atan2(py - y, px - x)
        d = math.hypot(ox, oy)
        ex, ey = x + ox - oy / d * step / math.sqrt(3), y + oy + ox / d * step / math.sqrt(3)
        spokes.append(LineString([((x + ex) / 2, (y + ey) / 2), (ex, ey)]))
    return ShapelyPolygon(sorted(corners, key=corners.__getitem__)), spokes


def _florets(p: FloretParams) -> list[ShapelyPolygon]:
    step = lattice_step(p.size_mm)
    return [
        _pentagon(m, n, x, y, step)
        for m, n, x, y in _lattice(p, step, step * ROSETTE_RADIUS)
        if not _is_centre(m, n)
    ]


def _rosettes(p: FloretParams) -> list[tuple[ShapelyPolygon, list[LineString]]]:
    step = lattice_step(p.size_mm)
    return [_rosette(m, n, x, y, step) for m, n, x, y in _lattice(p, step, step * ROSETTE_RADIUS) if _is_centre(m, n)]


def _snub(p: FloretParams) -> list[ShapelyPolygon]:
    """Hexagons around the removed lattice points and the lattice triangles that avoid them."""
    step = lattice_step(p.size_mm)
    cells: list[ShapelyPolygon] = []
    for m, n, x, y in _lattice(p, step, step):
        if _is_centre(m, n):
            cells.append(ShapelyPolygon([(x + dx, y + dy) for dx, dy in (_offset(*d, step) for d in NEIGHBOURS)]))
        for tri in (((0, 0), (1, 0), (0, 1)), ((1, 0), (1, 1), (0, 1))):
            if not any(_is_centre(m + dm, n + dn) for dm, dn in tri):
                cells.append(ShapelyPolygon([(x + dx, y + dy) for dx, dy in (_offset(*d, step) for d in tri)]))
    return cells


def _kites(p: FloretParams) -> list[ShapelyPolygon]:
    """Six kites per lattice point: centre, edge midpoint, triangle centroid, next edge midpoint."""
    a = kite_spacing(p.size_mm)
    cells: list[ShapelyPolygon] = []
    for _, _, x, y in _lattice(p, a, a / math.sqrt(3)):
        for k in range(6):
            corners = [(x, y)]
            for deg, dist in ((60 * k, a / 2), (60 * k + 30, a / math.sqrt(3)), (60 * k + 60, a / 2)):
                r = math.radians(deg)
                corners.append((x + dist * math.cos(r), y + dist * math.sin(r)))
            cells.append(ShapelyPolygon(corners))
    return cells


def tile(params: FloretParams) -> list[ShapelyPolygon]:
    """Unclipped cells of the style (pentagons, rosettes, snub triangles and hexagons, kites) over the inner area."""
    p = params
    if p.style == "floret":
        cells = _florets(p)
    elif p.style == "flower":
        cells = [outline for outline, _ in _rosettes(p)]
    elif p.style == "snub":
        cells = _snub(p)
    else:
        cells = _kites(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return [c for c in cells if c.bounds[2] > x0 and c.bounds[0] < x1 and c.bounds[3] > y0 and c.bounds[1] < y1]


def _flower_holes(p: FloretParams, inner: ShapelyPolygon, radius_mm: float) -> list[Polygon]:
    """Rosettes inset by half the border, minus their spokes buffered to the border width, then opened."""
    shapes = []
    for outline, spokes in _rosettes(p):
        cell = outline.intersection(inner)
        if not cell.is_empty:
            petals = cell.buffer(-p.line_mm / 2, join_style="mitre")
            shapes.append(petals.difference(MultiLineString(spokes).buffer(p.line_mm / 2)))
    return open_holes(shapes, inset_mm=0.0, radius_mm=radius_mm, min_feature_mm=p.min_feature_mm)


def generate(params: FloretParams) -> Pattern:
    """Build the floret pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    radius = fillet_radius(p.corner_mm, p.min_gap_mm)
    if p.style == "flower":
        holes = _flower_holes(p, inner, radius)
    else:
        cells = [c for c in (cell.intersection(inner) for cell in tile(p)) if not c.is_empty]
        holes = cells_to_holes(cells, line_mm=p.line_mm, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "size_mm": round(p.size_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "style": p.style,
        "cells": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "floret", meta)
