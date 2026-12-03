"""Trellis pattern: classic wallpaper lattices of curved white cells in black borders.

Each style tiles the plane exactly with curved cells centred on the sheet centre:

* ``moroccan``: lanterns in brick-offset rows. The boundary between two rows is one wavy curve of
  semicircular domes, alternately up (the lower row's lantern tops) and down (the upper row's
  lantern bottoms), joined by flat shoulders; straight vertical sides split each row into lanterns.
  Every lantern is a ``size_mm``-wide box with a dome on top and bottom and a quarter-circle bite
  at each corner, where the neighbouring rows' domes poke in.
* ``quatrefoil``: four-lobed cells (four overlapping disks around a diamond core) on a square
  lattice of pitch ``size_mm``; neighbouring lobes are clipped flat where they meet, and the
  four-pointed stars left between four quatrefoils are filler cells.
* ``ogee``: a diamond lattice whose edges are S-curves (two point-reflected circular arcs), so the
  edges join into two families of crossing wavy lines and every cell is an onion arch, convex at
  the waist and drawn to a point at top and bottom.
* ``diamond``: the garden lattice of crossed diagonal laths, i.e. tall rhombi on a centred
  rectangular lattice; the fillet rounds the lath joints.
* ``fretwork``: a Chinese window fret (square-in-square lattice, cf. D. S. Dye, "A Grammar of
  Chinese Lattice", 1937): every ``size_mm`` square holds a central square pane ringed by four
  trapezoid panes whose mitred corner bars run diagonally to the outer grid.

Neighbouring cells share their curved edges point for point: moroccan cells slice one sampled row
curve, ogee edges are sampled from their lattice endpoints alone, and quatrefoil fillers are cut
from the very quatrefoil polygons. Each cell clipped to the inner area becomes a hole via
``cells_to_holes`` (inset by half the border, opened with the fillet radius), which makes the
contest rules hold by construction; edge cells too small to keep a hole stay solid.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import shapely
from shapely import affinity, box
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

Style = Literal["moroccan", "quatrefoil", "ogee", "diamond", "fretwork"]
Point2 = tuple[float, float]

ARC_SEGMENTS = 12
"""Straight segments per sampled arc (quarter dome, half S-curve)."""
PIECE_POINTS = 2 * ARC_SEGMENTS + 1
"""Sampled points per half-period piece of a moroccan row curve (both quarter domes, both flat ends)."""

DOME_RATIO = 0.2
"""Moroccan dome radius as a fraction of ``size_mm`` (< 1/4 keeps a flat shoulder between domes)."""

ROW_RATIO = 1.0
"""Moroccan row pitch as a fraction of ``size_mm``; lanterns are ``size * (ROW_RATIO + 2 * DOME_RATIO)`` tall."""

LOBE_RADIUS = 0.25
"""Quatrefoil lobe radius as a fraction of ``size_mm``."""

LOBE_OFFSET = 0.27
"""Quatrefoil lobe centre distance from the cell centre; ``LOBE_OFFSET + LOBE_RADIUS > 1/2`` gives flat necks."""

OGEE_ASPECT = 1.2
"""Ogee cell height over width (the horizontal period is ``size_mm``)."""

OGEE_TIP_DEG = 12.0
"""Interior angle of the ogee points; the S-curve bulge is the largest that keeps this tip angle."""

DIAMOND_ASPECT = 1.4
"""Diamond rhombus height over width (the horizontal period is ``size_mm``)."""

FRET_PANE = 0.5
"""Fretwork central pane side as a fraction of ``size_mm``; the trapezoids are ``(1 - FRET_PANE) / 2`` deep."""

CORE_RATIO: dict[str, float] = {
    "moroccan": 0.5,
    "quatrefoil": 0.29,
    "ogee": 0.35,
    "diamond": 0.4,
    "fretwork": 0.125,
}
"""Inradius of each style's smallest main cell (lantern box, quatrefoil filler, ogee waist, rhombus, fret trapezoid) per ``size_mm``."""

HOLE_MARGIN_MM = 0.1
"""Extra core inradius beyond half the border and the fillet so main cells keep a visible hole."""


@dataclass(frozen=True)
class TrellisParams:
    # Moroccan lantern trellis, quatrefoil (four-lobed) lattice, ogee (onion-arch) lattice,
    # diamond (crossed garden laths), fretwork (Chinese square-in-square fret)
    style: Style = "moroccan"
    # motif period: lantern width, quatrefoil pitch, ogee/diamond cell width, fret square
    size_mm: float = 24.0
    # width of the black border between neighbouring cells
    line_mm: float = 2.0
    # fillet radius of the hole corners (raised to min_gap / 2 if smaller)
    corner_mm: float = 1.0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: TrellisParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}; use corner_mm >= 0")
    required = (p.line_mm / 2 + fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM) / CORE_RATIO[p.style]
    if p.size_mm < required:
        raise ValueError(
            f"size_mm {p.size_mm:g} is too small for the {p.style} style: the hole left inside the {p.line_mm:g} mm"
            f" border must be at least min_gap {p.min_gap_mm:g} mm wide and fit corner {p.corner_mm:g} mm;"
            f" use size_mm >= {math.ceil(required * 10) / 10:g}"
        )


def _index_range(lo: float, hi: float, centre: float, pitch: float) -> range:
    """Lattice indices ``n`` with ``centre + n * pitch`` covering ``[lo, hi]`` plus two pitches of margin."""
    return range(math.floor((lo - centre) / pitch) - 2, math.ceil((hi - centre) / pitch) + 3)


def _row_curve(base_y: float, row: int, cx: float, knots: range, size: float) -> list[Point2]:
    """Boundary above moroccan row ``row``: domes up at that row's lantern centres, down between them.

    Knot ``m`` sits at ``x = cx + m * size / 2``; its point has index ``(m - knots.start) * PIECE_POINTS``.
    """
    r, half = DOME_RATIO * size, size / 2
    quarter = [math.pi / 2 * t / ARC_SEGMENTS for t in range(ARC_SEGMENTS + 1)]
    points: list[Point2] = []
    for m in knots[:-1]:
        x0, x1 = cx + m * half, cx + (m + 1) * half
        up = 1.0 if (m - row) % 2 == 0 else -1.0  # +1: dome bulges up (towards smaller y) at knot m
        points.extend((x0 + r * math.sin(a), base_y - up * r * math.cos(a)) for a in quarter)
        points.extend((x1 - r * math.cos(a), base_y + up * r * math.sin(a)) for a in quarter[:-1])
    m = knots[-1]
    points.append((cx + m * half, base_y - (1.0 if (m - row) % 2 == 0 else -1.0) * r))
    return points


def _moroccan(size: float, centre: Point2, bounds: tuple[float, float, float, float]) -> list[ShapelyPolygon]:
    (cx, cy), (x0, y0, x1, y1) = centre, bounds
    row_pitch = ROW_RATIO * size
    knots = _index_range(x0, x1, cx, size / 2)
    rows = _index_range(y0, y1, cy, row_pitch)
    curves = {j: _row_curve(cy + (j - 0.5) * row_pitch, j, cx, knots, size) for j in range(rows.start, rows.stop + 1)}
    cells: list[ShapelyPolygon] = []
    for j in rows:
        top, bottom = curves[j], curves[j + 1]
        for m in knots[1:-1]:
            if (m - j) % 2 == 0:  # lantern centres of row j sit on knots of its parity
                a, b = (m - 1 - knots.start) * PIECE_POINTS, (m + 1 - knots.start) * PIECE_POINTS + 1
                cells.append(ShapelyPolygon(top[a:b] + bottom[a:b][::-1]))
    return cells


def _quatrefoil(size: float, centre: Point2, bounds: tuple[float, float, float, float]) -> list[ShapelyPolygon]:
    (cx, cy), (x0, y0, x1, y1) = centre, bounds
    a, r, half = LOBE_OFFSET * size, LOBE_RADIUS * size, size / 2
    lobes = [Point(dx, dy).buffer(r, quad_segs=4 * ARC_SEGMENTS) for dx, dy in ((a, 0), (0, a), (-a, 0), (0, -a))]
    core = ShapelyPolygon([(a, 0), (0, a), (-a, 0), (0, -a)])
    foil = shapely.union_all([core, *lobes]).intersection(box(-half, -half, half, half))
    corners = [affinity.translate(foil, dx, dy) for dx in (0, size) for dy in (0, size)]
    filler = box(0, 0, size, size).difference(shapely.union_all(corners))
    cells: list[ShapelyPolygon] = []
    for i in _index_range(x0, x1, cx, size):
        for j in _index_range(y0, y1, cy, size):
            x, y = cx + i * size, cy + j * size
            cells.append(affinity.translate(foil, x, y))
            cells.append(affinity.translate(filler, x, y))
    return cells


def _s_curve(p: Point2, q: Point2, tip_turn: float) -> list[Point2]:
    """Ogee edge from ``p`` to ``q`` (``p`` left of ``q``): two point-reflected arcs, ``p`` to midpoint and on to ``q``.

    The first arc bulges up for a rising edge and down for a falling one (outwards at the cell waists),
    the second the opposite way; ``tip_turn`` is the angle the curve turns off its chord at the ends.
    """
    dx, dy = q[0] - p[0], q[1] - p[1]
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    nx, ny = uy, -ux  # normal pointing up (towards smaller y) since dx > 0
    sign = 1.0 if dy < 0 else -1.0
    chord = length / 2
    sag = chord / 2 * math.tan(tip_turn / 2)
    radius = (chord * chord / 4 + sag * sag) / (2 * sag)
    points: list[Point2] = []
    for half, side in ((0, sign), (1, -sign)):
        for t in range(ARC_SEGMENTS):
            u = chord * t / ARC_SEGMENTS
            offset = side * (math.sqrt(radius * radius - (u - chord / 2) ** 2) - (radius - sag))
            along = half * chord + u
            points.append((p[0] + along * ux + offset * nx, p[1] + along * uy + offset * ny))
    points.append(q)
    return points


def _ogee(size: float, centre: Point2, bounds: tuple[float, float, float, float]) -> list[ShapelyPolygon]:
    (cx, cy), (x0, y0, x1, y1) = centre, bounds
    half_w, half_h = size / 2, OGEE_ASPECT * size / 2
    tip_turn = math.atan2(half_w, half_h) - math.radians(OGEE_TIP_DEG) / 2

    def vertex(i: int, j: int) -> Point2:
        return (cx + i * half_w, cy + j * half_h)

    def edge(i: int, j: int, k: int) -> list[Point2]:
        """Edge from lattice vertex ``(i, j)`` to ``(i + 1, k)``."""
        return _s_curve(vertex(i, j), vertex(i + 1, k), tip_turn)

    cells: list[ShapelyPolygon] = []
    for i in _index_range(x0, x1, cx, half_w):
        for j in _index_range(y0, y1, cy, half_h):
            if (i + j) % 2:
                continue
            upper_left, upper_right = edge(i - 1, j, j - 1), edge(i, j - 1, j)
            lower_right, lower_left = edge(i, j + 1, j)[::-1], edge(i - 1, j, j + 1)[::-1]
            cells.append(ShapelyPolygon(upper_left[:-1] + upper_right[:-1] + lower_right[:-1] + lower_left[:-1]))
    return cells


def _diamond(size: float, centre: Point2, bounds: tuple[float, float, float, float]) -> list[ShapelyPolygon]:
    (cx, cy), (x0, y0, x1, y1) = centre, bounds
    half_w, half_h = size / 2, DIAMOND_ASPECT * size / 2
    rhombus = ShapelyPolygon([(0, -half_h), (half_w, 0), (0, half_h), (-half_w, 0)])
    return [
        affinity.translate(rhombus, cx + i * half_w, cy + j * half_h)
        for i in _index_range(x0, x1, cx, half_w)
        for j in _index_range(y0, y1, cy, half_h)
        if (i + j) % 2 == 0
    ]


def _fretwork(size: float, centre: Point2, bounds: tuple[float, float, float, float]) -> list[ShapelyPolygon]:
    (cx, cy), (x0, y0, x1, y1) = centre, bounds
    h, d = size / 2, FRET_PANE * size / 2
    corners = [(-h, -h), (h, -h), (h, h), (-h, h)]
    inner = [(x * d / h, y * d / h) for x, y in corners]
    panes = [ShapelyPolygon(inner)] + [
        ShapelyPolygon([corners[k], corners[(k + 1) % 4], inner[(k + 1) % 4], inner[k]]) for k in range(4)
    ]
    return [
        affinity.translate(pane, cx + i * size, cy + j * size)
        for i in _index_range(x0, x1, cx, size)
        for j in _index_range(y0, y1, cy, size)
        for pane in panes
    ]


STYLES: dict[str, Callable[[float, Point2, tuple[float, float, float, float]], list[ShapelyPolygon]]] = {
    "moroccan": _moroccan,
    "quatrefoil": _quatrefoil,
    "ogee": _ogee,
    "diamond": _diamond,
    "fretwork": _fretwork,
}


def tile_cells(p: TrellisParams, region: ShapelyPolygon) -> list[ShapelyPolygon]:
    """The style's cells, centred on the sheet centre, clipped to ``region``; empty clips are dropped."""
    centre = (p.width_mm / 2, p.height_mm / 2)
    clipped = (cell.intersection(region) for cell in STYLES[p.style](p.size_mm, centre, region.bounds))
    return [cell for cell in clipped if not cell.is_empty]


def generate(params: TrellisParams) -> Pattern:
    """Build the trellis pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    cells = tile_cells(p, inner_box(p.width_mm, p.height_mm, p.frame_mm))
    holes = cells_to_holes(
        cells, line_mm=p.line_mm, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    meta: dict[str, object] = {
        "style": p.style,
        "size_mm": round(p.size_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "cells": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "trellis", meta)
