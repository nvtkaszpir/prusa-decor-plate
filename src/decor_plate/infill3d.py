"""3D slicer infills: the horizontal slice at height ``z_mm`` of a 3D infill structure, drawn as black extrusions.

Every pattern is a set of centre lines that are buffered to ``line_mm`` wide strokes (the extruded
material); white is what the strokes leave of the inner area. Patterns, with ``c = cell_mm`` and ``z`` the
slice height inside the structure (geometry derived from the public descriptions of the PrusaSlicer,
OrcaSlicer and Cura infills and from the underlying mathematics, not from slicer code):

* ``gyroid``, ``tpms_d``, ``tpms_fk``: zero level of a triply periodic minimal surface of period
  ``P = PERIOD_CELLS * c`` (``x, y, z`` scaled by ``2 pi / P``), traced with contourpy at fixed ``z``:
  gyroid ``sin x cos y + sin y cos z + sin z cos x``; Schwarz D
  ``sin x sin y sin z + sin x cos y cos z + cos x sin y cos z + cos x cos y sin z``; Fischer-Koch S
  ``cos 2x sin y cos z + cos x cos 2y sin z + sin x cos y cos 2z``;
* ``cubic``: a cube of edge ``c`` standing on its corner; each of its three face-plane families is
  tilted 35.26 degrees from vertical, so a layer shows three line families at 120 degrees, spaced
  ``c sqrt(3/2)`` and each shifted along its normal by ``z / sqrt(2)``;
* ``adaptive_cubic``, ``cubic_subdivision``, ``support_cubic``: the cubic slice inside the leaves of a
  quadtree (the slice of an octree) whose cubes halve towards the walls (adaptive: when a cube is
  closer to the border than its edge, three sizes ``c/2 .. 2c``), towards vertical refinement planes
  repeating every ``8c`` across the sheet (subdivision: when the cube centre lies less than its edge
  right of a plane, four sizes ``c/2 .. 4c`` in a repeated gradient band) or towards the top surface
  (support, the top edge of the sheet, four sizes). The finer families contain the coarser ones, so
  lines continue across leaves; dead ends left at leaf borders are pruned;
* ``octet``: the octet truss (tetrahedra + octahedra) of an FCC lattice of cube edge ``a = 2c``: the
  vertical cube planes ``x, y = k a`` and the four tetrahedral ``{111}`` plane families ``+-x +-y + z = k a``,
  which cross a layer as two diagonal line pairs that split apart with ``z``;
* ``quarter_cubic``: the four ``{111}`` families alone (``a = 2c``), the anti-diagonal pair a quarter
  cube edge higher, so it is fully split wherever the diagonal pair coincides (tetrahedra and truncated tetrahedra);
* ``cross_3d``: a square grid of zig-zag rows and columns (mirrored on every other line, so the pockets
  alternate between ``+`` and ``x`` crosses) whose zig-zag amplitude ``c/4 sin(2 pi z / c)`` varies with height;
* ``honeycomb_3d``: stacked truncated octahedra; a layer is the squares-and-octagons tiling whose
  octagons morph from diamonds (``z = 0``) to squares (``z = c/2``) and back;
* ``lateral_lattice``, ``lateral_honeycomb``: vertical lattices meant to be seen from the side, so the
  sheet shows their side section (sheet ``y`` = print height, shifted by ``z``): two strut families
  tilted +-40 degrees from vertical, or a honeycomb with vertical walls and 45 degree overhangs.

Why the contest rules hold:

* black width: strokes are ``line_mm >= min_feature`` wide; white regions are opened by a disk of radius
  ``>= min_gap / 2`` and split pieces are kept ``min_feature`` apart (``decor_plate.geometry``);
* connectivity: lines run ``frame / 2`` into the frame; every stroke component that touches neither the
  frame nor the network (closed TPMS loops) is tied to its nearest neighbour by a
  straight connector, like a slicer connecting infill lines, until all strokes form one region with the frame;
* white kept: the opening fills slivers between near-touching lines; if it would fill more than 40 % of the
  white area the slice is too dense to read and ``ValueError`` asks for a larger ``cell_mm``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import contourpy
import numpy as np
import shapely
from shapely import LineString, box
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Infill = Literal[
    "gyroid",
    "cubic",
    "adaptive_cubic",
    "support_cubic",
    "quarter_cubic",
    "octet",
    "cubic_subdivision",
    "cross_3d",
    "honeycomb_3d",
    "tpms_d",
    "tpms_fk",
    "lateral_lattice",
    "lateral_honeycomb",
]
Box = tuple[float, float, float, float]

MIN_WHITE_KEPT = 0.6
"""Fraction of the white area between strokes that must survive the gap opening."""

GRID_STEPS_PER_PERIOD = 64
"""Field samples per TPMS period (contour resolution)."""

SIMPLIFY_MM = 0.02
"""Tolerance for simplifying traced contours."""

CUBIC_SPACING = math.sqrt(1.5)
"""Layer line spacing per cube edge for a cube standing on its corner."""

CUBIC_SHIFT = 1 / math.sqrt(2)
"""Shift of each cubic line family along its normal per unit of height."""

CUBIC_NORMALS_DEG = (90.0, 210.0, 330.0)
"""Directions of the three cubic line-family normals (90 degrees: horizontal lines)."""

PERIOD_CELLS = {"gyroid": 2.0, "tpms_d": 1.5, "tpms_fk": 2.0, "octet": 2.0, "quarter_cubic": 2.0}
"""Structure period (TPMS) or cube edge (octet, quarter cubic) per ``cell_mm``.

These structures carry more lines per period, so this keeps the default ``cell_mm`` and ``z_mm`` on a
characteristic, readable slice: the woven gyroid, wavy Schwarz D diagonals, Fischer-Koch rings and crosses.
"""

LATTICE_TILT_DEG = 40.0
"""Tilt of the lateral lattice struts from vertical."""

HONEYCOMB_OVERHANG_DEG = 45.0
"""Tilt of the lateral honeycomb's slanted walls from vertical."""


@dataclass(frozen=True)
class Infill3dParams:
    pattern: Infill = "gyroid"  # 3D infill whose horizontal slice is drawn
    cell_mm: float = 12.0  # period of the 3D structure
    z_mm: float = 3.0  # slice height inside the period
    line_mm: float = 1.8  # black extrusion width
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


# --- shared helpers ------------------------------------------------------------------------------


def _reach_box(p: Infill3dParams) -> Box:
    """The inner area grown ``frame / 2`` into the frame: lines are drawn up to here."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    r = p.frame_mm / 2
    return x0 - r, y0 - r, x1 + r, y1 + r


def _centre(p: Infill3dParams) -> tuple[float, float]:
    return p.width_mm / 2, p.height_mm / 2


def _family(normal_deg: float, spacing: float, offset: float, bounds: Box, centre: tuple[float, float]) -> list[LineString]:
    """Lines ``u . (q - centre) = offset + k spacing`` (``u`` the unit normal) clipped to ``bounds``."""
    x0, y0, x1, y1 = bounds
    cx, cy = centre
    ux, uy = math.cos(math.radians(normal_deg)), math.sin(math.radians(normal_deg))
    corners = [(x - cx) * ux + (y - cy) * uy for x in (x0, x1) for y in (y0, y1)]
    k0, k1 = math.ceil((min(corners) - offset) / spacing), math.floor((max(corners) - offset) / spacing)
    half = math.hypot(x1 - x0, y1 - y0) + max(math.hypot(x - cx, y - cy) for x in (x0, x1) for y in (y0, y1))
    lines = []
    for k in range(k0, k1 + 1):
        d = offset + k * spacing
        px, py = cx + d * ux, cy + d * uy
        lines.append(LineString([(px - half * uy, py + half * ux), (px + half * uy, py - half * ux)]))
    clipped = shapely.clip_by_rect(np.array(lines, dtype=object), *bounds) if lines else np.array([])
    return [g for g in clipped if not g.is_empty and g.length > 0]


def _polylines(xy: np.ndarray, bounds: Box) -> list[BaseGeometry]:
    clipped = shapely.clip_by_rect(shapely.linestrings(xy), *bounds)
    return [g for g in np.atleast_1d(clipped) if not g.is_empty]


def _tri(t: np.ndarray | float) -> np.ndarray:
    """Triangle wave with period 1: 1 at integers, -1 at half-integers."""
    return 1 - 4 * np.abs(np.asarray(t) - np.round(t))


# --- TPMS ----------------------------------------------------------------------------------------

Field = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


def _gyroid(x: np.ndarray, y: np.ndarray, z: float) -> np.ndarray:
    return np.sin(x) * np.cos(y) + np.sin(y) * math.cos(z) + math.sin(z) * np.cos(x)


def _schwarz_d(x: np.ndarray, y: np.ndarray, z: float) -> np.ndarray:
    sz, cz = math.sin(z), math.cos(z)
    return np.sin(x) * np.sin(y) * sz + np.sin(x) * np.cos(y) * cz + np.cos(x) * np.sin(y) * cz + np.cos(x) * np.cos(y) * sz


def _fischer_koch(x: np.ndarray, y: np.ndarray, z: float) -> np.ndarray:
    return (
        np.cos(2 * x) * np.sin(y) * math.cos(z)
        + np.cos(x) * np.cos(2 * y) * math.sin(z)
        + np.sin(x) * np.cos(y) * math.cos(2 * z)
    )


TPMS: dict[str, Field] = {"gyroid": _gyroid, "tpms_d": _schwarz_d, "tpms_fk": _fischer_koch}


def _tpms(p: Infill3dParams) -> list[BaseGeometry]:
    x0, y0, x1, y1 = _reach_box(p)
    cx, cy = _centre(p)
    period = PERIOD_CELLS[p.pattern] * p.cell_mm
    k = 2 * math.pi / period
    step = period / GRID_STEPS_PER_PERIOD
    xs = np.linspace(x0, x1, math.ceil((x1 - x0) / step) + 1)
    ys = np.linspace(y0, y1, math.ceil((y1 - y0) / step) + 1)
    gx, gy = np.meshgrid(k * (xs - cx), k * (ys - cy))
    values = TPMS[p.pattern](gx, gy, k * p.z_mm)
    lines = [LineString(xy) for xy in contourpy.contour_generator(xs, ys, values).lines(0.0) if len(xy) > 1]
    return [g for g in shapely.simplify(np.array(lines, dtype=object), SIMPLIFY_MM) if g.length > 0]


# --- plane families ------------------------------------------------------------------------------


def _cubic_lines(edge: float, z: float, bounds: Box, centre: tuple[float, float]) -> list[LineString]:
    return [
        line
        for normal in CUBIC_NORMALS_DEG
        for line in _family(normal, edge * CUBIC_SPACING, -z * CUBIC_SHIFT, bounds, centre)
    ]


def _cubic(p: Infill3dParams) -> list[BaseGeometry]:
    return list(_cubic_lines(p.cell_mm, p.z_mm, _reach_box(p), _centre(p)))


def _tetrahedral(edge: float, z: float, phase: float, bounds: Box, centre: tuple[float, float]) -> list[LineString]:
    """The four ``{111}`` families ``+-x +- y = k edge -+ z``; the anti-diagonal pair sits ``phase * edge`` higher."""
    spacing = edge / math.sqrt(2)
    lines = []
    for normal, extra in ((45.0, 0.0), (135.0, phase * edge)):
        for sign in (1, -1):
            lines += _family(normal, spacing, sign * (z + extra) / math.sqrt(2), bounds, centre)
    return lines


def _octet(p: Infill3dParams) -> list[BaseGeometry]:
    edge, bounds, centre = PERIOD_CELLS["octet"] * p.cell_mm, _reach_box(p), _centre(p)
    cube = [line for normal in (0.0, 90.0) for line in _family(normal, edge, 0.0, bounds, centre)]
    return cube + _tetrahedral(edge, p.z_mm, 0.0, bounds, centre)


def _quarter_cubic(p: Infill3dParams) -> list[BaseGeometry]:
    return list(_tetrahedral(PERIOD_CELLS["quarter_cubic"] * p.cell_mm, p.z_mm, 0.25, _reach_box(p), _centre(p)))


# --- quadtree cubic ------------------------------------------------------------------------------

Split = Callable[[Box, float, Box, float], bool]
"""Whether a leaf square of the given edge is subdivided, given the inner box and the coarsest cube edge."""


def _border_distance(sq: Box, inner: Box) -> float:
    """Distance from the square to the nearest side of the inner box (0 if it reaches past it)."""
    return max(0.0, min(sq[0] - inner[0], inner[2] - sq[2], sq[1] - inner[1], inner[3] - sq[3]))


def _near_walls(sq: Box, edge: float, inner: Box, top: float) -> bool:
    return _border_distance(sq, inner) < edge


def _in_sphere(sq: Box, edge: float, inner: Box, top: float) -> bool:
    """Nearer than ``edge`` to the last refinement plane on its left (measured from the square's centre).

    Refinement planes are vertical and repeat every ``2 top`` across the sheet, so the cube size grows
    from ``c / 2`` right of each plane to ``4 c`` before the next one: a gradient band repeated all
    over the sheet instead of a density growing around one point.
    """
    return ((sq[0] + sq[2]) / 2 - (inner[0] + inner[2]) / 2) % (2 * top) < edge


def _near_top(sq: Box, edge: float, inner: Box, top: float) -> bool:
    return sq[1] - inner[1] < edge



QUADTREES: dict[str, tuple[int, Split]] = {
    "adaptive_cubic": (3, _near_walls),
    "cubic_subdivision": (4, _in_sphere),
    "support_cubic": (4, _near_top),
}
"""Quadtree cubic patterns: number of cube sizes (finest ``cell / 2``, each next one doubled) and split rule."""


def leaves(p: Infill3dParams) -> list[tuple[Box, float]]:
    """Quadtree leaves ``(square, cube edge)`` covering the reach box, aligned at the sheet centre."""
    levels, split = QUADTREES[p.pattern]
    inner = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    rx0, ry0, rx1, ry1 = _reach_box(p)
    cx, cy = _centre(p)
    finest = p.cell_mm / 2
    top = finest * 2 ** (levels - 1)
    stack = [
        ((cx + i * top, cy + j * top, cx + (i + 1) * top, cy + (j + 1) * top), top)
        for i in range(math.floor((rx0 - cx) / top), math.ceil((rx1 - cx) / top))
        for j in range(math.floor((ry0 - cy) / top), math.ceil((ry1 - cy) / top))
    ]
    out: list[tuple[Box, float]] = []
    while stack:
        sq, edge = stack.pop()
        if edge > finest * (1 + 1e-9) and split(sq, edge, inner, top):
            h = edge / 2
            x, y = sq[0], sq[1]
            stack += [((x + a * h, y + b * h, x + (a + 1) * h, y + (b + 1) * h), h) for a in (0, 1) for b in (0, 1)]
        else:
            out.append((sq, edge))
    return out


def _prune(lines: list[BaseGeometry], bounds: Box) -> list[BaseGeometry]:
    """Node the lines into a planar graph and drop dead ends (edges ending neither at a crossing nor at ``bounds``)."""
    edges = list(shapely.get_parts(shapely.line_merge(shapely.union_all(np.array(lines, dtype=object)))))
    x0, y0, x1, y1 = bounds

    def node(x: float, y: float) -> tuple[float, float]:
        return round(x, 6), round(y, 6)

    def on_bounds(q: tuple[float, float]) -> bool:
        return min(abs(q[0] - x0), abs(q[0] - x1), abs(q[1] - y0), abs(q[1] - y1)) < 1e-6

    while True:
        ends = [(node(*e.coords[0]), node(*e.coords[-1])) for e in edges]
        degree = Counter(q for pair in ends for q in pair)
        keep = [e for e, pair in zip(edges, ends, strict=True) if all(degree[q] > 1 or on_bounds(q) for q in pair)]
        if len(keep) == len(edges):
            return keep
        edges = keep


def _quadtree_cubic(p: Infill3dParams) -> list[BaseGeometry]:
    """Cubic lines of each leaf's cube size, clipped to the leaf; dead ends at leaf borders are pruned."""
    bounds = _reach_box(p)
    rx0, ry0, rx1, ry1 = bounds
    lines: list[BaseGeometry] = []
    for (x0, y0, x1, y1), edge in leaves(p):
        clip = (max(x0, rx0), max(y0, ry0), min(x1, rx1), min(y1, ry1))
        if clip[0] < clip[2] and clip[1] < clip[3]:
            lines += _cubic_lines(edge, p.z_mm, clip, _centre(p))
    return _prune(lines, bounds)


# --- zig-zag and tiling patterns -------------------------------------------------------------------


def _sample(lo: float, hi: float, period: float) -> np.ndarray:
    """Sample positions every ``period / 4`` (zig-zag corners included) covering ``[lo, hi]``."""
    return np.arange(math.floor(lo / period * 4), math.ceil(hi / period * 4) + 1) * period / 4


def _cross_3d(p: Infill3dParams) -> list[BaseGeometry]:
    bounds = _reach_box(p)
    x0, y0, x1, y1 = bounds
    cx, cy = _centre(p)
    c = p.cell_mm
    amp = c / 4 * math.sin(2 * math.pi * p.z_mm / c)
    us = _sample(x0 - cx, x1 - cx, c)
    vs = _sample(y0 - cy, y1 - cy, c)
    lines: list[BaseGeometry] = []
    for j in range(math.floor((y0 - cy) / c) - 1, math.ceil((y1 - cy) / c) + 2):
        ys = j * c + (-1) ** j * amp * _tri(us / c)
        lines += _polylines(np.column_stack([us + cx, ys + cy]), bounds)
    for i in range(math.floor((x0 - cx) / c) - 1, math.ceil((x1 - cx) / c) + 2):
        xs = i * c + (-1) ** i * amp * _tri(vs / c)
        lines += _polylines(np.column_stack([xs + cx, vs + cy]), bounds)
    return lines


def _honeycomb_3d(p: Infill3dParams) -> list[BaseGeometry]:
    bounds = _reach_box(p)
    x0, y0, x1, y1 = bounds
    cx, cy = _centre(p)
    c = p.cell_mm
    h = c / 2
    q = h * (1 - _tri(p.z_mm / c)) / 2  # diagonal cut: 0 at z = 0 (diamonds) .. c/2 at z = c/2 (squares)
    octagon = np.array([(h, q), (q, h), (-q, h), (-h, q), (-h, -q), (-q, -h), (q, -h), (h, -q), (h, q)])
    rings = [
        shapely.linestrings(octagon + (cx + i * c, cy + j * c))
        for i in range(math.floor((x0 - cx) / c), math.ceil((x1 - cx) / c) + 1)
        for j in range(math.floor((y0 - cy) / c), math.ceil((y1 - cy) / c) + 1)
    ]
    return [g for g in shapely.clip_by_rect(np.array(rings, dtype=object), *bounds) if not g.is_empty]


def _lateral_lattice(p: Infill3dParams) -> list[BaseGeometry]:
    bounds = _reach_box(p)
    cx, cy = _centre(p)
    tilt = math.radians(LATTICE_TILT_DEG)
    spacing = p.cell_mm * math.cos(tilt)  # struts p.cell_mm apart along the horizontal
    shift = p.z_mm * math.sin(tilt)  # the section starts z_mm higher
    return [
        line
        for sign in (1, -1)
        for line in _family(sign * LATTICE_TILT_DEG, spacing, sign * shift, bounds, (cx, cy))
    ]


def _lateral_honeycomb(p: Infill3dParams) -> list[BaseGeometry]:
    """Vertical zig-zag walls ``x = k a + (-1)^k a/2 w(y)``; neighbours meet on the flats of the trapezoid wave ``w``."""
    bounds = _reach_box(p)
    x0, y0, x1, y1 = bounds
    cx, cy = _centre(p)
    a = p.cell_mm / 2
    rise = a / math.tan(math.radians(HONEYCOMB_OVERHANG_DEG))
    flat = a
    period = 2 * (flat + rise)
    knots_y = np.array([0.0, flat, flat + rise, 2 * flat + rise, period])
    knots_w = np.array([1.0, 1.0, -1.0, -1.0, 1.0])
    start = y0 - cy + p.z_mm
    turns = np.arange(math.floor(start / period), math.ceil((y1 - cy + p.z_mm) / period) + 1)
    ys = (turns[:, None] * period + knots_y[None, :-1]).ravel()
    ws = np.tile(knots_w[:-1], len(turns))
    lines: list[BaseGeometry] = []
    for k in range(math.floor((x0 - cx) / a) - 1, math.ceil((x1 - cx) / a) + 2):
        xs = k * a + (-1) ** k * a / 2 * ws
        lines += _polylines(np.column_stack([xs + cx, ys - p.z_mm + cy]), bounds)
    return lines


BUILDERS: dict[str, Callable[[Infill3dParams], list[BaseGeometry]]] = {
    "gyroid": _tpms,
    "cubic": _cubic,
    "adaptive_cubic": _quadtree_cubic,
    "support_cubic": _quadtree_cubic,
    "quarter_cubic": _quarter_cubic,
    "octet": _octet,
    "cubic_subdivision": _quadtree_cubic,
    "cross_3d": _cross_3d,
    "honeycomb_3d": _honeycomb_3d,
    "tpms_d": _tpms,
    "tpms_fk": _tpms,
    "lateral_lattice": _lateral_lattice,
    "lateral_honeycomb": _lateral_honeycomb,
}


def centerlines(params: Infill3dParams) -> list[BaseGeometry]:
    """Extrusion centre lines of the slice, clipped ``frame / 2`` into the frame (before connecting)."""
    return BUILDERS[params.pattern](params)


# --- connecting ----------------------------------------------------------------------------------


def frame_band(p: Infill3dParams) -> BaseGeometry:
    """The frame: the sheet minus the inner area."""
    return box(0, 0, p.width_mm, p.height_mm).difference(box(*inner_bounds(p.width_mm, p.height_mm, p.frame_mm)))


def _connectors(parts: list[BaseGeometry], band: BaseGeometry) -> list[LineString]:
    """Shortest segments tying every part to the frame band, Boruvka style (each round halves the free clusters)."""
    geoms = [band, *parts]
    root = list(range(len(geoms)))

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for i in np.flatnonzero(shapely.intersects(np.array(parts, dtype=object), band)):
        root[find(int(i) + 1)] = find(0)
    links: list[LineString] = []
    while True:
        clusters: dict[int, list[BaseGeometry]] = {}
        for i, g in enumerate(geoms):
            clusters.setdefault(find(i), []).append(g)
        if len(clusters) == 1:
            return links
        ids = list(clusters)
        merged = np.array([shapely.union_all(clusters[r]) for r in ids], dtype=object)
        tree = shapely.STRtree(merged)
        main = ids.index(find(0))
        for n, r in enumerate(ids):
            if n == main:
                continue
            other = int(tree.query_nearest(merged[n], exclusive=True, all_matches=False)[0])
            if find(ids[other]) == find(r):
                continue
            links.append(shapely.shortest_line(merged[n], merged[other]))
            root[find(r)] = find(ids[other])


def strokes(params: Infill3dParams) -> BaseGeometry:
    """Black strokes of the slice plus connectors: one region together with the frame band."""
    p = params
    lines = np.array(centerlines(p), dtype=object)
    body = shapely.union_all(shapely.buffer(lines, p.line_mm / 2, cap_style="flat"))
    parts = list(getattr(body, "geoms", [body]))
    links = _connectors(parts, frame_band(p))
    if not links:
        return body
    return shapely.union(body, shapely.union_all(shapely.buffer(np.array(links, dtype=object), p.line_mm / 2)))


# --- generate ------------------------------------------------------------------------------------


def _validate(p: Infill3dParams) -> None:
    if p.pattern not in BUILDERS:
        raise ValueError(f"pattern must be one of {', '.join(BUILDERS)}, got {p.pattern!r}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm")
    if p.cell_mm <= 0:
        raise ValueError(f"cell_mm must be > 0, got {p.cell_mm:g}")
    inner_bounds(p.width_mm, p.height_mm, p.frame_mm)


def generate(params: Infill3dParams) -> Pattern:
    """Build the infill slice; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = box(*inner_bounds(p.width_mm, p.height_mm, p.frame_mm))
    black = strokes(p)
    holes = strokes_to_holes(black, inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    white = inner.difference(black).area
    kept = sum(ShapelyPolygon(h).area for h in holes)
    if white <= 0 or kept < MIN_WHITE_KEPT * white:
        raise ValueError(
            f"{p.pattern} slice with cell_mm {p.cell_mm:g} and line_mm {p.line_mm:g} keeps only"
            f" {kept / white if white > 0 else 0:.0%} of its white area after opening the gaps to"
            f" {p.min_gap_mm:g} mm (needs {MIN_WHITE_KEPT:.0%}); use a larger cell_mm or a thinner line_mm"
        )
    meta: dict[str, object] = {
        "pattern": p.pattern,
        "cell_mm": round(p.cell_mm, 4),
        "z_mm": round(p.z_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "white_kept": round(kept / white, 4),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "infill3d", meta)
