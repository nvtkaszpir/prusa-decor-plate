"""Space-filling and fractal curve patterns: Peano, Gosper, Moore, dragon, Koch and arrowhead, drawn as black paths.

Every curve comes from an L-system walked by a turtle on an integer lattice:

* ``peano``: the serpentine Peano curve visits every cell of a ``3^k x 3^k`` grid, from the
  bottom-left to the top-right corner; both ends are extended straight into the frame.
* ``moore``: the Moore curve is a closed Hilbert loop through every cell of a ``2^k x 2^k`` grid;
  a straight connector joins its start cell (on the left side) to the frame.
* ``gosper``: the flowsnake walks a triangular lattice with segment length ``s``; parallel segments
  sit ``s * sqrt(3) / 2`` apart. The curve is centred on the inner rectangle, made big enough to
  cover it with both ends outside, and clipped, so every piece runs into the frame.
* ``dragon``: four Heighway dragons (``FX``, ``X -> X+YF+``, ``Y -> -FX-Y``) start at the top-left corner of the
  inner rectangle, turned by 90 degrees each; together they cover every square-lattice edge around it exactly
  once (the dragon tiling, https://larryriddle.agnesscott.org/ifs/heighway/heighwayTiling.htm). The corner anchor
  keeps their four-fold start motif out of view. Dragon vertices touch, so every corner is cut: the path runs
  through edge midpoints and parallel diagonals sit ``s / sqrt(2)`` apart. The four dragons meet at the corner.
* ``koch``: every edge of a square grid becomes a quadratic Koch type-2 curve (Minkowski sausage,
  ``F -> F+F-F-FF+F+F-F``, https://en.wikipedia.org/wiki/Koch_snowflake#Variants); its bumps
  preserve area, so the grid squares turn into tiling quadratic Koch islands. Vertical edges are mirrored, so
  no grid node gets a four-armed pinwheel.
* ``arrowhead``: Sierpinski arrowhead curves (``A -> B-A-B``, ``B -> A+B+A``,
  https://mathworld.wolfram.com/SierpinskiArrowheadCurve.html) fill the triangles of a triangular tiling,
  chained corner to corner along each row of triangles, so every row runs from frame to frame.

Grid curves are fitted to the inner rectangle (the pitch may differ between x and y). Koch and arrowhead
tiles have ``4^k`` and ``2^k`` segments per side; auto picks the largest order whose tile side is at most half
the inner rectangle's short side. The path is buffered to ``line_mm`` (mitre joins and square caps on grids,
round joins otherwise); everything else inside the frame becomes white holes, opened so every gap is wide enough.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Literal, get_args

import numpy as np
from shapely import LinearRing, LineString, MultiLineString, clip_by_rect
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import QUAD_SEGS, fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Curve = Literal["peano", "gosper", "moore", "dragon", "koch", "arrowhead"]
GRID_CURVES = ("peano", "moore")
HEX_CURVES = ("gosper", "arrowhead")
Cell = tuple[int, int]
Bounds = tuple[float, float, float, float]
Layout = tuple[BaseGeometry, dict[str, object]]

SQUARE_DIRS: tuple[Cell, ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))
"""Unit steps on the square grid, counter-clockwise."""

HEX_DIRS: tuple[Cell, ...] = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
"""Unit steps on the triangular lattice in ``(a, b)`` coordinates (basis ``(1, 0)``, ``(1/2, sqrt(3)/2)``)."""

LSYSTEMS: dict[str, tuple[str, dict[str, str], str]] = {
    # curve: (axiom, rewrite rules, symbols that draw a unit step)
    "peano": ("X", {"X": "XFYFX+F+YFXFY-F-XFYFX", "Y": "YFXFY-F-XFYFX+F+YFXFY"}, "F"),
    "moore": ("LFL+F+LFL", {"L": "-RF+LFL+FR-", "R": "+LF-RFR-FL+"}, "F"),
    "gosper": ("A", {"A": "A-B--B+A++AA+B-", "B": "+A-BB--B-A++A+B"}, "AB"),
    "dragon": ("FX", {"X": "X+YF+", "Y": "-FX-Y"}, "F"),
    "koch": ("F", {"F": "F+F-F-FF+F+F-F"}, "F"),
    "arrowhead": ("A", {"A": "B-A-B", "B": "A+B+A"}, "AB"),
}

MAX_ORDER: dict[str, int] = {"peano": 5, "moore": 8, "gosper": 6, "dragon": 16, "koch": 3, "arrowhead": 6}
MIN_GOSPER_ORDER = 2
"""The order-1 flowsnake (8 vertices) is too small to cover a rectangle at any scale."""

SCALE_STEP = 1.02
"""Growth factor while searching the smallest segment at which an explicit gosper/dragon order covers the inner area."""

TILE_GROWTH: dict[str, int] = {"koch": 4, "arrowhead": 2}
"""Segments per tile side gained with each koch/arrowhead order."""

TILE_FRACTION = 0.5
"""Auto koch/arrowhead order: the largest whose tile side is at most this fraction of the inner short side."""

ROW = math.sqrt(3) / 2
"""Distance between neighbouring triangular-lattice rows, per unit segment."""

OMEGA = complex(0.5, ROW)
"""The second triangular-lattice basis vector as a complex number."""


@dataclass(frozen=True)
class CurvesParams:
    curve: Curve = "gosper"  # peano (3^k serpentine grid), gosper flowsnake (hexagonal), moore (closed Hilbert loop), dragon (4 Heighway dragons, cut corners), koch (type-2 quadratic Koch islands), arrowhead (Sierpinski arrowhead triangle rows)
    line_mm: float = 1.9  # black path width
    gap_mm: float = 1.8  # target white gap between neighbouring path segments
    order: int = 0  # 0 = auto (finest order whose spacing >= line+gap; koch/arrowhead: tile side <= half the inner side)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def lsystem(axiom: str, rules: dict[str, str], iterations: int) -> str:
    program = axiom
    for _ in range(iterations):
        program = "".join(rules.get(c, c) for c in program)
    return program


def walk(program: str, draw: str, dirs: tuple[Cell, ...]) -> list[Cell]:
    """Turtle vertices from (0, 0): ``draw`` symbols step along the heading, ``+``/``-`` turn by one direction."""
    x = y = heading = 0
    points = [(0, 0)]
    for c in program:
        if c in draw:
            dx, dy = dirs[heading]
            x, y = x + dx, y + dy
            points.append((x, y))
        elif c == "+":
            heading = (heading + 1) % len(dirs)
        elif c == "-":
            heading = (heading - 1) % len(dirs)
    return points


def curve_points(curve: Curve, order: int) -> list[Cell]:
    """Integer vertices: grid cells ``(0..n-1)^2`` for peano/moore; otherwise the turtle walk from ``(0, 0)``,
    in ``(a, b)`` lattice coordinates for gosper and arrowhead."""
    axiom, rules, draw = LSYSTEMS[curve]
    if curve not in GRID_CURVES:
        return walk(lsystem(axiom, rules, order), draw, HEX_DIRS if curve in HEX_CURVES else SQUARE_DIRS)
    points = walk(lsystem(axiom, rules, order if curve == "peano" else order - 1), draw, SQUARE_DIRS)
    mx, my = min(x for x, _ in points), min(y for _, y in points)
    return [(x - mx, y - my) for x, y in points]


def grid_size(curve: Curve, order: int) -> int:
    return 3**order if curve == "peano" else 2**order


def _top_grid_order(curve: Curve, inner_w: float, inner_h: float, spacing_mm: float) -> int:
    """Finest order whose grid pitch is >= ``spacing_mm`` on both axes (0 if none)."""
    fits = (k for k in range(1, MAX_ORDER[curve] + 1) if min(inner_w, inner_h) / grid_size(curve, k) >= spacing_mm)
    return max(fits, default=0)


def _grid_order(params: CurvesParams, inner_w: float, inner_h: float) -> int:
    top = _top_grid_order(params.curve, inner_w, inner_h, params.line_mm + params.min_gap_mm)
    if top == 0:
        raise ValueError(
            f"inner area {inner_w:g} x {inner_h:g} mm is too small for a {params.curve} curve with line "
            f"{params.line_mm:g} mm plus min gap {params.min_gap_mm:g} mm even at order 1; use a thinner line_mm"
        )
    if params.order == 0:
        order = _top_grid_order(params.curve, inner_w, inner_h, params.line_mm + params.gap_mm)
        if order == 0:
            raise ValueError(
                f"gap_mm {params.gap_mm:g} does not fit a {params.curve} curve of order 1 in {inner_w:g} x "
                f"{inner_h:g} mm; use gap_mm <= {min(inner_w, inner_h) / grid_size(params.curve, 1) - params.line_mm:g}"
            )
        return order
    if not 1 <= params.order <= top:
        raise ValueError(f"{params.curve} order {params.order} leaves a gap below min gap {params.min_gap_mm:g} mm; "
                         f"use order 1..{top}")
    return params.order


def _edge_point(cell: Cell, n: int, centre: tuple[float, float], bounds: Bounds) -> tuple[float, float]:
    """Point on the inner rectangle's edge straight out from a boundary cell (bottom/top row first)."""
    x0, y0, x1, y1 = bounds
    cx, cy = cell
    x, y = centre
    if cy == 0:
        return (x, y1)
    if cy == n - 1:
        return (x, y0)
    return (x0 if cx == 0 else x1, y)


def _grid_layout(params: CurvesParams, bounds: Bounds) -> Layout:
    x0, y0, x1, y1 = bounds
    order = _grid_order(params, x1 - x0, y1 - y0)
    n = grid_size(params.curve, order)
    px, py = (x1 - x0) / n, (y1 - y0) / n
    cells = curve_points(params.curve, order)
    centres = [(x0 + (cx + 0.5) * px, y1 - (cy + 0.5) * py) for cx, cy in cells]
    start = _edge_point(cells[0], n, centres[0], bounds)
    half = params.line_mm / 2
    if params.curve == "peano":
        end = _edge_point(cells[-1], n, centres[-1], bounds)
        stroke = LineString([start, *centres, end]).buffer(half, cap_style="square", join_style="mitre")
    else:
        loop = LinearRing(centres).buffer(half, join_style="mitre")
        stroke = loop.union(LineString([start, centres[0]]).buffer(half, cap_style="square", join_style="mitre"))
    meta: dict[str, object] = {"order": order, "pitch_x_mm": round(px, 4), "pitch_y_mm": round(py, 4)}
    return stroke, meta


def _gosper_offset(lattice: np.ndarray, segment_mm: float, bounds: Bounds) -> tuple[float, float]:
    """Sheet position of lattice point (0, 0) that puts the vertex centroid at the inner rectangle's centre."""
    x0, y0, x1, y1 = bounds
    a, b = lattice.mean(axis=0)
    return (x0 + x1) / 2 - segment_mm * (a + b / 2), (y0 + y1) / 2 - segment_mm * b * ROW


def _gosper_xy(lattice: np.ndarray, segment_mm: float, bounds: Bounds) -> np.ndarray:
    ox, oy = _gosper_offset(lattice, segment_mm, bounds)
    a, b = lattice[:, 0], lattice[:, 1]
    return np.column_stack((ox + segment_mm * (a + b / 2), oy + segment_mm * b * ROW))


def _gosper_covers(lattice: np.ndarray, visited: set[Cell], segment_mm: float, bounds: Bounds, margin_mm: float) -> bool:
    """Whether the centred curve has both ends beyond ``margin_mm`` of the inner rectangle and visits every
    lattice point within one segment of it (so no point inside is farther than ``s / sqrt(3)`` from a vertex)."""
    x0, y0, x1, y1 = bounds
    ends = _gosper_xy(lattice[[0, -1]], segment_mm, bounds)
    if any(x0 - margin_mm < x < x1 + margin_mm and y0 - margin_mm < y < y1 + margin_mm for x, y in ends):
        return False
    ox, oy = _gosper_offset(lattice, segment_mm, bounds)
    row = segment_mm * ROW
    for b in range(math.ceil((y0 - segment_mm - oy) / row), math.floor((y1 + segment_mm - oy) / row) + 1):
        a_lo = math.ceil((x0 - segment_mm - ox) / segment_mm - b / 2)
        a_hi = math.floor((x1 + segment_mm - ox) / segment_mm - b / 2)
        if any((a, b) not in visited for a in range(a_lo, a_hi + 1)):
            return False
    return True


@cache
def _gosper_curve(order: int) -> tuple[np.ndarray, set[Cell]]:
    points = curve_points("gosper", order)
    return np.asarray(points, dtype=float), set(points)


def _fit(params: CurvesParams, bounds: Bounds, target: float, first: int, covers: Callable[[int, float], bool]) -> tuple[int, float]:
    """``(order, segment_mm)``: auto picks the smallest covering order at the target segment;
    an explicit order grows the segment until that order covers the inner area."""
    top = MAX_ORDER[params.curve]
    if params.order == 0:
        for order in range(first, top + 1):
            if covers(order, target):
                return order, target
        raise ValueError(
            f"a {params.curve} curve of order <= {top} cannot cover the inner area at spacing "
            f"{params.line_mm + params.gap_mm:g} mm; use a larger line_mm or gap_mm"
        )
    if not first <= params.order <= top:
        raise ValueError(f"{params.curve} order {params.order} cannot cover the inner area; use order {first}..{top}")
    segment = target
    largest = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    while not covers(params.order, segment):
        segment *= SCALE_STEP
        if segment > largest:
            raise ValueError(f"{params.curve} order {params.order} cannot cover the inner area; use order 0 (auto)")
    return params.order, segment


def _clipped_stroke(path: BaseGeometry, bounds: Bounds, line_mm: float) -> BaseGeometry:
    """``path`` clipped to the inner rectangle grown by ``line_mm`` (so cut ends lie in the frame), buffered round."""
    x0, y0, x1, y1 = bounds
    return clip_by_rect(path, x0 - line_mm, y0 - line_mm, x1 + line_mm, y1 + line_mm).buffer(line_mm / 2, quad_segs=QUAD_SEGS)


def _gosper_layout(params: CurvesParams, bounds: Bounds) -> Layout:
    target = (params.line_mm + params.gap_mm) / ROW
    order, segment = _fit(
        params, bounds, target, MIN_GOSPER_ORDER,
        lambda k, s: _gosper_covers(*_gosper_curve(k), s, bounds, params.line_mm),
    )
    stroke = _clipped_stroke(LineString(_gosper_xy(_gosper_curve(order)[0], segment, bounds)), bounds, params.line_mm)
    return stroke, {"order": order, "segment_mm": round(segment, 4)}


def _centre(bounds: Bounds) -> tuple[float, float]:
    x0, y0, x1, y1 = bounds
    return (x0 + x1) / 2, (y0 + y1) / 2


@cache
def dragon_curves(order: int) -> tuple[np.ndarray, frozenset[tuple[Cell, Cell]]]:
    """The four dragons from the origin, turned by 0/90/180/270 degrees: ``(4, n, 2)`` integer vertices,
    and the set of lattice edges they walk (each as a sorted vertex pair)."""
    x, y = np.asarray(curve_points("dragon", order)).T
    dragons = np.stack([np.column_stack(xy) for xy in ((x, y), (-y, x), (-x, -y), (y, -x))])
    edges = frozenset(
        (min(a, b), max(a, b)) for d in dragons.tolist() for a, b in zip(map(tuple, d), map(tuple, d[1:]))
    )
    return dragons, edges


def _dragon_covers(edges: frozenset[tuple[Cell, Cell]], segment_mm: float, bounds: Bounds, margin_mm: float) -> bool:
    """Whether every lattice edge with an end within ``margin_mm`` plus one segment of the inner rectangle
    (lattice origin at its top-left corner) belongs to a dragon."""
    x0, y0, x1, y1 = bounds
    reach = margin_mm + segment_mm
    xs = range(math.floor(-reach / segment_mm), math.ceil((x1 - x0 + reach) / segment_mm) + 1)
    ys = range(math.floor(-reach / segment_mm), math.ceil((y1 - y0 + reach) / segment_mm) + 1)
    return all(((x, y), (x + 1, y)) in edges and ((x, y), (x, y + 1)) in edges for x in xs for y in ys)


def dragon_paths(dragons: np.ndarray) -> list[np.ndarray]:
    """Corner-cut lattice paths: each dragon runs from the origin through the midpoints of its edges."""
    return [np.vstack((d[:1], (d[:-1] + d[1:]) / 2)) for d in dragons.astype(float)]


def _dragon_layout(params: CurvesParams, bounds: Bounds) -> Layout:
    target = (params.line_mm + params.gap_mm) * math.sqrt(2)
    order, segment = _fit(
        params, bounds, target, 1, lambda k, s: _dragon_covers(dragon_curves(k)[1], s, bounds, params.line_mm)
    )
    corner = np.asarray(bounds[:2])
    paths = MultiLineString([path * segment + corner for path in dragon_paths(dragon_curves(order)[0])])
    return _clipped_stroke(paths, bounds, params.line_mm), {"order": order, "segment_mm": round(segment, 4)}


def _tile_order(params: CurvesParams, bounds: Bounds, segment_mm: float) -> int:
    """Explicit koch/arrowhead order, or the largest whose tile side is at most ``TILE_FRACTION`` of the inner short side."""
    top = MAX_ORDER[params.curve]
    if params.order == 0:
        limit = TILE_FRACTION * min(bounds[2] - bounds[0], bounds[3] - bounds[1])
        growth = TILE_GROWTH[params.curve]
        return max((k for k in range(1, top + 1) if segment_mm * growth**k <= limit), default=1)
    if not 1 <= params.order <= top:
        raise ValueError(f"{params.curve} order {params.order} is out of range; use order 0 (auto) or 1..{top}")
    return params.order


def _koch_layout(params: CurvesParams, bounds: Bounds) -> Layout:
    """Koch curves on every edge of a square grid with a node at the inner centre (vertical edges mirrored)."""
    segment = params.line_mm + params.gap_mm
    order = _tile_order(params, bounds, segment)
    side = segment * TILE_GROWTH["koch"] ** order
    horizontal = np.asarray(curve_points("koch", order), dtype=float) * segment
    vertical = horizontal[:, ::-1]
    x0, y0, x1, y1 = bounds
    cx, cy = _centre(bounds)
    cols = range(math.floor((x0 - cx) / side) - 1, math.ceil((x1 - cx) / side) + 2)
    rows = range(math.floor((y0 - cy) / side) - 1, math.ceil((y1 - cy) / side) + 2)
    nodes = [np.array((cx + i * side, cy + j * side)) for i in cols for j in rows]
    paths = MultiLineString([edge + node for node in nodes for edge in (horizontal, vertical)])
    return _clipped_stroke(paths, bounds, params.line_mm), {"order": order, "segment_mm": round(segment, 4)}


@cache
def arrowhead_tile(order: int) -> np.ndarray:
    """The arrowhead curve as complex points from 0 to 1, inside the triangle ``0, 1, exp(i pi / 3)``."""
    a, b = np.asarray(curve_points("arrowhead", order), dtype=float).T
    z = a + b * OMEGA
    w = z / z[-1]
    return w if w.imag.mean() > 0 else w.conj()


def arrowhead_piece(tile: np.ndarray, p: complex, q: complex, r: complex) -> np.ndarray:
    """The tile mapped onto triangle ``p q r``, running from ``p`` to ``q`` (mirrored when ``r`` is on the right)."""
    return p + (q - p) * (tile if ((r - p) / (q - p)).imag > 0 else tile.conj())


def arrowhead_row(tile: np.ndarray, base: list[complex], apex_offset: complex) -> np.ndarray:
    """One row of triangles as a single path: up triangle ``i`` from its base-left corner to its apex, then
    the down triangle beside it from that apex to the base-right corner (= the next up triangle's start)."""
    apex = [v + apex_offset for v in base]
    pieces = [np.array([base[0]])]
    for i in range(len(base) - 1):
        pieces.append(arrowhead_piece(tile, base[i], apex[i], base[i + 1])[1:])
        pieces.append(arrowhead_piece(tile, apex[i], base[i + 1], apex[i + 1])[1:])
    return np.concatenate(pieces)


def _arrowhead_layout(params: CurvesParams, bounds: Bounds) -> Layout:
    """Rows of triangles with a base vertex at the inner centre; row ``j``'s bases lie on ``y = cy + j * height``."""
    segment = (params.line_mm + params.gap_mm) / ROW
    order = _tile_order(params, bounds, segment)
    side = segment * TILE_GROWTH["arrowhead"] ** order
    height = side * ROW
    tile = arrowhead_tile(order)
    x0, y0, x1, y1 = bounds
    cx, cy = _centre(bounds)
    cols = range(math.floor((x0 - cx) / side) - 2, math.ceil((x1 - cx) / side) + 2)
    paths = []
    for j in range(math.floor((y0 - cy) / height), math.ceil((y1 - cy) / height) + 2):
        base = [complex(cx + (i + (j % 2) / 2) * side, cy + j * height) for i in cols]
        row = arrowhead_row(tile, base, complex(side / 2, -height))
        paths.append(np.column_stack((row.real, row.imag)))
    return _clipped_stroke(MultiLineString(paths), bounds, params.line_mm), {"order": order, "segment_mm": round(segment, 4)}


LAYOUTS: dict[str, Callable[[CurvesParams, Bounds], Layout]] = {
    "peano": _grid_layout,
    "moore": _grid_layout,
    "gosper": _gosper_layout,
    "dragon": _dragon_layout,
    "koch": _koch_layout,
    "arrowhead": _arrowhead_layout,
}


def layout(params: CurvesParams) -> Layout:
    """The black path clipped to the inner rectangle, and the effective parameters."""
    if params.curve not in get_args(Curve):
        raise ValueError(f"unknown curve {params.curve!r}; use one of {', '.join(get_args(Curve))}")
    if params.line_mm < params.min_feature_mm:
        raise ValueError(f"line_mm {params.line_mm:g} is below min feature {params.min_feature_mm:g} mm; "
                         f"use line_mm >= {params.min_feature_mm:g}")
    if params.gap_mm < params.min_gap_mm:
        raise ValueError(f"gap_mm {params.gap_mm:g} is below min gap {params.min_gap_mm:g} mm; "
                         f"use gap_mm >= {params.min_gap_mm:g}")
    bounds = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    stroke, fitted = LAYOUTS[params.curve](params, bounds)
    meta: dict[str, object] = {
        "curve": params.curve,
        **fitted,
        "line_mm": round(params.line_mm, 4),
        "gap_mm": round(params.gap_mm, 4),
    }
    return stroke.intersection(inner_box(params.width_mm, params.height_mm, params.frame_mm)), meta


def generate(params: CurvesParams) -> Pattern:
    stroke, meta = layout(params)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    holes = strokes_to_holes(stroke, inner, radius_mm=fillet_radius(0, params.min_gap_mm), min_feature_mm=params.min_feature_mm)
    return hole_pattern(params.width_mm, params.height_mm, params.frame_mm, holes, "curves", meta)
