"""Space-filling curve patterns: Peano, Gosper (flowsnake) and Moore, drawn as black paths.

Every curve comes from an L-system walked by a turtle on an integer lattice:

* ``peano``: the serpentine Peano curve visits every cell of a ``3^k x 3^k`` grid, from the
  bottom-left to the top-right corner; both ends are extended straight into the frame.
* ``moore``: the Moore curve is a closed Hilbert loop through every cell of a ``2^k x 2^k`` grid;
  a straight connector joins its start cell (on the left side) to the frame.
* ``gosper``: the flowsnake walks a triangular lattice with segment length ``s``; parallel segments
  sit ``s * sqrt(3) / 2`` apart. The curve is centred on the inner rectangle, made big enough to
  cover it with both ends outside, and clipped, so every piece runs into the frame.

Grid curves are fitted to the inner rectangle (the pitch may differ between x and y). The path is
buffered to ``line_mm`` (mitre joins and square caps on grids, round joins on the flowsnake);
everything else inside the frame becomes white holes, opened so every gap is wide enough.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from shapely import LinearRing, LineString, clip_by_rect
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import QUAD_SEGS, fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Curve = Literal["peano", "gosper", "moore"]
Cell = tuple[int, int]
Bounds = tuple[float, float, float, float]

SQUARE_DIRS: tuple[Cell, ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))
"""Unit steps on the square grid, counter-clockwise."""

HEX_DIRS: tuple[Cell, ...] = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
"""Unit steps on the triangular lattice in ``(a, b)`` coordinates (basis ``(1, 0)``, ``(1/2, sqrt(3)/2)``)."""

LSYSTEMS: dict[str, tuple[str, dict[str, str], str]] = {
    # curve: (axiom, rewrite rules, symbols that draw a unit step)
    "peano": ("X", {"X": "XFYFX+F+YFXFY-F-XFYFX", "Y": "YFXFY-F-XFYFX+F+YFXFY"}, "F"),
    "moore": ("LFL+F+LFL", {"L": "-RF+LFL+FR-", "R": "+LF-RFR-FL+"}, "F"),
    "gosper": ("A", {"A": "A-B--B+A++AA+B-", "B": "+A-BB--B-A++A+B"}, "AB"),
}

MAX_ORDER: dict[str, int] = {"peano": 5, "moore": 8, "gosper": 6}
MIN_GOSPER_ORDER = 2
"""The order-1 flowsnake (8 vertices) is too small to cover a rectangle at any scale."""

GOSPER_SCALE_STEP = 1.02
"""Growth factor while searching the smallest flowsnake segment that covers the inner area."""

ROW = math.sqrt(3) / 2
"""Distance between neighbouring triangular-lattice rows, per unit segment."""


@dataclass(frozen=True)
class CurvesParams:
    curve: Curve = "gosper"  # Peano (3^k serpentine grid), Gosper flowsnake (hexagonal), Moore (closed Hilbert loop)
    line_mm: float = 1.9  # black path width
    gap_mm: float = 1.8  # target white gap between neighbouring path segments
    order: int = 0  # 0 = auto (finest order whose spacing >= line+gap)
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
    """Integer vertices: grid cells ``(0..n-1)^2`` for peano/moore, ``(a, b)`` lattice points for gosper."""
    axiom, rules, draw = LSYSTEMS[curve]
    if curve == "gosper":
        return walk(lsystem(axiom, rules, order), draw, HEX_DIRS)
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


def _grid_layout(params: CurvesParams, bounds: Bounds) -> tuple[BaseGeometry, dict[str, object]]:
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


def _gosper_curve(order: int) -> tuple[np.ndarray, set[Cell]]:
    points = curve_points("gosper", order)
    return np.asarray(points, dtype=float), set(points)


def _gosper_fit(params: CurvesParams, bounds: Bounds) -> tuple[int, float, np.ndarray]:
    """``(order, segment_mm, lattice)``: auto picks the smallest covering order at the target segment;
    an explicit order grows the segment until that order covers the inner area."""
    target = (params.line_mm + params.gap_mm) / ROW
    top = MAX_ORDER["gosper"]
    if params.order == 0:
        for order in range(MIN_GOSPER_ORDER, top + 1):
            lattice, visited = _gosper_curve(order)
            if _gosper_covers(lattice, visited, target, bounds, params.line_mm):
                return order, target, lattice
        raise ValueError(
            f"a gosper curve of order <= {top} cannot cover the inner area at spacing "
            f"{params.line_mm + params.gap_mm:g} mm; use a larger line_mm or gap_mm"
        )
    if not MIN_GOSPER_ORDER <= params.order <= top:
        raise ValueError(f"gosper order {params.order} cannot cover the inner area; use order {MIN_GOSPER_ORDER}..{top}")
    lattice, visited = _gosper_curve(params.order)
    segment = target
    largest = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    while not _gosper_covers(lattice, visited, segment, bounds, params.line_mm):
        segment *= GOSPER_SCALE_STEP
        if segment > largest:
            raise ValueError(f"gosper order {params.order} cannot cover the inner area; use order 0 (auto)")
    return params.order, segment, lattice


def _gosper_layout(params: CurvesParams, bounds: Bounds) -> tuple[BaseGeometry, dict[str, object]]:
    order, segment, lattice = _gosper_fit(params, bounds)
    x0, y0, x1, y1 = bounds
    m = params.line_mm
    path = clip_by_rect(LineString(_gosper_xy(lattice, segment, bounds)), x0 - m, y0 - m, x1 + m, y1 + m)
    stroke = path.buffer(params.line_mm / 2, quad_segs=QUAD_SEGS)
    return stroke, {"order": order, "segment_mm": round(segment, 4)}


def layout(params: CurvesParams) -> tuple[BaseGeometry, dict[str, object]]:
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
    if params.curve == "gosper":
        stroke, fitted = _gosper_layout(params, bounds)
    else:
        stroke, fitted = _grid_layout(params, bounds)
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
