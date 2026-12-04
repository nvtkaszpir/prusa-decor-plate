"""Jigsaw puzzle cut patterns: white puzzle pieces separated by connected black cut lines.

Every cut builds a planar network of piece edges whose endpoints are shared puzzle-piece corners.
Each interior edge is drawn once as one curve - a straight run, a tab ("knob") built from smooth cubic
Bezier segments that bulges into one of the two neighbouring pieces, and a straight run again - and the
pieces are the faces of that network inside the frame (``polygonize``). Neighbouring pieces therefore
share their edges exactly and tile the inner area with no gaps or overlaps. ``cells_to_holes`` insets
every piece by half the cut line, so the black cuts are ``cut_mm`` wide and, reaching the frame
everywhere, form one connected region.

The tab is drawn from scratch: a shoulder curving off the edge into a narrow neck, an S-curve out to
the widest point of a round head, and the head's crown, mirrored; consecutive Bezier segments share
their tangents, so the outline is smooth. A tab whose outline would leave less than a white passage
(cut line, plus room for a rule-wide gap) to another edge or to the frame falls back to a centred
regular tab, then to a straight edge.

Cuts follow the die-cut and hand-cut puzzle styles described in the Jigsaw-Wiki
(https://www.jigsaw-wiki.com/wiki/Press_cut), Bob Armstrong's classification of jigsaw cutting styles
(https://www.oldpuzzles.com/history-techniques-styles/jigsaw-puzzle-cutting-styles-new-method-classification)
and KDE Palapeli's slicer collection of rectangular, hexagonal and irregular piece grids
(https://docs.kde.org/stable_kf6/en/palapeli/palapeli/psc.html):

- ``classic``: grid punching - a checkerboard of square pieces, one tab or blank on every interior
  edge, each edge touching exactly one other piece; tabs point in or out at random (seeded).
- ``hexagonal``: a honeycomb of hexagonal pieces with a tab on every interior edge.
- ``triangular``: a triangle grid (continuous horizontal cuts, alternating up/down pieces) with tabs.
- ``random_grid``: a grid whose piece corners are jittered and whose tabs vary in position, size and
  lean from edge to edge, as in irregular ("random cut") die patterns.
- ``strip``: strip punching - long horizontal strips of pieces two units long whose joints are
  staggered by one unit from strip to strip, so a long side meets two pieces; all joint tabs of a
  strip point the same way, alternating from strip to strip.
- ``voronoi``: irregular pieces - the Voronoi cells (https://en.wikipedia.org/wiki/Voronoi_diagram) of a
  jittered hexagonal seed lattice smoothed by ``LLOYD_STEPS`` step(s) of Lloyd's algorithm
  (https://en.wikipedia.org/wiki/Lloyd%27s_algorithm). The seeds are mirrored across the four sides of the
  inner area, so the cells are exactly the Voronoi cells clipped to it and end on the frame. Every edge
  long enough to carry a tab gets one; short edges stay straight.
- ``brick``: running bond (https://en.wikipedia.org/wiki/Brickwork) - courses of bricks ``BRICK_RATIO``
  course heights long, the joints of each course offset by half a brick from the next, a tab on every
  joint and on every stretch of course line between two joints.
- ``double_tab``: a square grid of larger cells where about ``DOUBLE_FRACTION`` of the edges carry two
  smaller tabs, either both into the same piece or one into each (a tab and a blank on either piece).
- ``wave``: a square grid whose lines run as smooth waves: every edge rises off its chord in a cosine
  ramp that is level at both ends, runs level - carrying its tab - and drops back. The bulges alternate
  along every line and in a checkerboard across lines, so each cell is pinched in on all four sides or
  swollen out on all four; the lines cross square, and the two lines through a corner curve opposite ways
  round (mirror images across the diagonal, no pinwheel twist).
- ``polyomino``: grid cells grouped into random polyominoes (https://en.wikipedia.org/wiki/Polyomino),
  mostly tetrominoes, a tab on every cell edge between two different pieces.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import shapely
from scipy.spatial import Voronoi
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import polygonize, unary_union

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

Cut = Literal["classic", "hexagonal", "triangular", "random_grid", "strip", "voronoi", "brick", "double_tab", "wave", "polyomino"]
Point = tuple[float, float]
Segment = tuple[Point, Point]

TAB_ANCHORS: tuple[tuple[float, float, float, float], ...] = (
    (-0.19, 0.00, 1.0, 0.0),  # shoulder: the tab leaves the straight edge
    (-0.10, 0.07, 0.0, 1.0),  # neck, narrowest point
    (-0.16, 0.17, 0.0, 1.0),  # widest point of the head
    (0.00, 0.27, 1.0, 0.0),  # crown
    (0.16, 0.17, 0.0, -1.0),
    (0.10, 0.07, 0.0, -1.0),
    (0.19, 0.00, 1.0, 0.0),
)
"""Tab outline anchors ``(u, v, du, dv)`` in tab units: ``u`` along the edge from the tab centre, ``v``
towards the piece the tab bulges into, ``(du, dv)`` the tangent direction there. The head is sized so
that two tabs pointing into one square piece from both sides of a corner stay at least a neck width
apart, so a piece that keeps its necks also keeps its corners."""

NECK_WIDTH = 0.20
"""Width of the tab neck, in tab units."""

BEZIER_HANDLE = 0.5523
"""Bezier handle length as a fraction of the chord's projection on each tangent (exact for circular arcs)."""

BEZIER_SAMPLES = 10
"""Polyline points per cubic Bezier segment."""

HOLE_MARGIN_MM = 0.1
"""Extra neck width beyond the cut line and fillet so every tab keeps a visible white neck."""

EDGE_SCALE: dict[str, float] = {"hexagonal": 0.8, "triangular": 1.7, "voronoi": 0.9}
"""Edge length of hexagonal and triangular pieces per unit ``piece_mm``; for ``voronoi`` the edge of the
hexagonal seed lattice's cells, which the jittered and relaxed cells match on average."""

TAB_SCALE: dict[str, float] = {
    "classic": 1.0,
    "hexagonal": 1.0,
    "triangular": 1.1,
    "random_grid": 1.0,
    "strip": 1.0,
    "voronoi": 0.9,
    "brick": 1.0,
    "double_tab": 1.0,
    "wave": 1.0,
    "polyomino": 1.0,
}
"""Tab unit per unit piece size (grid cell side, strip unit, or ``piece_mm`` for hexagons and triangles). Two
tabs pointing into one piece from both sides of any of its corners stay at least a neck width apart."""

GRID_SCALE: dict[str, float] = {"double_tab": 1.3}
"""Grid cell side per unit ``piece_mm`` for grid cuts other than 1 (room for two tabs on one edge)."""

CORNER_JITTER = 0.12
"""``random_grid``: largest corner displacement as a fraction of the cell side, along each axis."""

TAB_OFFSET = 0.06
"""``random_grid``: largest shift of a tab along its edge, as a fraction of the edge length."""

TAB_SIZE_JITTER = 0.1
"""``random_grid``: largest relative change of a tab's size."""

TAB_LEAN = 0.2
"""``random_grid``: largest lean (shear along the edge per unit height) of a tab."""

DOUBLE_TAB_SCALE = 0.7
"""``double_tab``: tab unit of each of an edge's two tabs, as a fraction of the single tab unit."""

DOUBLE_FRACTION = 0.5
"""``double_tab``: share of the edges that carry two tabs."""

TAB_MIN: dict[str, float] = {"random_grid": 1 - TAB_SIZE_JITTER, "double_tab": DOUBLE_TAB_SCALE}
"""Smallest tab of a cut as a fraction of its tab unit, where that is below 1."""

BRICK_RATIO = 2.5
"""``brick``: brick length per course height (before stretching to a whole number of bricks per course)."""

WAVE_AMPLITUDE = 0.09
"""``wave``: how far an edge's level middle stands off its chord, as a fraction of the edge length."""

WAVE_RAMP = 0.28
"""``wave``: share of the edge length at each end over which the edge rises to its level middle."""

WAVE_SAMPLES = 8
"""``wave``: polyline points per rise or drop."""

VORONOI_JITTER = 0.5
"""``voronoi``: largest seed displacement along each axis, as a fraction of the lattice edge."""

VORONOI_MARGIN = 0.05
"""``voronoi``: least distance of a seed from the frame, as a fraction of the lattice edge."""

LLOYD_STEPS = 1
"""``voronoi``: Lloyd relaxation steps applied to the jittered seeds."""

POLYOMINO_CELLS = 4
"""``polyomino``: cells per piece the grouping aims for (a lone left-over cell joins a neighbour)."""

PIECES_ACROSS_MIN = 2.0
"""The inner area must be at least this many ``piece_mm`` across in both directions."""


@dataclass(frozen=True)
class JigsawParams:
    cut: Cut = "classic"  # classic (square grid) | hexagonal | triangular | random_grid (jittered) | strip (staggered strips) | voronoi (irregular cells) | brick (running bond) | double_tab (some edges with two tabs) | wave (wavy grid) | polyomino (grouped cells)
    piece_mm: float = 22.0  # nominal piece size (grid cell side, strip height, hexagon/triangle scale)
    cut_mm: float = 1.8  # black cut-line width between neighbouring pieces
    seed: int = 0  # random seed of the tab directions (and of the random_grid jitter)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class Edge:
    """One piece edge: its corners, the sign of the side its tab bulges into and its tab variation."""

    p: Point
    q: Point
    tab_mm: float  # tab unit; 0 for an edge that never gets a tab
    sign: float  # preferred side of the tab: +1 left of p -> q, -1 right
    offset: float = 0.0  # tab centre shift along the edge, as a fraction of the edge length
    scale: float = 1.0
    lean: float = 0.0
    pair: float = 0.0  # 0: one tab; +1: two tabs into the same piece; -1: a tab into each piece
    bulge: float = 0.0  # wave: offset of the edge's level middle from its chord, +1 side positive (mm)


def _radius(p: JigsawParams) -> float:
    return fillet_radius(0.0, p.min_gap_mm)

def _passage_mm(p: JigsawParams) -> float:
    """Narrowest piece part (neck, corner passage) that keeps white after the cut-line inset and the opening."""
    return p.cut_mm + 2 * _radius(p) + HOLE_MARGIN_MM


def _validate(p: JigsawParams) -> None:
    if p.cut_mm < p.min_feature_mm:
        raise ValueError(
            f"cut_mm {p.cut_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use cut_mm >= {p.min_feature_mm:g}"
        )
    if p.piece_mm <= 0:
        raise ValueError(f"piece_mm must be positive, got {p.piece_mm:g}")
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    largest = min(x1 - x0, y1 - y0) / PIECES_ACROSS_MIN
    if p.piece_mm > largest:
        raise ValueError(
            f"piece_mm {p.piece_mm:g} is too large for the {x1 - x0:g} x {y1 - y0:g} mm inner area;"
            f" use piece_mm <= {math.floor(largest * 10) / 10:g}"
        )
    needed = _passage_mm(p)
    if not _necks_open(p, p.piece_mm):
        sizes = (t / 10 for t in range(math.ceil(p.piece_mm * 10), math.floor(largest * 10) + 1))
        piece = next((s for s in sizes if _necks_open(p, s)), None)
        fix = f"use piece_mm >= {piece:g} or a thinner cut" if piece else "use a thinner cut"
        raise ValueError(
            f"piece_mm {p.piece_mm:g} is too small for cut {p.cut!r} with cut_mm {p.cut_mm:g}: the tab necks"
            f" (narrower than {needed:.2f} mm) would close up; {fix}"
        )


def _divisions(lo: float, hi: float, nominal: float) -> np.ndarray:
    """Evenly spaced cuts of ``[lo, hi]`` into the whole number of parts closest to ``nominal`` (at least two)."""
    n = max(2, round((hi - lo) / nominal))
    return lo + (hi - lo) * np.arange(n + 1) / n


def _tab_unit(p: JigsawParams, piece_mm: float) -> float:
    """Tab unit of ``p.cut`` at nominal piece size ``piece_mm``; grid cuts use their stretched cell side."""
    if p.cut in EDGE_SCALE:
        return TAB_SCALE[p.cut] * piece_mm
    w, h = p.width_mm - 2 * p.frame_mm, p.height_mm - 2 * p.frame_mm
    cell = piece_mm * GRID_SCALE.get(p.cut, 1.0)
    return TAB_SCALE[p.cut] * min(w / max(2, round(w / cell)), h / max(2, round(h / cell)))


def _necks_open(p: JigsawParams, piece_mm: float) -> bool:
    """Whether the narrowest tab neck at piece size ``piece_mm`` keeps white after the inset and the opening."""
    smallest = _tab_unit(p, piece_mm) * TAB_MIN.get(p.cut, 1.0)
    return NECK_WIDTH * smallest >= _passage_mm(p)


def _grid_edges(corners: np.ndarray, tab_mm: float, rng: np.random.Generator) -> list[Edge]:
    """Interior edges of a quadrilateral grid with corners ``corners[i, j] = (x, y)``; boundary edges are the frame."""
    nx, ny = corners.shape[0] - 1, corners.shape[1] - 1
    segments: list[Segment] = []
    for i in range(1, nx):
        segments += [(tuple(corners[i, j]), tuple(corners[i, j + 1])) for j in range(ny)]
    for j in range(1, ny):
        segments += [(tuple(corners[i, j]), tuple(corners[i + 1, j])) for i in range(nx)]
    signs = rng.choice((-1.0, 1.0), len(segments))
    return [Edge(a, b, tab_mm, s) for (a, b), s in zip(segments, signs.tolist(), strict=True)]


def _classic(p: JigsawParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Edge]:
    x0, y0, x1, y1 = inner.bounds
    xs, ys = _divisions(x0, x1, p.piece_mm), _divisions(y0, y1, p.piece_mm)
    tab_mm = _tab_unit(p, p.piece_mm)
    corners = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)
    return _grid_edges(corners, tab_mm, rng)


def _random_grid(p: JigsawParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Edge]:
    x0, y0, x1, y1 = inner.bounds
    xs, ys = _divisions(x0, x1, p.piece_mm), _divisions(y0, y1, p.piece_mm)
    cw, ch = xs[1] - xs[0], ys[1] - ys[0]
    tab_mm = _tab_unit(p, p.piece_mm)
    corners = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)
    jitter = rng.uniform(-CORNER_JITTER, CORNER_JITTER, corners.shape) * (cw, ch)
    jitter[[0, -1], :, 0] = 0.0  # corners on the left/right frame slide only along it
    jitter[:, [0, -1], 1] = 0.0  # likewise top/bottom
    corners = corners + jitter
    edges = _grid_edges(corners, tab_mm, rng)
    n = len(edges)
    offsets = rng.uniform(-TAB_OFFSET, TAB_OFFSET, n)
    scales = rng.uniform(1 - TAB_SIZE_JITTER, 1 + TAB_SIZE_JITTER, n)
    leans = rng.uniform(-TAB_LEAN, TAB_LEAN, n)
    return [
        Edge(e.p, e.q, e.tab_mm, e.sign, float(o), float(s), float(l))
        for e, o, s, l in zip(edges, offsets, scales, leans, strict=True)
    ]


def _strip(p: JigsawParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Edge]:
    """Strips of height ~``piece_mm``, cut into pieces two units long with joints staggered by one unit."""
    x0, y0, x1, y1 = inner.bounds
    xs, ys = _divisions(x0, x1, p.piece_mm), _divisions(y0, y1, p.piece_mm)
    tab_mm = _tab_unit(p, p.piece_mm)
    edges: list[Edge] = []
    for j in range(1, len(ys) - 1):  # the long cuts between strips, broken at every joint above or below
        signs = rng.choice((-1.0, 1.0), len(xs) - 1)
        edges += [Edge((xs[i], ys[j]), (xs[i + 1], ys[j]), tab_mm, float(s)) for i, s in enumerate(signs)]
    strip_sign = rng.choice((-1.0, 1.0))
    for j in range(len(ys) - 1):  # joints within each strip, every second unit, staggered between strips
        sign = float(strip_sign) * (1 if j % 2 == 0 else -1)
        edges += [Edge((xs[i], ys[j]), (xs[i], ys[j + 1]), tab_mm, sign) for i in range(1 + j % 2, len(xs) - 1, 2)]
    return edges


def _brick(p: JigsawParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Edge]:
    """Courses of height ~``piece_mm`` in running bond: each course's joints sit half a brick from the next's."""
    x0, y0, x1, y1 = inner.bounds
    ys = _divisions(y0, y1, p.piece_mm)
    n = max(2, round((x1 - x0) / (BRICK_RATIO * (ys[1] - ys[0]))))
    brick = (x1 - x0) / n
    tab_mm = _tab_unit(p, p.piece_mm)
    joints = [x0 + brick * (np.arange(1, n) if j % 2 == 0 else np.arange(n) + 0.5) for j in range(len(ys) - 1)]
    segments: list[Segment] = []
    for j, xs in enumerate(joints):
        segments += [((x, ys[j]), (x, ys[j + 1])) for x in xs]
    for j in range(1, len(ys) - 1):  # course lines, broken at every joint above or below
        breaks = np.concatenate(([x0], np.sort(np.concatenate((joints[j - 1], joints[j]))), [x1]))
        segments += [((a, ys[j]), (b, ys[j])) for a, b in zip(breaks, breaks[1:])]
    signs = rng.choice((-1.0, 1.0), len(segments))
    return [Edge(a, b, tab_mm, s) for (a, b), s in zip(segments, signs.tolist(), strict=True)]


def _double_tab(p: JigsawParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Edge]:
    """A square grid of ``GRID_SCALE`` larger cells; a random share of its edges carries a tab pair."""
    x0, y0, x1, y1 = inner.bounds
    cell = p.piece_mm * GRID_SCALE["double_tab"]
    xs, ys = _divisions(x0, x1, cell), _divisions(y0, y1, cell)
    corners = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)
    edges = _grid_edges(corners, _tab_unit(p, p.piece_mm), rng)
    doubled = rng.random(len(edges)) < DOUBLE_FRACTION
    pairs = rng.choice((-1.0, 1.0), len(edges))
    return [replace(e, pair=float(s)) if d else e for e, d, s in zip(edges, doubled, pairs, strict=True)]


def _wave(p: JigsawParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Edge]:
    """A square grid whose edges bulge off their chords, alternating along each line and between lines.

    The vertical edge below corner ``(i, j)`` bulges right and the horizontal edge right of it bulges down
    when ``i + j`` is even, the other way when odd: each cell bulges in on all four sides or out on all four,
    in a checkerboard. Every edge leaves its corners level, so the lines run smoothly and cross square; at
    each corner the two lines curve opposite ways round, mirror images across the corner's diagonal.
    """
    x0, y0, x1, y1 = inner.bounds
    xs, ys = _divisions(x0, x1, p.piece_mm), _divisions(y0, y1, p.piece_mm)
    nx, ny = len(xs) - 1, len(ys) - 1
    corners = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)
    edges = _grid_edges(corners, _tab_unit(p, p.piece_mm), rng)
    # The +1 side is +x for a downward vertical edge and -y (up) for a rightward horizontal edge.
    bulges = [(-1) ** (i + j) * WAVE_AMPLITUDE * (ys[j + 1] - ys[j]) for i in range(1, nx) for j in range(ny)]
    bulges += [-((-1) ** (i + j)) * WAVE_AMPLITUDE * (xs[i + 1] - xs[i]) for j in range(1, ny) for i in range(nx)]
    return [replace(e, bulge=float(b)) for e, b in zip(edges, bulges, strict=True)]


def _polyominoes(nx: int, ny: int, rng: np.random.Generator) -> np.ndarray:
    """Group an ``nx`` x ``ny`` cell grid into edge-connected pieces of up to ``POLYOMINO_CELLS`` cells (a
    left-over single cell joins its smallest neighbour, so no piece exceeds ``POLYOMINO_CELLS + 2``, too few
    to enclose a cell); returns each cell's piece index."""
    owner = np.full((nx, ny), -1)

    def neighbours(cell: tuple[int, int]) -> list[tuple[int, int]]:
        i, j = cell
        return [(a, b) for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)) if 0 <= a < nx and 0 <= b < ny]

    def free(cell: tuple[int, int]) -> list[tuple[int, int]]:
        return [c for c in neighbours(cell) if owner[c] < 0]

    pieces: list[list[tuple[int, int]]] = []
    for j in range(ny):
        for i in range(nx):
            if owner[i, j] >= 0:
                continue
            cells = [(i, j)]
            owner[i, j] = len(pieces)
            while len(cells) < POLYOMINO_CELLS:
                frontier = sorted({c for cell in cells for c in free(cell)})
                if not frontier:
                    break
                # Lean towards cells with few free neighbours, which would otherwise be left stranded.
                keys = [len(free(c)) + 2.0 * rng.random() for c in frontier]
                chosen = frontier[int(np.argmin(keys))]
                owner[chosen] = len(pieces)
                cells.append(chosen)
            pieces.append(cells)
    for k, cells in enumerate(pieces):
        if len(cells) != 1:
            continue
        around = sorted({int(owner[c]) for c in neighbours(cells[0])}, key=lambda m: (len(pieces[m]), m))
        if around and len(pieces[around[0]]) <= POLYOMINO_CELLS + 1:
            pieces[around[0]].append(cells[0])
            owner[cells[0]] = around[0]
            pieces[k] = []
    return owner


def _polyomino(p: JigsawParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Edge]:
    """Grid cells grouped into polyomino pieces; only the cell edges between two pieces are cuts."""
    x0, y0, x1, y1 = inner.bounds
    xs, ys = _divisions(x0, x1, p.piece_mm), _divisions(y0, y1, p.piece_mm)
    nx, ny = len(xs) - 1, len(ys) - 1
    owner = _polyominoes(nx, ny, rng)
    segments: list[Segment] = []
    for i in range(1, nx):
        segments += [((xs[i], ys[j]), (xs[i], ys[j + 1])) for j in range(ny) if owner[i - 1, j] != owner[i, j]]
    for j in range(1, ny):
        segments += [((xs[i], ys[j]), (xs[i + 1], ys[j])) for i in range(nx) if owner[i, j - 1] != owner[i, j]]
    tab_mm = _tab_unit(p, p.piece_mm)
    signs = rng.choice((-1.0, 1.0), len(segments))
    return [Edge(a, b, tab_mm, s) for (a, b), s in zip(segments, signs.tolist(), strict=True)]


def _lattice_edges(
    polygons: list[list[Point]], inner: ShapelyPolygon, tab_mm: float, rng: np.random.Generator
) -> list[Edge]:
    """Unique edges of lattice polygons near the inner area, with corners snapped to one shared coordinate."""
    x0, y0, x1, y1 = inner.bounds
    canonical: dict[tuple[float, float], Point] = {}
    seen: set[tuple[Point, Point]] = set()
    segments: list[Segment] = []
    for poly in polygons:
        ring = [canonical.setdefault((round(x, 6), round(y, 6)), (x, y)) for x, y in poly]
        for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
            key = (a, b) if a < b else (b, a)
            if key in seen or max(a[0], b[0]) < x0 or min(a[0], b[0]) > x1 or max(a[1], b[1]) < y0 or min(a[1], b[1]) > y1:
                continue
            seen.add(key)
            segments.append(key)
    signs = rng.choice((-1.0, 1.0), len(segments))
    return [
        Edge(a, b, tab_mm if inner.covers(LineString([a, b])) else 0.0, s)
        for (a, b), s in zip(segments, signs.tolist(), strict=True)
    ]


def _span(lo: float, hi: float, centre: float, step: float) -> range:
    """Lattice indices ``k`` whose positions ``centre + k * step`` cover ``[lo, hi]`` with one step to spare."""
    return range(math.floor((lo - centre) / step) - 1, math.ceil((hi - centre) / step) + 2)


def _hexagonal(p: JigsawParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Edge]:
    """Pointy-top hexagons of edge ``EDGE_SCALE * piece_mm``, one centred on the sheet centre."""
    tab_mm = _tab_unit(p, p.piece_mm)
    x0, y0, x1, y1 = inner.bounds
    a = EDGE_SCALE["hexagonal"] * p.piece_mm
    cx, cy, pitch, row = p.width_mm / 2, p.height_mm / 2, math.sqrt(3) * a, 1.5 * a
    corners = [(a * math.cos(math.radians(30 + 60 * k)), a * math.sin(math.radians(30 + 60 * k))) for k in range(6)]
    hexagons = []
    for j in _span(y0, y1, cy, row):
        for i in _span(x0, x1, cx, pitch):
            hx, hy = cx + (i + (j % 2) / 2) * pitch, cy + j * row
            hexagons.append([(hx + dx, hy + dy) for dx, dy in corners])
    return _lattice_edges(hexagons, inner, tab_mm, rng)


def _triangular(p: JigsawParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Edge]:
    """Equilateral triangles of edge ``EDGE_SCALE * piece_mm`` in rows, one corner on the sheet centre."""
    tab_mm = _tab_unit(p, p.piece_mm)
    x0, y0, x1, y1 = inner.bounds
    a = EDGE_SCALE["triangular"] * p.piece_mm
    cx, cy, row = p.width_mm / 2, p.height_mm / 2, a * math.sqrt(3) / 2

    def corner(i: int, j: int) -> Point:
        return cx + (i + (j % 2) / 2) * a, cy + j * row

    triangles = []
    for j in _span(y0, y1, cy, row):
        for i in _span(x0, x1, cx, a):
            k = j % 2  # odd rows are shifted half an edge right
            triangles.append([corner(i, j), corner(i + 1, j), corner(i + k, j + 1)])
            triangles.append([corner(i + 1, j), corner(i + 1 + k, j + 1), corner(i + k, j + 1)])
    return _lattice_edges(triangles, inner, tab_mm, rng)


def _voronoi(p: JigsawParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[Edge]:
    """Lloyd-relaxed Voronoi cells of a jittered hexagonal seed lattice, the seeds mirrored across the frame.

    The lattice is stretched to whole rows and columns of the inner area; odd rows are shifted half a column
    and start and end on the frame, so the cells along it are half cells, as in a clipped honeycomb.
    """
    tab_mm = _tab_unit(p, p.piece_mm)
    x0, y0, x1, y1 = inner.bounds
    a = EDGE_SCALE["voronoi"] * p.piece_mm
    rows, cols = max(1, round((y1 - y0) / (1.5 * a))), max(1, round((x1 - x0) / (math.sqrt(3) * a)))
    row, col = (y1 - y0) / rows, (x1 - x0) / cols
    lattice = np.array(
        [(x0 + (i + 0.5 * (1 - j % 2)) * col, y0 + (j + 0.5) * row) for j in range(rows) for i in range(cols + j % 2)]
    )
    margin = VORONOI_MARGIN * a
    seeds = lattice + rng.uniform(-VORONOI_JITTER, VORONOI_JITTER, lattice.shape) * a
    seeds = np.clip(seeds, (x0 + margin, y0 + margin), (x1 - margin, y1 - margin))
    n = len(seeds)
    for step in range(LLOYD_STEPS + 1):
        # A point of the inner area is nearer a seed than that seed's mirror image, and a point outside it is
        # nearer some mirror image: the seeds' cells are exactly their Voronoi cells clipped to the area.
        x, y = seeds[:, 0], seeds[:, 1]
        diagram = Voronoi(
            np.vstack([seeds, np.c_[2 * x0 - x, y], np.c_[2 * x1 - x, y], np.c_[x, 2 * y0 - y], np.c_[x, 2 * y1 - y]])
        )
        if step == LLOYD_STEPS:
            break
        regions = [diagram.vertices[diagram.regions[diagram.point_region[k]]] for k in range(n)]
        seeds = np.array([ShapelyPolygon(cell).centroid.coords[0] for cell in regions])
    vertices = np.clip(diagram.vertices, (x0, y0), (x1, y1))
    for axis, bounds in ((0, (x0, x1)), (1, (y0, y1))):
        for bound in bounds:  # vertices on the frame sit there exactly, so the network closes
            vertices[np.abs(vertices[:, axis] - bound) < 1e-6, axis] = bound
    segments: list[Segment] = [
        (tuple(vertices[u].tolist()), tuple(vertices[v].tolist()))
        for (i, j), (u, v) in zip(diagram.ridge_points.tolist(), diagram.ridge_vertices, strict=True)
        if i < n and j < n and not np.array_equal(vertices[u], vertices[v])
    ]
    signs = rng.choice((-1.0, 1.0), len(segments))
    return [Edge(a, b, tab_mm, s) for (a, b), s in zip(segments, signs.tolist(), strict=True)]


CUTS: dict[str, Callable[[JigsawParams, ShapelyPolygon, np.random.Generator], list[Edge]]] = {
    "classic": _classic,
    "hexagonal": _hexagonal,
    "triangular": _triangular,
    "random_grid": _random_grid,
    "strip": _strip,
    "voronoi": _voronoi,
    "brick": _brick,
    "double_tab": _double_tab,
    "wave": _wave,
    "polyomino": _polyomino,
}


def _bezier_tab() -> np.ndarray:
    """The tab outline in tab units, shoulder to shoulder, as polyline points ``(u, v)``."""
    t = np.linspace(0.0, 1.0, BEZIER_SAMPLES + 1)[1:, None]
    points = [np.array(TAB_ANCHORS[0][:2])]
    for (u0, v0, du0, dv0), (u1, v1, du1, dv1) in zip(TAB_ANCHORS, TAB_ANCHORS[1:]):
        a, b = np.array((u0, v0)), np.array((u1, v1))
        d0, d1 = np.array((du0, dv0)), np.array((du1, dv1))
        c0 = a + d0 * BEZIER_HANDLE * abs(np.dot(b - a, d0))
        c1 = b - d1 * BEZIER_HANDLE * abs(np.dot(b - a, d1))
        points.append((1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t**2 * c1 + t**3 * b)
    return np.vstack(points)


TAB_OUTLINE = _bezier_tab()
"""Sampled tab outline in tab units."""


def _tab(edge: Edge, varied: bool, sign: float) -> np.ndarray:
    """The tab of ``edge`` in mm, shoulder to shoulder, bulging to side ``sign``; ``varied`` applies the
    edge's offset, size and lean."""
    p, q = np.array(edge.p), np.array(edge.q)
    length = float(np.hypot(*(q - p)))
    e = (q - p) / length
    n = sign * np.array((e[1], -e[0]))  # side +1 is the left of p -> q in y-down coordinates
    offset, scale, lean = (edge.offset, edge.scale, edge.lean) if varied else (0.0, 1.0, 0.0)
    u = (TAB_OUTLINE[:, 0] + lean * TAB_OUTLINE[:, 1]) * scale * edge.tab_mm
    v = TAB_OUTLINE[:, 1] * scale * edge.tab_mm
    centre = p + (0.5 + offset) * (q - p)
    if edge.bulge:
        centre = centre + edge.bulge * np.array((e[1], -e[0]))
    return centre + u[:, None] * e + v[:, None] * n


def _fits(tab: np.ndarray, edge: Edge, clearance: float) -> bool:
    """Whether the tab's footprint lies inside its edge, with ``clearance`` to both corners (and, on a wave
    edge, on its level middle)."""
    p, q = np.array(edge.p), np.array(edge.q)
    length = float(np.hypot(*(q - p)))
    along = (tab[[0, -1]] - p) @ ((q - p) / length)
    margin = max(clearance, WAVE_RAMP * length) if edge.bulge else clearance
    return along[0] >= margin and along[1] <= length - margin


def _allowed(tab: np.ndarray, edge: Edge, clearance: float, inner: ShapelyPolygon) -> bool:
    """Whether ``tab`` fits on ``edge`` and keeps ``clearance`` to the frame."""
    outline = LineString(tab)
    return _fits(tab, edge, clearance) and inner.contains(outline) and outline.distance(inner.exterior) >= clearance


def _pair(edge: Edge, sign: float, clearance: float, inner: ShapelyPolygon) -> np.ndarray | None:
    """The two smaller tabs of a pair edge, the first bulging to side ``sign``, if they fit and keep apart.

    The tabs sit symmetrically about the edge centre, spaced so the gaps to the corners and between them match.
    """
    length = float(np.hypot(edge.q[0] - edge.p[0], edge.q[1] - edge.p[1]))
    tab_mm = DOUBLE_TAB_SCALE * edge.tab_mm
    half = float(TAB_OUTLINE[-1, 0]) * tab_mm  # half the tab's footprint
    shift = (length / 6 + half / 3) / length
    first = _tab(replace(edge, tab_mm=tab_mm, offset=-shift), True, sign)
    second = _tab(replace(edge, tab_mm=tab_mm, offset=shift), True, sign * edge.pair)
    if LineString(first).distance(LineString(second)) < clearance:
        return None
    tabs = np.vstack([first, second])
    return tabs if _allowed(tabs, edge, clearance, inner) else None


def _options(edge: Edge, clearance: float, inner: ShapelyPolygon) -> list[np.ndarray]:
    """The tabs ``edge`` may carry, in order of preference, that fit on it and keep ``clearance`` to the frame.

    A pair edge's two tabs come first, either way round. Then the edge's own (varied) tab, then a regular
    centred tab, then both bulging the other way.
    """
    if edge.tab_mm <= 0:
        return []
    options = []
    if edge.pair:
        pairs = (_pair(edge, s, clearance, inner) for s in (edge.sign, -edge.sign))
        options += [tabs for tabs in pairs if tabs is not None]
    variants = (True, False) if edge.offset or edge.scale != 1.0 or edge.lean else (False,)
    for sign, varied in ((s, v) for s in (edge.sign, -edge.sign) for v in variants):
        tab = _tab(edge, varied, sign)
        if _allowed(tab, edge, clearance, inner):
            options.append(tab)
    return options


def _curve(edge: Edge, tab: np.ndarray | None) -> LineString:
    """The curve of ``edge`` carrying ``tab`` (the outline points of one or two tabs), or none."""
    if not edge.bulge:
        return LineString([edge.p, edge.q]) if tab is None else LineString(np.vstack([edge.p, tab, edge.q]))
    p, q = np.array(edge.p), np.array(edge.q)
    e = q - p
    n = edge.bulge * np.array((e[1], -e[0])) / float(np.hypot(*e))
    s = np.linspace(0.0, 1.0, WAVE_SAMPLES + 1)[:, None]
    rise = p + s * WAVE_RAMP * e + (1 - np.cos(np.pi * s)) / 2 * n
    drop = q - (1 - s) * WAVE_RAMP * e + (1 + np.cos(np.pi * s)) / 2 * n
    return LineString(np.vstack([rise, drop] if tab is None else [rise, tab, drop]))


def _curves(p: JigsawParams, edges: list[Edge], inner: ShapelyPolygon) -> tuple[list[LineString], list[bool]]:
    """Each edge's final curve and whether it carries a tab.

    Every tab outline stays a white passage (``_passage_mm``) away from the frame and from every other
    edge's curve. Edges take the first of their ``_options`` that does so, in order; an edge left
    straight then retries its options after moving the tabs blocking it to their other options.
    """
    clearance = _passage_mm(p)
    base = [_curve(e, None) for e in edges]
    curves = list(base)
    tabs: list[np.ndarray | None] = [None] * len(edges)
    options = [_options(e, clearance, inner) for e in edges]
    tree = shapely.STRtree(base)
    # Other edges' tabs bulge at most this far from their chords, so search that much further.
    reach = clearance + float(TAB_OUTLINE[:, 1].max()) * (1 + TAB_SIZE_JITTER) * max(e.tab_mm for e in edges)
    reach += max(abs(e.bulge) for e in edges)

    def near(i: int) -> list[int]:
        return [j for j in tree.query(base[i], predicate="dwithin", distance=2 * reach).tolist() if j != i]

    def blockers(i: int, tab: np.ndarray) -> list[int]:
        outline = LineString(tab)
        found = tree.query(outline, predicate="dwithin", distance=reach).tolist()
        return [j for j in found if j != i and outline.distance(curves[j]) < clearance]

    def place(i: int, tab: np.ndarray | None) -> None:
        tabs[i] = tab
        curves[i] = base[i] if tab is None else _curve(edges[i], tab)

    def first_clear(i: int) -> np.ndarray | None:
        return next((tab for tab in options[i] if not blockers(i, tab)), None)

    for i in range(len(edges)):
        place(i, first_clear(i))
    for i in range(len(edges)):
        if tabs[i] is not None:
            continue
        for tab in options[i]:
            blocking = blockers(i, tab)
            if any(tabs[j] is None for j in blocking):
                continue  # a straight edge has no other option to move to
            saved = {j: tabs[j] for j in blocking}
            place(i, tab)
            for j in blocking:
                place(j, None)
            for j in blocking:
                place(j, first_clear(j))
            affected = {i, *blocking, *(k for j in (i, *blocking) for k in near(j))}
            if all(tabs[j] is not None for j in blocking) and all(
                tabs[k] is None or not blockers(k, tabs[k]) for k in affected
            ):
                break
            for j, old in saved.items():
                place(j, old)
            place(i, None)
    return curves, [tab is not None for tab in tabs]


@dataclass(frozen=True)
class Puzzle:
    """The cut layout before the cut-line inset: pieces tiling the inner area and the edge curves between them."""

    pieces: list[ShapelyPolygon]  # faces of the edge network inside the frame
    edges: list[LineString]  # every edge's curve, from one piece corner to the other
    tabbed: list[bool]  # whether each edge carries a tab


def puzzle(params: JigsawParams) -> Puzzle:
    """Build the puzzle layout; raises ``ValueError`` if the feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    edges = CUTS[p.cut](p, inner, np.random.default_rng(p.seed))
    curves, tabbed = _curves(p, edges, inner)
    clipped = [c if inner.covers(c) else c.intersection(inner) for c in curves]
    network = unary_union([inner.exterior, *(c for c in clipped if not c.is_empty)])
    faces = [f for f in polygonize(network) if inner.contains(f.representative_point())]
    return Puzzle(faces, curves, tabbed)


def generate(params: JigsawParams) -> Pattern:
    """Build the jigsaw pattern; raises ``ValueError`` if the feature/gap or coverage rules cannot be met."""
    p = params
    layout = puzzle(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = cells_to_holes(layout.pieces, line_mm=p.cut_mm, radius_mm=_radius(p), min_feature_mm=p.min_feature_mm)
    material = 1.0 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"cut_mm {p.cut_mm:g} with piece_mm {p.piece_mm:g} leaves {material:.0%} material, outside"
            f" {low:.0%}..{high:.0%}; use {'a thicker cut or smaller pieces' if material < low else 'a thinner cut or larger pieces'}"
        )
    meta: dict[str, object] = {
        "cut": p.cut,
        "piece_mm": round(p.piece_mm, 4),
        "cut_mm": round(p.cut_mm, 4),
        "seed": p.seed,
        "pieces": len(holes),
        "tabs": sum(layout.tabbed),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "jigsaw", meta)
