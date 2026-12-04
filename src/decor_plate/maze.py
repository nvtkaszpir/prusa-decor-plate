"""Perfect maze pattern: black passages (material) separated by white walls (gaps).

``grid`` picks the cell tessellation (Pullen's Orthogonal / Theta / Sigma / Delta mazes,
https://www.astrolog.org/labyrnth/algrithm.htm#tessellation):

* ``square``: the inner area (sheet minus frame) is an exact-fit lattice per axis of ``n``
  square-ish cells and ``n + 1`` walls, with the outermost walls lying directly against
  the frame.  Every cell is material; each carved wall becomes a material bridge between
  its two cells.  Wall-junction posts are never bridged, so they stay white.  Two openings
  cut the outer wall (above the top-left cell and below the bottom-right cell).
* ``circular`` (theta): a centred disc cell inside concentric rings whose cell count doubles
  outward whenever the halved cells stay at least one passage + wall wide.
* ``hex`` (sigma): flat-topped hexagons in staggered columns.
* ``triangular`` (delta): rows of alternately up- and down-pointing equilateral triangles.

``wall_mm`` is the width of the white walls.  ``passage_mm`` is the diameter of the circle
inscribed in a black cell, except in the hex grid, where it is the side of a black hexagon
(the width of a bridge).  For the non-square grids the walls are strokes along the uncarved
cell edges and the outline; everything else inside the outline is material, carved edges
additionally get a bridge spanning the cells shrunk by half a wall (which cuts into the hex
wall junctions), and the area outside the maze is solid black.  A morphological closing
rounds the material's sharp corners, an opening those of the walls.  A randomized
depth-first search carves a spanning tree over the cell adjacency graph, so the passages
form a tree; the openings join it to the frame, making the material one connected region
while the white walls may enclose each other freely.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal, TypeVar

import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import FILLET_MARGIN_MM, QUAD_SEGS, coords, frame_rects, hole_pattern, inner_bounds, rect
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Point,
    Polygon,
)

EPS = 1e-9

SQRT3 = math.sqrt(3)

LINK_OVERLAP_MM = 0.01
"""Bridges reach this far into the shrunk cells they join, so their union has no seams."""

ROUND_SLACK_MM = 0.03
"""Corner rounding radii stay this far below half the minimum, so features of exactly the minimum survive."""

ARC_STEP_RAD = math.pi / 360
"""Angular step of the theta maze's circles and wall arcs."""

WEDGE_STEP_RAD = math.pi / 90
"""Angular step of the far arc of the wedges that bound theta cells."""

THETA_CORE_CELLS = 6
"""Cells of the theta maze's first ring around the central disc (radius one passage + wall)."""

Cell = tuple[int, int]
Bounds = tuple[float, float, float, float]
N = TypeVar("N")


@dataclass(frozen=True)
class MazeParams:
    passage_mm: float = 3.0
    wall_mm: float = 2.0
    grid: Literal["square", "circular", "hex", "triangular"] = "square"  # square | circular (theta) | hex | triangular
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Layout:
    """Cell adjacency graph of a non-square maze with the geometry of its walls."""

    cells: int
    """Number of cells (graph nodes ``0 .. cells - 1``)."""
    walls: dict[tuple[int, int], BaseGeometry]
    """Centre line of the wall shared by nodes ``a < b``, in a deterministic order."""
    bridges: dict[tuple[int, int], BaseGeometry]
    """Material across that wall when it is carved, spanning the cells shrunk by half a wall."""
    rim: BaseGeometry
    """Centre line of the outer wall."""
    region: BaseGeometry
    """Area enclosed by ``rim``; everything more than half a wall outside it is solid material."""
    openings: list[BaseGeometry]
    """Entrance and exit: material from a boundary cell through the outer wall into the frame."""
    meta: dict[str, object]

    def neighbours(self) -> list[list[int]]:
        adjacent: list[list[int]] = [[] for _ in range(self.cells)]
        for a, b in self.walls:
            adjacent[a].append(b)
            adjacent[b].append(a)
        return adjacent


def _fit(inner: float, passage: float, wall: float) -> tuple[int, float, float]:
    """Cell count, cell size and wall size with ``n * cell + (n + 1) * wall == inner`` at the requested ratio.

    ``n`` is rounded down, so the fitted cell and wall never shrink below the requested sizes.
    """
    n = max(1, int((inner - wall) / (passage + wall)))
    ratio = wall / passage
    cell = inner / (n + (n + 1) * ratio)
    return n, cell, cell * ratio


def _fits(p: MazeParams, passage: float, wall: float) -> bool:
    for inner in (p.width_mm - 2 * p.frame_mm, p.height_mm - 2 * p.frame_mm):
        _, cell, gap = _fit(inner, passage, wall)
        if cell < p.min_feature_mm - EPS or gap < p.min_gap_mm - EPS:
            return False
    return True


def _suggest(start: float, fits: Callable[[float], bool]) -> float | None:
    """Smallest value on a 0.1 mm grid from ``start`` for which ``fits(value)`` holds, if any within reach."""
    base = math.ceil(start * 10) / 10
    for k in range(1000):
        value = round(base + k / 10, 1)
        if fits(value):
            return value
    return None


def _infeasible(p: MazeParams, axis: str, inner: float, cell: float, wall: float) -> ValueError:
    if cell < p.min_feature_mm - EPS:
        what = f"passage {cell:.3f} mm is below min_feature {p.min_feature_mm:g} mm"
        value = _suggest(max(p.passage_mm, p.min_feature_mm), lambda v: _fits(p, v, p.wall_mm))
        hint = f"; use passage_mm >= {value:g}" if value is not None else ""
    else:
        what = f"wall {wall:.3f} mm is below min_gap {p.min_gap_mm:g} mm"
        value = _suggest(max(p.wall_mm, p.min_gap_mm), lambda v: _fits(p, p.passage_mm, v))
        hint = f"; use wall_mm >= {value:g}" if value is not None else ""
    return ValueError(
        f"{what} (passage_mm={p.passage_mm:g}, wall_mm={p.wall_mm:g} fitted to the {inner:g} mm inner {axis}){hint}"
    )


def _check_cells(p: MazeParams) -> None:
    """Fixed-size cells: passages and walls must meet the minimums.

    The hex wall junction beside a bridge is only wall * sqrt 3 / 2 thick (from the third cell's
    corner to the bridge's end).
    """
    if p.passage_mm < p.min_feature_mm - EPS:
        raise ValueError(
            f"passage {p.passage_mm:g} mm is below min_feature {p.min_feature_mm:g} mm; "
            f"use passage_mm >= {p.min_feature_mm:g}"
        )
    ratio = SQRT3 / 2 if p.grid == "hex" else 1.0
    if p.wall_mm * ratio < p.min_gap_mm - EPS:
        need = math.ceil(p.min_gap_mm / ratio * 10 - EPS) / 10
        raise ValueError(
            f"wall {p.wall_mm * ratio:.3f} mm is below min_gap {p.min_gap_mm:g} mm "
            f"(grid={p.grid}); use wall_mm >= {need:g}"
        )


def _too_small(p: MazeParams) -> ValueError:
    return ValueError(
        f"a {p.width_mm:g}x{p.height_mm:g} mm sheet fits fewer than two {p.grid} maze cells "
        f"(passage_mm={p.passage_mm:g}, wall_mm={p.wall_mm:g})"
    )


def _spanning_tree(start: N, neighbours: Callable[[N], Iterable[N]], rng: random.Random) -> list[tuple[N, N]]:
    """Spanning-tree edges of a connected graph by iterative randomized depth-first search from ``start``."""
    visited = {start}
    stack = [start]
    edges: list[tuple[N, N]] = []
    while stack:
        node = stack[-1]
        options = [n for n in neighbours(node) if n not in visited]
        if not options:
            stack.pop()
            continue
        nxt = rng.choice(options)
        visited.add(nxt)
        edges.append((node, nxt))
        stack.append(nxt)
    return edges


def _carve(nx: int, ny: int, rng: random.Random) -> list[tuple[Cell, Cell]]:
    """Spanning-tree edges of the ``nx`` x ``ny`` cell grid by iterative randomized depth-first search from (0, 0)."""

    def neighbours(cell: Cell) -> list[Cell]:
        i, j = cell
        return [(a, b) for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if 0 <= a < nx and 0 <= b < ny]

    return _spanning_tree((0, 0), neighbours, rng)


def _bridge(a: Point, b: Point, inset: float, half_width: float) -> ShapelyPolygon:
    """Rectangle across the wall on edge ``ab``, from ``inset`` past ``a`` to ``inset`` before ``b``."""
    length = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    nx, ny = -uy * half_width, ux * half_width
    sx, sy = a[0] + ux * inset, a[1] + uy * inset
    ex, ey = b[0] - ux * inset, b[1] - uy * inset
    return ShapelyPolygon([(sx + nx, sy + ny), (ex + nx, ey + ny), (ex - nx, ey - ny), (sx - nx, sy - ny)])


def _edge_key(a: Point, b: Point) -> tuple[Point, Point]:
    ka, kb = (round(a[0], 6), round(a[1], 6)), (round(b[0], 6), round(b[1], 6))
    return (ka, kb) if ka <= kb else (kb, ka)


def _tile_layout(
    p: MazeParams,
    tiles: list[list[Point]],
    corner_deg: float,
    entrance: tuple[int, int],
    exit_: tuple[int, int],
    meta: dict[str, object],
) -> _Layout:
    """Layout of a tiling by polygons with equal corner angles.

    Tiles sharing an edge are linked; ``entrance`` / ``exit_`` are ``(tile, edge)`` of a horizontal
    boundary edge on the top / bottom of the maze, opened straight up / down into the frame.
    """
    d = p.wall_mm / 2
    reach = d + LINK_OVERLAP_MM
    inset = d / math.tan(math.radians(corner_deg) / 2)  # where the shrunk tiles' corners project onto the edge
    unmatched: dict[tuple[Point, Point], tuple[int, Point, Point]] = {}
    walls: dict[tuple[int, int], BaseGeometry] = {}
    bridges: dict[tuple[int, int], BaseGeometry] = {}
    for c, tile in enumerate(tiles):
        for k, a in enumerate(tile):
            b = tile[(k + 1) % len(tile)]
            key = _edge_key(a, b)
            if key in unmatched:
                pair = (unmatched.pop(key)[0], c)
                walls[pair] = shapely.LineString([a, b])
                bridges[pair] = _bridge(a, b, inset, reach)
            else:
                unmatched[key] = (c, a, b)

    def opening(tile_edge: tuple[int, int], frame_y: float) -> BaseGeometry:
        tile = tiles[tile_edge[0]]
        a, b = tile[tile_edge[1]], tile[(tile_edge[1] + 1) % len(tile)]
        inside = a[1] + reach if frame_y < a[1] else a[1] - reach
        return shapely.box(min(a[0], b[0]) + inset, min(frame_y, inside), max(a[0], b[0]) - inset, max(frame_y, inside))

    return _Layout(
        cells=len(tiles),
        walls=walls,
        bridges=bridges,
        rim=shapely.MultiLineString([[a, b] for _, a, b in unmatched.values()]),
        region=shapely.unary_union([ShapelyPolygon(tile) for tile in tiles]),
        openings=[opening(entrance, 0.0), opening(exit_, p.height_mm)],
        meta=meta,
    )


def _hex_layout(p: MazeParams, bounds: Bounds) -> _Layout:
    """Sigma maze: flat-topped hexagons in columns, odd columns staggered down by half a row."""
    x0, y0, x1, y1 = bounds
    side = p.passage_mm + p.wall_mm / SQRT3  # the shrunk hexagon's side, i.e. a bridge, is one passage wide
    rise = SQRT3 * side
    span_w, span_h = x1 - x0 - p.wall_mm, y1 - y0 - p.wall_mm
    cols = int((span_w - 2 * side) / (1.5 * side) + EPS) + 1 if span_w >= 2 * side - EPS else 0
    stagger = rise / 2 if cols > 1 else 0.0
    rows = max(0, int((span_h - stagger) / rise + EPS))
    if cols * rows < 2:
        raise _too_small(p)
    left = (x0 + x1) / 2 - (cols - 1) * 0.75 * side
    top = (y0 + y1) / 2 - (rows * rise + stagger) / 2 + rise / 2
    angles = [k * math.pi / 3 for k in range(6)]  # vertex k=4..5 is the top edge, 1..2 the bottom edge
    tiles = [
        [
            (left + 1.5 * side * c + side * math.cos(t), top + rise * (r + c % 2 / 2) + side * math.sin(t))
            for t in angles
        ]
        for c in range(cols)
        for r in range(rows)
    ]
    lowest = cols - 1 if cols % 2 == 0 or cols == 1 else cols - 2
    meta: dict[str, object] = {"cols": cols, "rows": rows}
    return _tile_layout(p, tiles, 120.0, (0, 4), (lowest * rows + rows - 1, 1), meta)


def _triangle_layout(p: MazeParams, bounds: Bounds) -> _Layout:
    """Delta maze: rows of equilateral triangles, up-pointing where ``column + row`` is even."""
    x0, y0, x1, y1 = bounds
    side = SQRT3 * (p.passage_mm + p.wall_mm)
    rise = SQRT3 / 2 * side
    per_row = int(2 * (x1 - x0 - p.wall_mm) / side + EPS) - 1
    rows = int((y1 - y0 - p.wall_mm) / rise + EPS)
    if per_row < 2 or rows < 1:
        raise _too_small(p)
    left = (x0 + x1) / 2 - (per_row + 1) * side / 4
    top = (y0 + y1) / 2 - rows * rise / 2
    tiles: list[list[Point]] = []
    for j in range(rows):
        yt, yb = top + j * rise, top + (j + 1) * rise
        for i in range(per_row):
            xl = left + i * side / 2
            if (i + j) % 2 == 0:  # edge 0 is the base: at the bottom when pointing up, at the top when pointing down
                tiles.append([(xl, yb), (xl + side, yb), (xl + side / 2, yt)])
            else:
                tiles.append([(xl, yt), (xl + side, yt), (xl + side / 2, yb)])
    last = per_row - 1 if (per_row + rows) % 2 == 0 else per_row - 2
    meta: dict[str, object] = {"per_row": per_row, "rows": rows}
    return _tile_layout(p, tiles, 60.0, (1, 0), ((rows - 1) * per_row + last, 0), meta)


def _ring_counts(rings: int, core: float, pitch: float) -> list[int]:
    """Cells per theta ring (ring ``k`` spans radii ``core + k * pitch`` to ``core + (k + 1) * pitch``).

    A ring doubles its inner neighbour's count whenever the halved cells keep an inner arc of at least ``pitch``.
    """
    counts = [THETA_CORE_CELLS]
    for k in range(1, rings):
        n = counts[-1]
        counts.append(2 * n if math.pi * (core + k * pitch) / n >= pitch - EPS else n)
    return counts


def _theta_layout(p: MazeParams, bounds: Bounds) -> _Layout:
    """Theta maze: a central disc and concentric rings of sectors, centred in the inner area."""
    x0, y0, x1, y1 = bounds
    d = p.wall_mm / 2
    reach = d + LINK_OVERLAP_MM
    pitch = p.passage_mm + p.wall_mm
    rings = int((min(x1 - x0, y1 - y0) / 2 - d - pitch) / pitch + EPS)
    if rings < 1:
        raise _too_small(p)
    counts = _ring_counts(rings, pitch, pitch)
    radii = [pitch * (k + 1) for k in range(rings + 1)]  # wall circles; radii[0] bounds the central disc
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    far = p.width_mm + p.height_mm
    start = -math.pi / 2 - math.pi / counts[-1]  # the outer ring's cell 0 is centred on top

    def point(radius: float, angle: float) -> Point:
        return cx + radius * math.cos(angle), cy + radius * math.sin(angle)

    def arc(radius: float, a0: float, a1: float, step: float = ARC_STEP_RAD) -> list[Point]:
        steps = max(1, math.ceil((a1 - a0) / step - EPS))
        return [point(radius, a0 + (a1 - a0) * s / steps) for s in range(steps + 1)]

    def disc(radius: float) -> ShapelyPolygon:
        return ShapelyPolygon(arc(radius, 0.0, 2 * math.pi)[:-1])

    def band(r0: float, r1: float) -> BaseGeometry:
        return disc(r1).difference(disc(r0))

    def span(n: int, j: int) -> tuple[float, float]:
        return start + 2 * math.pi * j / n, start + 2 * math.pi * (j + 1) / n

    def lane(n: int, j: int) -> BaseGeometry:
        """Points of cell ``j``'s wedge (of ``n``) at least half a wall away from both of its radial walls."""
        wedge = ShapelyPolygon([(cx, cy), *arc(far, *span(n, j), step=WEDGE_STEP_RAD)])
        return wedge.buffer(-d, join_style="mitre")

    first = list(itertools.accumulate(counts[:-1], initial=1))  # node of each ring's cell 0; node 0 is the disc
    walls: dict[tuple[int, int], BaseGeometry] = {}
    bridges: dict[tuple[int, int], BaseGeometry] = {}

    def link(a: int, b: int, wall: BaseGeometry, bridge: BaseGeometry) -> None:
        pair = (min(a, b), max(a, b))
        walls[pair] = wall
        bridges[pair] = bridge

    across = band(radii[0] - reach, radii[0] + reach)
    for j in range(counts[0]):
        link(0, first[0] + j, shapely.LineString(arc(radii[0], *span(counts[0], j))), across.intersection(lane(counts[0], j)))
    for k, n in enumerate(counts):
        inside = band(radii[k] + d, radii[k + 1] - d)
        for j in range(n):
            a = span(n, j)[1]
            spoke = shapely.LineString([point(radii[k], a), point(radii[k + 1], a)])
            link(first[k] + j, first[k] + (j + 1) % n, spoke, inside.intersection(spoke.buffer(reach, cap_style="flat")))
        if k + 1 < rings:
            m = counts[k + 1]
            across = band(radii[k + 1] - reach, radii[k + 1] + reach)
            for j in range(m):
                wall = shapely.LineString(arc(radii[k + 1], *span(m, j)))
                link(first[k] + j * n // m, first[k + 1] + j, wall, across.intersection(lane(m, j)))

    inner_end = disc(radii[-1] - reach)
    outer = disc(radii[-1])
    return _Layout(
        cells=1 + sum(counts),
        walls=walls,
        bridges=bridges,
        rim=outer.exterior,
        region=outer,
        openings=[lane(counts[-1], j).difference(inner_end) for j in (0, counts[-1] // 2)],
        meta={"rings": rings, "outer_cells": counts[-1]},
    )


_LAYOUTS: dict[str, Callable[[MazeParams, Bounds], _Layout]] = {
    "circular": _theta_layout,
    "hex": _hex_layout,
    "triangular": _triangle_layout,
}


def _layout(p: MazeParams) -> _Layout:
    return _LAYOUTS[p.grid](p, inner_bounds(p.width_mm, p.height_mm, p.frame_mm))


def _validate(p: MazeParams) -> None:
    if p.passage_mm <= 0:
        raise ValueError(f"passage_mm must be > 0, got {p.passage_mm}")
    if p.wall_mm <= 0:
        raise ValueError(f"wall_mm must be > 0, got {p.wall_mm}")
    inner_bounds(p.width_mm, p.height_mm, p.frame_mm)


def generate(params: MazeParams) -> Pattern:
    """Build the maze pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    if p.grid == "square":
        return _square_maze(p)
    _check_cells(p)
    return _tiled_maze(p)


def _tiled_maze(p: MazeParams) -> Pattern:
    """Walls = strokes of the uncarved walls and the rim, cut by the carved tree's bridges and the openings."""
    w, h, f = p.width_mm, p.height_mm, p.frame_mm
    layout = _layout(p)
    d = p.wall_mm / 2
    tree = _spanning_tree(0, layout.neighbours().__getitem__, random.Random(p.seed))
    carved = {(min(a, b), max(a, b)) for a, b in tree}
    standing = [line for pair, line in layout.walls.items() if pair not in carved]
    strokes = shapely.union_all(shapely.buffer([layout.rim, *standing], d, quad_segs=QUAD_SEGS))
    enclosure = layout.region.buffer(d, quad_segs=QUAD_SEGS)
    # Solid surround; slivers thinner than the minimum feature between maze and frame stay white.
    thin = p.min_feature_mm / 2 + FILLET_MARGIN_MM
    surround = shapely.box(0, 0, w, h).difference(enclosure).buffer(-thin).buffer(thin, quad_segs=QUAD_SEGS)
    # Inside the rim, whatever no standing wall covers is material; bridges also cut into wall junctions.
    bridges = [layout.bridges[pair] for pair in layout.walls if pair in carved]
    material = shapely.union_all([enclosure.difference(strokes), *bridges, *layout.openings, surround])
    inner = shapely.box(*inner_bounds(w, h, f))
    black_r = p.min_feature_mm / 2 - ROUND_SLACK_MM
    white_r = p.min_gap_mm / 2 - ROUND_SLACK_MM
    # Closing rounds the material's sharp corners (60 degree wedges between walls), opening the walls' corners.
    closed = inner.intersection(inner.difference(material).buffer(black_r, quad_segs=QUAD_SEGS).buffer(-black_r))
    walls = closed.buffer(-white_r).buffer(white_r, quad_segs=QUAD_SEGS)
    meta: dict[str, object] = {
        "grid": p.grid,
        "cells": layout.cells,
        **layout.meta,
        "passage_mm": p.passage_mm,
        "wall_mm": p.wall_mm,
        "seed": p.seed,
    }
    return hole_pattern(w, h, f, [coords(part) for part in shapely.get_parts(walls)], "maze", meta)


def _square_maze(p: MazeParams) -> Pattern:
    w, h, f = p.width_mm, p.height_mm, p.frame_mm
    inner_w, inner_h = w - 2 * f, h - 2 * f
    nx, cell_w, wall_x = _fit(inner_w, p.passage_mm, p.wall_mm)
    ny, cell_h, wall_y = _fit(inner_h, p.passage_mm, p.wall_mm)
    for axis, inner, cell, wall in (("width", inner_w, cell_w, wall_x), ("height", inner_h, cell_h, wall_y)):
        if cell < p.min_feature_mm - EPS or wall < p.min_gap_mm - EPS:
            raise _infeasible(p, axis, inner, cell, wall)

    # Cell spans per axis; wall k lies between cell k-1 and cell k (wall 0 and wall n touch the frame).
    xs = [(f + wall_x + i * (cell_w + wall_x), f + wall_x + i * (cell_w + wall_x) + cell_w) for i in range(nx)]
    ys = [(f + wall_y + j * (cell_h + wall_y), f + wall_y + j * (cell_h + wall_y) + cell_h) for j in range(ny)]

    polygons: list[Polygon] = frame_rects(w, h, f)
    polygons.extend(rect(x0, y0, x1, y1) for y0, y1 in ys for x0, x1 in xs)
    for (i, j), (a, b) in _carve(nx, ny, random.Random(p.seed)):
        lo_i, hi_i, lo_j, hi_j = min(i, a), max(i, a), min(j, b), max(j, b)
        if lo_i != hi_i:
            polygons.append(rect(xs[lo_i][1], ys[j][0], xs[hi_i][0], ys[j][1]))
        else:
            polygons.append(rect(xs[i][0], ys[lo_j][1], xs[i][1], ys[hi_j][0]))
    polygons.append(rect(xs[0][0], f, xs[0][1], ys[0][0]))
    polygons.append(rect(xs[-1][0], ys[-1][1], xs[-1][1], h - f))

    meta: dict[str, object] = {
        "grid": p.grid,
        "nx": nx,
        "ny": ny,
        "cell_w_mm": round(cell_w, 4),
        "cell_h_mm": round(cell_h, 4),
        "passage_mm": round(min(cell_w, cell_h), 4),
        "wall_mm": round(min(wall_x, wall_y), 4),
        "seed": p.seed,
    }
    return Pattern(width_mm=w, height_mm=h, polygons=tuple(polygons), name="maze", meta=meta)
