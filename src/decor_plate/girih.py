"""Girih strapwork: the decoration lines of Lu & Steinhardt's five girih tiles on five tile layouts.

Lu and Steinhardt (Science 315, 1106-1110, 2007) showed that medieval Islamic strapwork was
drawn on five "girih" tiles with equal edges: a regular decagon, a regular pentagon, an
elongated hexagon (angles 72-144-144), a bowtie (72-72-216) and a rhombus (72-108). Every
tile carries decoration lines that cross each edge midpoint at 54 degrees to the edge, so
lines continue straight from tile to tile whatever the neighbour, and the tile outlines
themselves are never drawn. This module cuts only the decoration ("straps"), never the
outlines; the straps form 10-pointed stars in decagons, 5-pointed stars in pentagons and
zig-zag bands in the other tiles.

Decoration: each edge midpoint sends two rays into its tile at 54 degrees to the edge; rays
are paired greedily by their first meeting point inside the tile (Hankin's "polygons in
contact" method, Kaplan 2005, https://cs.uwaterloo.ca/~csk/publications/Papers/kaplan_2005.pdf).
Rays aimed at a 72 degree corner are collinear and join into one straight segment, so the
bowtie and rhombus get Lu & Steinhardt's lens shapes and the hexagon its zig-zag.

Layouts (``layout``), all edge-to-edge with edge length ``edge_mm``; decagons share edges
along their edge normals at distance ``2 * apothem``:

* ``decagon_periodic``: decagons on the 72 degree rhombic lattice with one bowtie in every
  lattice rhombus, the decagon-and-bowtie panel familiar from Darb-i Imam style girih;
* ``hexagon_bowtie``: the same lattice with every decagon split into three hexagons and a
  bowtie (a decagon has exactly that area, 3 H + B), all splits pointing the same way;
* ``pentagon_rhombus``: a periodic tiling by pentagon pairs, hexagons and rhombi, one of each
  pair per lattice cell. (Pentagons cannot tile with rhombi alone: every vertex of such a
  tiling would need as many 72 degree as 108 degree corners, so some 144 degree corners are
  required; the hexagon supplies them.)
* ``quasi_decagon``: a fivefold quasi-periodic decagon-hexagon-bowtie tiling in the spirit of
  the Tilings Encyclopedia's "Bowtie-Hexagon-Decagon" substitutions (1-3) by L. Andritz:
  decagons sit on the vertices of index 2 and 3 of a de Bruijn pentagrid (Penrose rhombus)
  tiling with edge ``2 * apothem``; such decagons never overlap, and the gaps left between
  them (around the index 1 and 4 vertices) are filled edge-to-edge with hexagons, bowties
  and decagons by a deterministic exact search. Around every fivefold vertex the gap fill is
  a decagon ringed by five decagons and five bowties, which is the decagon rule of
  Bowtie-Hexagon-Decagon 1;
* ``quasi_bowtie_hexagon``: the quasi-periodic tiling with every decagon split into three
  hexagons and a bowtie, a hexagon-bowtie tiling inspired by L. Andritz's Bowtie-Hexagon
  substitution (not that tiling itself), whose rule builds supertiles from decagons split
  exactly that way; the splits of neighbouring decagons point in opposite directions (by
  pentagrid index) as in the rule's bowtie supertile.

The published rules of the substitutions are given only as figures, so the quasi-periodic
layouts are built by the cut-and-project construction above rather than by iterating the
figures; they have the same tiles and fivefold order but are not claimed to be identical.

Sources (catalogues and entry pages used):

* Tilings Encyclopedia, substitutions: https://tilings.math.uni-bielefeld.de/substitution/
  - Bowtie-Hexagon (L. Andritz): https://tilings.math.uni-bielefeld.de/substitution/bowtie-hexagon/
  - Bowtie-Hexagon-Decagon 1-3: https://tilings.math.uni-bielefeld.de/substitution/bowtie-hexagon-10gon-1/
    (also ``-10gon-2/`` and ``-10gon-3/``)
* The Bridges Archive: https://archive.bridgesmathart.org/ (girih and Hankin strapwork papers)
* Wikimedia Commons, Category:Geometrical mosaics:
  https://commons.wikimedia.org/wiki/Category:Geometrical_mosaics
* P. J. Lu, P. J. Steinhardt, "Decagonal and quasi-crystalline tilings in medieval Islamic
  architecture", Science 315 (2007) 1106; N. G. de Bruijn, "Algebraic theory of Penrose's
  non-periodic tilings of the plane", Indag. Math. 43 (1981) 39 (pentagrid).

Why the contest rules hold:

* feature width: straps are the decoration lines buffered by ``strap_mm / 2`` (>= min
  feature); where two lines meet inside a tile they enclose at least 108 degrees, so mitred
  strap corners are never thin spikes;
* gap width and connectivity: holes are the white regions between straps opened with a disk
  of radius >= min_gap / 2 (``geometry.strokes_to_holes``), disjoint and simply connected
  inside the solid inner rectangle, so the material stays one region with the frame;
* repeat (rule 4.4): the decoration covers the whole inner area, and ``generate`` raises if
  one decagon would be wider than the shorter inner side;
* tile size: if the opening would drop more than ``1 - MIN_KEPT_SHARE`` of the white area
  near the sheet centre, the tiles are too small for the straps and ``generate`` raises with
  a feasible ``edge_mm``; it also raises if the material share leaves ``COVERAGE_RANGE``
  (less ``COVERAGE_MARGIN``), e.g. thin straps on very large tiles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cache
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

Layout = Literal["decagon_periodic", "hexagon_bowtie", "pentagon_rhombus", "quasi_bowtie_hexagon", "quasi_decagon"]

CONTACT_ANGLE_DEG = 54.0
"""Angle between every decoration line and the tile edge it crosses at the midpoint."""

COVERAGE_MARGIN = 0.01
"""Safety margin inside ``validate.COVERAGE_RANGE`` for the material share computed from the vector holes."""

MIN_KEPT_SHARE = 0.7
"""Least share of the white area that must survive the min-gap opening for an edge length to be accepted."""

EDGE_SEARCH_STEP = 1.1
"""Growth factor when searching a feasible ``edge_mm`` to suggest."""

CORNER_MM = 0.0
"""Requested hole corner radius; ``fillet_radius`` raises it to half the min gap, so star points stay as sharp as allowed."""

PHI = (1 + math.sqrt(5)) / 2
UNIT = np.array([[math.cos(k * math.pi / 5), math.sin(k * math.pi / 5)] for k in range(10)])
"""Unit vectors at multiples of 36 degrees; every tile edge points along one of them."""

APOTHEM = PHI * math.cos(math.pi / 10)
"""Decagon apothem for unit edges (its circumradius is the golden ratio)."""

FIT_TOLERANCE = 1e-4
"""Slack (edge units) when testing whether a tile fits a gap; float noise grows at the gaps' acute corners."""

SHAPES: dict[str, tuple[int, ...]] = {
    "decagon": tuple(range(10)),
    "pentagon": (0, 2, 4, 6, 8),
    "hexagon": (0, 1, 2, 5, 6, 7),
    "bowtie": (0, 3, 2, 5, 8, 7),
    "rhombus": (0, 2, 5, 7),
}
"""Counter-clockwise edge directions of the girih tiles in steps of 36 degrees."""

FILL_ORDER = ("decagon", "hexagon", "bowtie")
"""Tiles tried, in order, when filling the gaps between the pentagrid decagons."""

PENTAGRID_SHIFT = (0.2, 0.17, -0.31, 0.11, -0.17)
"""Offsets of the five pentagrid line families (sum 0, generic: no three lines meet)."""

EPS = 1e-6
"""Geometric tolerance in edge units."""

Tile = tuple[str, tuple[float, float], int]
"""Girih tile: kind, first vertex (edge units) and rotation of its edge directions (steps of 36 degrees)."""


def _z(a: int, b: int, c: int, d: int) -> np.ndarray:
    """The point ``a u0 + b u1 + c u2 + d u3`` of the lattice spanned by the unit edge vectors."""
    return a * UNIT[0] + b * UNIT[1] + c * UNIT[2] + d * UNIT[3]


DECAGON_STEP = (PHI * (UNIT[0] + UNIT[1]), PHI * (UNIT[2] + UNIT[3]))
"""Centre offsets of the decagons sharing the edges with normals at 18 and 90 degrees."""

DECAGON_SPLIT = (("hexagon", _z(-1, 0, 0, 1), 7), ("hexagon", _z(1, 0, 1, -1), 5), ("bowtie", _z(0, -1, 1, 0), 8), ("hexagon", _z(-1, 0, 0, 1), 9))
"""A decagon centred on the origin as three hexagons and a bowtie, the bowtie towards 18 degrees."""

PENTAGON_RHOMBUS_CELL = (("pentagon", _z(0, 0, 0, 0), 0), ("pentagon", _z(2, 0, 1, 0), 5), ("hexagon", _z(1, 0, 0, 0), 5), ("rhombus", _z(1, 0, 0, 0), 7))
"""One lattice cell of ``pentagon_rhombus``: two pentagons, a hexagon and a rhombus."""

PENTAGON_RHOMBUS_STEP = (_z(-1, 1, 1, 1), _z(-2, 0, -1, 1))


@dataclass(frozen=True)
class GirihParams:
    # tile layout: decagon_periodic (decagons + bowties) | hexagon_bowtie (decagons split into hexagons + bowtie) | pentagon_rhombus (pentagons, rhombi, hexagons) | quasi_bowtie_hexagon (quasi-periodic hexagons + bowties) | quasi_decagon (quasi-periodic decagons, hexagons, bowties)
    layout: Layout = "decagon_periodic"
    # edge length shared by all girih tiles
    edge_mm: float = 14.0
    # width of the black decoration straps
    strap_mm: float = 1.8
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@cache
def _offsets(kind: str, rot: int) -> np.ndarray:
    """Vertices of a unit-edge tile relative to its first vertex, counter-clockwise."""
    steps = UNIT[[(d + rot) % 10 for d in SHAPES[kind]]]
    return np.vstack([np.zeros(2), np.cumsum(steps[:-1], axis=0)])


def vertices(tile: Tile) -> np.ndarray:
    kind, start, rot = tile
    return _offsets(kind, rot) + np.asarray(start)


def decoration(verts: np.ndarray) -> list[np.ndarray]:
    """The girih decoration of a counter-clockwise tile: polylines ``(midpoint, meeting point, midpoint)``.

    Each edge midpoint sends two rays inwards at ``CONTACT_ANGLE_DEG`` to its edge; rays of
    different edges are paired by their earliest meeting point inside the tile.
    """
    verts = np.asarray(verts, dtype=float)
    n = len(verts)
    mids = (verts + np.roll(verts, -1, axis=0)) / 2
    edge = np.roll(verts, -1, axis=0) - verts
    tangent = edge / np.linalg.norm(edge, axis=1)[:, None]
    inward = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    c, s = math.cos(math.radians(CONTACT_ANGLE_DEG)), math.sin(math.radians(CONTACT_ANGLE_DEG))
    origins = np.repeat(mids, 2, axis=0)
    dirs = np.empty((2 * n, 2))
    dirs[0::2] = c * tangent + s * inward
    dirs[1::2] = -c * tangent + s * inward
    size = float(np.max(np.linalg.norm(edge, axis=1)))
    region = ShapelyPolygon(verts).buffer(EPS * size)
    meetings: list[tuple[float, float, int, int, np.ndarray]] = []
    for i in range(2 * n):
        for j in range(i + 1, 2 * n):
            if i // 2 == j // 2:
                continue
            gap = origins[j] - origins[i]
            det = dirs[i, 0] * -dirs[j, 1] + dirs[j, 0] * dirs[i, 1]
            if abs(det) < EPS:
                # Collinear rays facing each other (both aimed at a 72 degree corner) meet halfway.
                if abs(dirs[i, 0] * gap[1] - dirs[i, 1] * gap[0]) < EPS * size and gap @ dirs[i] > 0 > gap @ dirs[j]:
                    half = float(np.linalg.norm(gap)) / 2
                    meetings.append((half, half, i, j, origins[i] + half * dirs[i]))
                continue
            si = (gap[0] * -dirs[j, 1] + dirs[j, 0] * gap[1]) / det
            sj = (dirs[i, 0] * gap[1] - dirs[i, 1] * gap[0]) / det
            point = origins[i] + si * dirs[i]
            if si > EPS * size and sj > EPS * size and region.contains(shapely.Point(point)):
                meetings.append((max(si, sj), si + sj, i, j, point))
    meetings.sort(key=lambda m: (m[0], m[1]))
    paired: set[int] = set()
    lines: list[np.ndarray] = []
    for _, _, i, j, point in meetings:
        if i in paired or j in paired:
            continue
        paired.update((i, j))
        lines.append(np.array([origins[i], point, origins[j]]))
    return lines


@cache
def _unit_decoration(kind: str, rot: int) -> tuple[np.ndarray, ...]:
    return tuple(decoration(_offsets(kind, rot)))


def _decagon(centre: np.ndarray) -> Tile:
    """Decagon with vertices at ``centre + phi u_k``; its first edge points at 108 degrees."""
    start = centre + PHI * UNIT[0]
    return ("decagon", (float(start[0]), float(start[1])), 3)


def _moved(tiles: tuple[tuple[str, np.ndarray, int], ...], offset: np.ndarray, turn: int = 0) -> list[Tile]:
    """``tiles`` rotated by ``turn`` steps of 36 degrees about the origin, then shifted by ``offset``."""
    cos, sin = math.cos(turn * math.pi / 5), math.sin(turn * math.pi / 5)
    moved: list[Tile] = []
    for kind, start, rot in tiles:
        x, y = cos * start[0] - sin * start[1] + offset[0], sin * start[0] + cos * start[1] + offset[1]
        moved.append((kind, (float(x), float(y)), (rot + turn) % 10))
    return moved


def _split(centre: np.ndarray, turn: int) -> list[Tile]:
    """The decagon at ``centre`` as three hexagons and a bowtie pointing at ``18 + 36 turn`` degrees."""
    return _moved(DECAGON_SPLIT, centre, turn)


def _lattice_points(step: tuple[np.ndarray, np.ndarray], hx: float, hy: float, reach: float) -> list[np.ndarray]:
    """Lattice points within ``reach`` of the box ``[-hx, hx] x [-hy, hy]``."""
    basis = np.column_stack(step)
    corners = np.array([[sx * (hx + reach), sy * (hy + reach)] for sx in (-1, 1) for sy in (-1, 1)])
    coords = np.linalg.solve(basis, corners.T)
    lo, hi = np.floor(coords.min(axis=1)).astype(int), np.ceil(coords.max(axis=1)).astype(int)
    points = []
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            p = basis @ (i, j)
            if abs(p[0]) <= hx + reach and abs(p[1]) <= hy + reach:
                points.append(p)
    return points


def _decagon_lattice(hx: float, hy: float, split: bool) -> list[Tile]:
    tiles: list[Tile] = []
    for p in _lattice_points(DECAGON_STEP, hx, hy, 2 * PHI + 1):
        tiles.extend(_split(p, 2) if split else [_decagon(p)])
        tiles.append(("bowtie", tuple(map(float, p + PHI * UNIT[2])), 9))
    return tiles


def _pentagon_rhombus(hx: float, hy: float) -> list[Tile]:
    tiles: list[Tile] = []
    for p in _lattice_points(PENTAGON_RHOMBUS_STEP, hx, hy, 4.0):
        tiles.extend(_moved(PENTAGON_RHOMBUS_CELL, p))
    return tiles


def _pentagrid_vertices(radius: float) -> dict[tuple[int, ...], int]:
    """Vertices (integer pentagrid coordinates) of the de Bruijn rhombus tiling within ``radius`` decagon steps.

    The value is the vertex index, the sum of its coordinates (1 to 4).
    """
    normals = np.array([[math.cos((1 + 4 * j) * math.pi / 10), math.sin((1 + 4 * j) * math.pi / 10)] for j in range(5)])
    shift = np.array(PENTAGRID_SHIFT)
    lines = math.ceil(radius / 2.5) + 3
    found: dict[tuple[int, ...], int] = {}
    for r in range(5):
        for s in range(r + 1, 5):
            pair = np.array([normals[r], normals[s]])
            for kr in range(-lines, lines + 1):
                for ks in range(-lines, lines + 1):
                    p = np.linalg.solve(pair, [kr + shift[r], ks + shift[s]])
                    base = np.ceil(normals @ p - shift).astype(int)
                    for dr, ds in ((0, 0), (1, 0), (0, 1), (1, 1)):
                        k = base.copy()
                        k[r], k[s] = kr + dr, ks + ds
                        found[tuple(int(v) for v in k)] = int(k.sum())
    return found


def _clean_parts(region: BaseGeometry) -> list[ShapelyPolygon]:
    """Polygons of ``region`` without float slivers and needle spikes."""
    cleaned = region.buffer(-EPS, join_style="mitre").buffer(EPS, join_style="mitre").simplify(10 * EPS)
    return [g for g in shapely.get_parts(cleaned) if isinstance(g, ShapelyPolygon) and g.area > 1e3 * EPS]


def _fill(region: BaseGeometry) -> list[Tile] | None:
    """Tile ``region`` edge-to-edge with ``FILL_ORDER`` tiles (deterministic depth-first search), or ``None``."""
    tiles: list[Tile] = []
    for part in _clean_parts(region):
        ring = np.asarray(shapely.geometry.polygon.orient(part, 1).exterior.coords)[:-1]
        low = int(np.lexsort((ring[:, 0], np.round(ring[:, 1], 6)))[0])
        key = tuple(np.round(np.roll(ring, -low, axis=0) - ring[low], 6).ravel().tolist())
        relative = _fill_shape(key)
        if relative is None:
            return None
        tiles.extend(_moved(relative, ring[low]))
    return tiles


@cache
def _fill_shape(key: tuple[float, ...]) -> tuple[tuple[str, np.ndarray, int], ...] | None:
    """Tiles filling the polygon ``key`` (flattened ring starting at its lowest vertex, which sits at the origin)."""
    ring = np.array(key).reshape(-1, 2)
    part = ShapelyPolygon(ring)
    loose = part.buffer(FIT_TOLERANCE, join_style="mitre")
    for kind in FILL_ORDER:
        for rot in range(10):
            offsets = _offsets(kind, rot)
            for corner in range(len(offsets)):
                start = -offsets[corner]
                tile = ShapelyPolygon(offsets + start)
                if not loose.contains(tile):
                    continue
                rest = _fill(part.difference(tile))
                if rest is not None:
                    return (((kind, start, rot)),) + tuple((k, np.array(s), r) for k, s, r in rest)
    return None


def _quasi(hx: float, hy: float, split: bool) -> list[Tile]:
    """Decagons on the index 2 and 3 pentagrid vertices plus the filled gaps, covering the box."""
    step = 2 * APOTHEM
    radius = math.hypot(hx, hy) + 5 * step
    grid = _pentagrid_vertices(radius / step + 1)
    lifts = np.array([PHI * (UNIT[2 * j % 10] + UNIT[(2 * j + 1) % 10]) for j in range(5)])
    keys = list(grid)
    points = np.array(keys, dtype=float) @ lifts
    index = np.array([grid[k] for k in keys])
    # Centre the box on the decagon nearest the pentagrid origin.
    hosts = np.flatnonzero(np.isin(index, (2, 3)))
    origin = points[hosts[np.argmin(np.linalg.norm(points[hosts], axis=1))]]
    points = points - origin
    near = np.max(np.abs(points) - (hx, hy), axis=1) <= 4 * step
    decagons = {i: _decagon(points[i]) for i in np.flatnonzero(near & np.isin(index, (2, 3)))}
    reach = 3 * step
    box = shapely.box(-hx - reach, -hy - reach, hx + reach, hy + reach)
    cover = shapely.union_all([ShapelyPolygon(vertices(t)).buffer(EPS, join_style="mitre") for t in decagons.values()])
    target = shapely.box(-hx, -hy, hx, hy)
    filled: list[Tile] = []
    for gap in _clean_parts(box.difference(cover)):
        if not gap.intersects(target):
            continue
        if not box.buffer(-EPS).contains(gap):
            raise RuntimeError("girih gap reaches the edge of the generated pentagrid patch")
        tiles = _fill(gap)
        if tiles is None:
            raise RuntimeError(f"girih gap of area {gap.area:.4f} cannot be tiled")
        filled.extend(tiles)
    if not split:
        return list(decagons.values()) + filled
    # Split decagons point their bowties at 90 degrees (index 2, 4) or 270 degrees (index 1, 3).
    by_point = {tuple(np.round(points[i], 4)): int(index[i]) for i in np.flatnonzero(near)}
    tiles: list[Tile] = []
    for tile in list(decagons.values()) + filled:
        if tile[0] != "decagon":
            tiles.append(tile)
            continue
        centre = vertices(tile).mean(axis=0)
        turn = 2 if by_point[tuple(np.round(centre, 4))] % 2 == 0 else 7
        tiles.extend(_split(centre, turn))
    return tiles


def unit_tiles(layout: str, hx: float, hy: float) -> list[Tile]:
    """Tiles (unit edges) of ``layout`` covering the box ``[-hx, hx] x [-hy, hy]``, a decagon or cell on the origin."""
    if layout == "decagon_periodic":
        return _decagon_lattice(hx, hy, split=False)
    if layout == "hexagon_bowtie":
        return _decagon_lattice(hx, hy, split=True)
    if layout == "pentagon_rhombus":
        return _pentagon_rhombus(hx, hy)
    if layout == "quasi_decagon":
        return _quasi(hx, hy, split=False)
    if layout == "quasi_bowtie_hexagon":
        return _quasi(hx, hy, split=True)
    raise ValueError(f"unknown layout {layout!r}; use one of {', '.join(Layout.__args__)}")


def _box_tiles(p: GirihParams, hx_mm: float, hy_mm: float) -> list[Tile]:
    return unit_tiles(p.layout, hx_mm / p.edge_mm, hy_mm / p.edge_mm)


def tiles(params: GirihParams) -> list[tuple[str, np.ndarray]]:
    """The girih tiles touching the area inside the frame: kind and vertices in sheet millimetres."""
    p = params
    x0, y0, x1, y1 = inner_box(p.width_mm, p.height_mm, p.frame_mm).bounds
    centre = np.array([p.width_mm / 2, p.height_mm / 2])
    inner = shapely.box(x0, y0, x1, y1)
    out = []
    for tile in _box_tiles(p, (x1 - x0) / 2, (y1 - y0) / 2):
        verts = vertices(tile) * p.edge_mm + centre
        if ShapelyPolygon(verts).intersects(inner):
            out.append((tile[0], verts))
    return out


def _network(p: GirihParams, centre: np.ndarray, hx_mm: float, hy_mm: float) -> BaseGeometry:
    """Buffered decoration lines of the tiles covering the box of half sizes ``hx_mm, hy_mm`` around ``centre``."""
    lines = [
        line * p.edge_mm + (np.asarray(start) * p.edge_mm + centre)
        for kind, start, rot in _box_tiles(p, hx_mm, hy_mm)
        for line in _unit_decoration(kind, rot)
    ]
    strings = shapely.linestrings(np.array(lines))
    return shapely.union_all(shapely.buffer(strings, p.strap_mm / 2, join_style="mitre", cap_style="square"))


def straps(params: GirihParams) -> BaseGeometry:
    """The black strap network clipped to the area inside the frame."""
    p = params
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    centre = np.array([p.width_mm / 2, p.height_mm / 2])
    return _network(p, centre, (x1 - x0) / 2, (y1 - y0) / 2).intersection(inner)


def _kept_share(p: GirihParams) -> float:
    """Share of the white area near the layout origin that survives the min-gap opening.

    The opening is local, so white regions are opened on a patch twice the size of the
    measured square, which holds every region reaching into it whole.
    """
    half = 2.5 * APOTHEM * p.edge_mm
    origin = np.zeros(2)
    network = _network(p, origin, 2 * half, 2 * half)
    square = shapely.box(-half, -half, half, half)
    white = square.difference(network).area
    if white == 0:
        return 0.0
    patch = shapely.box(-2 * half, -2 * half, 2 * half, 2 * half)
    holes = strokes_to_holes(network, patch, radius_mm=fillet_radius(CORNER_MM, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    kept = shapely.union_all([ShapelyPolygon(h) for h in holes]).intersection(square).area
    return kept / white


def _validate(p: GirihParams) -> None:
    if p.layout not in Layout.__args__:
        raise ValueError(f"unknown layout {p.layout!r}; use one of {', '.join(Layout.__args__)}")
    if p.edge_mm <= 0:
        raise ValueError(f"edge_mm must be > 0, got {p.edge_mm:g}")
    if p.strap_mm < p.min_feature_mm:
        raise ValueError(f"strap_mm {p.strap_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use strap_mm >= {p.min_feature_mm:g}")
    x0, y0, x1, y1 = inner_box(p.width_mm, p.height_mm, p.frame_mm).bounds
    side = min(x1 - x0, y1 - y0)
    if side < 2 * APOTHEM * p.edge_mm:
        raise ValueError(
            f"edge_mm {p.edge_mm:g} makes one decagon ({2 * APOTHEM * p.edge_mm:.1f} mm across) wider than the"
            f" {side:g} mm inner side, so the pattern would not repeat; use edge_mm <= {math.floor(side / (2 * APOTHEM) * 10) / 10:g}"
        )
    kept = _kept_share(p)
    if kept < MIN_KEPT_SHARE:
        edge = max(p.edge_mm, p.strap_mm) * EDGE_SEARCH_STEP
        while _kept_share(replace(p, edge_mm=edge)) < MIN_KEPT_SHARE:
            edge *= EDGE_SEARCH_STEP
        raise ValueError(
            f"edge_mm {p.edge_mm:g} is too small for {p.strap_mm:g} mm straps: holes narrower than min_gap"
            f" {p.min_gap_mm:g} mm would drop {1 - kept:.0%} of the white area (at most {1 - MIN_KEPT_SHARE:.0%});"
            f" use edge_mm >= {math.ceil(edge * 2) / 2:g} or thinner straps"
        )


def generate(params: GirihParams) -> Pattern:
    """Cut the girih decoration of ``params.layout``; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(straps(p), inner, radius_mm=fillet_radius(CORNER_MM, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    material = 1 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    lo, hi = COVERAGE_RANGE[0] + COVERAGE_MARGIN, COVERAGE_RANGE[1] - COVERAGE_MARGIN
    if not lo <= material <= hi:
        hint = "thicker straps or a smaller edge_mm" if material < lo else "thinner straps or a larger edge_mm"
        raise ValueError(
            f"straps of {p.strap_mm:g} mm on {p.edge_mm:g} mm tiles leave {material:.1%} material inside the frame"
            f" (allowed {lo:.0%}-{hi:.0%}); use {hint}"
        )
    meta: dict[str, object] = {
        "layout": p.layout,
        "edge_mm": round(p.edge_mm, 4),
        "strap_mm": round(p.strap_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "girih", meta)
