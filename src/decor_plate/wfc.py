"""Wave Function Collapse: square tiles with edge sockets collapsed into a sheet-filling white figure.

Sources: Maxim Gumin, WaveFunctionCollapse, "simple tiled model" (algorithm description in the
README, https://github.com/mxgmn/WaveFunctionCollapse), listed in the Generative Art Index
(https://generative-art-index.vercel.app/algorithm/wave-function-collapse/); I. Karth and A. M. Smith,
"WaveFunctionCollapse is Constraint Solving in the Wild", FDG 2017
(https://adamsmith.as/papers/wfc_is_constraint_solving_in_the_wild.pdf); Boris the Brave, "Wave
Function Collapse explained" (https://www.boristhebrave.com/2020/04/13/wave-function-collapse-explained/).
The solver below is written from those descriptions; no code was copied.

Model: every tile is a few white *pieces* (simply connected regions) inside a ``tile_mm`` square.
A piece reaches the tile edge only at its *ports* (intervals along a side); the *socket* of a side
is the sorted list of its port intervals, plus an over/under label for knots. Two tiles may be
neighbours only when the touching sockets are equal, so white channels always continue across a
tile edge. Rotated and mirrored copies of each prototype tile are added, duplicates dropped.

Solver: the wave holds, for every cell, the set of tiles still possible (``rooms`` start with
wall-only sockets on the sheet border), as bit sets. Observation picks the undecided cell of least
Shannon entropy of its tile weights (tiny random tie-break), collapses it to a weighted random tile
and propagates arc consistency: a neighbour keeps a tile only if some remaining tile here matches
it. A contradiction (a cell with no tile left) restores the snapshot taken before the latest
decision and bans that tile there (bounded backtracking, ``SNAPSHOTS`` deep); when no snapshot is
left the solve restarts. Two figures are kept out of the result (see ``blemish``): a hooked cross
(a four-way hub whose four arms all turn the same way, i.e. a swastika-like figure) and a ring of
four elbows around one tile corner (its loop-breaking bridge would make it read as a letter C).
Observation avoids closing a ring where it can; any remaining blemish is repaired by collapsing
its neighbourhood again against the fixed surroundings.

Tilesets (``tileset``):

* ``pipes``: wide channels with straights, elbows, tees, crosses, flanged ends and round tanks.
* ``knots``: narrower bands with arcs, double arcs and over/under crossings: the under strand stops
  ``line_mm`` short of the over strand. Port labels record whether the next crossing met entering
  the tile there is over or under; matching sockets demand opposite labels across an edge and a
  plain strand flips the label, so every strand alternates over and under like woven knotwork.
* ``circuit``: two trace lanes per side with 45 degree bends, lane jogs, tees with vias, round pads.
* ``rooms``: a floor plan: room cells inset by half a ``line_mm`` wall, each side a wall, a door or
  fully open to the next room (leaving square pillars), plus corridors; the outer wall is closed.
* ``rivers``: wide rivers and narrow creeks enter a side centred or shifted either way and ease
  across each tile to any shift, so they meander over many tiles; elbows, confluences, springs
  ending in ponds, tapering reaches and small lakes.

Rendering and why the contest rules hold: every pair of touching ports is a link between two
pieces. Links are added in a spanning-forest (Kruskal) order, wider links first, ties at random;
a link that would close a loop is cut instead, i.e. both pieces stop ``line_mm / 2`` short of the
shared edge, leaving a black bridge of ``line_mm`` (ports facing the frame are cut too). Each white
component is therefore a tree of simply connected pieces glued along disjoint intervals, i.e. one
simply connected hole, and holes are pairwise separated by >= ``line_mm`` (pieces of one tile stay
that far apart, and away from the tile edge by half of it outside their ports, which is checked for
the requested sizes). Disjoint simply connected holes inside the frame leave the black as one region.
``open_holes`` rounds the corners, drops anything narrower than ``min_gap`` and fills any interior
ring, so no material island can survive even a design slip.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import shapely
from shapely import affinity, box
from shapely.geometry import LineString
from shapely.geometry import Point as ShapelyPoint
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import QUAD_SEGS, fillet_radius, hole_pattern, inner_bounds, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

Tileset = Literal["pipes", "knots", "circuit", "rooms", "rivers"]
TILESETS: tuple[Tileset, ...] = get_args(Tileset)

STEPS = ((1, 0), (0, 1), (-1, 0), (0, -1))
"""Sides are numbered E, S, W, N: side ``d`` faces the neighbour at ``STEPS[d]``, its opposite is ``(d + 2) % 4``."""
FLIP = {"o": "u", "u": "o", "": ""}

EDGE_EPS = 1e-3
"""Depth of the strip along a tile side in which a piece counts as reaching the edge (a port)."""
CAP_MM = 0.01
"""Depth of the exact rectangle that ends a band at a tile edge (must exceed ``EDGE_EPS``)."""
PORT_DECIMALS = 3
"""Port intervals are rounded to this many decimals (mm) so rotated copies match exactly."""
SNAP_MM = 1e-6
"""Grid the transformed tile geometry is snapped to (rotation noise would hide ports)."""
GLUE_MM = 0.01
"""Half depth of the rectangle that welds two linked pieces across their shared edge."""
STRAY_AREA_MM2 = 1e-3
"""White area a piece may have within half a line of the tile edge outside its port corridors."""
ARC_SEGMENTS = 32
WHITE_SLACK_MM = 0.05
"""Bands must be this much wider than ``min_gap`` to survive the opening in ``open_holes``."""

SNAPSHOTS = 64
"""Decisions that backtracking can undo before the solve restarts."""
MAX_BACKTRACKS = 4000
"""Backtracks allowed per attempt before restarting."""
MAX_ATTEMPTS = 20
MAX_REPAIRS = 200
"""Blemishes repaired per attempt before restarting."""
HOOK_REACH = 3
"""Tiles an arm of a four-way hub is followed when looking for hooked crosses."""
REPAIR_REACH = 2
"""Cells around a blemish that are reset and collapsed again."""
ENTROPY_NOISE = 1e-6
"""Random tie-break added to the entropies when picking the cell to observe."""
SUGGEST_STEP_MM = 0.5
SUGGEST_RANGE = 4.0
"""Suggested ``tile_mm`` values are searched up to this multiple of the requested one."""

# Tile proportions as fractions of tile_mm.
PIPE_WIDTH = 0.45
PIPE_FLANGE = 0.3
PIPE_TANK = 0.38
KNOT_WIDTH = 0.25
TRACE_WIDTH = 0.15
LANE_A, LANE_B = 0.3, 0.7
PAD_RADIUS = 0.15
DOOR_WIDTH = 0.4
RIVER_WIDTH = 0.34
CREEK_WIDTH = 0.16
RIVER_SHIFT = 0.15
"""Rivers and creeks enter a side centred or shifted by this much either way and ease between."""
LAKE_RADIUS = 0.4
POND_RADIUS = 0.25

Port = tuple[int, float, float, str]
"""``(side, lo, hi, label)``: interval along the side (x on N/S, y on E/W) and the over/under label."""
Socket = tuple[tuple[float, float, str], ...]
Anchor = tuple[float, float, str]
"""Port centre ``(x, y)`` with its label; carried through rotations to label the ports."""
Spec = tuple[BaseGeometry, tuple[Anchor, ...]]
Proto = tuple[str, float, list[Spec], int, bool]
"""``(name, weight, pieces, rotations, mirror)``: a prototype tile and the copies to generate."""


@dataclass(frozen=True)
class WfcParams:
    tileset: Tileset = "pipes"  # pipes | knots (alternating over/under) | circuit | rooms | rivers
    tile_mm: float = 12.0  # side of one square WFC tile
    line_mm: float = 1.8  # black bridges that break white loops, room walls, knot crossing gaps
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class Tile:
    name: str
    pieces: tuple[BaseGeometry, ...]
    """White regions in tile coordinates (mm, origin at the tile's top-left corner)."""
    ports: tuple[tuple[Port, ...], ...]
    """Ports of each piece."""
    sockets: tuple[Socket, Socket, Socket, Socket]
    """Per side (E, S, W, N); labels of W and N are flipped so matching sockets are equal."""
    weight: float

    def owner(self, side: int, lo: float, hi: float) -> int:
        """Index of the piece whose port on ``side`` spans ``lo .. hi``."""
        return next(i for i, ports in enumerate(self.ports) for s, a, b, _ in ports if (s, a, b) == (side, lo, hi))


@dataclass(frozen=True)
class Solution:
    tiles: tuple[Tile, ...]
    grid: np.ndarray
    """``(rows, cols)`` tile indices."""
    origin: tuple[float, float]
    """Top-left corner of the tile grid (mm)."""


# ----------------------------------------------------------------------------- tile geometry


def _edge_side(point: tuple[float, float], size: float) -> int | None:
    """Side (E, S, W, N = 0..3) of the tile boundary the point lies on, if any."""
    x, y = point
    for side, (value, edge) in enumerate(((x, size), (y, size), (x, 0.0), (y, 0.0))):
        if abs(value - edge) < 1e-9:
            return side
    return None


def _edge_box(side: int, lo: float, hi: float, size: float, depth: float) -> BaseGeometry:
    """Rectangle along ``side`` spanning ``lo .. hi`` and reaching ``depth`` into the tile."""
    return (box(size - depth, lo, size, hi), box(lo, size - depth, hi, size), box(0, lo, depth, hi), box(lo, 0, hi, depth))[side]


def _band(points: list[tuple[float, float]], width: float, size: float, join: str = "round") -> BaseGeometry:
    """Band of ``width`` along a polyline; ends on the tile boundary are cut flush with the edge.

    The last ``CAP_MM`` before such an edge is replaced by an exact rectangle, so the port spans
    exactly ``width`` even where a curved centre line's first chord leaves the edge at a slant.
    """
    pts = [(float(x), float(y)) for x, y in points]
    sides = [_edge_side(pts[0], size), _edge_side(pts[-1], size)]
    ext = [None if s is None else (pt[0] + STEPS[s][0] * width, pt[1] + STEPS[s][1] * width) for pt, s in zip((pts[0], pts[-1]), sides, strict=True)]
    line = LineString([*([ext[0]] if ext[0] else []), *pts, *([ext[1]] if ext[1] else [])])
    band = line.buffer(width / 2, cap_style="flat", join_style=join, quad_segs=QUAD_SEGS).intersection(box(0, 0, size, size))
    for pt, side in zip((pts[0], pts[-1]), sides, strict=True):
        if side is not None:
            along = pt[1] if side % 2 == 0 else pt[0]
            band = band.difference(_edge_box(side, along - width, along + width, size, CAP_MM))
            band = band.union(_edge_box(side, along - width / 2, along + width / 2, size, CAP_MM))
    return band


def _arc(cx: float, cy: float, r: float, a0: float, a1: float) -> list[tuple[float, float]]:
    return [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in np.linspace(a0, a1, ARC_SEGMENTS + 1)]


def _disc(x: float, y: float, r: float) -> BaseGeometry:
    return ShapelyPoint(x, y).buffer(r, quad_segs=2 * QUAD_SEGS)


def _union(*geoms: BaseGeometry) -> BaseGeometry:
    return shapely.union_all(geoms)


def _ports(piece: BaseGeometry, anchors: tuple[Anchor, ...], size: float) -> tuple[Port, ...]:
    strips = (
        box(size - EDGE_EPS, 0, size, size),
        box(0, size - EDGE_EPS, size, size),
        box(0, 0, EDGE_EPS, size),
        box(0, 0, size, EDGE_EPS),
    )
    ports: list[Port] = []
    for side, strip in enumerate(strips):
        for part in shapely.get_parts(piece.intersection(strip)):
            if part.area < EDGE_EPS * EDGE_EPS:
                continue
            x0, y0, x1, y1 = part.bounds
            lo, hi = (y0, y1) if side % 2 == 0 else (x0, x1)
            lo, hi = round(lo, PORT_DECIMALS), round(hi, PORT_DECIMALS)
            edge = (size, size, 0.0, 0.0)[side]
            label = next(
                (
                    lab
                    for ax, ay, lab in anchors
                    if abs((ax, ay)[side % 2] - edge) < 1e-6 and lo - 1e-6 <= (ay, ax)[side % 2] <= hi + 1e-6
                ),
                "",
            )
            ports.append((side, lo, hi, label))
    return tuple(sorted(ports))


def _make_tile(name: str, specs: list[Spec], weight: float, size: float) -> Tile:
    pieces = tuple(geom for geom, _ in specs)
    ports = tuple(_ports(geom, anchors, size) for geom, anchors in specs)
    sockets = tuple(
        tuple(sorted((lo, hi, lab if side < 2 else FLIP[lab]) for piece in ports for s, lo, hi, lab in piece if s == side))
        for side in range(4)
    )
    return Tile(name, pieces, ports, sockets, weight)  # type: ignore[arg-type]


def _transform(spec: Spec, turns: int, mirror: bool, size: float) -> Spec:
    geom, anchors = spec
    centre = (size / 2, size / 2)
    points = [ShapelyPoint(x, y) for x, y, _ in anchors]
    if mirror:
        geom = affinity.scale(geom, -1, 1, origin=centre)
        points = [affinity.scale(pt, -1, 1, origin=centre) for pt in points]
    geom = shapely.set_precision(affinity.rotate(geom, 90 * turns, origin=centre), SNAP_MM)
    points = [affinity.rotate(pt, 90 * turns, origin=centre) for pt in points]
    return geom, tuple((pt.x, pt.y, lab) for pt, (_, _, lab) in zip(points, anchors, strict=True))


def _expand(protos: list[Proto], size: float) -> tuple[Tile, ...]:
    """Rotated (and mirrored) copies of every prototype without duplicates; weights split over copies."""
    tiles: list[Tile] = []
    seen: set[object] = set()
    for name, weight, specs, turns, mirror in protos:
        copies: list[Tile] = []
        for flip in (False, True) if mirror else (False,):
            for k in range(turns):
                tile = _make_tile(name, [_transform(s, k, flip, size) for s in specs], weight, size)
                key = (
                    tile.sockets,
                    tuple(sorted((round(g.centroid.x, 2), round(g.centroid.y, 2), round(g.area, 1)) for g in tile.pieces)),
                )
                if key not in seen:
                    seen.add(key)
                    copies.append(tile)
        if copies:
            tiles.extend(Tile(t.name, t.pieces, t.ports, t.sockets, weight / len(copies)) for t in copies)
    return tuple(tiles)


def _labelled(name: str, weight: float, strands: list[tuple[BaseGeometry, tuple[float, float], tuple[float, float]]], turns: int) -> list[Proto]:
    """Every over/under labelling of plain strands (a strand's two ends carry opposite labels)."""
    combos = list(itertools.product("ou", repeat=len(strands)))
    return [
        (
            name,
            weight / len(combos),
            [(g, ((*a, lab), (*b, FLIP[lab]))) for (g, a, b), lab in zip(strands, labels, strict=True)],
            turns,
            False,
        )
        for labels in combos
    ]


def _pipes(size: float, line: float) -> tuple[list[Proto], float]:
    c, w = size / 2, PIPE_WIDTH * size
    straight = _band([(c, 0), (c, size)], w, size)
    across = _band([(0, c), (size, c)], w, size)
    stub = _band([(c, 0), (c, c)], w, size)
    protos: list[Proto] = [
        ("straight", 3.0, [(straight, ())], 2, False),
        ("elbow", 3.0, [(_band(_arc(size, 0, c, math.pi, math.pi / 2), w, size), ())], 4, False),
        ("tee", 1.2, [(_union(across, stub), ())], 4, False),
        ("cross", 0.5, [(_union(straight, across), ())], 1, False),
        ("end", 0.5, [(_union(stub, _disc(c, c, PIPE_FLANGE * size)), ())], 4, False),
        ("tank", 0.4, [(_union(straight, _disc(c, c, PIPE_TANK * size)), ())], 2, False),
        ("blank", 0.6, [], 1, False),
    ]
    return protos, w


def _knots(size: float, line: float) -> tuple[list[Proto], float]:
    c, w = size / 2, KNOT_WIDTH * size
    north, west, south, east = (c, 0.0), (0.0, c), (c, size), (size, c)
    arc_nw = _band(_arc(0, 0, c, 0, math.pi / 2), w, size)
    arc_se = _band(_arc(size, size, c, math.pi, 1.5 * math.pi), w, size)
    gap = w / 2 + line
    crossing: Proto = (
        "crossing",
        2.0,
        [
            (_band([west, east], w, size), ((*west, "o"), (*east, "o"))),
            (_band([north, (c, c - gap)], w, size), ((*north, "u"),)),
            (_band([(c, c + gap), south], w, size), ((*south, "u"),)),
        ],
        2,
        False,
    )
    protos = [
        *_labelled("double_arc", 2.0, [(arc_nw, north, west), (arc_se, south, east)], 2),
        *_labelled("arc", 1.0, [(arc_nw, north, west)], 4),
        *_labelled("straight", 1.0, [(_band([north, south], w, size), north, south)], 2),
        crossing,
        ("blank", 0.4, [], 1, False),
    ]
    return protos, w


def _circuit(size: float, line: float) -> tuple[list[Proto], float]:
    w, r = TRACE_WIDTH * size, PAD_RADIUS * size
    a, b, s = LANE_A * size, LANE_B * size, size

    def lane(x: float) -> BaseGeometry:
        return _band([(x, 0), (x, s)], w, s)

    def bend(x: float, knee: float) -> BaseGeometry:
        return _band([(x, 0), (x, knee), (knee, x), (0, x)], w, s)

    def pad(x: float, y: float) -> BaseGeometry:
        return _union(_band([(x, 0), (x, y)], w, s), _disc(x, y, r))

    protos: list[Proto] = [
        ("bus", 2.0, [(lane(a), ()), (lane(b), ())], 2, False),
        ("trace", 1.5, [(lane(a), ())], 4, False),
        ("bus_bend", 1.5, [(bend(a, 0.1 * s), ()), (bend(b, 0.3 * s), ())], 4, True),
        ("inner_bend", 1.0, [(bend(a, 0.1 * s), ())], 4, True),
        ("outer_bend", 1.0, [(bend(b, 0.3 * s), ())], 4, True),
        ("pad", 0.8, [(pad(a, 0.5 * s), ())], 4, True),
        ("vias", 0.6, [(pad(a, 0.35 * s), ()), (pad(b, 0.65 * s), ())], 4, True),
        ("jog", 0.8, [(_band([(a, 0), (a, 0.3 * s), (b, 0.7 * s), (b, s)], w, s), ())], 2, True),
        ("tee", 0.6, [(_union(lane(a), _band([(s, a), (a, a)], w, s), _disc(a, a, r)), ())], 4, True),
        ("blank", 0.8, [], 1, False),
    ]
    return protos, w


ROOM_SIDES = {"wall": 1.0, "door": 0.6, "open": 0.3}


def _rooms(size: float, line: float) -> tuple[list[Proto], float]:
    c, h, d = size / 2, line / 2, DOOR_WIDTH * size

    def stub(side: int, kind: str) -> BaseGeometry | None:
        lo, hi = {"wall": (0.0, 0.0), "door": (c - d / 2, c + d / 2), "open": (h, size - h)}[kind]
        if hi <= lo:
            return None
        return (box(size - h, lo, size, hi), box(lo, size - h, hi, size), box(0, lo, h, hi), box(lo, 0, hi, h))[side]

    total = sum(ROOM_SIDES.values()) ** 4
    protos: list[Proto] = []
    for kinds in itertools.product(ROOM_SIDES, repeat=4):
        parts = [box(h, h, size - h, size - h), *(g for k, kind in enumerate(kinds) if (g := stub(k, kind)))]
        weight = 4.0 * math.prod(ROOM_SIDES[kind] for kind in kinds) / total
        protos.append(("room", weight, [(_union(*parts), ())], 1, False))
    north, south, west, east, mid = (c, 0.0), (c, size), (0.0, c), (size, c), (c, c)
    straight = _band([north, south], d, size, join="mitre")
    protos += [
        ("corridor", 0.6, [(straight, ())], 2, False),
        ("corridor_turn", 0.5, [(_band([north, mid, west], d, size, join="mitre"), ())], 4, False),
        ("corridor_tee", 0.3, [(_union(straight, _band([mid, east], d, size, join="mitre")), ())], 4, False),
        ("corridor_cross", 0.1, [(_union(straight, _band([west, east], d, size, join="mitre")), ())], 1, False),
    ]
    return protos, min(d, size - line)


def _rivers(size: float, line: float) -> tuple[list[Proto], float]:
    c, wr, wc, shift = size / 2, RIVER_WIDTH * size, CREEK_WIDTH * size, RIVER_SHIFT * size
    v = np.linspace(0.0, size, 33)
    ease = (1 - np.cos(math.pi * v / size)) / 2

    def reach(a: float, b: float, width: float) -> BaseGeometry:
        """From the north side at ``c + a`` to the south side at ``c + b``, easing across."""
        return _band([(c + a + (b - a) * e, y) for e, y in zip(ease, v, strict=True)], width, size)

    def elbow(a: float, width: float) -> BaseGeometry:
        """From the north side at ``c + a`` to the east side at ``c - a`` around the north-east corner."""
        return _band(_arc(size, 0, c - a, math.pi, math.pi / 2), width, size)

    offsets = (-shift, 0.0, shift)
    half = wc / 2 + (wr - wc) / 2 * (1 + np.cos(math.pi * v / size)) / 2
    taper = shapely.Polygon([*zip(c - half, v, strict=True), *zip(c + half[::-1], v[::-1], strict=True)])
    straight = reach(0.0, 0.0, wr)
    lake = _disc(c, c, LAKE_RADIUS * size)
    river_n = _band([(c, 0), (c, c)], wr, size)
    protos: list[Proto] = []
    for width, scale, kind in ((wr, 1.0, "river"), (wc, 0.35, "creek")):
        for a, b in itertools.product(offsets, repeat=2):
            protos.append((f"{kind}_reach", scale * (0.6 if a == b else 0.5), [(reach(a, b, width), ())], 2, False))
        protos += [(f"{kind}_elbow", scale * 0.5, [(elbow(a, width), ())], 4, False) for a in offsets]
    protos += [
        ("confluence", 0.5, [(_union(straight, _band([(size, c), (c, c)], wc, size)), ())], 4, True),
        ("spring", 0.15, [(_union(_band([(c, 0), (c, 0.5 * size)], wc, size), _disc(c, 0.55 * size, POND_RADIUS * size)), ())], 4, False),
        ("taper", 0.3, [(taper, ())], 4, False),
        ("lake", 0.1, [(_union(lake, river_n), ())], 4, False),
        ("lake_through", 0.1, [(_union(lake, straight), ())], 2, False),
        ("lake_bend", 0.1, [(_union(lake, river_n, _band([(c, c), (size, c)], wr, size)), ())], 4, False),
        ("land", 1.5, [], 1, False),
    ]
    return protos, wc


BUILDERS = {"pipes": _pipes, "knots": _knots, "circuit": _circuit, "rooms": _rooms, "rivers": _rivers}


def build_tiles(tileset: str, tile_mm: float, line_mm: float) -> tuple[tuple[Tile, ...], float]:
    """The tileset's tiles at the given sizes and the width of its narrowest white band."""
    protos, narrowest = BUILDERS[tileset](tile_mm, line_mm)
    return _expand(protos, tile_mm), narrowest


# ----------------------------------------------------------------------------- checks


def _flaw(tiles: tuple[Tile, ...], narrowest: float, p: WfcParams, size: float) -> str | None:
    """Why tiles of ``size`` would break a minimum width, or None."""
    h, need = p.line_mm / 2, max(p.line_mm, p.min_feature_mm)
    if narrowest < p.min_gap_mm + WHITE_SLACK_MM:
        return f"the narrowest white band is {narrowest:.2f} mm, below min_gap {p.min_gap_mm:g} mm"
    core = box(h, h, size - h, size - h)
    for tile in tiles:
        for piece, ports in zip(tile.pieces, tile.ports, strict=True):
            corridors = [_edge_box(s, lo - h, hi + h, size, h) for s, lo, hi, _ in ports]
            if piece.difference(core).difference(_union(*corridors)).area > STRAY_AREA_MM2:
                return f"{tile.name} white comes within {h:.2f} mm of the tile edge"
            if any(lo < h - 1e-6 or hi > size - h + 1e-6 for _, lo, hi, _ in ports):
                return f"a {tile.name} socket comes within {h:.2f} mm of a tile corner"
        for a, b in itertools.combinations(tile.pieces, 2):
            if a.distance(b) < need - 1e-6:
                return f"{tile.name} white parts are {a.distance(b):.2f} mm apart, below {need:g} mm"
        for socket in tile.sockets:
            for (_, hi, _), (lo, _, _) in itertools.pairwise(socket):
                if lo - hi < need - 1e-6:
                    return f"{tile.name} sockets are {lo - hi:.2f} mm apart, below {need:g} mm"
    return None


def _grid(p: WfcParams) -> tuple[int, int, float, float]:
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    cols, rows = int((x1 - x0) / p.tile_mm + 1e-9), int((y1 - y0) / p.tile_mm + 1e-9)
    return cols, rows, x0 + (x1 - x0 - cols * p.tile_mm) / 2, y0 + (y1 - y0 - rows * p.tile_mm) / 2


def _checked_tiles(p: WfcParams) -> tuple[Tile, ...]:
    if p.tileset not in TILESETS:
        raise ValueError(f"unknown tileset {p.tileset!r}; use one of {', '.join(TILESETS)}")
    if p.tile_mm <= 0:
        raise ValueError(f"tile_mm must be > 0, got {p.tile_mm}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is below min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}")
    cols, rows, _, _ = _grid(p)
    if min(cols, rows) < 2:
        raise ValueError(
            f"tile_mm {p.tile_mm:g} fits {cols}x{rows} tiles on a {p.width_mm:g}x{p.height_mm:g} mm sheet; "
            "use a smaller tile_mm (at least 2x2 tiles)"
        )
    tiles, narrowest = build_tiles(p.tileset, p.tile_mm, p.line_mm)
    flaw = _flaw(tiles, narrowest, p, p.tile_mm)
    if flaw is None:
        return tiles
    start = math.ceil(p.tile_mm / SUGGEST_STEP_MM) * SUGGEST_STEP_MM
    fit = next(
        (
            size
            for size in np.arange(start, SUGGEST_RANGE * p.tile_mm + 1e-9, SUGGEST_STEP_MM)
            if size > p.tile_mm and _flaw(*build_tiles(p.tileset, size, p.line_mm), p, size) is None
        ),
        None,
    )
    hint = f"use tile_mm >= {fit:g}" if fit is not None else "use a larger tile_mm or a smaller line_mm"
    raise ValueError(f"{p.tileset} tiles with tile_mm={p.tile_mm:g}, line_mm={p.line_mm:g}: {flaw}; {hint}")


# ----------------------------------------------------------------------------- solver

RING_OFFSETS = ((0, 0), (0, 1), (1, 0), (1, 1))
"""Cells of a 2x2 block: top-left, top-right, bottom-left, bottom-right."""
RING_EXITS = ((0, 1), (2, 1), (3, 0), (3, 2))
"""``(entry, exit)`` sides each cell of a 2x2 block routes to close a loop around the block centre."""


def _routes(tiles: tuple[Tile, ...]) -> np.ndarray:
    """``(K, 4)``: exit side of the two-port piece entered through a side's only port, else -1."""
    routes = np.full((len(tiles), 4), -1, dtype=int)
    for t, tile in enumerate(tiles):
        for side, socket in enumerate(tile.sockets):
            if len(socket) == 1:
                ports = tile.ports[tile.owner(side, socket[0][0], socket[0][1])]
                others = {s for s, *_ in ports} - {side}
                if len(ports) == 2 and len(others) == 1:
                    routes[t, side] = others.pop()
    return routes


@dataclass(frozen=True)
class _Rules:
    """Tile adjacency and weights in bit-set form: bit ``t`` of a domain stands for tile ``t``."""

    weights: np.ndarray
    sockets: tuple[tuple[tuple[int, int], ...], ...]
    """Per side ``d``: ``(tiles with socket s on d, tiles with socket s on the opposite side)`` per socket ``s``."""
    rings: tuple[int, int, int, int]
    """Tiles that can play each cell of a closed 2x2 loop (``RING_OFFSETS`` order)."""
    entropy_memo: dict[int, float]

    def entropy(self, domain: int) -> float:
        """Shannon entropy of the weights of ``domain``; inf once decided (or empty)."""
        if domain & (domain - 1) == 0:
            return math.inf
        if (value := self.entropy_memo.get(domain)) is None:
            w = self.weights[[t for t in range(domain.bit_length()) if domain >> t & 1]]
            total = w.sum()
            value = self.entropy_memo[domain] = float(math.log(total) - (w * np.log(w)).sum() / total)
        return value


def _rules(tiles: tuple[Tile, ...]) -> _Rules:
    sockets = []
    for d in range(4):
        here: dict[Socket, int] = {}
        there: dict[Socket, int] = {}
        for t, tile in enumerate(tiles):
            here[tile.sockets[d]] = here.get(tile.sockets[d], 0) | 1 << t
            there[tile.sockets[(d + 2) % 4]] = there.get(tile.sockets[(d + 2) % 4], 0) | 1 << t
        sockets.append(tuple((mask, there.get(s, 0)) for s, mask in here.items()))
    routes = _routes(tiles)
    rings = tuple(sum(1 << t for t in range(len(tiles)) if routes[t, a] == b) for a, b in RING_EXITS)
    return _Rules(np.array([t.weight for t in tiles]), tuple(sockets), rings, {})  # type: ignore[arg-type]


class _Wave:
    """Possible tiles per cell (row-major bit sets) and their entropies."""

    def __init__(self, rules: _Rules, domains: list[int], cols: int) -> None:
        self.rules, self.cols, self.rows = rules, cols, len(domains) // cols
        self.domains = domains
        self.entropy = np.array([rules.entropy(d) for d in domains])
        self.neighbours = [
            [
                (d, (y + dy) * cols + x + dx)
                for d, (dx, dy) in enumerate(STEPS)
                if 0 <= x + dx < cols and 0 <= y + dy < self.rows
            ]
            for y in range(self.rows)
            for x in range(cols)
        ]

    def set(self, cell: int, domain: int) -> None:
        self.domains[cell] = domain
        self.entropy[cell] = self.rules.entropy(domain)

    def propagate(self, stack: list[int]) -> bool:
        """Arc consistency from the cells on ``stack``; False on a contradiction."""
        domains, sockets = self.domains, self.rules.sockets
        while stack:
            cell = stack.pop()
            here = domains[cell]
            for d, other in self.neighbours[cell]:
                allowed = 0
                for mask, beyond in sockets[d]:
                    if here & mask:
                        allowed |= beyond
                kept = domains[other] & allowed
                if kept != domains[other]:
                    if not kept:
                        return False
                    self.set(other, kept)
                    stack.append(other)
        return True

    def ring_ban(self, cell: int) -> int:
        """Tiles that would close a 2x2 loop with three neighbours already bound to their loop roles."""
        y, x = divmod(cell, self.cols)
        ban = 0
        for k, (oy, ox) in enumerate(RING_OFFSETS):
            by, bx = y - oy, x - ox
            if 0 <= by < self.rows - 1 and 0 <= bx < self.cols - 1 and all(
                self.domains[(by + ry) * self.cols + bx + rx] & ~self.rules.rings[j] == 0
                for j, (ry, rx) in enumerate(RING_OFFSETS)
                if j != k
            ):
                ban |= self.rules.rings[k]
        return ban

    def grid(self) -> np.ndarray:
        return np.array([d.bit_length() - 1 for d in self.domains]).reshape(self.rows, self.cols)


def _collapse(wave: _Wave, rng: np.random.Generator) -> np.ndarray | None:
    """Observe and propagate until every cell is decided; None if backtracking runs out."""
    weights = wave.rules.weights
    history: deque[tuple[list[int], np.ndarray, int, int]] = deque(maxlen=SNAPSHOTS)
    backtracks = 0
    while True:
        noisy = wave.entropy + ENTROPY_NOISE * rng.random(wave.entropy.size)
        cell = int(np.argmin(noisy))
        if math.isinf(noisy[cell]):
            return wave.grid()
        domain = wave.domains[cell]
        options = [t for t in range(domain.bit_length()) if domain >> t & 1]
        ban = wave.ring_ban(cell)
        options = [t for t in options if not ban >> t & 1] or options
        choice = int(rng.choice(options, p=weights[options] / weights[options].sum()))
        history.append((wave.domains.copy(), wave.entropy.copy(), cell, choice))
        wave.set(cell, 1 << choice)
        while not wave.propagate([cell]):
            if not history or backtracks >= MAX_BACKTRACKS:
                return None
            wave.domains, wave.entropy, cell, choice = history.pop()
            backtracks += 1
            wave.set(cell, wave.domains[cell] & ~(1 << choice))  # an emptied cell fails on and backtracks further


def _hooked_hub(routes: np.ndarray, hubs: np.ndarray, grid: np.ndarray) -> tuple[int, int] | None:
    rows, cols = grid.shape

    def turn(y: int, x: int, d: int) -> int:
        for _ in range(HOOK_REACH):
            x, y = x + STEPS[d][0], y + STEPS[d][1]
            if not (0 <= x < cols and 0 <= y < rows):
                return 0
            exit_ = routes[grid[y, x], (d + 2) % 4]
            if exit_ < 0:
                return 0
            if exit_ != d:
                return 1 if exit_ == (d + 1) % 4 else -1
        return 0

    for y, x in np.argwhere(hubs[grid]).tolist():
        if {turn(y, x, d) for d in range(4)} in ({1}, {-1}):
            return y, x
    return None


def _ring(routes: np.ndarray, grid: np.ndarray) -> tuple[int, int] | None:
    rows, cols = grid.shape
    closed = np.ones((rows - 1, cols - 1), dtype=bool)
    for (oy, ox), (entry, exit_) in zip(RING_OFFSETS, RING_EXITS, strict=True):
        closed &= routes[grid[oy : rows - 1 + oy, ox : cols - 1 + ox], entry] == exit_
    found = np.argwhere(closed)
    return (int(found[0][0]), int(found[0][1])) if len(found) else None


def blemish(tiles: tuple[Tile, ...], grid: np.ndarray) -> tuple[int, int] | None:
    """``(row, col)`` at a figure the solved grid must not show, or None.

    * a hooked cross: a four-way hub whose four arms all turn the same way within ``HOOK_REACH``
      tiles, a swastika-like figure the contest forbids;
    * a ring: four elbows closing a loop around one tile corner; its loop-breaking bridge would
      make it read as a letter C.
    """
    routes = _routes(tiles)
    hubs = np.array([all(len(s) == 1 for s in tile.sockets) for tile in tiles])
    return _ring(routes, grid) or _hooked_hub(routes, hubs, grid)


def solve(params: WfcParams) -> Solution:
    """Collapse the tile grid; raises ``ValueError`` if the sizes break a rule or no solution is found.

    A ``blemish`` is repaired by resetting the cells within ``REPAIR_REACH`` of it and collapsing
    them again against the fixed surroundings.
    """
    p = params
    tiles = _checked_tiles(p)
    cols, rows, x0, y0 = _grid(p)
    rules = _rules(tiles)
    initial = [(1 << len(tiles)) - 1] * (rows * cols)
    if p.tileset == "rooms":  # closed outer wall
        walled = [sum(1 << t for t, tile in enumerate(tiles) if not tile.sockets[d]) for d in range(4)]
        for y in range(rows):
            for x in range(cols):
                for d, at_edge in enumerate((x == cols - 1, y == rows - 1, x == 0, y == 0)):
                    if at_edge:
                        initial[y * cols + x] &= walled[d]
    rng = np.random.default_rng(p.seed % (1 << 64))
    for _ in range(MAX_ATTEMPTS):
        wave = _Wave(rules, initial.copy(), cols)
        if not wave.propagate(list(range(rows * cols))):
            break
        grid = _collapse(wave, rng)
        for _ in range(MAX_REPAIRS):
            if grid is None or (spot := blemish(tiles, grid)) is None:
                break
            domains = [1 << int(t) for t in grid.ravel()]
            for y in range(max(spot[0] - REPAIR_REACH, 0), min(spot[0] + REPAIR_REACH + 2, rows)):
                for x in range(max(spot[1] - REPAIR_REACH, 0), min(spot[1] + REPAIR_REACH + 2, cols)):
                    domains[y * cols + x] = initial[y * cols + x]
            wave = _Wave(rules, domains, cols)
            wave.propagate(list(range(rows * cols)))  # the previous grid is a solution: never contradicts
            grid = _collapse(wave, rng)
        if grid is not None and blemish(tiles, grid) is None:
            return Solution(tiles, grid, (x0, y0))
    raise ValueError(f"wave function collapse found no {p.tileset} solution for seed {p.seed}; try another seed")


# ----------------------------------------------------------------------------- rendering


def _strip(side: int, lo: float, hi: float, size: float, depth: float) -> BaseGeometry:
    """Area within ``depth`` of ``side`` across the port ``lo .. hi`` (widened by ``depth``)."""
    return _edge_box(side, lo - depth, hi + depth, size, depth)


def render(p: WfcParams, solution: Solution) -> tuple[list[BaseGeometry], int]:
    """White components of the solved grid (one simply connected shape each) and the number of cut links."""
    size, depth = p.tile_mm, p.line_mm / 2
    tiles, grid = solution.tiles, solution.grid
    rows, cols = grid.shape
    x0, y0 = solution.origin
    pieces = [(y, x, i) for y in range(rows) for x in range(cols) for i in range(len(tiles[grid[y, x]].pieces))]
    node = {key: n for n, key in enumerate(pieces)}
    links: list[tuple[int, int, int, int, int, float, float]] = []
    cuts: dict[int, list[tuple[int, float, float]]] = {}
    for (y, x, i), n in node.items():
        tile = tiles[grid[y, x]]
        for side, lo, hi, _ in tile.ports[i]:
            nx, ny = x + STEPS[side][0], y + STEPS[side][1]
            if not (0 <= nx < cols and 0 <= ny < rows):
                cuts.setdefault(n, []).append((side, lo, hi))
            elif side < 2:
                other = node[(ny, nx, tiles[grid[ny, nx]].owner(side + 2, lo, hi))]
                links.append((n, other, y, x, side, lo, hi))
    rng = np.random.default_rng((p.seed % (1 << 64), len(links)))
    order = np.lexsort((rng.random(len(links)), [-(hi - lo) for *_, lo, hi in links]))
    parent = list(range(len(pieces)))

    def find(n: int) -> int:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    glue: list[tuple[int, BaseGeometry]] = []
    for k in order.tolist():
        a, b, y, x, side, lo, hi = links[k]
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            if side == 0:
                edge = x0 + (x + 1) * size
                glue.append((a, box(edge - GLUE_MM, y0 + y * size + lo, edge + GLUE_MM, y0 + y * size + hi)))
            else:
                edge = y0 + (y + 1) * size
                glue.append((a, box(x0 + x * size + lo, edge - GLUE_MM, x0 + x * size + hi, edge + GLUE_MM)))
        else:
            cuts.setdefault(a, []).append((side, lo, hi))
            cuts.setdefault(b, []).append((side + 2, lo, hi))
    groups: dict[int, list[BaseGeometry]] = {}
    for (y, x, i), n in node.items():
        shape = tiles[grid[y, x]].pieces[i]
        if n in cuts:
            shape = shape.difference(_union(*(_strip(s, lo, hi, size, depth) for s, lo, hi in cuts[n])))
        groups.setdefault(find(n), []).append(affinity.translate(shape, x0 + x * size, y0 + y * size))
    for n, g in glue:
        groups[find(n)].append(g)
    components = [shapely.union_all(parts) for _, parts in sorted(groups.items())]
    cut_links = len(links) - len(glue)
    return components, cut_links


def generate(params: WfcParams) -> Pattern:
    """Build the pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    solution = solve(p)
    components, cut_links = render(p, solution)
    radius = fillet_radius(0.0, p.min_gap_mm)
    holes = open_holes(components, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    material = 1 - sum(shapely.Polygon(h).area for h in holes) / ((x1 - x0) * (y1 - y0))
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"{p.tileset} tiles leave {material:.0%} material, outside {low:.0%}-{high:.0%}; try another seed or tile_mm"
        )
    rows, cols = solution.grid.shape
    meta: dict[str, object] = {
        "tileset": p.tileset,
        "tile_mm": round(p.tile_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "cols": cols,
        "rows": rows,
        "tiles": len(solution.tiles),
        "bridges": cut_links,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "wfc", meta)

