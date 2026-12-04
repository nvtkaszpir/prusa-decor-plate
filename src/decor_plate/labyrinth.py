"""Unicursal labyrinths (not mazes): one white path, without branches, from the entrance to the centre.

A labyrinth is a set of concentric circuits (lanes) numbered 1 (outermost) to ``n``; 0 is the outside
and ``n + 1`` the centre. Its signature lists the lanes in walking order together with how far the
path runs along each before it turns (in quarter turns, the "prefixed" notation of J. Hébert,
"A Mathematical Notation for Medieval Labyrinths", Caerdroia 34 (2004) pp. 37-41,
https://labyrinthos.net/Caerdroia%2034%20HR.pdf). Turns sit next to the axes (the entrance axis at the
bottom and, for quadrant labyrinths, the left, top and right axes); every turn is a U-turn, so the
direction of travel alternates.

Kinds:

- ``cretan``: the classical 7-circuit labyrinth grown from the cross, angles and dots seed pattern,
  path 0 3 2 1 4 7 6 5 8, drawn round with all turns on the entrance axis
  (https://labyrinthlocator.org/labyrinth-typology/classical-labyrinths);
- ``chartres``: the 11-circuit medieval labyrinth of Chartres cathedral with its four axes,
  signature 0-5-6+11+10-9-8+7-8+9-10+11-10-9+8-7+6-5+4-3-2+1-2+3-4+5-4-3+2+1-6-7-12 (Hébert, above;
  also https://blogmymaze.wordpress.com/2014/01/05/the-chartres-labyrinth-is-self-dual-and-symmetrical);
- ``roman``: a square Roman mosaic labyrinth of the meander type (e.g. Harpham, England,
  https://labyrinthlocator.org/labyrinth-typology/roman-labyrinths): each quadrant is completed with a
  meander (lanes 1 6 5 4 3 2 7, then mirrored outwards) before the next, then the path runs straight
  into the central panel;
- ``baltic``: the Baltic wheel (Hanover "Rad", Scandinavian stone labyrinths): the 11-circuit
  classical path 0 5 2 3 4 1 6 11 8 9 10 7 leads into a double spiral at the centre, from which a
  separate exit runs straight out next to the entrance (labyrinthlocator, classical typology;
  https://blogmymaze.wordpress.com/2021/08/29/the-rad-in-the-eilenriede-hannover-was-originally-a-wunderkreis).

Geometry (in lane pitches, ``pitch = path + wall``): lane ``c`` is a circle (or, for ``roman``, a
square) of radius ``R + n - c + 1/2`` around the centre of radius ``R``. A turn between lanes ``lo``
and ``hi`` is a straight connector - radial on circles, perpendicular to the side on squares - offset
from its axis so that turns nested inside it (on the same side of the same axis) stay one pitch
further out and every connector keeps one pitch from the straight corridors on the axis (entrance,
Baltic exit and spiral entry), measured half way to the lane's inner edge where a radial connector's
corner leans closest to the corridor. A lane meeting a corridor (the spiral entry) ends in a straight
run square-on to it, so the wall between them has no acute tip. The centre radius ``R`` grows until
every connector fits and every arc between two turns is at least a pitch long.

Why the contest rules hold: path passes are one pitch apart, so walls are ``wall >= min feature``
wide and the path is ``path >= min gap`` wide; the white path of a labyrinth is one simply connected
strip (the centre disk/square included), so the black around it is one region joined to the frame.
Each labyrinth grows (path and wall in proportion) to fill its grid cell; when even the minimum widths
do not fit, it is clipped by its cell and the pieces are opened and separated like any other holes.
``repeat = 0`` (default) tiles the sheet with the densest grid whose labyrinths still fit whole at the
minimum widths, so the sheet reads as a repeating pattern rather than one centred illustration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from shapely import box
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, open_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Kind = Literal["cretan", "chartres", "roman", "baltic"]
Shape = Literal["circle", "square"]
Point2 = tuple[float, float]

ARC_STEP = math.radians(1.5)
"""Angular step of sampled circle arcs."""
MAX_SIN = 0.62
"""Largest sine of a connector's angle from its axis (keeps wall ends close to square-cut)."""
MIN_ARC = 1.0
"""Shortest arc between two turns, in pitches."""
CENTRE_STEP = 0.25
"""Growth step of the centre radius while searching for a layout that fits, in pitches."""
SPIRAL_ENTRY = 2.0
"""Offset of the Baltic spiral entry corridor from the entrance axis, in pitches (exit: one less)."""
SPIRAL_ARCS = ((0.5, 3.5, 1), (-0.5, 2.5, -1), (0.5, 1.5, 1), (-0.5, 0.5, -1), (0.5, 0.5, 1), (-0.5, 1.5, -1), (0.5, 2.5, 1))
"""Semicircles ``(centre x, radius, half)`` of the double spiral, from the entry arm's end to the exit arm's end."""
CORRIDOR_TAIL = 1.0
"""Length of the straight end, in pitches, where a circle lane meets a corridor square-on (no acute wall tip)."""


@dataclass(frozen=True)
class LabyrinthParams:
    kind: Kind = "chartres"  # labyrinth: cretan | chartres | roman | baltic
    path_mm: float = 1.8  # white path width (minimum; grows with wall_mm so a labyrinth fills its cell)
    wall_mm: float = 1.5  # black wall width (minimum; grows with path_mm)
    repeat: int = 0  # labyrinths per row of the tiled grid, 0 = auto: as many as fit whole (rows follow the aspect ratio)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class Design:
    shape: Shape
    path: tuple[tuple[int, int], ...]  # (lane, quarter turns along it) in walking order
    min_centre: float  # smallest centre radius, in pitches
    spiral: bool = False  # Baltic wheel: double spiral centre and a separate exit

    @property
    def lanes(self) -> int:
        return max(lane for lane, _ in self.path)


@dataclass(frozen=True)
class Turn:
    pos: int  # axis position in quarter turns (unwrapped, so arcs know their direction)
    side: int  # +1 / -1: side of the axis the U-turn bends into
    lo: int  # outer lane
    hi: int  # inner lane (lanes + 1 = the centre)


@dataclass(frozen=True)
class Corridor:
    """A straight corridor along the entrance axis, ``x`` pitches to ``side`` (0: on the axis)."""

    side: int
    x: float
    lo: int
    hi: int


def _radius(design: Design, centre: float, lane: int) -> float:
    """Centreline radius of ``lane`` (the centre's edge for the centre itself), in pitches."""
    n = design.lanes
    return centre if lane > n else centre + n - lane + 0.5


@dataclass(frozen=True)
class Layout:
    design: Design
    centre: float  # centre radius, in pitches
    turns: tuple[Turn, ...]  # turns[i] ends segment i of the path
    offsets: tuple[float, ...]  # connector offset per turn (angle on circles, distance on squares)
    vertical: tuple[bool, ...]  # connector parallel to the axis rather than radial

    def radius(self, lane: int) -> float:
        return _radius(self.design, self.centre, lane)

    @property
    def outer(self) -> float:
        """Radius of the path ends outside the outer lane (entrance and exit)."""
        return self.radius(1) + 1.0


def _signature(text: str) -> tuple[tuple[int, int], ...]:
    """Hébert's prefixed notation: ``-`` one quadrant, ``+`` two, between lane numbers (0 and centre dropped)."""
    tokens = text.replace("-", " -").replace("+", " +").split()[1:-1]
    return tuple((int(t[1:]), 1 if t[0] == "-" else 2) for t in tokens)


def _roman_path() -> tuple[tuple[int, int], ...]:
    inwards, outwards = (1, 6, 5, 4, 3, 2, 7), (7, 2, 3, 4, 5, 6, 1)
    lanes = [*inwards, *outwards[1:], *inwards[1:], *outwards[1:]]
    # the lane leaving one quadrant runs on through the next one; the very first and last lanes do not
    return tuple((lane, 1 if i in (0, len(lanes) - 1) or lane not in (1, 7) else 2) for i, lane in enumerate(lanes))


DESIGNS: dict[str, Design] = {
    "cretan": Design("circle", tuple((lane, 4) for lane in (3, 2, 1, 4, 7, 6, 5)), 1.5),
    "chartres": Design(
        "circle", _signature("0-5-6+11+10-9-8+7-8+9-10+11-10-9+8-7+6-5+4-3-2+1-2+3-4+5-4-3+2+1-6-7-12"), 3.5
    ),
    "roman": Design("square", _roman_path(), 2.5),
    "baltic": Design("circle", tuple((lane, 4) for lane in (5, 2, 3, 4, 1, 6, 11, 8, 9, 10, 7)), 5.5, spiral=True),
}


def turns(design: Design) -> list[Turn]:
    """The U-turn at the end of every segment; the path enters going in the + direction."""
    out, pos, direction = [], 0, 1
    lanes = [lane for lane, _ in design.path] + [design.lanes + 1]
    for (lane, quarters), nxt in zip(design.path, lanes[1:], strict=True):
        pos += direction * quarters
        out.append(Turn(pos, -direction, min(lane, nxt), max(lane, nxt)))
        direction = -direction
    return out


def _corridors(design: Design, last: Turn) -> list[Corridor]:
    entrance = Corridor(0, 0.0, 0, design.path[0][0])
    if not design.spiral:
        return [entrance]
    exit_ = Corridor(last.side, SPIRAL_ENTRY - 1, 0, last.hi)
    return [entrance, exit_, Corridor(last.side, SPIRAL_ENTRY, last.lo, last.hi)]


def _parent(ts: list[Turn], i: int, skip: int) -> int | None:
    """The tightest turn at the same axis and side that encloses turn ``i``, if any."""
    t = ts[i]
    parents = [
        j for j, p in enumerate(ts)
        if j not in (i, skip) and p.pos % 4 == t.pos % 4 and p.side == t.side
        and p.lo <= t.lo and t.hi <= p.hi and p.hi - p.lo > t.hi - t.lo
    ]
    return min(parents, key=lambda j: ts[j].hi - ts[j].lo, default=None)


def _layout(design: Design, centre: float) -> Layout | None:
    """Connector offsets for centre radius ``centre``; ``None`` if they do not fit."""
    ts = turns(design)
    fixed = len(ts) - 1 if design.spiral else -1  # the Baltic spiral entry is a corridor, not a radial turn
    corridors = _corridors(design, ts[-1])
    circle = design.shape == "circle"
    offsets = [0.0] * len(ts)
    for i in sorted(range(len(ts)), key=lambda i: ts[i].lo - ts[i].hi):  # enclosing turns first
        t = ts[i]
        if i == fixed:
            offsets[i] = SPIRAL_ENTRY
            continue
        r_in = _radius(design, centre, t.hi)
        r_edge = r_in - 0.25  # corridor clearance radius: a radial connector's corner leans closest to the axis there
        # distances from the axis the connector must keep: one pitch beyond every corridor beside it
        clear = [
            (c.x if c.side in (0, t.side) else -c.x) + 1.0
            for c in corridors if t.pos % 4 == 0 and c.lo <= t.hi and t.lo <= c.hi
        ]
        parent = _parent(ts, i, fixed)
        if circle:
            if max(clear, default=0.0) > MAX_SIN * r_edge:
                return None
            angles = [math.asin(c / r_edge) for c in clear]
            if parent is not None:
                angles.append(offsets[parent] + math.asin(1.0 / r_in))
            # alone at an axis: half the angle that keeps a pitch to a turn on the other side
            offsets[i] = max(angles, default=math.asin(1.0 / r_in) / 2)
            if math.sin(offsets[i]) > MAX_SIN:
                return None
        else:
            if parent is not None:
                clear.append(offsets[parent] + 1.0)
            offsets[i] = max(clear, default=0.5)
            if offsets[i] > r_in - 1.0:  # keep a pitch away from the corners
                return None
    vertical = tuple(not circle or i == fixed for i in range(len(ts)))
    found = Layout(design, centre, tuple(ts), tuple(offsets), vertical)
    for k, (lane, _) in enumerate(design.path):
        r = found.radius(lane)
        if abs(_param(found, k, r) - _start(found, k, r)) * (r if circle else 1.0) < MIN_ARC:
            return None
    return found


def layout(kind: Kind) -> Layout:
    """The smallest-centre layout of ``kind`` whose connectors and arcs all fit."""
    design = DESIGNS[kind]
    centre = design.min_centre
    while (found := _layout(design, centre)) is None:
        centre += CENTRE_STEP
    return found


def _param(layout: Layout, k: int, r: float) -> float:
    """Position along a lane of radius ``r`` of the connector of turn ``k`` (angle, or perimeter length)."""
    t, off = layout.turns[k], layout.offsets[k]
    if layout.design.shape == "square":
        return t.pos * 2 * r + t.side * off
    return t.pos * math.pi / 2 + t.side * (math.asin(off / r) if layout.vertical[k] else off)


def _start(layout: Layout, k: int, r: float) -> float:
    """Where segment ``k`` starts on its lane: the entrance (axis 0) or the previous turn."""
    return 0.0 if k == 0 else _param(layout, k - 1, r)


def _point(shape: Shape, r: float, u: float) -> Point2:
    """Lane point; ``u`` runs bottom -> left -> top -> right (y grows down)."""
    if shape == "circle":
        return (-r * math.sin(u), r * math.cos(u))
    s = u % (8 * r)
    if s <= r:
        return (-s, r)
    if s <= 3 * r:
        return (-r, 2 * r - s)
    if s <= 5 * r:
        return (s - 4 * r, -r)
    if s <= 7 * r:
        return (r, s - 6 * r)
    return (8 * r - s, r)


def _arc(shape: Shape, r: float, u0: float, u1: float) -> list[Point2]:
    if shape == "circle":
        steps = max(1, math.ceil(abs(u1 - u0) / ARC_STEP))
        return [_point(shape, r, u) for u in np.linspace(u0, u1, steps + 1)]
    lo, hi = min(u0, u1), max(u0, u1)
    corners = (r * (2 * j + 1) for j in range(math.floor(lo / (2 * r)) - 1, math.ceil(hi / (2 * r)) + 1))
    inside = sorted((c for c in corners if lo < c < hi), reverse=u1 < u0)
    return [_point(shape, r, u) for u in (u0, *inside, u1)]


def _spiral() -> list[Point2]:
    """Double spiral of semicircles, entry arm end (x = 2, y = 0) to exit arm end (x = 1, y = 0).

    Both arms leave downwards; the spiral body lies left of them. Passes are one pitch apart and the
    S-bend in the middle has radius 1/2, so the black walls end in round tips one wall wide.
    """
    x = SPIRAL_ARCS[0][0] + SPIRAL_ARCS[0][1]  # the entry arm's end, moved onto the entry corridor
    shift = SPIRAL_ENTRY - x
    steps = math.ceil(math.pi / ARC_STEP)
    pts: list[Point2] = []
    for cx, rho, half in SPIRAL_ARCS:
        a0 = 0.0 if x > cx else math.pi
        for a in np.linspace(a0, math.pi - a0, steps + 1)[1 if pts else 0 :]:
            pts.append((cx + rho * math.cos(a) + shift, -half * rho * math.sin(a)))
        x = 2 * cx - x
    return pts


def centreline(lay: Layout) -> list[Point2]:
    """The path's centreline in pitches around the labyrinth centre, from the entrance to the centre (or exit)."""
    design, shape = lay.design, lay.design.shape
    pts: list[Point2] = [_point(shape, lay.outer, 0.0)]
    for k, (lane, _) in enumerate(design.path):
        r = lay.radius(lane)
        if shape == "circle" and lay.vertical[k]:
            # end the arc square-on to the corridor: a straight run along the axis' normal
            t = lay.turns[k]
            tail = t.pos * math.pi / 2 + t.side * math.asin((lay.offsets[k] + CORRIDOR_TAIL) / r)
            pts += _arc(shape, r, _start(lay, k, r), tail)
            pts.append((_point(shape, r, _param(lay, k, r))[0], pts[-1][1]))
            continue
        pts += _arc(shape, r, _start(lay, k, r), _param(lay, k, r))
    if design.spiral:
        exit_x = SPIRAL_ENTRY - 1
        return [*pts, *_spiral(), (exit_x, math.sqrt(lay.outer**2 - exit_x**2))]
    inner = lay.centre - 0.5
    return [*pts, _point(shape, inner, _param(lay, len(design.path) - 1, inner))]


def white(lay: Layout, path: float) -> BaseGeometry:
    """The white path (and centre) of one labyrinth in pitches; ``path`` is the path width in pitches."""
    strip = LineString(centreline(lay)).buffer(path / 2, cap_style="flat", join_style="mitre")
    if lay.design.spiral:
        return strip
    r = lay.centre - (1.0 - path) / 2
    centre = Point(0.0, 0.0).buffer(r, quad_segs=64) if lay.design.shape == "circle" else box(-r, -r, r, r)
    return strip.union(centre)


def _cells(inner_w: float, inner_h: float, repeat: int) -> tuple[float, float, int]:
    """Cell width, cell height and row count of a grid ``repeat`` cells wide (rows as square as possible)."""
    cell_w = inner_w / repeat
    rows = max(1, round(inner_h / cell_w))
    return cell_w, inner_h / rows, rows


def _auto_repeat(inner_w: float, inner_h: float, radius_mm: float) -> int:
    """Most labyrinths per row whose cells still hold a whole labyrinth of ``radius_mm`` (at least 1)."""
    repeat = 1
    while min(_cells(inner_w, inner_h, repeat + 1)[:2]) >= 2 * radius_mm:
        repeat += 1
    return repeat


def generate(params: LabyrinthParams) -> Pattern:
    radius = fillet_radius(0.0, params.min_gap_mm)
    if params.path_mm < 2 * radius:
        raise ValueError(
            f"path_mm {params.path_mm:g} is not wider than min gap {params.min_gap_mm:g} mm plus the fillet margin;"
            f" use path_mm >= {2 * radius:g}"
        )
    if params.wall_mm < params.min_feature_mm:
        raise ValueError(f"wall_mm {params.wall_mm:g} is below min feature {params.min_feature_mm:g} mm")
    if params.repeat < 0:
        raise ValueError(f"repeat {params.repeat} must be >= 0 (0 = auto)")
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    lay = layout(params.kind)
    base = params.path_mm + params.wall_mm
    extent = lay.outer + 0.5  # labyrinth radius in pitches, with half a pitch of black around it
    repeat = params.repeat or _auto_repeat(x1 - x0, y1 - y0, extent * base)
    cell_w, cell_h, rows = _cells(x1 - x0, y1 - y0, repeat)
    pitch = max(base, min(cell_w, cell_h) / 2 / extent)
    path_mm, wall_mm = params.path_mm * pitch / base, params.wall_mm * pitch / base
    unit = np.array(white(lay, path_mm / pitch).exterior.coords)
    shapes: list[BaseGeometry] = []
    for row in range(rows):
        for col in range(repeat):
            cx, cy = x0 + (col + 0.5) * cell_w, y0 + (row + 0.5) * cell_h
            hx, hy = (cell_w - wall_mm) / 2, (cell_h - wall_mm) / 2
            labyrinth = ShapelyPolygon(unit * pitch + (cx, cy))
            shapes.append(labyrinth.intersection(box(cx - hx, cy - hy, cx + hx, cy + hy)))
    holes = open_holes(shapes, inset_mm=0.0, radius_mm=radius, min_feature_mm=params.min_feature_mm)
    meta: dict[str, object] = {
        "kind": params.kind,
        "path_mm": round(params.path_mm, 4),
        "wall_mm": round(params.wall_mm, 4),
        "repeat": repeat,
        "rows": rows,
        "circuits": lay.design.lanes,
        "pitch_mm": round(pitch, 4),
        "path_effective_mm": round(path_mm, 4),
        "wall_effective_mm": round(wall_mm, 4),
    }
    return hole_pattern(params.width_mm, params.height_mm, params.frame_mm, holes, "labyrinth", meta)
