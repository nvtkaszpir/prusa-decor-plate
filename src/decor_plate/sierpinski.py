"""Relatives of the Sierpinski gasket and carpet, cut as depth-limited white holes.

Sources (Larry Riddle, "Classic Iterated Function Systems", Agnes Scott College,
https://larryriddle.agnesscott.org/ifs/fractalIndex.htm):

* Sierpinski Relatives, https://larryriddle.agnesscott.org/ifs/siertri/boxVariation.htm and the
  dihedral group labels https://larryriddle.agnesscott.org/ifs/siertri/dihedral8.htm;
* Sierpinski Carpet Relatives, https://larryriddle.agnesscott.org/ifs/carpet/rotatedivide9.htm
  (after R. Fathauer, https://www.mathartfun.com/fractaldiversions/NineSquareRep.html);
* Right Triangle Divide Nine, https://larryriddle.agnesscott.org/ifs/carpet/divide9.htm
  (after R. Fathauer, https://mathartfun.com/fractaldiversions/NineRightTriRep.html);
* Sierpinski Pedal Triangle, https://larryriddle.agnesscott.org/ifs/siertri/sierpedal.htm
  (X.-M. Zhang, R. Hitt, B. Wang, J. Ding, "Sierpinski pedal triangles", Fractals 16 (2008),
  https://doi.org/10.1142/S0218348X08003958);
* Fat Sierpinski Gasket, https://larryriddle.agnesscott.org/ifs/siertri/sierfat.htm
  (D. Broomhead, J. Montaldi, N. Sidorov, "Golden gaskets: variations on the Sierpinski sieve",
  Nonlinearity 17 (2004), https://doi.org/10.1088/0951-7715/17/4/014);
* Triangle Fractals, https://larryriddle.agnesscott.org/ifs/siertri/triangleVariation.htm with
  https://larryriddle.agnesscott.org/ifs/siertri/dihedral.htm (and, for why the Z3 Sierpinski
  Gasket itself is not used, https://larryriddle.agnesscott.org/ifs/siertri/symmetricZ3hexagon.htm).

Every relative is an iterated function system on a reference tile (unit square, right isosceles
triangle or triangle, y up): one level replaces each kept tile by its kept children (the published
IFS maps, composed so every tile carries its own orientation) and cuts its removed cells.
Implemented from the maps and constructions on those pages; no code was copied.

* ``box_relative_a`` / ``_b`` / ``_c``: the square splits into quadrants, the top-right one (read
  in the tile's own orientation) is removed and the other three are each turned by one of the eight
  symmetries of the square. Riddle's codes 214, 184 and 748 (top-left, bottom-left, bottom-right;
  1 identity, 2-4 quarter turns, 5/6 flips across the horizontal/vertical axis, 7/8 flips across
  the two diagonals): connected relatives with infinitely many holes, a lace, a crystal and a chain.
* ``carpet_relative``: a square standing on a corner splits into nine; Riddle's "flower"
  142-214-xx1 (squares 1-9 bottom to top: quarter turns 1-4 or removed) cuts squares 7 and 8 and
  turns five others. The diamonds tile the sheet on a 45-degree lattice.
* ``divide_nine``: the right isosceles triangle splits into nine similar right triangles (the
  published IFS f1..f9); triangles 2 (bottom middle) and 8 (inverted middle) are removed. Four
  triangles meet hypotenuse-out in every square motif, so neighbouring motifs mirror each other.
* ``pedal``: the 65-50-65 degree acute triangle; its pedal triangle (feet of the altitudes) is
  removed and the three corner triangles, similar to the parent with ratio ``cos`` of their angle,
  recurse.
* ``fat_gasket``: three corner copies scaled by ``lambda = w3 = 0.5437`` (the multinacci root of
  ``x^3 + x^2 + x = 1``) overlap, leaving a central triangle of side ``2 - 3 lambda`` per tile.
  No overlapping sibling covers a tile's central hole, so the cut cells are exactly the uncovered
  part of the finite iterate; from level 5 holes of overlapping branches coincide (w3's "total
  self-similarity") and merge.
* ``triangle_213``: Riddle's triangle fractal 213: the top quarter is removed and the left, middle
  (upside down) and right quarters are turned by 120, 0 and 240 degrees, a mirror-symmetric relative
  using only the rotations of the cyclic group Z3. (Riddle's Z3 Sierpinski Gasket, which composes
  the gasket maps with Z3 about a corner, has the solid hexagon as attractor: its finite stages are
  plain lattices of ordinary gaskets and its overlap density shows a central hexagram, so it is not
  a distinct stencil.)

Triangles lie in rows of alternating up and down tiles, each row the mirror of the one above;
row ends are clipped by the frame. Square motifs (box relatives, divide nine) fill a grid of
``repeat`` columns, diamonds ``repeat`` per row; all motifs are stretched to fit the inner area.

The removed cells are merged where they share an edge, also across motif outlines (all relatives
but ``triangle_213``, whose quarters stay separate cells with a ``line_mm`` border each), so the black
is exactly the kept tiles. Each removed region is inset by half ``line_mm`` with round joins:
regions touching at a point keep a black bridge at least ``line_mm`` wide, and kept corners poking
into a region end in a ``line_mm / 2`` radius instead of a sharp tip. The regions are then opened
with the fillet radius (``open_holes``). Holes are disjoint and simply connected (a removed region
never encloses kept tiles: the chosen relatives are connected), so the black stays one region with
the frame.

A tile is only subdivided while its smallest removed cell still holds a hole after inset and
opening, so ``depth = 0`` gives the deepest printable level everywhere (pedal tiles of different
sizes stop at different levels) and an explicit ``depth`` caps the recursion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import (
    QUAD_SEGS,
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
)
from decor_plate.validate import COVERAGE_RANGE

Relative = Literal[
    "box_relative_a",
    "box_relative_b",
    "box_relative_c",
    "carpet_relative",
    "divide_nine",
    "pedal",
    "fat_gasket",
    "triangle_213",
]
Layout = Literal["square", "diamond", "tetrakis", "rows"]
Point = tuple[float, float]
Poly = tuple[Point, ...]
Affine = tuple[float, float, float, float, float, float]
"""``(a, b, c, d, e, f)`` maps ``(x, y)`` to ``(a x + b y + e, c x + d y + f)``."""

CORNER_MM = 0.6
"""Fillet radius of the hole corners (raised to half ``min_gap_mm`` when that is larger)."""
HOLE_MARGIN_MM = 0.1
"""Extra cell in-diameter beyond border and fillet so the smallest removed cells keep a visible hole."""
SNAP_MM = 1e-6
"""Grid the cells snap to before merging, so edges shared by neighbouring cells match exactly."""
SQRT3 = math.sqrt(3)


@dataclass(frozen=True)
class Rule:
    """One level of a relative in the unit frame of its reference tile."""

    tile: Poly  # reference tile, y up
    children: tuple[Affine, ...]  # maps of the kept children onto parts of the tile
    removed: tuple[Poly, ...]  # cells cut from every subdivided tile
    layout: Layout  # motif arrangement on the sheet
    merge: bool = True  # merge removed cells that share an edge into one region


def _compose(m: Affine, n: Affine) -> Affine:
    """``m`` after ``n``."""
    a, b, c, d, e, f = m
    p, q, r, s, t, u = n
    return (a * p + b * r, a * q + b * s, c * p + d * r, c * q + d * s, a * t + b * u + e, c * t + d * u + f)


def _apply(m: Affine, poly: Poly) -> Poly:
    a, b, c, d, e, f = m
    return tuple((a * x + b * y + e, c * x + d * y + f) for x, y in poly)


def _about(centre: Point, scale: float, linear: tuple[float, float, float, float], origin: Point) -> Affine:
    """Map taking ``origin`` to ``centre`` with linear part ``scale * linear``."""
    a, b, c, d = (scale * v for v in linear)
    return (a, b, c, d, centre[0] - a * origin[0] - b * origin[1], centre[1] - c * origin[0] - d * origin[1])


def _through(src: tuple[Point, Point, Point], dst: tuple[Point, Point, Point]) -> Affine:
    """The affine map taking the three ``src`` points to the three ``dst`` points."""
    (x0, y0), (x1, y1), (x2, y2) = src
    (u0, v0), (u1, v1), (u2, v2) = dst
    det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    a = ((u1 - u0) * (y2 - y0) - (u2 - u0) * (y1 - y0)) / det
    b = ((u2 - u0) * (x1 - x0) - (u1 - u0) * (x2 - x0)) / det
    c = ((v1 - v0) * (y2 - y0) - (v2 - v0) * (y1 - y0)) / det
    d = ((v2 - v0) * (x1 - x0) - (v1 - v0) * (x2 - x0)) / det
    return (a, b, c, d, u0 - a * x0 - b * y0, v0 - c * x0 - d * y0)


def _min_stretch(m: Affine) -> float:
    """Smallest singular value of the linear part: the image of a disk of radius ``r`` holds one of ``r`` times it."""
    a, b, c, d = m[:4]
    total = a * a + b * b + c * c + d * d
    det = a * d - b * c
    return math.sqrt(max(total - math.sqrt(max(total * total - 4 * det * det, 0.0)), 0.0) / 2)


def _inradius(poly: Poly) -> float:
    """Inradius of a triangle or square (``2 * area / perimeter``, exact for tangential polygons)."""
    ring = ShapelyPolygon(poly)
    return 2 * ring.area / ring.length


def _rotation(degrees: float) -> tuple[float, float, float, float]:
    t = math.radians(degrees)
    return (math.cos(t), -math.sin(t), math.sin(t), math.cos(t))


UNIT_SQUARE: Poly = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
SQUARE_SYMMETRIES: dict[str, tuple[float, float, float, float]] = {
    "1": (1, 0, 0, 1),
    "2": (0, -1, 1, 0),
    "3": (-1, 0, 0, -1),
    "4": (0, 1, -1, 0),
    "5": (1, 0, 0, -1),
    "6": (-1, 0, 0, 1),
    "7": (0, 1, 1, 0),
    "8": (0, -1, -1, 0),
}
"""Riddle's labels of the dihedral group of the square (y up)."""


def _box_rule(code: str) -> Rule:
    """Sierpinski relative ``code``: symmetries of the top-left, bottom-left and bottom-right quadrants."""
    centres = ((0.25, 0.75), (0.25, 0.25), (0.75, 0.25))
    children = tuple(_about(q, 0.5, SQUARE_SYMMETRIES[k], (0.5, 0.5)) for q, k in zip(centres, code, strict=True))
    removed = ((0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.5, 1.0))
    return Rule(UNIT_SQUARE, children, (removed,), "square")


NINTHS = ((0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0), (1, 2), (2, 1), (2, 2))
"""``(u, v)`` ninth of Riddle's squares 1-9: ``u`` runs up the diamond's lower-right edge, ``v`` up its lower-left one."""


def _carpet_rule(code: str) -> Rule:
    """Carpet relative ``code`` (nine of ``1234x``: quarter turns or removal of squares 1-9, bottom to top)."""
    children: list[Affine] = []
    removed: list[Poly] = []
    for (i, j), k in zip(NINTHS, code, strict=True):
        if k == "x":
            removed.append(((i / 3, j / 3), ((i + 1) / 3, j / 3), ((i + 1) / 3, (j + 1) / 3), (i / 3, (j + 1) / 3)))
        else:
            centre = ((i + 0.5) / 3, (j + 0.5) / 3)
            children.append(_about(centre, 1 / 3, _rotation(90 * (int(k) - 1)), (0.5, 0.5)))
    return Rule(UNIT_SQUARE, tuple(children), tuple(removed), "diamond")


RIGHT_TRIANGLE: Poly = ((0.0, 0.0), (1.0, 0.0), (0.5, 0.5))
NINE_MAPS: tuple[Affine, ...] = (
    (1 / 3, 0, 0, 1 / 3, 0, 0),
    (1 / 3, 0, 0, 1 / 3, 1 / 3, 0),
    (1 / 3, 0, 0, 1 / 3, 2 / 3, 0),
    (0, -1 / 3, 1 / 3, 0, 1 / 3, 0),
    (0, 1 / 3, -1 / 3, 0, 1 / 3, 1 / 3),
    (0, -1 / 3, 1 / 3, 0, 2 / 3, 0),
    (0, 1 / 3, -1 / 3, 0, 2 / 3, 1 / 3),
    (-1 / 3, 0, 0, -1 / 3, 2 / 3, 1 / 3),
    (1 / 3, 0, 0, 1 / 3, 1 / 3, 1 / 3),
)
"""Riddle's IFS f1..f9 of the right isosceles triangle with hypotenuse (0, 0)-(1, 0)."""


def _divide_nine_rule(removed: frozenset[int]) -> Rule:
    children = tuple(m for k, m in enumerate(NINE_MAPS, 1) if k not in removed)
    cells = tuple(_apply(m, RIGHT_TRIANGLE) for k, m in enumerate(NINE_MAPS, 1) if k in removed)
    return Rule(RIGHT_TRIANGLE, children, cells, "tetrakis")


def _foot(p: Point, a: Point, b: Point) -> Point:
    """Foot of the perpendicular from ``p`` onto line ``a b``."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
    return (a[0] + t * dx, a[1] + t * dy)


def _pedal_rule(apex_deg: float, left_deg: float) -> Rule:
    """Pedal triangle relative of the acute triangle B (0, 0), C (1, 0), apex A with the given angles at A and B."""
    right_deg = 180 - apex_deg - left_deg
    tb, tc = math.tan(math.radians(left_deg)), math.tan(math.radians(right_deg))
    height = tb * tc / (tb + tc)
    b, c, a = (0.0, 0.0), (1.0, 0.0), (height / tb, height)
    a1, b1, c1 = _foot(a, b, c), _foot(b, c, a), _foot(c, a, b)
    # the corner triangles are similar to ABC: B A1 C1 with A1 ~ A, C1 ~ C, and so on round the corners
    children = (_through((b, c, a), (b, c1, a1)), _through((b, c, a), (a1, c, b1)), _through((b, c, a), (c1, b1, a)))
    return Rule((b, c, a), children, ((a1, b1, c1),), "rows")


EQUILATERAL: Poly = ((0.0, 0.0), (1.0, 0.0), (0.5, SQRT3 / 2))
EQUILATERAL_CENTRE: Point = (0.5, SQRT3 / 6)


def _fat_rule(scale: float) -> Rule:
    """Three corner copies scaled by ``scale`` in (1/2, 2/3); the uncovered central triangle is removed."""
    rest = 1 - scale
    corners = ((0.0, 0.0), (rest, 0.0), (rest / 2, rest * SQRT3 / 2))
    children = tuple((scale, 0.0, 0.0, scale, x, y) for x, y in corners)
    # the points whose three barycentric coordinates are all below 1 - scale: an upside-down triangle
    # with corners (rest, rest, 1 - 2 rest) and its cyclic shifts; (b, c) -> (b + c / 2, c sqrt(3) / 2)
    third = 1 - 2 * rest
    hole = tuple((b + c / 2, c * SQRT3 / 2) for b, c in ((rest, third), (rest, rest), (third, rest)))
    return Rule(EQUILATERAL, children, (hole,), "rows")


def _triangle_fractal_rule(code: str) -> Rule:
    """Riddle's triangle fractal ``code`` with Z3 digits only (1, 2, 3 = turns by 0, 120, 240 degrees)
    of the left, middle (upside down) and right quarters; the top quarter is removed.

    The removed quarters stay separate cells: merged, they flood most of the sheet white.
    """
    cx, cy = EQUILATERAL_CENTRE
    centres = ((cx / 2, cy / 2), (cx, cy), (cx / 2 + 0.5, cy / 2))
    signs = (0.5, -0.5, 0.5)
    children = tuple(
        _about(q, s, _rotation(120 * (int(k) - 1)), EQUILATERAL_CENTRE)
        for q, s, k in zip(centres, signs, code, strict=True)
    )
    top = ((0.25, SQRT3 / 4), (0.75, SQRT3 / 4), (0.5, SQRT3 / 2))
    return Rule(EQUILATERAL, children, (top,), "rows", merge=False)


W3 = 0.5436890126920764
"""Multinacci number ``w3``: the positive root of ``x^3 + x^2 + x = 1``."""

RULES: dict[str, Rule] = {
    "box_relative_a": _box_rule("214"),
    "box_relative_b": _box_rule("184"),
    "box_relative_c": _box_rule("748"),
    "carpet_relative": _carpet_rule("142" "214" "xx1"),
    "divide_nine": _divide_nine_rule(frozenset({2, 8})),
    "pedal": _pedal_rule(50, 65),
    "fat_gasket": _fat_rule(W3),
    "triangle_213": _triangle_fractal_rule("213"),
}


@dataclass(frozen=True)
class SierpinskiParams:
    relative: Relative = "box_relative_a"  # box_relative_a/b/c (Sierpinski relatives 214 lace, 184 crystal, 748 chain), carpet_relative (flower on diamonds), divide_nine (right triangle, 2 and 8 cut), pedal (65-50-65 triangle), fat_gasket (lambda = w3), triangle_213 (triangle fractal 213, Z3-turned quarters)
    depth: int = 0  # recursion levels; 0 = deepest level whose smallest holes stay printable
    repeat: int = 2  # motifs per row; the motif grid is fitted to cover the inner area
    line_mm: float = 1.8  # black border kept around every removed cell
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _grid(p: SierpinskiParams, natural: float) -> tuple[float, float, int]:
    """``(motif width, row height, rows)``: ``repeat`` columns, rows ``natural`` times as tall, stretched to fit."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    motif_w = (x1 - x0) / p.repeat
    rows = max(1, round((y1 - y0) / (natural * motif_w)))
    return motif_w, (y1 - y0) / rows, rows


def _square_motifs(p: SierpinskiParams) -> list[Affine]:
    """Unit square onto each grid cell, y flipped so the tile reads upright."""
    x0, y0, _, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    w, h, rows = _grid(p, 1.0)
    return [(w, 0.0, 0.0, -h, x0 + i * w, y0 + (j + 1) * h) for j in range(rows) for i in range(p.repeat)]


def _tetrakis_motifs(p: SierpinskiParams) -> list[Affine]:
    """Four right triangles per grid cell, hypotenuses on its edges and right angles at its centre."""
    turn = (0.0, -1.0, 1.0, 0.0, 1.0, 0.0)  # quarter turn of the unit square about its centre
    motifs: list[Affine] = []
    for square in _square_motifs(p):
        m = square
        for _ in range(4):
            motifs.append(m)
            m = _compose(m, turn)
    return motifs


def _diamond_motifs(p: SierpinskiParams) -> list[Affine]:
    """Unit square onto diamonds (squares on a corner): ``repeat`` whole ones per row plus the offset rows."""
    x0, y0, _, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    w, h, rows = _grid(p, 1.0)
    a, b = w / 2, h / 2
    centres = [(x0 + (i + 0.5) * w, y0 + (j + 0.5) * h) for j in range(rows) for i in range(p.repeat)]
    centres += [(x0 + i * w, y0 + j * h) for j in range(rows + 1) for i in range(p.repeat + 1)]
    # (0, 0) -> bottom corner, (1, 0) -> right corner, (0, 1) -> left corner
    return [(a, -a, -b, -b, cx, cy + b) for cx, cy in centres]


def _triangle_motifs(p: SierpinskiParams, tile: Poly) -> list[Affine]:
    """Rows of the tile (base on the row line) and its half-turned copy, each row the mirror of the one above."""
    x0, y0, _, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    ax, ay = tile[2]
    w, h, rows = _grid(p, ay)
    corners = (tile[0], tile[1], tile[2])
    motifs: list[Affine] = []
    for j in range(rows):
        top, bottom = y0 + j * h, y0 + (j + 1) * h
        base, tip = (top, bottom) if j % 2 else (bottom, top)
        for i in range(-2, p.repeat + 2):
            left = x0 + i * w
            motifs.append(_through(corners, ((left, base), (left + w, base), (left + ax * w, tip))))
            motifs.append(_through(corners, ((left + w + ax * w, tip), (left + ax * w, tip), (left + w, base))))
    return motifs


def _motifs(p: SierpinskiParams, rule: Rule) -> list[Affine]:
    if rule.layout == "square":
        return _square_motifs(p)
    if rule.layout == "tetrakis":
        return _tetrakis_motifs(p)
    if rule.layout == "diamond":
        return _diamond_motifs(p)
    return _triangle_motifs(p, rule.tile)


def _required_inradius(p: SierpinskiParams) -> float:
    """Smallest removed-cell inradius that still holds a hole after the inset and the opening."""
    return p.line_mm / 2 + fillet_radius(CORNER_MM, p.min_gap_mm) + HOLE_MARGIN_MM / 2


def _overlaps(poly: Poly, bounds: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = bounds
    xs, ys = [x for x, _ in poly], [y for _, y in poly]
    return min(xs) < x1 and max(xs) > x0 and min(ys) < y1 and max(ys) > y0


def _cells(p: SierpinskiParams, rule: Rule, cap: int) -> tuple[list[Poly], int]:
    """Removed cells in sheet mm down to level ``cap`` (0 = no cap) and the deepest level cut.

    A tile is subdivided only while its smallest removed cell keeps the required inradius; tiles
    wholly outside the inner area are dropped.
    """
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    smallest = min(_inradius(cell) for cell in rule.removed)
    required = _required_inradius(p)
    cells: list[Poly] = []
    reached = 0
    for motif in _motifs(p, rule):
        level: list[Affine] = [motif]
        for depth in range(1, cap + 1 if cap else 1 << 30):
            level = [
                m for m in level if _min_stretch(m) * smallest >= required and _overlaps(_apply(m, rule.tile), bounds)
            ]
            if not level:
                break
            cells.extend(_apply(m, cell) for m in level for cell in rule.removed)
            reached = max(reached, depth)
            level = [_compose(m, child) for m in level for child in rule.children]
    return cells, reached


def _validate(p: SierpinskiParams) -> None:
    if p.relative not in RULES:
        raise ValueError(f"unknown relative {p.relative!r}; use one of {', '.join(RULES)}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.repeat < 1:
        raise ValueError(f"repeat must be >= 1, got {p.repeat}")
    if p.depth < 0:
        raise ValueError(f"depth must be >= 0 (0 = deepest printable), got {p.depth}")
    x0, _, x1, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if (x1 - x0) / p.repeat < 2 * _required_inradius(p):
        raise ValueError(
            f"repeat {p.repeat} makes the motifs narrower than one printable hole; use repeat <= "
            f"{max(1, math.floor((x1 - x0) / (2 * _required_inradius(p))))}"
        )


def _regions(cells: list[Poly], inner: ShapelyPolygon, line_mm: float) -> list[ShapelyPolygon]:
    """The removed area inside the frame as edge-connected regions, each inset by half the line.

    Cells sharing an edge merge, so the black is exactly the kept tiles plus the border. The inset
    has round joins: kept corners poking into a region (60 or 45 degree tips) end in a ``line_mm / 2``
    radius instead of a sharp point.
    """
    snapped = shapely.set_precision([ShapelyPolygon(cell) for cell in cells], SNAP_MM)
    removed = shapely.get_parts(shapely.union_all(snapped).intersection(inner))
    inset = shapely.buffer([g for g in removed if isinstance(g, ShapelyPolygon)], -line_mm / 2, quad_segs=QUAD_SEGS)
    return [part for part in shapely.get_parts(inset) if isinstance(part, ShapelyPolygon) and not part.is_empty]


def generate(params: SierpinskiParams) -> Pattern:
    """Build the relative's pattern; raises ``ValueError`` if the minimum feature/gap or coverage rules cannot be met."""
    p = params
    _validate(p)
    rule = RULES[p.relative]
    cells, reached = _cells(p, rule, p.depth)
    if reached == 0:
        raise ValueError(
            f"repeat {p.repeat} makes the {p.relative} motifs too small for one level with line {p.line_mm:g} mm"
            f" and min_gap {p.min_gap_mm:g} mm; use a smaller repeat"
        )
    if p.depth > reached:
        raise ValueError(
            f"depth {p.depth} is too deep: the smallest {p.relative} holes would close up below min_gap"
            f" {p.min_gap_mm:g} mm; use depth <= {reached}"
        )
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    radius = fillet_radius(CORNER_MM, p.min_gap_mm)
    if rule.merge:
        regions = _regions(cells, inner, p.line_mm)
        holes = open_holes(regions, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    else:
        clipped = [c for c in shapely.intersection([ShapelyPolygon(cell) for cell in cells], inner) if not c.is_empty]
        holes = cells_to_holes(clipped, line_mm=p.line_mm, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    cut = shapely.area([ShapelyPolygon(h) for h in holes]).sum() / inner.area
    min_cut, max_cut = 1 - COVERAGE_RANGE[1], 1 - COVERAGE_RANGE[0]
    if cut < min_cut:
        raise ValueError(
            f"the {p.relative} holes cut only {cut:.1%} of the inner area (at least {min_cut:.0%} needed);"
            f" use a smaller repeat or a thinner line"
        )
    if cut > max_cut:
        raise ValueError(
            f"the {p.relative} holes cut {cut:.1%} of the inner area (at most {max_cut:.0%} allowed);"
            f" use a smaller depth or a thicker line"
        )
    meta: dict[str, object] = {
        "relative": p.relative,
        "depth": reached,
        "repeat": p.repeat,
        "line_mm": round(p.line_mm, 4),
        "cells": len(cells),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "sierpinski", meta)
