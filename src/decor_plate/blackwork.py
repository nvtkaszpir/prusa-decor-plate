"""Blackwork: Spanish / Holbein blackwork embroidery filling patterns as a connected line lattice.

Blackwork (Spanish work) is counted-thread embroidery in black silk on linen, worked in double
running (Holbein) stitch: every stitch spans a whole number of fabric threads, so the design lines
run horizontally, vertically or at 45 degrees between the holes of the even-weave grid, and the
filling patterns ("diapers") repeat a small geometric unit over the whole shape; historical fillings
are continuous lattices that the needle can travel in two passes
(https://en.wikipedia.org/wiki/Blackwork, https://cunnan.lochac.sca.org/index.php/Blackwork,
V&A "Embroidery styles: an illustrated guide"
https://www.vam.ac.uk/articles/embroidery-styles-an-illustrated-guide, Mary Gostelow
"Blackwork" (Dover 1998), Elisabeth Geddes & Moyra McNeill "Blackwork Embroidery" (Dover 1976)).

Each ``fill`` is a list of segments with integer end points on the counted grid (one unit =
``grid_mm``, the stitch length over the fabric threads) inside a repeat unit of ``FILLS[fill].period``
units, centred on the motif:

* ``stars_and_crosses``: eight-point stars (a square and a diamond whose tips are stitched over
  2 x 1 threads, merged into one outline) joined tip to tip by short bars, with saltire (X) marks
  running corner to corner between four stars;
* ``interlaced_squares``: large and small square outlines chained diagonally, each small square
  overlapping a corner of four large ones, so every square locks into four neighbours;
* ``diamond_vines``: a diagonal diamond trellis with vertical vine stems through every other
  column of crossings; each stem carries a pair of leaves, and the diamonds between the stems hold
  a small diamond tied in by horizontal tendrils;
* ``octagon_lattice``: the octagon-and-square (truncated square) diaper; every octagon holds a
  small square tied diagonally to the middles of its four chamfers;
* ``stepped_diamonds``: stair-stepped diamonds (stitches only along the threads) meeting tip to
  tip, with concentric rings joined by short axial ties, and a smaller ring in the stepped
  diamond left between four of them;
* ``holbein_border_tile``: a Holbein (double running stitch) border band tiled vertically: rails
  between rows of diamonds that each frame a small tied square, with leaf sprigs rising and
  hanging from the rails between the diamonds.

The fills are generic geometric diapers drawn from the cited descriptions and charts; hooked-cross
(fylfot) fillings that occur in some historical pieces are deliberately not used, and the only
crosses are saltire X marks and connecting ties.

Why the contest rules hold:

* feature width: every segment is buffered to a line of ``line_mm`` >= min feature with round
  caps and joins, anchored on the sheet centre and clipped to the area inside the frame;
* connectivity: every fill is one connected line network when tiled (checked by the tests), so
  clipped to the inner rectangle every piece either reaches the frame or is the whole network;
  any piece that would still be left on its own is joined to the nearest line by a bridge;
* gap width: the white openings between the lines are opened with a disk of radius >=
  min_gap / 2 (``geometry.strokes_to_holes``), and ``grid_mm`` must leave the closest parallel
  lines of the fill at least ``min_gap_mm`` apart (otherwise ``generate`` raises with the
  smallest workable ``grid_mm``);
* repeat: at least one whole unit fits across the inner area in each direction, and it is repeated over all of it.

The geometry is implemented from scratch from the cited descriptions; no code was copied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import Literal, NamedTuple

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

Fill = Literal["stars_and_crosses", "interlaced_squares", "diamond_vines", "octagon_lattice", "stepped_diamonds", "holbein_border_tile"]

CORNER_MM = 0.6
"""Fillet radius of the opening corners (at least half the minimum gap is used)."""

MIN_REPEATS = 1
"""Least number of whole repeat units that must fit across the inner area in each direction."""

QUAD_SEGS = 4
"""Segments per quarter circle of the round line caps and joins."""

Segment = tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True)
class BlackworkParams:
    fill: Fill = "octagon_lattice"  # filling pattern: stars_and_crosses | interlaced_squares | diamond_vines | octagon_lattice | stepped_diamonds | holbein_border_tile
    grid_mm: float = 3.6  # one counted thread unit (stitch length on the grid)
    line_mm: float = 1.5  # width of the black stitch lines
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


class Unit(NamedTuple):
    """One repeat of a fill: ``period`` grid units across (square unit) and its segments in grid units."""

    period: int
    segments: tuple[Segment, ...]


def _path(*points: tuple[int, int], closed: bool = False) -> list[Segment]:
    pts = [*points, points[0]] if closed else list(points)
    return list(zip(pts, pts[1:], strict=False))


def _mirror4(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """A closed outline from its first-quadrant run (from the +x axis side to the +y axis side), mirrored."""
    q1 = points
    q2 = [(-x, y) for x, y in reversed(points)]
    q3 = [(-x, -y) for x, y in points]
    q4 = [(x, -y) for x, y in reversed(points)]
    out: list[tuple[int, int]] = []
    for p in q1 + q2 + q3 + q4:
        if not out or out[-1] != p:
            out.append(p)
    if out[0] == out[-1]:
        out.pop()
    return out


def _stepped_diamond(n: int, cx: int = 0, cy: int = 0) -> list[Segment]:
    """Stair-stepped diamond of radius ``n`` (flat tips two units wide) centred at ``(cx, cy)``."""
    run = [(n, 0), (n, 1)]
    for k in range(n - 1, 0, -1):
        run += [(k, n - k), (k, n - k + 1)]
    run.append((0, n))
    return _path(*[(x + cx, y + cy) for x, y in _mirror4(run)], closed=True)


def _stars_and_crosses() -> Unit:
    star = _mirror4([(4, 0), (2, 1), (2, 2), (1, 2), (0, 4)])  # square corners and diamond tips over 2x1 threads
    segs = _path(*star, closed=True)
    segs += [((4, 0), (6, 0)), ((0, 4), (0, 6))]  # bars from tip to tip
    segs += [((2, 2), (8, 8)), ((8, 2), (2, 8))]  # saltire between four stars
    return Unit(10, tuple(segs))


def _interlaced_squares() -> Unit:
    segs = _path((-3, -3), (3, -3), (3, 3), (-3, 3), closed=True)
    segs += _path((2, 2), (6, 2), (6, 6), (2, 6), closed=True)
    return Unit(8, tuple(segs))


def _diamond_vines() -> Unit:
    segs: list[Segment] = [((-4, -4), (4, 4)), ((-4, 4), (4, -4))]  # diamond trellis
    segs += [((0, -4), (0, 4))]  # vine stem through the crossing
    segs += _path((0, 2), (2, 4), (0, 6)) + _path((0, 2), (-2, 4), (0, 6))  # leaf pair on the stem
    segs += _path((2, 0), (4, 2), (6, 0), (4, -2), closed=True)  # small diamond between stems
    segs += [((0, 0), (2, 0)), ((6, 0), (8, 0))]  # tendrils tying it in
    return Unit(8, tuple(segs))


def _octagon_lattice() -> Unit:
    octagon = _mirror4([(3, 0), (3, 1), (1, 3), (0, 3)])
    segs = _path(*octagon, closed=True)
    segs += _path((1, 1), (-1, 1), (-1, -1), (1, -1), closed=True)  # inner square
    segs += [((1, 1), (2, 2)), ((-1, 1), (-2, 2)), ((-1, -1), (-2, -2)), ((1, -1), (2, -2))]  # ties to the chamfers
    return Unit(6, tuple(segs))


def _stepped_diamonds() -> Unit:
    segs = _stepped_diamond(5) + _stepped_diamond(3) + _stepped_diamond(1)
    segs += [((1, 0), (5, 0)), ((-1, 0), (-5, 0)), ((0, 1), (0, 5)), ((0, -1), (0, -5))]  # ties between rings
    segs += _stepped_diamond(2, 5, 5)  # ring in the stepped diamond between four
    segs += [((5, 1), (5, 3)), ((5, 7), (5, 9)), ((1, 5), (3, 5)), ((7, 5), (9, 5))]
    return Unit(10, tuple(segs))


def _holbein_border_tile() -> Unit:
    segs = _path((4, 0), (0, 4), (-4, 0), (0, -4), closed=True)  # diamond between the rails
    segs += [((-4, 4), (4, 4))]  # rail
    segs += _path((1, 1), (-1, 1), (-1, -1), (1, -1), closed=True)  # tied square
    segs += [((1, 0), (4, 0)), ((-1, 0), (-4, 0)), ((0, 1), (0, 4)), ((0, -1), (0, -4))]
    for s in (1, -1):  # leaf sprigs hanging from / rising off the rails between the diamonds
        segs += [((4, 4 * s), (4, 2 * s))] + _path((3, s), (4, 2 * s), (5, s))
    return Unit(8, tuple(segs))


FILLS: dict[str, Unit] = {
    "stars_and_crosses": _stars_and_crosses(),
    "interlaced_squares": _interlaced_squares(),
    "diamond_vines": _diamond_vines(),
    "octagon_lattice": _octagon_lattice(),
    "stepped_diamonds": _stepped_diamonds(),
    "holbein_border_tile": _holbein_border_tile(),
}


def tiled_segments(fill: str, i_range: range, j_range: range) -> np.ndarray:
    """``(n, 2, 2)`` segment end points in grid units, the unit of ``fill`` repeated over the index ranges."""
    unit = FILLS[fill]
    base = np.array(unit.segments, dtype=float)
    shifts = np.array([(i, j) for i in i_range for j in j_range], dtype=float) * unit.period
    return (base[None, :, :, :] + shifts[:, None, None, :]).reshape(-1, 2, 2)


@cache
def clearance_units(fill: str) -> float:
    """Closest approach, in grid units, of two segments of the tiled fill that do not touch."""
    segs = shapely.linestrings(tiled_segments(fill, range(-1, 2), range(-1, 2)))
    centre = shapely.linestrings(tiled_segments(fill, range(1), range(1)))
    best = math.inf
    for a in centre:
        d = shapely.distance(a, segs)
        d = d[d > 1e-9]
        best = min(best, float(d.min()))
    return best


def _validate(p: BlackworkParams) -> None:
    if p.fill not in FILLS:
        raise ValueError(f"unknown fill {p.fill!r}; use one of {', '.join(FILLS)}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}")
    if p.grid_mm <= 0:
        raise ValueError(f"grid_mm must be > 0, got {p.grid_mm:g}; use e.g. grid_mm=3.6")
    clear = clearance_units(p.fill)
    if p.grid_mm * clear - p.line_mm < p.min_gap_mm:
        need = (p.line_mm + p.min_gap_mm) / clear
        raise ValueError(
            f"grid_mm {p.grid_mm:g} is too small for {p.line_mm:g} mm lines in {p.fill}: its closest lines would leave"
            f" {p.grid_mm * clear - p.line_mm:.2f} mm of white (min_gap {p.min_gap_mm:g} mm); use grid_mm >= {math.ceil(need * 10) / 10:g}"
        )
    x0, y0, x1, y1 = inner_box(p.width_mm, p.height_mm, p.frame_mm).bounds
    span = min(x1 - x0, y1 - y0)
    period = FILLS[p.fill].period
    if MIN_REPEATS * period * p.grid_mm > span:
        raise ValueError(
            f"grid_mm {p.grid_mm:g} makes the {period}-unit repeat of {p.fill} too large to repeat {MIN_REPEATS} times in the"
            f" {x1 - x0:g} x {y1 - y0:g} mm inner area; use grid_mm <= {math.floor(span / (MIN_REPEATS * period) * 100) / 100:g}"
        )


def _index_range(lo: float, hi: float, origin: float, step: float) -> range:
    return range(math.floor((lo - origin) / step) - 1, math.ceil((hi - origin) / step) + 2)


def _joined(black: BaseGeometry, inner: shapely.Polygon, line_mm: float) -> BaseGeometry:
    """Bridge every black piece that reaches neither the frame nor another piece to its nearest neighbour."""
    edge = inner.exterior
    parts = list(getattr(black, "geoms", [black]))
    loose = [g for g in parts if g.distance(edge) > 1e-6]
    if not loose:
        return black
    bridges = []
    for piece in loose:
        rest = shapely.union_all([g for g in parts if g is not piece] + [edge])
        bridges.append(shapely.shortest_line(piece, rest).buffer(line_mm / 2, quad_segs=QUAD_SEGS))
    return shapely.union_all([black, *bridges]).intersection(inner)


def stitches(p: BlackworkParams) -> BaseGeometry:
    """The black line network of ``p.fill`` clipped to the inner area, unit centred on the sheet centre."""
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    cx, cy = p.width_mm / 2, p.height_mm / 2
    step = FILLS[p.fill].period * p.grid_mm
    segs = tiled_segments(p.fill, _index_range(x0, x1, cx, step), _index_range(y0, y1, cy, step)) * p.grid_mm
    segs += (cx, cy)
    lines = shapely.multilinestrings(shapely.linestrings(segs)).intersection(inner.buffer(p.line_mm, join_style="mitre"))
    black = lines.buffer(p.line_mm / 2, quad_segs=QUAD_SEGS).intersection(inner)
    return _joined(black, inner, p.line_mm)


def generate(params: BlackworkParams) -> Pattern:
    """Build the blackwork filling ``params.fill``; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(stitches(p), inner, radius_mm=fillet_radius(CORNER_MM, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    coverage = 1 - sum(shapely.Polygon(h).area for h in holes) / inner.area
    lo, hi = COVERAGE_RANGE
    if not lo <= coverage <= hi:
        hint = "a larger grid_mm or thinner line_mm" if coverage > hi else "a smaller grid_mm or thicker line_mm"
        raise ValueError(f"{p.fill} covers {coverage:.0%} of the inner area, outside {lo:.0%}..{hi:.0%}; use {hint}")
    meta: dict[str, object] = {
        "fill": p.fill,
        "grid_mm": round(p.grid_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "period_mm": round(FILLS[p.fill].period * p.grid_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "blackwork", meta)
