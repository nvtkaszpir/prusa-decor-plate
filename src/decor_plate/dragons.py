"""Dragon-family fractal tiles: self-similar tiles whose boundaries are dragon curves, cut as rounded holes.

``dragon`` picks the fractal (Larry Riddle, Classic Iterated Function Systems,
https://larryriddle.agnesscott.org/ifs/fractalIndex.htm; C. Davis and D. E. Knuth, "Number
representations and dragon curves", J. Recreational Math. 3, 1970):

* ``twindragon`` - two Heighway dragons placed back to back on one segment, the second turned by
  180 degrees about its midpoint (https://larryriddle.agnesscott.org/ifs/heighway/twindragon.htm).
  Copies translated by the lattice spanned by the segment and its quarter turn tile the plane.
* ``terdragon`` - the terdragon (https://larryriddle.agnesscott.org/ifs/heighway/terdragon.htm):
  every segment becomes a Z of three segments scaled by ``1 / sqrt(3)``, the first turned 30 degrees
  to the left. One terdragon sits on every edge of a triangular lattice, so copies in three
  directions 120 degrees apart tile the plane.
* ``fudgeflake`` - the three terdragons on the sides of one triangle form a fudgeflake
  (https://larryriddle.agnesscott.org/ifs/heighway/fudgeflake.htm); fudgeflakes tile the plane by
  translation, one per triangle of one orientation.
* ``golden`` - the Z2 golden dragon (https://larryriddle.agnesscott.org/ifs/heighway/Z2golden.htm,
  after https://larryriddle.agnesscott.org/ifs/heighway/goldenDragon.htm; M. Field and
  M. Golubitsky, "Symmetry in Chaos", chapter 7): the golden dragon IFS with scales
  ``r = (1 / phi) ** (1 / phi)`` and ``r ** 2`` plus its turn by 180 degrees, an S-shaped blob with
  half-turn symmetry. It does not tile, so the blobs are packed on the densest lattice found that
  keeps neighbours ``line_mm`` apart; their hooks interlock.
* ``levy_tapestry`` - Lauwerier's Levy tapestry, inside version
  (https://larryriddle.agnesscott.org/ifs/levy/tapestryInside.htm; H. Lauwerier, "Fractals:
  Endlessly Repeated Geometric Figures", 1991, pp. 45-48): Levy C curves (``F -> +F--F+``, 45 degrees)
  on the four sides of a square, all folding inwards. The curves overlap themselves, so they are
  drawn as black lines; the faces between them are the holes. Copies sit edge to edge on a square
  lattice whose period is the extent of one tapestry, their outermost straight edges coinciding.
* ``gosper_islands`` - Gosper islands, the boundary of the flowsnake
  (https://larryriddle.agnesscott.org/ifs/ksnow/flowsnake.htm; M. Gardner, "Mathematical Games",
  Scientific American, December 1976): start with a regular hexagon and replace every edge by three
  edges scaled by ``1 / sqrt(7)``, the middle one turned 60 degrees (a Koch-like zigzag that is
  point-symmetric about the edge's midpoint, so neighbours sharing an edge build the same zigzag).
  Islands translated by the hexagon tiling's lattice tile the plane exactly at every depth.
* ``gosper_clusters`` - the same islands, and seven of them (one plus its six neighbours) form an
  island one depth larger, turned by ``atan(sqrt(3) / 5)``; every cluster outline is drawn
  ``CLUSTER_LINE`` times as wide as the lines between the small islands.
* ``twindragon_boundary`` - the twindragon tiling drawn as an outline network
  (https://larryriddle.agnesscott.org/ifs/heighway/twindragonBoundary.htm): black strokes of
  ``line_mm`` along the boundary of every twindragon and along the seam between its two Heighway
  dragons, so each half dragon is its own hole.

Four Heighway dragons around a point also tile the plane (Davis and Knuth), as do Riddle's Z2
Heighway dragons; both arrangements turn four dragon arms the same way about a point, a pinwheel
that can read as a hooked cross, so they are left out. Levy dragon tiles are approximated by
triangles that only touch at corners, so their outlines degenerate to the square grid.

Gosper islands use the same exact Eisenstein arithmetic: the hexagon's side is ``(3 + omega) ** depth``
and every fold divides by ``3 + omega`` exactly (multiplying by ``(2 - omega) / 7``).

Exact finite tilings (twindragon, terdragon, fudgeflake): after ``depth`` folds every dragon curve
runs along the edges of a fine lattice (square for the Heighway dragon, triangular for the
terdragon), and each fine edge belongs to exactly one curve of the tiling. Every edge owns the cell
spanned by its endpoints and the centres of its two adjacent lattice faces (a square standing on its
diagonal, or a 60 degree rhombus); these cells tile the plane, so the unions of the cells of each
tile's curves tile it too - the polygonal approximation of the fractal tiling at that depth. The
arithmetic runs on exact Gaussian / Eisenstein integers. Tiles, scaled so one has area
``tile_mm ** 2``, are clipped to the inner rectangle and become holes via ``cells_to_holes``
(inset by ``line_mm / 2``, opened with a disk of radius >= min_gap / 2).

The golden dragon is approximated by the union of the IFS images of its convex hull, refined until
each piece is at most ``r ** depth`` of the whole (``tile_mm ** 2`` is the area at a fixed reference
depth, so depth does not change the motif size). The union is closed with a disk of min_feature / 2
plus a margin (so no black notch is too thin); the densest lattice keeping the copies ``line_mm``
apart is searched by correlating rasters (FFT) over pairs of free translations next to the forbidden
region, smallest cell first, and confirmed exactly on the polygons. The copies are clipped and
opened with the fillet radius. The Levy lines are buffered to ``line_mm`` and the faces opened with
the fillet radius.

``depth = 0`` picks the deepest level whose smallest cell (fine-lattice cell, golden piece, Levy grid
step) is still ``line_mm`` plus a min_gap-wide hole plus a margin across, so the boundary detail of
every hole is cut, not smoothed away; an explicit finer depth raises ``ValueError``, as do tiles so
large or small that the material fraction leaves ``COVERAGE_RANGE``. Holes are disjoint, simply
connected, at least min_gap wide and >= min_feature apart, so the material is one region with the
frame.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np
import shapely
from scipy.signal import fftconvolve
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import (
    cells_to_holes,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    open_holes,
    strokes_to_holes,
)
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern, Polygon
from decor_plate.validate import COVERAGE_RANGE

Dragon = Literal[
    "twindragon",
    "terdragon",
    "fudgeflake",
    "golden",
    "levy_tapestry",
    "gosper_islands",
    "gosper_clusters",
    "twindragon_boundary",
]
Bounds = tuple[float, float, float, float]

HR3 = math.sqrt(3) / 2
PHI = (1 + math.sqrt(5)) / 2

DETAIL_MARGIN_MM = 0.3
"""Extra smallest-cell width beyond the border line and a min_gap-wide hole for an automatic depth."""

COVERAGE_MARGIN = 0.005
"""Material fraction kept inside ``COVERAGE_RANGE`` by this much, covering rasterisation differences."""

MIN_DEPTH = 2
"""Shallowest depth that still shows a dragon rather than a few lattice cells."""

MIN_GOSPER_DEPTH = 1
"""Shallowest Gosper depth: one fold already turns the hexagon into an island with zigzag edges."""

MAX_DEPTH: dict[str, int] = {
    "twindragon": 12,
    "terdragon": 8,
    "fudgeflake": 7,
    "golden": 12,
    "levy_tapestry": 12,
    "gosper_islands": 5,
    "gosper_clusters": 5,
    "twindragon_boundary": 12,
}
"""Deepest depth tried, bounding the work for huge tiles."""

GOLDEN_R = (1 / PHI) ** (1 / PHI)
"""Golden dragon scale: the two IFS maps shrink by ``r`` and ``r ** 2`` (``r ** phi + r ** (2 phi) = 1``)."""

GOLDEN_HULL_SCALE = 0.01
"""IFS pieces are refined down to this scale to find the golden dragon's convex hull."""

GOLDEN_AREA_DEPTH = 8
"""Depth whose golden dragon area sets the scale (``tile_mm ** 2``), so the motif size does not depend on depth."""

PACK_PX = 160
"""Raster resolution (pixels across the golden motif) of the lattice packing search."""

PACK_MARGIN_PX = 3.0
"""Extra spacing (pixels) covering the raster error of the packing search; checked exactly afterwards."""

PACK_REACH = 3
"""Lattice combinations ``i v1 + j v2`` with ``|i|, |j| <= PACK_REACH`` screened per candidate basis."""

PACK_CHUNK = 20000
"""Candidate bases screened per vectorised batch."""

CLUSTER_LINE = 2.0
"""Width of a gosper_clusters cluster outline, in multiples of ``line_mm``."""


@dataclass(frozen=True)
class DragonsParams:
    dragon: Dragon = "twindragon"  # twindragon | terdragon | fudgeflake (3 terdragons) | golden (Z2 golden dragon blobs) | levy_tapestry (Levy C curve lines) | gosper_islands (flowsnake islands) | gosper_clusters (islands grouped in sevens) | twindragon_boundary (outlines of every Heighway half)
    tile_mm: float = 30.0  # tile size: side of the square with the same area as one tile (levy_tapestry: side of the tapestry's starting square; gosper_clusters: one small island)
    line_mm: float = 1.8  # width of the black border between neighbouring tiles (levy_tapestry: width of the curve lines)
    depth: int = 0  # dragon fold depth; 0 = deepest whose smallest boundary cell keeps every width >= the minimum
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


# --- exact lattice arithmetic ---------------------------------------------------------------------
#
# A lattice point is an integer pair (a, b) = a + b * u with u = i (Gaussian integers, square lattice)
# or u = omega = exp(2 pi i / 3) (Eisenstein integers, triangular lattice).

UNIT = {"gauss": complex(0, 1), "eisenstein": complex(-0.5, HR3)}


def _mul(x: np.ndarray, y: np.ndarray, ring: str) -> np.ndarray:
    """Product of lattice points ``x * y`` (broadcast over leading axes)."""
    a, b, c, d = x[..., 0], x[..., 1], y[..., 0], y[..., 1]
    if ring == "gauss":  # i^2 = -1
        return np.stack([a * c - b * d, a * d + b * c], axis=-1)
    return np.stack([a * c - b * d, a * d + b * c - b * d], axis=-1)  # omega^2 = -1 - omega


def _power(x: tuple[int, int], n: int, ring: str) -> np.ndarray:
    result = np.array([1, 0])
    for _ in range(n):
        result = _mul(result, np.array(x), ring)
    return result


def _complex(points: np.ndarray, ring: str) -> np.ndarray:
    return points[..., 0] + points[..., 1] * UNIT[ring]


# Folding rules: every segment a -> b gains the points a + (b - a) * f / den for the factors f of its
# parity class (segments alternate through the classes).
HEIGHWAY = ("gauss", 2, (((1, 1),), ((1, -1),)))  # corner (1 + i) / 2 to the left, then (1 - i) / 2 to the right
LEVY = ("gauss", 2, (((1, 1),),))  # corner (1 + i) / 2, always to the left
TERDRAGON = ("eisenstein", 3, (((2, 1), (1, -1)),))  # Z corners 1 / (1 - omega) and 1 / (1 - omega^2)
Rule = tuple[str, int, tuple[tuple[tuple[int, int], ...], ...]]


def fold(points: np.ndarray, rule: Rule) -> np.ndarray:
    """One fold of the polyline ``points`` (``(n, 2)`` lattice points) by ``rule``.

    The curves start from a segment that is a power of the fold's denominator factor ``1 + i`` or
    ``1 - omega``, so every division is exact and the vertices stay on the lattice.
    """
    ring, den, classes = rule
    a, v = points[:-1], np.diff(points, axis=0)
    inserted = []
    for k in range(len(classes[0])):
        factors = np.array([classes[j % len(classes)][k] for j in range(len(v))])
        inserted.append(a + _mul(v, factors, ring) // den)
    stride = len(inserted) + 1
    result = np.empty(((len(points) - 1) * stride + 1, 2), dtype=np.int64)
    result[:-1:stride] = a
    for k, p in enumerate(inserted, start=1):
        result[k:-1:stride] = p
    result[-1] = points[-1]
    return result


def curve(rule: Rule, start: np.ndarray, end: np.ndarray, depth: int) -> np.ndarray:
    """The dragon curve from ``start`` to ``end`` after ``depth`` folds (vertices on the fine lattice)."""
    points = np.array([start, end], dtype=np.int64)
    for _ in range(depth):
        points = fold(points, rule)
    return points


def edge_cells(points: np.ndarray, ring: str) -> np.ndarray:
    """``(n, 4, 2)`` integer quads (coordinates scaled by 2 or 3) of the cells owned by the curve's edges.

    A cell is spanned by the edge's endpoints and the centres of the two lattice faces beside it.
    """
    u, v = points[:-1], points[1:]
    e = v - u
    if ring == "gauss":
        side = _mul(e, np.array([0, 1]), ring)  # e turned by 90 degrees
        return np.stack([2 * u, u + v + side, 2 * v, u + v - side], axis=1)
    left = u + _mul(e, np.array([1, 1]), ring)  # third corner of the triangle left of the edge (e * exp(i pi / 3))
    right = u + _mul(e, np.array([0, -1]), ring)  # ... right of the edge (e * exp(-i pi / 3))
    return np.stack([3 * u, u + v + left, 3 * v, u + v + right], axis=1)


CELL_SCALE = {"gauss": 2, "eisenstein": 3}


@dataclass(frozen=True)
class Tiling:
    """Prototiles (each a list of curves) repeated by the lattice ``periods``, all in fine-lattice points."""

    ring: str
    segment: np.ndarray  # the unfolded segment: the curves' big edge as a fine-lattice vector
    prototiles: tuple[tuple[np.ndarray, ...], ...]
    periods: tuple[np.ndarray, np.ndarray]


def tiling(dragon: str, depth: int) -> Tiling:
    """The exact depth-``depth`` dragon tiling of ``dragon`` (twindragon, terdragon or fudgeflake)."""
    origin = np.array([0, 0])
    if dragon == "twindragon":
        big = _power((1, 1), depth, "gauss")  # (1 + i)^depth
        twin = (curve(HEIGHWAY, origin, big, depth), curve(HEIGHWAY, big, origin, depth))
        return Tiling("gauss", big, (twin,), (big, _mul(big, np.array([0, 1]), "gauss")))
    big = _power((1, -1), depth, "eisenstein")  # (1 - omega)^depth
    turned = _mul(big, np.array([0, 1]), "eisenstein")  # big * omega
    corners = (origin, big, big + turned)  # an upward triangle, counter-clockwise
    sides = tuple(curve(TERDRAGON, corners[k], corners[(k + 1) % 3], depth) for k in range(3))
    prototiles = tuple((side,) for side in sides) if dragon == "terdragon" else (sides,)
    return Tiling("eisenstein", big, prototiles, (big, turned))


@cache
def prototile_shapes(dragon: str, depth: int) -> tuple[tuple[ShapelyPolygon, ...], Tiling]:
    """The prototiles' cell unions in scaled integer coordinates (exact) and the tiling."""
    t = tiling(dragon, depth)
    shapes = tuple(
        shapely.union_all(shapely.polygons(np.concatenate([edge_cells(c, t.ring) for c in proto]).astype(float)))
        for proto in t.prototiles
    )
    return shapes, t


def _lattice_map(ring: str, segment: np.ndarray, unit_mm: float) -> np.ndarray:
    """2x2 matrix taking fine-lattice integer pairs to sheet mm (y down), the big segment horizontal."""
    turn = complex(np.conj(_complex(segment.astype(float), ring)))
    turn /= abs(turn)
    first, second = turn, turn * UNIT[ring]
    return unit_mm * np.array([[first.real, second.real], [-first.imag, -second.imag]])


def _placements(periods_mm: np.ndarray, extent: Bounds, bounds: Bounds) -> list[np.ndarray]:
    """Lattice translations (mm) that move a shape with bounding box ``extent`` onto ``bounds``."""
    x0, y0, x1, y1 = bounds
    ex0, ey0, ex1, ey1 = extent
    corners = np.array([(x, y) for x in (x0 - ex1, x1 - ex0) for y in (y0 - ey1, y1 - ey0)])
    coefficients = np.linalg.solve(periods_mm, corners.T)
    (p0, q0), (p1, q1) = np.floor(coefficients.min(axis=1)).astype(int), np.ceil(coefficients.max(axis=1)).astype(int)
    shifts = []
    for p in range(p0, p1 + 1):
        for q in range(q0, q1 + 1):
            dx, dy = periods_mm @ (p, q)
            if ex1 + dx >= x0 and ex0 + dx <= x1 and ey1 + dy >= y0 and ey0 + dy <= y1:
                shifts.append(np.array([dx, dy]))
    return shifts


def tiles(dragon: str, tile_mm: float, depth: int, bounds: Bounds, *, halves: bool = False) -> list[ShapelyPolygon]:
    """The tiles (mm) of an exact dragon tiling that meet ``bounds``, one tile's centroid at the bounds' centre.

    ``halves`` returns every curve's own cell union instead (the two Heighway dragons of a twindragon).
    """
    shapes, t = prototile_shapes(dragon, depth)
    scale = CELL_SCALE[t.ring]
    # Area of one tile in fine-lattice units: integer-pair area / scale^2 times the lattice basis determinant.
    area = shapes[0].area / scale**2 * abs(np.linalg.det(_lattice_map(t.ring, t.segment, 1.0)))
    linear = _lattice_map(t.ring, t.segment, tile_mm / math.sqrt(area))
    matrix = [*(linear / scale).ravel(), 0.0, 0.0]
    placed = [affinity.affine_transform(s, matrix) for s in shapes]
    centre = np.array([(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2])
    shift = centre - np.array(placed[0].centroid.coords[0])
    placed = [affinity.translate(s, *shift) for s in placed]
    periods_mm = linear @ np.column_stack(t.periods)
    result = []
    for k, shape in enumerate(placed):
        pieces = [shape]
        if halves:
            pieces = [
                affinity.translate(affinity.affine_transform(piece, matrix), *shift) for piece in curve_shapes(dragon, depth)[k]
            ]
        for dx, dy in _placements(periods_mm, shape.bounds, bounds):
            result.extend(affinity.translate(piece, dx, dy) for piece in pieces)
    return result


@cache
def curve_shapes(dragon: str, depth: int) -> tuple[tuple[ShapelyPolygon, ...], ...]:
    """Every prototile's curves' own cell unions, in the scaled integer coordinates of ``prototile_shapes``."""
    t = prototile_shapes(dragon, depth)[1]
    return tuple(
        tuple(shapely.union_all(shapely.polygons(edge_cells(c, t.ring).astype(float))) for c in proto)
        for proto in t.prototiles
    )


# --- Gosper islands --------------------------------------------------------------------------------

GOSPER_SIDE = (3, 1)
"""``3 + omega``: one hexagon side after a fold is three unit edges summing to it (norm 7)."""

GOSPER_INVERSE = (2, -1)
"""``(2 - omega) / 7 = 1 / (3 + omega)``: the first new edge of a folded segment, before the division by 7."""

SIXTH_TURN = (1, 1)
"""``1 + omega = exp(i pi / 3)``, the turn of the zigzag's middle edge and between hexagon sides."""


def gosper_fold(points: np.ndarray) -> np.ndarray:
    """One fold of a closed or open Eisenstein polyline: each edge ``a -> b`` becomes ``s, s * exp(i pi / 3), s``."""
    a, v = points[:-1], np.diff(points, axis=0)
    step = _mul(v, np.array(GOSPER_INVERSE), "eisenstein") // 7  # exact: v is a multiple of 3 + omega
    first = a + step
    result = np.empty(((len(points) - 1) * 3 + 1, 2), dtype=np.int64)
    result[:-1:3] = a
    result[1:-1:3] = first
    result[2:-1:3] = first + _mul(step, np.array(SIXTH_TURN), "eisenstein")
    result[-1] = points[-1]
    return result


def gosper_side(depth: int) -> np.ndarray:
    """The unfolded hexagon's side ``(3 + omega) ** depth`` (an Eisenstein integer)."""
    return _power(GOSPER_SIDE, depth, "eisenstein")


def gosper_periods(depth: int) -> tuple[np.ndarray, np.ndarray]:
    """Lattice of the island centres: the hexagon tiling's translations ``side * (2 + omega)`` and its sixth turn."""
    period = _mul(gosper_side(depth), np.array([2, 1]), "eisenstein")
    return period, _mul(period, np.array(SIXTH_TURN), "eisenstein")


@cache
def gosper_ring(depth: int) -> np.ndarray:
    """Closed vertex ring (Eisenstein integers, unit edges) of the depth-``depth`` island centred at the origin."""
    corners = [gosper_side(depth)]
    for _ in range(5):
        corners.append(_mul(corners[-1], np.array(SIXTH_TURN), "eisenstein"))
    ring = np.array([*corners, corners[0]], dtype=np.int64)
    for _ in range(depth):
        ring = gosper_fold(ring)
    return ring


def gosper_unit_mm(tile_mm: float, depth: int) -> float:
    """Length of one boundary edge when an island (the area of its hexagon) has area ``tile_mm ** 2``."""
    return tile_mm / math.sqrt(3 * math.sqrt(3) / 2 * 7**depth)


def gosper_shapes(tile_mm: float, depth: int, bounds: Bounds, *, cluster: bool = False) -> list[ShapelyPolygon]:
    """Gosper islands (mm) meeting ``bounds``, one centred; ``cluster`` gives the seven-island clusters instead.

    Both share the small islands' unit lattice and centre, the period of the small islands horizontal.
    """
    linear = _lattice_map("eisenstein", gosper_periods(depth)[0], gosper_unit_mm(tile_mm, depth))
    level = depth + cluster
    shape = ShapelyPolygon(gosper_ring(level) @ linear.T)
    centre = ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
    shape = affinity.translate(shape, *centre)
    periods_mm = linear @ np.column_stack(gosper_periods(level))
    return [affinity.translate(shape, dx, dy) for dx, dy in _placements(periods_mm, shape.bounds, bounds)]


def outline_strokes(shapes: list[ShapelyPolygon], line_mm: float) -> shapely.Geometry:
    """The shapes' boundaries buffered to ``line_mm`` (shared edges are drawn once)."""
    return shapely.union_all(shapely.buffer(shapely.boundary(np.array(shapes)), line_mm / 2, join_style="mitre"))


# --- golden dragon ---------------------------------------------------------------------------------


def golden_maps() -> list[tuple[complex, complex]]:
    """The Z2 golden dragon IFS as ``z -> a z + b`` (Riddle's h1, h3, h4; h2 has the same image as h1)."""
    angle_a = math.acos((1 + GOLDEN_R**2 - GOLDEN_R**4) / (2 * GOLDEN_R))
    angle_b = math.acos((1 + GOLDEN_R**4 - GOLDEN_R**2) / (2 * GOLDEN_R**2))
    first = GOLDEN_R * cmath.exp(1j * angle_a)
    second = GOLDEN_R**2 * cmath.exp(1j * (math.pi - angle_b))
    return [(first, 0j), (second, 1 + 0j), (-second, -1 + 0j)]


def _golden_pieces(scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Compositions of the IFS maps refined until each scale is <= ``scale``: arrays of ``a`` and ``b``."""
    maps = golden_maps()
    a_maps = np.array([a for a, _ in maps])
    b_maps = np.array([b for _, b in maps])
    done_a, done_b = [], []
    a, b = np.array([1 + 0j]), np.array([0j])
    while a.size:
        small = np.abs(a) <= scale * (1 + 1e-9)
        done_a.append(a[small])
        done_b.append(b[small])
        a, b = a[~small], b[~small]
        a, b = (a[:, None] * a_maps).ravel(), (a[:, None] * b_maps + b[:, None]).ravel()
    return np.concatenate(done_a), np.concatenate(done_b)


@cache
def golden_hull() -> ShapelyPolygon:
    """Convex hull of the Z2 golden dragon (from the IFS images of the maps' fixed points)."""
    maps = golden_maps()
    fixed = np.array([b / (1 - a) for a, b in maps])
    a, b = _golden_pieces(GOLDEN_HULL_SCALE)
    points = (a[:, None] * fixed + b[:, None]).ravel()
    return shapely.MultiPoint(np.column_stack([points.real, points.imag])).convex_hull


def _hull_width(hull: ShapelyPolygon) -> float:
    rectangle = np.asarray(shapely.minimum_rotated_rectangle(hull).exterior.coords)
    return float(np.hypot(*np.diff(rectangle[:3], axis=0).T).min())


@cache
def golden_motif(depth: int) -> ShapelyPolygon:
    """Depth-``depth`` golden dragon (unit IFS coordinates): union of the hull's images at scale <= ``r ** depth``."""
    hull = golden_hull()
    ring = np.asarray(hull.exterior.coords)
    z = ring[:, 0] + 1j * ring[:, 1]
    a, b = _golden_pieces(GOLDEN_R**depth)
    images = a[:, None] * z + b[:, None]
    union = shapely.union_all(shapely.polygons(np.stack([images.real, images.imag], axis=-1)))
    largest = max(getattr(union, "geoms", [union]), key=lambda g: g.area)
    return ShapelyPolygon(largest.exterior)


def _golden_unit_mm(tile_mm: float) -> float:
    return tile_mm / math.sqrt(golden_motif(GOLDEN_AREA_DEPTH).area)


def _boundary_cells(forbidden: np.ndarray) -> np.ndarray:
    """Free translation pixels (``(dx, dy)`` from the centre) next to the forbidden region, upper half plane only."""
    near = np.zeros_like(forbidden)
    near[1:] |= forbidden[:-1]
    near[:-1] |= forbidden[1:]
    near[:, 1:] |= forbidden[:, :-1]
    near[:, :-1] |= forbidden[:, 1:]
    rows, cols = np.nonzero(near & ~forbidden)
    h, w = forbidden.shape
    dy, dx = rows - (h - 1) // 2, cols - (w - 1) // 2
    upper = (dy > 0) | ((dy == 0) & (dx > 0))  # v and -v give the same lattices
    return np.column_stack([dx[upper], dy[upper]])


def _forbidden(motif: ShapelyPolygon, gap_mm: float, px: float) -> np.ndarray:
    """Raster of translations ``t`` (centred, ``px`` mm steps) with ``dist(motif, motif + t) < gap_mm``."""
    x0, y0, x1, y1 = motif.buffer(gap_mm).bounds
    n = math.ceil(max(x1 - x0, y1 - y0) / px) + 1
    xs = x0 + np.arange(n) * px
    grid_x, grid_y = np.meshgrid(xs, y0 + np.arange(n) * px)
    shapely.prepare(motif)
    inside = shapely.contains_xy(motif, grid_x, grid_y).astype(np.float32)
    grown = motif.buffer(gap_mm + PACK_MARGIN_PX * px)
    shapely.prepare(grown)
    near = shapely.contains_xy(grown, grid_x, grid_y).astype(np.float32)
    overlap = fftconvolve(inside, near[::-1, ::-1], mode="full")
    return overlap > 0.5  # (2n - 1) square, zero shift at the centre


def _lattice_ok(basis: np.ndarray, forbidden: np.ndarray, reach: int) -> np.ndarray:
    """For ``(m, 2, 2)`` pixel bases, whether no combination ``i v1 + j v2`` (|i|, |j| <= reach) is forbidden."""
    h, w = forbidden.shape
    ok = np.ones(len(basis), dtype=bool)
    for i in range(-reach, reach + 1):
        for j in range(0, reach + 1):
            if j == 0 and i <= 0:
                continue
            v = i * basis[:, 0] + j * basis[:, 1]
            row, col = v[:, 1] + (h - 1) // 2, v[:, 0] + (w - 1) // 2
            inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
            hit = np.zeros(len(basis), dtype=bool)
            hit[inside] = forbidden[row[inside], col[inside]]
            ok &= ~hit
    return ok


def pack_lattice(motif: ShapelyPolygon, gap_mm: float) -> np.ndarray:
    """A dense lattice (columns = periods, mm) keeping translated copies of ``motif`` >= ``gap_mm`` apart.

    The forbidden translations are found by correlating rasters (FFT); the bases are pairs of free
    vectors next to the forbidden region, tried in order of cell area until one keeps every lattice
    vector free, which is then confirmed exactly on the polygons.
    """
    x0, y0, x1, y1 = motif.bounds
    px = max(x1 - x0, y1 - y0) / PACK_PX
    forbidden = _forbidden(motif, gap_mm, px)
    vectors = _boundary_cells(forbidden)
    first, second = np.repeat(vectors, len(vectors), axis=0), np.tile(vectors, (len(vectors), 1))
    area = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    keep = area > 0
    first, second, area = first[keep], second[keep], area[keep]
    order = np.argsort(area, kind="stable")
    reach_mm = math.hypot(*np.subtract(motif.buffer(gap_mm).bounds[2:], motif.bounds[:2]))
    for start in range(0, len(order), PACK_CHUNK):
        chunk = order[start : start + PACK_CHUNK]
        basis = np.stack([first[chunk], second[chunk]], axis=-1).transpose(0, 2, 1)  # (m, 2 vectors, 2 coords)
        for k in np.flatnonzero(_lattice_ok(basis, forbidden, PACK_REACH)):
            periods = basis[k].T.astype(float) * px
            if _keeps_apart(motif, periods, gap_mm, reach_mm):
                return periods
    raise ValueError("no lattice packing found for the golden dragon motif; use a larger tile_mm")


def _keeps_apart(motif: ShapelyPolygon, periods: np.ndarray, gap_mm: float, reach_mm: float) -> bool:
    """Exact check: every translate of ``motif`` by a lattice vector shorter than ``reach_mm`` is >= gap away."""
    det = abs(np.linalg.det(periods))
    bound = math.ceil(reach_mm * max(np.hypot(*periods.T)) / det) + 1
    for i in range(-bound, bound + 1):
        for j in range(-bound, bound + 1):
            v = periods @ (i, j)
            if (i, j) != (0, 0) and math.hypot(*v) <= reach_mm:
                if motif.distance(affinity.translate(motif, *v)) < gap_mm:
                    return False
    return True


def golden_shapes(tile_mm: float, depth: int, line_mm: float, closing_mm: float, bounds: Bounds) -> list[ShapelyPolygon]:
    """Golden dragon motifs (mm, closed by ``closing_mm``) on a packing lattice ``line_mm`` apart, meeting ``bounds``."""
    unit_mm = _golden_unit_mm(tile_mm)
    motif = affinity.scale(golden_motif(depth), unit_mm, -unit_mm, origin=(0, 0))
    motif = motif.buffer(closing_mm).buffer(-closing_mm)
    motif = ShapelyPolygon(max(getattr(motif, "geoms", [motif]), key=lambda g: g.area).exterior)
    periods = pack_lattice(motif, line_mm)
    centre = np.array([(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2])
    motif = affinity.translate(motif, *(centre - np.array(motif.centroid.coords[0])))
    return [affinity.translate(motif, dx, dy) for dx, dy in _placements(periods, motif.bounds, bounds)]


# --- Levy tapestry ---------------------------------------------------------------------------------


@cache
def levy_motif(depth: int) -> tuple[np.ndarray, int, int]:
    """Unique segments ``(n, 2, 2)`` of the inside tapestry on the square ``[0, side]^2``, its side and period.

    ``depth`` must be even, so the fine lattice is axis-parallel and the square's side is ``2 ** (depth / 2)``.
    """
    side = 2 ** (depth // 2)
    corners = [np.array(c) for c in ((0, 0), (side, 0), (side, side), (0, side))]  # counter-clockwise: folds go inside
    curves = [curve(LEVY, corners[k], corners[(k + 1) % 4], depth) for k in range(4)]
    segments = np.concatenate([np.stack([c[:-1], c[1:]], axis=1) for c in curves])
    flip = (segments[:, 0, 0] > segments[:, 1, 0]) | (
        (segments[:, 0, 0] == segments[:, 1, 0]) & (segments[:, 0, 1] > segments[:, 1, 1])
    )
    segments[flip] = segments[flip, ::-1]
    segments = np.unique(segments, axis=0)  # the curves overlap themselves and each other
    xs = segments[..., 0]
    return segments, side, int(xs.max() - xs.min())


def levy_segments(tile_mm: float, depth: int, bounds: Bounds) -> np.ndarray:
    """Tapestry segments (mm, ``(n, 2, 2)``) on the period lattice meeting ``bounds``; one tapestry centred."""
    segments, side, period = levy_motif(depth)
    unit_mm = tile_mm / side
    origin = np.array([(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2]) - side / 2 * unit_mm
    extent = (*(origin + segments.min(axis=(0, 1)) * unit_mm), *(origin + segments.max(axis=(0, 1)) * unit_mm))
    shifts = _placements(np.eye(2) * period * unit_mm, extent, bounds)
    steps = np.rint(np.array(shifts) / (period * unit_mm)).astype(np.int64)
    lattice = np.unique(np.concatenate([segments + step * period for step in steps]), axis=0)  # shared edges once
    return lattice * unit_mm + origin


# --- parameters and generation ---------------------------------------------------------------------


def detail_mm(dragon: str, tile_mm: float, depth: int) -> float:
    """Width of the smallest boundary cell at ``depth``: lattice cell, golden piece or Levy grid step."""
    if dragon in ("twindragon", "twindragon_boundary"):
        return tile_mm / 2 ** ((depth + 1) / 2)  # 2^(depth + 1) squares of this side make one tile
    if dragon in ("gosper_islands", "gosper_clusters"):
        return gosper_unit_mm(tile_mm, depth) * HR3  # how far one zigzag edge bulges out
    if dragon in ("terdragon", "fudgeflake"):
        rhombi = 3 ** (depth + (dragon == "fudgeflake"))
        edge = tile_mm * math.sqrt(2 * math.sqrt(3) / rhombi)  # a rhombus has area edge^2 / (2 sqrt 3)
        return edge / 2  # distance between opposite sides of the 60 degree rhombus
    if dragon == "levy_tapestry":
        return tile_mm / 2 ** (depth / 2)
    a, _ = _golden_pieces(GOLDEN_R**depth)
    return float(np.abs(a).min()) * _hull_width(golden_hull()) * _golden_unit_mm(tile_mm)


def _required_mm(p: DragonsParams) -> float:
    return p.line_mm + 2 * fillet_radius(0.0, p.min_gap_mm) + DETAIL_MARGIN_MM


def _min_depth(dragon: str) -> int:
    return MIN_GOSPER_DEPTH if dragon.startswith("gosper") else MIN_DEPTH


def _deepest_fit(dragon: str, tile_mm: float, required_mm: float, below: int) -> int | None:
    """Deepest depth < ``below`` whose cells are >= ``required_mm`` (cells shrink with depth, so stop at the first miss)."""
    best = None
    for depth in range(_min_depth(dragon), min(below, MAX_DEPTH[dragon] + 1), 2 if dragon == "levy_tapestry" else 1):
        if detail_mm(dragon, tile_mm, depth) < required_mm:
            break
        best = depth
    return best


def effective_depth(p: DragonsParams) -> int:
    """The explicit depth, or the deepest one whose smallest cell is wide enough; raises ``ValueError``."""
    required = _required_mm(p)
    shallowest = _min_depth(p.dragon)
    if p.depth:
        if p.dragon == "levy_tapestry" and p.depth % 2:
            raise ValueError(
                f"levy_tapestry needs an even depth (the Levy curve lies on the square grid after an even number"
                f" of folds), got {p.depth}; use depth={p.depth - 1 if p.depth > shallowest else shallowest} or 0 (auto)"
            )
        if not shallowest <= p.depth <= MAX_DEPTH[p.dragon]:
            raise ValueError(f"depth must be 0 (auto) or {shallowest}-{MAX_DEPTH[p.dragon]} for {p.dragon}, got {p.depth}")
        cell = detail_mm(p.dragon, p.tile_mm, p.depth)
        if cell < required:
            fit = _deepest_fit(p.dragon, p.tile_mm, required, p.depth)
            hint = f"use depth <= {fit} or 0 (auto)" if fit else f"use a larger tile_mm than {p.tile_mm:g}"
            raise ValueError(
                f"depth {p.depth} makes {p.dragon} cells {cell:.2f} mm wide, below line_mm plus a min_gap hole"
                f" ({required:.2f} mm); {hint}"
            )
        return p.depth
    fit = _deepest_fit(p.dragon, p.tile_mm, required, MAX_DEPTH[p.dragon] + 1)
    if fit is None:
        least = required / detail_mm(p.dragon, 1.0, shallowest)
        raise ValueError(
            f"tile_mm {p.tile_mm:g} is too small for {p.dragon} with line_mm {p.line_mm:g}: its depth-{shallowest}"
            f" cells would be {detail_mm(p.dragon, p.tile_mm, shallowest):.2f} mm wide, below {required:.2f} mm;"
            f" use tile_mm >= {math.ceil(least * 10) / 10:g}"
        )
    return fit


def _validate(p: DragonsParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.tile_mm <= 0:
        raise ValueError(f"tile_mm must be positive, got {p.tile_mm:g}")
    if p.depth < 0:
        raise ValueError(f"depth must be 0 (auto) or positive, got {p.depth}")


def _holes(p: DragonsParams, depth: int) -> list[Polygon]:
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    radius = fillet_radius(0.0, p.min_gap_mm)
    if p.dragon == "levy_tapestry":
        segments = levy_segments(p.tile_mm, depth, bounds)
        strokes = shapely.buffer(shapely.multilinestrings(segments), p.line_mm / 2, cap_style="square", join_style="mitre")
        return strokes_to_holes(strokes, inner, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    if p.dragon in ("twindragon_boundary", "gosper_clusters"):
        if p.dragon == "twindragon_boundary":
            strokes = outline_strokes(tiles("twindragon", p.tile_mm, depth, bounds, halves=True), p.line_mm)
        else:
            seams = outline_strokes(gosper_shapes(p.tile_mm, depth, bounds), p.line_mm)
            outlines = outline_strokes(gosper_shapes(p.tile_mm, depth, bounds, cluster=True), CLUSTER_LINE * p.line_mm)
            strokes = shapely.union(seams, outlines)
        return strokes_to_holes(strokes, inner, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    shapes: list[ShapelyPolygon]
    if p.dragon == "golden":
        closing = p.min_feature_mm / 2 + DETAIL_MARGIN_MM
        clipped = shapely.intersection(np.array(golden_shapes(p.tile_mm, depth, p.line_mm, closing, bounds)), inner)
        shapes = [s for s in clipped if not s.is_empty]
        return open_holes(shapes, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    if p.dragon == "gosper_islands":
        clipped = shapely.intersection(np.array(gosper_shapes(p.tile_mm, depth, bounds)), inner)
    else:
        clipped = shapely.intersection(np.array(tiles(p.dragon, p.tile_mm, depth, bounds)), inner)
    shapes = [s for s in clipped if not s.is_empty]
    return cells_to_holes(shapes, line_mm=p.line_mm, radius_mm=radius, min_feature_mm=p.min_feature_mm)


def generate(params: DragonsParams) -> Pattern:
    """Build the dragon tiling pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    depth = effective_depth(p)
    holes = _holes(p, depth)
    inner_area = shapely.area(inner_box(p.width_mm, p.height_mm, p.frame_mm))
    material = 1 - shapely.area([ShapelyPolygon(h) for h in holes]).sum() / inner_area
    low, high = COVERAGE_RANGE
    if not low + COVERAGE_MARGIN <= material <= high - COVERAGE_MARGIN:
        hint = "a larger tile_mm or thinner line_mm" if material > high - COVERAGE_MARGIN else "a smaller tile_mm or thicker line_mm"
        raise ValueError(
            f"{p.dragon} leaves {material:.1%} of the inner area as material (allowed {low:.0%}-{high:.0%}); use {hint}"
        )
    meta: dict[str, object] = {
        "dragon": p.dragon,
        "tile_mm": round(p.tile_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "depth": depth,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "dragons", meta)
