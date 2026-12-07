"""Concrete surfaces: aggregate, pebbles, air bubbles and shrinkage cracks as white holes in black cement paste.

Every finish packs stones (or bubbles) into the inner area in grades, largest first, so the smaller
grades fill the paste left between the larger ones, the way a graded concrete mix fills its volume:

- ``polished``: a ground and polished slab cutting through crushed-stone aggregate. Angular, convex
  stones of random outline, elongation and orientation follow a Fuller-like grading (a few large
  stones of half to full ``aggregate_mm``, more medium ones, then sand grains filling every gap left),
  with a sprinkle of small round air voids before the sand
  (https://en.wikipedia.org/wiki/Polished_concrete, https://en.wikipedia.org/wiki/Fuller%27s_curve).
- ``exposed``: washed exposed-aggregate concrete, the paste brushed off a layer of rounded river
  pebbles: smooth, slightly lumpy ellipses of varied size, aspect and rotation, each one sized to the
  free space at its site and then grown (as a whole, then along its length and width) until it meets
  its neighbours, so the pebbles pack tightly with little more than the paste gap between them
  (https://en.wikipedia.org/wiki/Exposed_aggregate_concrete).
- ``aerated``: autoclaved aerated (foam) concrete: round bubbles whose widths follow a power law
  (many small, few large), densely packed and grown until their paste walls are as thin as allowed
  (https://en.wikipedia.org/wiki/Autoclaved_aerated_concrete).
- ``cracked``: a polished slab with smaller and fewer stones, crossed by a shrinkage-crack network
  (map cracking): the edges of the Voronoi diagram of spread seeds, a share of them left uncracked,
  are chained into long cracks that run on through junctions along the straightest edge and end blind
  or in T-junctions; every edge meanders by midpoint displacement, and the cracks are drawn as dashed
  white bands broken by black bridges, with a clean paste margin between them and the stones
  (https://www.concretenetwork.com/concrete-cracks/).

Packing: candidate sites come from a distance transform of a coarse raster of the stones placed so far
(only sites with room for the grade's smallest stone are tried, each stone sized to the room at its
site); every candidate, and every growth step, is then checked exactly against its placed neighbours
with shapely.

Why the contest rules hold:

* black width: a stone is accepted (or grown) only when it is more than ``paste_mm >= min_feature``
  from every placed hole (and ``CRACK_CLEAR_MM`` further from crack dashes), so every paste wall
  between two holes is wide enough; crack dashes closer than that to each other are dropped
  (``separated``), and black notches a jagged crack folds into its band are filled by a closing;
* white width: every stone and crack dash is clipped to the inner rectangle and opened with a disk of
  radius >= min_gap / 2 (unclipped bubbles are already round and at least the smallest hole wide);
  stones are convex (pebbles and shards are convex hulls), so the opening never splits one and no
  stone has a concave corner wrapping a black tip; crack dashes go through ``open_holes`` and
  ``notch_free``;
* connectivity: holes are disjoint, simply connected and inside the inner rectangle; cracks are cut
  into dashes, so no crack fences off paste.

Implemented from scratch for this project.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import Voronoi
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import substring

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    coords,
    fillet_radius,
    hole_pattern,
    inner_box,
    notch_free,
    open_holes,
    separated,
)
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Finish = Literal["polished", "exposed", "aerated", "cracked"]
Shape = Literal["shard", "pebble", "bubble"]

DEFAULT_AGGREGATE_MM: dict[Finish, float] = {"polished": 16.0, "exposed": 12.0, "aerated": 6.0, "cracked": 10.0}
"""Largest stone (or bubble) width per finish when ``aggregate_mm`` is 0."""

HOLE_MARGIN_MM = 0.1
"""Extra width of the smallest stone beyond the minimum gap and the opening's fillet margin."""

RASTER_MM = 0.25
"""Pixel size of the occupancy raster that proposes candidate sites (hints only; acceptance is exact)."""

GRID_MM = 6.0
"""Cell size of the spatial hash used for the exact neighbour checks."""

ROUND_SITES = 1500
"""Candidate sites tried per packing round before the occupancy distance transform is refreshed."""

FIT_TRIES = 4
"""Shapes tried per candidate site, each one smaller than the last."""

FIT_SHRINK = 0.85
"""Width factor between two tries at one site."""

DISTANCE_SLACK_MM = 1e-3
"""Extra paste demanded by the exact check: absorbs rounding hole coordinates to 4 decimals."""

SHARD_VERTICES = (5, 9)
"""Vertex count range (end exclusive) of a crushed stone before its convex hull is taken."""

SHARD_JITTER = 0.35
"""Radial jitter of shard vertices (fraction of the radius) and angular jitter (fraction of the vertex spacing)."""

PEBBLE_POINTS = 48
"""Outline points of a pebble."""

PEBBLE_LUMP = (0.08, 0.05)
"""Largest relative amplitude of the second and third outline harmonics of a pebble."""

BUBBLE_QUAD_SEGS = 8
"""Segments per quarter circle of a bubble."""

CRACK_STEP_MM = 2.5
"""Midpoint displacement stops once crack segments are shorter than this."""

CRACK_WOBBLE = 0.12
"""Standard deviation of each midpoint displacement, as a fraction of the segment length."""

CRACK_DROP = 0.25
"""Share of the crack-network edges left uncracked, so cracks end blind or meet in T-junctions."""

CRACK_TURN = math.radians(50)
"""Largest turn a crack takes when it runs on through a junction of the crack network."""

CRACK_SPREAD = 0.6
"""Crack-network seeds are at least this fraction of ``crack_cell_mm`` apart."""

CRACK_DASH_MM = 20.0
"""Target length of a white dash along a crack."""

CRACK_CLEAR_MM = 2.0
"""Extra paste kept between a crack and the stones beside it, so the crack reads as a clean line."""

GROW_STEPS = 6
"""Bisection steps when growing a stone into the room around it."""


@dataclass(frozen=True)
class _Grade:
    shape: Shape
    size: tuple[float, float]  # width range, fractions of the aggregate size (floored to the smallest hole)
    aspect: tuple[float, float]  # length / width range
    budget: float  # share of the inner area this grade may cover; math.inf fills all room left
    exponent: float  # size density is proportional to width ** -exponent


GRADES: dict[Finish, tuple[_Grade, ...]] = {
    "polished": (
        _Grade("shard", (0.5, 1.0), (1.2, 1.9), 0.2, 1.0),
        _Grade("shard", (0.25, 0.5), (1.2, 1.9), 0.13, 1.0),
        _Grade("bubble", (0.0, 0.16), (1.0, 1.0), 0.01, 1.0),
        _Grade("shard", (0.0, 0.19), (1.1, 1.5), math.inf, 1.0),
    ),
    "exposed": (
        _Grade("pebble", (0.6, 1.0), (1.1, 1.8), 0.25, 1.0),
        _Grade("pebble", (0.35, 0.6), (1.1, 1.8), 0.2, 1.0),
        _Grade("pebble", (0.25, 0.35), (1.0, 1.6), math.inf, 1.0),
    ),
    "aerated": (
        _Grade("bubble", (0.6, 1.0), (1.0, 1.0), 0.16, 2.0),
        _Grade("bubble", (0.3, 0.6), (1.0, 1.0), 0.14, 2.0),
        _Grade("bubble", (0.0, 0.3), (1.0, 1.0), math.inf, 2.0),
    ),
    "cracked": (
        _Grade("shard", (0.5, 1.0), (1.2, 1.9), 0.12, 1.0),
        _Grade("shard", (0.3, 0.5), (1.2, 1.9), 0.07, 1.0),
    ),
}
"""Packing grades per finish, largest first.

``polished`` follows a Fuller-like grading (about 0.2, 0.13 and the rest of the area for the
coarse, medium and sand grades); ``cracked`` keeps fewer, smaller stones and no sand so the cracks read;
``exposed`` fills most of the area with pebbles; ``aerated`` bubble widths follow a power law with exponent 2.
"""

GROW: dict[Finish, tuple[float, bool]] = {
    "polished": (1.0, False),
    "exposed": (1.6, True),
    "aerated": (1.4, False),
    "cracked": (1.0, False),
}
"""Per finish, the largest scale a stone may grow by once packed (1 = no growth) and whether it also grows
along each axis on its own: pebbles and bubbles close up towards the paste gap."""


@dataclass(frozen=True)
class ConcreteParams:
    finish: Finish = "polished"  # polished (crushed aggregate) | exposed (washed pebbles) | aerated (foam bubbles) | cracked (aggregate with shrinkage cracks)
    aggregate_mm: float = 0.0  # largest stone or bubble width; 0 picks the finish default (polished 16, exposed 12, aerated 6, cracked 10)
    paste_mm: float = 1.5  # least black cement paste between two stones, bubbles or cracks
    crack_mm: float = 2.0  # white crack band width (cracked)
    bridge_mm: float = 2.0  # black bridge between the dashes of a crack (cracked)
    crack_cell_mm: float = 50.0  # typical crack-network cell size (cracked)
    seed: int = 0  # random seed of stone shapes, sizes, placement and cracks
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def smallest_hole_mm(p: ConcreteParams) -> float:
    """Width of the smallest stone or bubble: the minimum gap plus the opening's fillet margin and a hole margin."""
    return p.min_gap_mm + 2 * FILLET_MARGIN_MM + HOLE_MARGIN_MM


def aggregate_mm(p: ConcreteParams) -> float:
    """Effective largest stone width: ``aggregate_mm`` or the finish default."""
    return p.aggregate_mm or DEFAULT_AGGREGATE_MM[p.finish]


def _round_up(value: float) -> float:
    return math.ceil(value * 10 - 1e-9) / 10


def _validate(p: ConcreteParams) -> None:
    if p.paste_mm < p.min_feature_mm:
        raise ValueError(
            f"paste_mm {p.paste_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use paste_mm >= {p.min_feature_mm:g}"
        )
    if p.bridge_mm < p.min_feature_mm:
        raise ValueError(
            f"bridge_mm {p.bridge_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use bridge_mm >= {p.min_feature_mm:g}"
        )
    crack_min = 2 * fillet_radius(0.0, p.min_gap_mm)
    if p.crack_mm < crack_min:
        raise ValueError(
            f"crack_mm {p.crack_mm:g} is narrower than the min gap {p.min_gap_mm:g} mm plus fillet margin;"
            f" use crack_mm >= {_round_up(crack_min):g}"
        )
    if p.aggregate_mm < 0:
        raise ValueError(f"aggregate_mm must be >= 0 (0 picks the finish default), got {p.aggregate_mm:g}")
    least = 2 * smallest_hole_mm(p)
    if p.aggregate_mm and p.aggregate_mm < least:
        raise ValueError(
            f"aggregate_mm {p.aggregate_mm:g} leaves no size range above the smallest hole"
            f" {smallest_hole_mm(p):g} mm; use aggregate_mm >= {_round_up(least):g}"
        )
    if p.crack_cell_mm < 2 * CRACK_DASH_MM:
        raise ValueError(
            f"crack_cell_mm {p.crack_cell_mm:g} is too small for dashed cracks; use crack_cell_mm >= {2 * CRACK_DASH_MM:g}"
        )


def _width(lo: float, hi: float, exponent: float, rng: np.random.Generator) -> float:
    """A width in ``[lo, hi]`` drawn with density proportional to ``width ** -exponent``."""
    u = rng.random()
    if exponent == 1.0:
        return lo * (hi / lo) ** u
    k = 1.0 - exponent
    return (lo**k + u * (hi**k - lo**k)) ** (1.0 / k)


def _outline(shape: Shape, width: float, aspect: float, rng: np.random.Generator) -> np.ndarray:
    """Outline points of a stone ``width`` wide and ``aspect * width`` long, centred on the origin, long axis on x."""
    a, b = aspect * width / 2, width / 2
    if shape == "shard":
        n = int(rng.integers(*SHARD_VERTICES))
        theta = (np.arange(n) + rng.uniform(-SHARD_JITTER, SHARD_JITTER, n)) * (2 * math.pi / n) + rng.uniform(0, 2 * math.pi)
        r = 1 - rng.uniform(0, SHARD_JITTER, n)
    elif shape == "pebble":
        theta = np.linspace(0, 2 * math.pi, PEBBLE_POINTS, endpoint=False)
        amp2, amp3 = (rng.uniform(0, m) for m in PEBBLE_LUMP)
        r = 1 + amp2 * np.cos(2 * theta + rng.uniform(0, 2 * math.pi)) + amp3 * np.cos(3 * theta + rng.uniform(0, 2 * math.pi))
    else:
        n = 4 * BUBBLE_QUAD_SEGS
        theta = np.arange(n) * (2 * math.pi / n)
        r = np.ones(n)
    return np.column_stack([a * r * np.cos(theta), b * r * np.sin(theta)])


class _Stone(NamedTuple):
    outline: np.ndarray  # outline points around the origin, before rotation
    angle: float  # rotation of the long axis, radians
    x: float
    y: float
    bubble: bool  # a round bubble (needs no opening unless clipped)


class _Packer:
    """Non-overlapping holes inside ``inner``, each more than ``gap`` from all others."""

    def __init__(self, inner: ShapelyPolygon, gap: float, radius: float) -> None:
        self.inner = inner
        self.gap = gap
        self.radius = radius
        self.x0, self.y0, x1, y1 = inner.bounds
        self.size = (math.ceil((x1 - self.x0) / RASTER_MM), math.ceil((y1 - self.y0) / RASTER_MM))
        self.occupied = Image.new("1", self.size, 0)
        self.holes: list[ShapelyPolygon] = []
        self.stones: list[_Stone | None] = []  # how each hole was built; None for crack dashes
        self.grid: dict[tuple[int, int], list[int]] = {}

    def _cells(self, bounds: tuple[float, float, float, float]) -> list[tuple[int, int]]:
        x0, y0, x1, y1 = bounds
        i0, j0 = math.floor((x0 - self.gap) / GRID_MM), math.floor((y0 - self.gap) / GRID_MM)
        i1, j1 = math.floor((x1 + self.gap) / GRID_MM), math.floor((y1 + self.gap) / GRID_MM)
        return [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]

    def _pixels(self, poly: ShapelyPolygon) -> list[tuple[float, float]]:
        return [((x - self.x0) / RASTER_MM, (y - self.y0) / RASTER_MM) for x, y in poly.exterior.coords]

    def fits(self, hole: ShapelyPolygon, skip: int = -1) -> bool:
        near = {k for cell in self._cells(hole.bounds) for k in self.grid.get(cell, ())} - {skip}
        if not near:
            return True
        others = np.array([self.holes[k] for k in near], dtype=object)
        return not shapely.dwithin(others, hole, self.gap + DISTANCE_SLACK_MM).any()

    def _register(self, k: int, hole: ShapelyPolygon) -> None:
        for cell in self._cells(hole.bounds):
            ids = self.grid.setdefault(cell, [])
            if k not in ids:
                ids.append(k)

    def add(self, hole: ShapelyPolygon, stone: _Stone | None) -> None:
        self._register(len(self.holes), hole)
        self.holes.append(hole)
        self.stones.append(stone)
        ImageDraw.Draw(self.occupied).polygon(self._pixels(hole), fill=1)

    def place(self, stone: _Stone, scale: float | np.ndarray = 1.0) -> ShapelyPolygon | None:
        """``stone`` (its outline scaled by ``scale``, per local axis if an array) clipped and opened; ``None`` if nothing usable is left."""
        c, s = math.cos(stone.angle), math.sin(stone.angle)
        pts = (stone.outline * scale) @ np.array([[c, s], [-s, c]]) + (stone.x, stone.y)
        poly = ShapelyPolygon(pts)
        if not stone.bubble:
            poly = poly.convex_hull
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        x0, y0, x1, y1 = self.inner.bounds
        clipped = lo[0] < x0 or lo[1] < y0 or hi[0] > x1 or hi[1] > y1
        if clipped:
            poly = poly.intersection(self.inner)
        if clipped or not stone.bubble:
            poly = poly.buffer(-self.radius).buffer(self.radius, quad_segs=BUBBLE_QUAD_SEGS)
        if not isinstance(poly, ShapelyPolygon) or poly.is_empty:
            return None
        return poly

    def grow(self, top: float, most: float, *, axes: bool) -> None:
        """Scale every stone up about its centre, in placement order, as far as its neighbours allow.

        Each stone grows by up to ``most`` as a whole and then, with ``axes``, along its length and its width
        on their own (so pebbles also fill elongated gaps), never wider than ``top`` nor longer than twice that.
        """
        draw = ImageDraw.Draw(self.occupied)
        steps = (np.ones(2), np.array([1.0, 0.0]), np.array([0.0, 1.0])) if axes else (np.ones(2),)
        for k, stone in enumerate(self.stones):
            if stone is None:
                continue
            span = np.ptp(stone.outline, axis=0)
            best = None
            for step in steps:
                limit = np.minimum(most, np.array([2 * top, top]) / span)[step > 0].min()
                lo, hi = 1.0, limit
                for _ in range(GROW_STEPS):
                    if hi <= lo:
                        break
                    f = (lo + hi) / 2
                    hole = self.place(stone, 1 + step * (f - 1))
                    if hole is not None and self.fits(hole, k):
                        lo, best = f, hole
                    else:
                        hi = f
                if lo > 1:
                    stone = stone._replace(outline=stone.outline * (1 + step * (lo - 1)))
                    span = np.ptp(stone.outline, axis=0)
            if best is not None:
                self.stones[k] = stone
                self.holes[k] = best
                self._register(k, best)
                draw.polygon(self._pixels(best), fill=1)

    def fill(self, grade: _Grade, top: float, floor: float, rng: np.random.Generator) -> None:
        """Pack stones of ``grade`` (widths ``grade.size * top``, at least ``floor``) until its budget or the room runs out."""
        lo, hi = max(floor, grade.size[0] * top), max(floor, grade.size[1] * top)
        budget = grade.budget * self.inner.area
        need = self.gap + lo / 2  # free distance a site needs for the grade's smallest stone
        dead = np.zeros(self.size[::-1], bool)
        area = 0.0
        bubble = grade.shape == "bubble"
        while area < budget:
            free = ~np.asarray(self.occupied, dtype=bool)
            room = ndimage.distance_transform_edt(free) * RASTER_MM
            sites = np.flatnonzero((room >= need) & ~dead)
            if sites.size == 0:
                return
            sites = rng.choice(sites, min(sites.size, ROUND_SITES), replace=False)
            blocked = Image.new("1", self.size, 0)
            block = ImageDraw.Draw(blocked)
            for site in sites.tolist():
                row, col = divmod(site, self.size[0])
                if blocked.getpixel((col, row)):
                    continue
                x, y = self.x0 + (col + 0.5) * RASTER_MM, self.y0 + (row + 0.5) * RASTER_MM
                width = max(lo, min(_width(lo, hi, grade.exponent, rng), 2 * (room[row, col] - self.gap)))
                aspect = rng.uniform(*grade.aspect)
                hole = stone = None
                for _ in range(FIT_TRIES):
                    stone = _Stone(_outline(grade.shape, width, aspect, rng), rng.uniform(0, math.pi), x, y, bubble)
                    hole = self.place(stone)
                    if hole is not None and self.fits(hole):
                        break
                    hole = None
                    if width <= lo:
                        break
                    width = max(lo, width * FIT_SHRINK)
                if hole is None:
                    dead[row, col] = True
                    continue
                self.add(hole, stone)
                block.polygon(self._pixels(hole.buffer(need, quad_segs=2)), fill=1)
                area += hole.area
                if area >= budget:
                    return


def _seeds(bounds: tuple[float, float, float, float], spacing: float, rng: np.random.Generator) -> np.ndarray:
    """Dart-thrown points in ``bounds`` at least ``spacing`` apart (as many as fit in a fixed number of throws)."""
    x0, y0, x1, y1 = bounds
    n = max(4, round((x1 - x0) * (y1 - y0) / spacing**2 * 4))
    points: list[tuple[float, float]] = []
    for x, y in zip(rng.uniform(x0, x1, n).tolist(), rng.uniform(y0, y1, n).tolist(), strict=True):
        if all((x - u) ** 2 + (y - v) ** 2 >= spacing**2 for u, v in points):
            points.append((x, y))
    return np.array(points)


def _meander(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Polyline from ``a`` to ``b`` by midpoint displacement: a jagged, meandering crack path."""
    pts = np.array([a, b])
    while np.hypot(*(pts[1] - pts[0])) > CRACK_STEP_MM:
        d = np.diff(pts, axis=0)
        normal = np.column_stack([-d[:, 1], d[:, 0]])
        mids = (pts[:-1] + pts[1:]) / 2 + normal * rng.normal(0, CRACK_WOBBLE, (len(d), 1))
        out = np.empty((2 * len(pts) - 1, 2))
        out[0::2], out[1::2] = pts, mids
        pts = out
    return pts


def _dashes(line: LineString, p: ConcreteParams) -> list[LineString]:
    """Split ``line`` into dashes close to ``CRACK_DASH_MM`` with ``bridge_mm`` between them, ending in dashes."""
    length = line.length
    n = max(1, round((length + p.bridge_mm) / (CRACK_DASH_MM + p.bridge_mm)))
    dash = (length - (n - 1) * p.bridge_mm) / n
    if dash < p.crack_mm:
        return []
    step = dash + p.bridge_mm
    return [substring(line, i * step, i * step + dash) for i in range(n)]


def crack_lines(p: ConcreteParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[LineString]:
    """Meandering crack centrelines over the Voronoi network of spread seeds.

    A share of the network edges stays uncracked; the rest are chained into long cracks that run on through
    a junction along the straightest edge (turning by at most ``CRACK_TURN``). A crack ending at a junction
    another crack passes through (a T-junction) is cut back so its last dash keeps clear of the other crack.
    """
    x0, y0, x1, y1 = inner.bounds
    reach = p.crack_cell_mm
    seeds = _seeds((x0 - reach, y0 - reach, x1 + reach, y1 + reach), CRACK_SPREAD * p.crack_cell_mm, rng)
    vor = Voronoi(seeds)
    edges = [(a, b) for a, b in vor.ridge_vertices if a != -1 and b != -1]
    keep = rng.random(len(edges)) >= CRACK_DROP
    paths = {e: _meander(vor.vertices[e[0]], vor.vertices[e[1]], rng) for e, k in zip(edges, keep.tolist(), strict=True) if k}
    at: dict[int, list[tuple[int, int]]] = {}
    for e in paths:
        for v in e:
            at.setdefault(v, []).append(e)
    trim = 2 * (p.paste_mm + p.crack_mm)
    used: set[tuple[int, int]] = set()
    lines: list[LineString] = []
    for first in paths:
        if first in used:
            continue
        used.add(first)
        pts = paths[first]
        tips: list[int] = []
        for prev, v in (first, first[::-1]):  # extend at the tail, then flip and extend the other end
            while True:
                d_in = vor.vertices[v] - vor.vertices[prev]
                best, turn = None, CRACK_TURN
                for f in at[v]:
                    if f in used:
                        continue
                    other = f[0] if f[1] == v else f[1]
                    d_out = vor.vertices[other] - vor.vertices[v]
                    angle = math.acos(np.clip(d_in @ d_out / (np.hypot(*d_in) * np.hypot(*d_out)), -1.0, 1.0))
                    if angle < turn:
                        best, turn = f, angle
                if best is None:
                    break
                used.add(best)
                step = paths[best] if best[0] == v else paths[best][::-1]
                pts = np.concatenate([pts, step[1:]])
                prev, v = v, best[0] if best[1] == v else best[1]
            pts = pts[::-1]
            tips.append(v)
        line = LineString(pts)  # flipped twice: runs from the far tip tips[1] back to tips[0]
        start = trim if len(at[tips[1]]) > 1 else 0.0
        stop = line.length - (trim if len(at[tips[0]]) > 1 else 0.0)
        if stop - start < CRACK_DASH_MM / 2:
            continue
        clipped = substring(line, start, stop).intersection(inner)
        lines += [part for part in getattr(clipped, "geoms", [clipped]) if isinstance(part, LineString) and not part.is_empty]
    return lines


def _cracks(p: ConcreteParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[ShapelyPolygon]:
    """Dashed crack bands as rule-abiding holes, more than ``paste_mm`` apart."""
    radius = fillet_radius(0.0, p.min_gap_mm)
    close = p.min_feature_mm / 2 + FILLET_MARGIN_MM  # fills the black notches a jagged crack folds into its band
    bands = [
        dash.buffer(p.crack_mm / 2, cap_style="flat").buffer(close).buffer(-close).intersection(inner)
        for line in crack_lines(p, inner, rng)
        for dash in _dashes(line, p)
    ]
    shapes = [ShapelyPolygon(c) for c in open_holes(bands, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)]
    shapes = [shapes[i] for i in notch_free(shapes, p.min_feature_mm)]
    return [shapes[i] for i in separated(shapes, p.paste_mm + DISTANCE_SLACK_MM)]


def generate(params: ConcreteParams) -> Pattern:
    """Build the concrete pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    packer = _Packer(inner, p.paste_mm, fillet_radius(0.0, p.min_gap_mm))
    cracks = _cracks(p, inner, rng) if p.finish == "cracked" else []
    for crack in cracks:
        packer.add(crack.buffer(CRACK_CLEAR_MM, quad_segs=BUBBLE_QUAD_SEGS), None)  # stones keep clear of the cracks
    top, floor = aggregate_mm(p), smallest_hole_mm(p)
    for grade in GRADES[p.finish]:
        packer.fill(grade, top, floor, rng)
    most, axes = GROW[p.finish]
    if most > 1:
        packer.grow(top, most, axes=axes)
    holes: list[Polygon] = [coords(h) for h in cracks + packer.holes[len(cracks) :]]
    meta: dict[str, object] = {
        "finish": p.finish,
        "aggregate_mm": round(top, 4),
        "paste_mm": round(p.paste_mm, 4),
        "crack_mm": round(p.crack_mm, 4),
        "bridge_mm": round(p.bridge_mm, 4),
        "crack_cell_mm": round(p.crack_cell_mm, 4),
        "seed": p.seed,
        "cracks": len(cracks),
        "stones": len(holes) - len(cracks),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "concrete", meta)
