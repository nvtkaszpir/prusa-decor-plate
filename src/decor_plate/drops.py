"""Water drops: condensation, rain on a window, teardrops, falling rain and ripples on a puddle.

Every style builds its drops as shapely shapes and hands them, one at a time, to a packer that keeps
each new hole more than ``gap_mm`` away from every hole (and keep-out zone) placed before it; packed
drops take their candidate sites from a distance transform of what is already placed, largest first:

- ``condensation``: droplets condensed on a cold window, a breath figure
  (https://en.wikipedia.org/wiki/Breath_figure). Drop widths follow a power law from the smallest
  hole up to ``size_mm`` and are packed in grades, largest first: the large drops get lumpy outlines
  (low outline harmonics, as left by coalescing drops that have not relaxed yet), and dense small
  ones fill the gaps between them.
- ``window``: rain running down a window pane. A few large drops each leave a slowly wandering
  vertical trail above them: the trail leaves the drop as one hole with it, narrows upwards and
  breaks into ever shorter dashes and then into single beads; small static droplets cover the pane
  around, kept clear of the wiped trails.
- ``teardrops``: stylised teardrops (round bottom, pointed tip; the teardrop curve
  ``x = sin t sin(t / 2), y = cos t``) of mixed sizes, all leaning by ``slant_deg`` as if falling, packed
  without overlap.
- ``rainfall``: falling rain as short slanted streaks (a round head with a thinner tail), all parallel,
  thrown at random with a density that varies in curtains along the fall direction; a dashed water
  line runs along the bottom, with splash crowns (a bowl, a fan of spikes and flying beads) on it.
- ``puddle``: rain on a puddle: sets of concentric ripple rings around impact points, some with a
  small drop at their centre. Rings are dashed (cut by radial black bridges), get thinner and more
  broken outwards, and where two sets meet the rings of each stop short of the line where their
  wave fronts collide (``d_i - R_i = d_j - R_j``, a hyperbola), so neighbouring sets interrupt
  each other with a black seam.

Why the contest rules hold:

* black width: a hole is accepted only when it is more than ``gap_mm >= min_feature`` from every
  hole placed before it (exact shapely distance); ripple rings are ``RING_GAP_MM`` apart, their dash
  bridges are at least ``BRIDGE_MM`` wide at the ring's inner edge, and the rings of two sets stay
  ``gap_mm / 2`` on their own side of the collision line, so they also pass the packer's check;
* white width: every non-circular hole is clipped to the inner rectangle and opened with a disk of
  radius >= ``min_gap / 2`` (``open_holes``, which also rounds concave corners so no sharp black tip
  pokes into a hole); circles are at least the smallest hole wide, and clipped ones are opened too;
* connectivity: holes are disjoint, simply connected and inside the inner rectangle, and rings are
  dashed, so no hole fences off black.

Implemented from scratch for this project.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely import affinity
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import FILLET_MARGIN_MM, coords, fillet_radius, hole_pattern, inner_box, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Style = Literal["condensation", "window", "teardrops", "rainfall", "puddle"]

DEFAULT_SIZE_MM: dict[Style, float] = {
    "condensation": 10.0,
    "window": 10.0,
    "teardrops": 16.0,
    "rainfall": 24.0,
    "puddle": 40.0,
}
"""Largest drop per style when ``size_mm`` is 0: drop width (condensation, window), teardrop length,
rain streak length, outer radius of the largest ripple set (puddle)."""

LEAST_SIZE_MM: dict[Style, float] = {
    "condensation": 3.5,
    "window": 6.0,
    "teardrops": 5.0,
    "rainfall": 8.0,
    "puddle": 12.0,
}
"""Smallest ``size_mm`` per style that still leaves a size range above the smallest hole."""

HOLE_MARGIN_MM = 0.1
"""Extra width of the smallest drop beyond the minimum gap and the opening's fillet margin."""

RASTER_MM = 0.25
"""Pixel size of the occupancy raster that proposes candidate sites (hints only; acceptance is exact)."""

GRID_MM = 8.0
"""Cell size of the spatial hash used for the exact neighbour checks."""

ROUND_SITES = 1500
"""Candidate sites tried per packing round before the occupancy distance transform is refreshed."""

FIT_TRIES = 4
"""Shapes tried per candidate site, each one smaller than the last."""

FIT_SHRINK = 0.85
"""Size factor between two tries at one site."""

DISTANCE_SLACK_MM = 1e-3
"""Extra black demanded by the exact check: absorbs rounding hole coordinates to 4 decimals."""

CIRCLE_QUAD_SEGS = 8
"""Segments per quarter circle of a round drop."""

LUMP_POINTS = 48
"""Outline points of a lumpy drop."""

LUMP = (0.14, 0.08, 0.04)
"""Largest relative amplitudes of the second, third and fourth outline harmonics of the largest drops
(scaled down with the drop width, so small drops stay round)."""


@dataclass(frozen=True)
class _Grade:
    size: tuple[float, float]  # size range, fractions of the largest drop (floored to the smallest hole)
    budget: float  # share of the inner area this grade may cover; math.inf fills all room left
    exponent: float  # size density is proportional to size ** -exponent


CONDENSATION_GRADES = (
    _Grade((0.55, 1.0), 0.2, 1.0),
    _Grade((0.25, 0.55), 0.14, 1.5),
    _Grade((0.0, 0.25), math.inf, 2.0),
)
"""Condensation: a few large merged drops, medium ones, then small ones filling all room left."""

WINDOW_GRADES = (
    _Grade((0.25, 0.45), 0.03, 1.0),
    _Grade((0.0, 0.25), 0.16, 2.0),
)
"""Static droplets around the running drops of ``window``: a sprinkle of medium ones, then small ones."""

TEARDROP_GRADES = (
    _Grade((0.6, 1.0), 0.16, 1.0),
    _Grade((0.38, 0.6), 0.12, 1.0),
    _Grade((0.3, 0.38), 0.05, 1.0),
)
"""Teardrop lengths: large, medium and small, leaving black between them so the shapes read."""

TEAR_WIDTH = 0.62
"""Teardrop width as a fraction of its length."""

TEAR_POINTS = 64
"""Outline points of a teardrop."""

TEAR_JITTER_DEG = 5.0
"""Random lean added to ``slant_deg`` per teardrop and rain streak."""

TRAIL_PITCH_MM = 30.0
"""Typical horizontal spacing of the running drops of ``window``."""

TRAIL_WANDER_MM = (0.8, 2.0)
"""Amplitude range of the two slow sideways waves of a trail."""

TRAIL_WAVE_MM = (35.0, 90.0)
"""Wavelength range of the sideways waves of a trail."""

TRAIL_JITTER_MM = 0.12
"""Standard deviation of the sideways random walk of a trail per ``TRAIL_STEP_MM`` (smoothed over ``TRAIL_SMOOTH_MM``)."""

TRAIL_SMOOTH_MM = 2.0
"""Gaussian smoothing of the sideways random walk of a trail: short kinks where the drop jumped aside."""

TRAIL_HEAD = (0.3, 0.55)
"""Range of the share of a trail that stays one hole with its drop."""

TRAIL_WIDTH = 0.5
"""Trail width at the drop, as a fraction of the drop width."""

TRAIL_DASH_MM = 14.0
"""Length of the first dash after the continuous part; dashes shorten towards the end of the trail."""

TRAIL_CLEAR_MM = 1.5
"""Extra black kept between a trail and the static droplets beside it (the drop wiped them away)."""

TRAIL_STEP_MM = 0.3
"""Spacing of the disks a trail is drawn with."""

STROKE_SIMPLIFY_MM = 0.02
"""Simplification of the scalloped outline of a disk-drawn stroke."""

BRIDGE_MM = 2.0
"""Least black bridge between two dashes of a trail, of the water line or of a ripple ring (and at least ``gap_mm``)."""

MELD_MM = 1.5
"""Closing radius that blends a running drop into its trail."""

STREAK_WIDTH_MM = (1.9, 3.0)
"""Head width range of a rain streak."""

STREAK_TAIL = 0.65
"""Tail width of a rain streak as a fraction of its head width (floored to the smallest hole)."""

STREAK_SIZE = (0.3, 1.0)
"""Streak length range, fractions of the longest streak."""

STREAK_TRIES = 0.06
"""Random streak positions tried per mm^2 of rain area (before the curtain density thins them out)."""

CURTAIN_MM = 70.0
"""Spacing of the rain curtains (bands of denser rain along the fall direction)."""

CURTAIN_FLOOR = 0.05
"""Relative rain density between two curtains."""

CURTAIN_WOBBLE = 0.6
"""Phase sway (radians) of the rain curtains, so they bend gently down the sheet."""

CURTAIN_SWAY = 3.1
"""Wavelength of the curtain sway down the sheet, in curtain spacings."""

GROUND = 0.035
"""Height of the water line above the bottom of the inner area, as a fraction of the inner height."""

WATER_DASH_MM = (16.0, 34.0)
"""Dash length range of the water line."""

LINE_MM = 2.0
"""Width of the water line and of the bowl of a splash crown."""

CROWN_PITCH_MM = 50.0
"""Typical horizontal spacing of the splash crowns."""

CROWN_MM = (9.0, 13.0)
"""Half-width range of a splash crown's bowl."""

CROWN_SPIKES = (5, 8)
"""Spike count range (end exclusive) of a splash crown, capped by the room along its rim."""

CROWN_SPREAD = 0.85
"""Outermost spike roots sit this fraction of the bowl's half-width from its centre."""

CROWN_FAN = 0.8
"""Sideways lean of the outermost spikes per unit of upward run (the crown opens like a coronet)."""

CROWN_ROOM_MM = 0.4
"""Extra black between neighbouring spike roots and between the spikes and the bowl."""

RING_WIDTH_MM = (2.4, 1.7)
"""Band width of the innermost and of the outermost ripple ring."""

RING_GAP_MM = 2.0
"""Black between two ripple rings of one set (at least ``gap_mm``)."""

RING_DASH_MM = (30.0, 10.0)
"""Dash length of the innermost and of the outermost ripple ring."""

RING_MIN_DASHES = 3
"""Least dashes per ripple ring."""

RIPPLE_SIZE = (0.3, 1.0)
"""Outer radius range of the ripple sets, fractions of the largest."""

RIPPLE_COVER = 1.6
"""Ripple sets are placed until their disks add up to this share of the inner area."""

RIPPLE_SPACING = 0.55
"""Ripple-set centres are at least this fraction of the sum of their radii apart."""

RIPPLE_DROP = 0.6
"""Share of the ripple sets with a drop at their centre."""

RIPPLE_DROP_MM = (1.8, 3.4)
"""Diameter range of the drop at a ripple centre."""

ARC_POINTS_MM = 0.5
"""Outline point spacing along ripple arcs."""


@dataclass(frozen=True)
class DropsParams:
    style: Style = "condensation"  # condensation (breath figure) | window (running drops with trails) | teardrops | rainfall (slanted streaks, splashes) | puddle (dashed ripple rings)
    size_mm: float = 0.0  # largest drop; 0 picks the style default (condensation 10, window 10 wide, teardrops 16 long, rainfall 24 long streaks, puddle 40 ripple radius)
    gap_mm: float = 1.5  # least black between two drops
    slant_deg: float = 15.0  # lean of the falling drops from vertical, positive falls to the right (teardrops, rainfall)
    seed: int = 0  # random seed of drop sizes, shapes and placement
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def smallest_drop_mm(p: DropsParams) -> float:
    """Width of the smallest drop: the minimum gap plus the opening's fillet margin and a hole margin."""
    return p.min_gap_mm + 2 * FILLET_MARGIN_MM + HOLE_MARGIN_MM


def size_mm(p: DropsParams) -> float:
    """Effective largest drop size: ``size_mm`` or the style default."""
    return p.size_mm or DEFAULT_SIZE_MM[p.style]


def _validate(p: DropsParams) -> None:
    if p.gap_mm < p.min_feature_mm:
        raise ValueError(
            f"gap_mm {p.gap_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use gap_mm >= {p.min_feature_mm:g}"
        )
    if p.size_mm < 0:
        raise ValueError(f"size_mm must be >= 0 (0 picks the style default), got {p.size_mm:g}")
    least = LEAST_SIZE_MM[p.style]
    if p.size_mm and p.size_mm < least:
        raise ValueError(f"size_mm {p.size_mm:g} is too small for {p.style} drops; use size_mm >= {least:g}")
    if abs(p.slant_deg) > 45:
        raise ValueError(f"slant_deg must be between -45 and 45, got {p.slant_deg:g}")


def _power(lo: float, hi: float, exponent: float, rng: np.random.Generator) -> float:
    """A size in ``[lo, hi]`` drawn with density proportional to ``size ** -exponent``."""
    u = rng.random()
    if exponent == 1.0:
        return lo * (hi / lo) ** u
    k = 1.0 - exponent
    return (lo**k + u * (hi**k - lo**k)) ** (1.0 / k)


class _Packer:
    """Holes inside ``inner``, each more than ``gap`` from all other holes and keep-out zones."""

    def __init__(self, p: DropsParams) -> None:
        self.inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
        self.gap = p.gap_mm
        self.radius = fillet_radius(0.0, p.min_gap_mm)
        self.min_feature = p.min_feature_mm
        self.x0, self.y0, self.x1, self.y1 = self.inner.bounds
        self.size = (math.ceil((self.x1 - self.x0) / RASTER_MM), math.ceil((self.y1 - self.y0) / RASTER_MM))
        self.occupied = Image.new("1", self.size, 0)
        self.shapes: list[ShapelyPolygon] = []
        self.hole: list[bool] = []
        self.grid: dict[tuple[int, int], list[int]] = {}

    @property
    def holes(self) -> list[ShapelyPolygon]:
        return [s for s, h in zip(self.shapes, self.hole, strict=True) if h]

    def _cells(self, bounds: tuple[float, float, float, float]) -> list[tuple[int, int]]:
        x0, y0, x1, y1 = bounds
        i0, j0 = math.floor((x0 - self.gap) / GRID_MM), math.floor((y0 - self.gap) / GRID_MM)
        i1, j1 = math.floor((x1 + self.gap) / GRID_MM), math.floor((y1 + self.gap) / GRID_MM)
        return [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]

    def clean(self, shape: ShapelyPolygon) -> ShapelyPolygon | None:
        """``shape`` clipped to the inner area and opened (its largest piece); ``None`` if nothing usable is left."""
        if not self.inner.contains(shape):
            shape = shape.intersection(self.inner)
        pieces = open_holes([shape], inset_mm=0.0, radius_mm=self.radius, min_feature_mm=self.min_feature)
        if not pieces:
            return None
        return max((ShapelyPolygon(c) for c in pieces), key=lambda h: h.area)

    def circle(self, x: float, y: float, width: float) -> ShapelyPolygon | None:
        """A round drop; only clipped circles need the opening."""
        disk = Point(x, y).buffer(width / 2, quad_segs=CIRCLE_QUAD_SEGS)
        if self.inner.contains(disk):
            return ShapelyPolygon(coords(disk))
        return self.clean(disk)

    def fits(self, shape: ShapelyPolygon) -> bool:
        near = {k for cell in self._cells(shape.bounds) for k in self.grid.get(cell, ())}
        if not near:
            return True
        others = np.array([self.shapes[k] for k in near], dtype=object)
        return not shapely.dwithin(others, shape, self.gap + DISTANCE_SLACK_MM).any()

    def add(self, shape: ShapelyPolygon, *, hole: bool = True) -> None:
        k = len(self.shapes)
        for cell in self._cells(shape.bounds):
            self.grid.setdefault(cell, []).append(k)
        self.shapes.append(shape)
        self.hole.append(hole)
        pixels = [((x - self.x0) / RASTER_MM, (y - self.y0) / RASTER_MM) for x, y in shape.exterior.coords]
        ImageDraw.Draw(self.occupied).polygon(pixels, fill=1)

    def place(self, shape: ShapelyPolygon | None) -> bool:
        """Add the hole ``shape`` if it is usable and fits."""
        if shape is None or not self.fits(shape):
            return False
        self.add(shape)
        return True

    def fill(self, grade: _Grade, top: float, floor: float, make: Callable[[float, float, float], ShapelyPolygon | None], rng: np.random.Generator) -> None:
        """Pack drops ``make(size, x, y)`` of ``grade`` (sizes ``grade.size * top``, at least ``floor``) until its budget or the room runs out.

        Candidate sites come from a distance transform of the occupancy raster; a drop is never sized beyond
        the room at its site, and every drop is checked exactly before it is placed.
        """
        lo, hi = max(floor, grade.size[0] * top), max(floor, grade.size[1] * top)
        budget = grade.budget * self.inner.area
        need = self.gap + lo / 2
        dead = np.zeros(self.size[::-1], bool)
        area = 0.0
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
                size = max(lo, min(_power(lo, hi, grade.exponent, rng), 2 * (room[row, col] - self.gap)))
                drop = None
                for _ in range(FIT_TRIES):
                    drop = make(size, x, y)
                    if drop is not None and self.fits(drop):
                        break
                    drop = None
                    if size <= lo:
                        break
                    size = max(lo, size * FIT_SHRINK)
                if drop is None:
                    dead[row, col] = True
                    continue
                self.add(drop)
                pixels = [((u - self.x0) / RASTER_MM, (v - self.y0) / RASTER_MM) for u, v in drop.buffer(need, quad_segs=2).exterior.coords]
                block.polygon(pixels, fill=1)
                area += drop.area
                if area >= budget:
                    return


def _lumpy(packer: _Packer, width: float, top: float, x: float, y: float, rng: np.random.Generator) -> ShapelyPolygon | None:
    """A drop ``width`` wide: round when small, lumpier the closer it comes to the largest drop ``top``."""
    lump = max(0.0, (width / top - 0.25) / 0.75)
    if lump == 0.0:
        return packer.circle(x, y, width)
    theta = np.linspace(0, 2 * math.pi, LUMP_POINTS, endpoint=False)
    r = np.ones_like(theta)
    for k, amp in enumerate(LUMP, start=2):
        r += rng.uniform(0, amp * lump) * np.cos(k * theta + rng.uniform(0, 2 * math.pi))
    r *= width / 2 / r.max()
    return packer.clean(ShapelyPolygon(np.column_stack([x + r * np.cos(theta), y + r * np.sin(theta)])))


def _condensation(p: DropsParams, packer: _Packer, rng: np.random.Generator) -> None:
    top, floor = size_mm(p), smallest_drop_mm(p)
    for grade in CONDENSATION_GRADES:
        packer.fill(grade, top, floor, lambda w, x, y: _lumpy(packer, w, top, x, y, rng), rng)


def _rotate(u: np.ndarray, v: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Turn local ``(across, along)`` offsets (along points down) so that ``along`` leans ``angle`` to the right."""
    c, s = math.cos(angle), math.sin(angle)
    return u * c + v * s, v * c - u * s


def teardrop(x: float, y: float, length: float, angle: float) -> ShapelyPolygon:
    """A teardrop ``length`` long centred on ``(x, y)``, round end down, its tip up and leaning ``angle`` to the left."""
    t = np.linspace(0, 2 * math.pi, TEAR_POINTS, endpoint=False)
    scale = TEAR_WIDTH * length / 2 / 0.7698  # max of sin t sin(t / 2)
    u, v = _rotate(scale * np.sin(t) * np.sin(t / 2), -length / 2 * np.cos(t), angle)
    return ShapelyPolygon(np.column_stack([x + u, y + v]))


def _teardrops(p: DropsParams, packer: _Packer, rng: np.random.Generator) -> None:
    top = size_mm(p)
    slant = math.radians(p.slant_deg)

    def make(length: float, x: float, y: float) -> ShapelyPolygon | None:
        return packer.clean(teardrop(x, y, length, slant + math.radians(rng.uniform(-TEAR_JITTER_DEG, TEAR_JITTER_DEG))))

    for grade in TEARDROP_GRADES:
        packer.fill(grade, top, LEAST_SIZE_MM["teardrops"], make, rng)


def _stroke(points: np.ndarray, widths: np.ndarray) -> ShapelyPolygon:
    """Union of disks of diameter ``widths`` centred on ``points``: a stroke of varying width."""
    disks = shapely.buffer(shapely.points(points), widths / 2, quad_segs=CIRCLE_QUAD_SEGS)
    return shapely.union_all(disks).simplify(STROKE_SIMPLIFY_MM)


def _trail(packer: _Packer, x: float, y: float, drop: float, length: float, p: DropsParams, rng: np.random.Generator) -> ShapelyPolygon:
    """A running drop at ``(x, y)`` and its trail ``length`` mm up; places the holes and returns the wiped zone."""
    floor = smallest_drop_mm(p)
    s = np.arange(0.0, length, TRAIL_STEP_MM)
    walk = ndimage.gaussian_filter1d(np.cumsum(rng.normal(0, TRAIL_JITTER_MM, s.size)), TRAIL_SMOOTH_MM / TRAIL_STEP_MM)
    wander = walk - walk[0]
    for _ in range(2):
        amp, wave, phase = rng.uniform(*TRAIL_WANDER_MM), rng.uniform(*TRAIL_WAVE_MM), rng.uniform(0, 2 * math.pi)
        wander += amp * (np.sin(2 * math.pi * s / wave + phase) - math.sin(phase))
    centre = np.column_stack([x + wander, y - s])
    width = floor + (TRAIL_WIDTH * drop - floor) * (1 - s / length) ** 1.5
    head = rng.uniform(*TRAIL_HEAD) * length
    pieces: list[ShapelyPolygon] = []
    body = affinity.scale(Point(x, y).buffer(drop / 2, quad_segs=CIRCLE_QUAD_SEGS), 1.0, 1.1)
    near = s <= head
    pieces.append(_stroke(centre[near], width[near]).union(body).buffer(MELD_MM).buffer(-MELD_MM))
    end, reach = max(head + width[near][-1] / 2, 0.55 * drop), 0.0  # top of the previous piece: last disk centre, radius
    while True:
        frac = max(0.0, end - head) / (length - head)
        edge = end + reach + max(p.gap_mm, BRIDGE_MM) * rng.uniform(1.0, 1.4 + 2.5 * frac)  # bridge, wider towards the end
        i = min(int(edge / TRAIL_STEP_MM), len(s) - 1)
        dash = min(TRAIL_DASH_MM * (1 - frac) ** 1.5 * rng.uniform(0.5, 1.3), length - edge - width[i])
        if dash < 1.5 * width[i]:
            bead = max(floor, width[i] * rng.uniform(0.9, 1.3))
            end, reach = edge + bead / 2, bead / 2
            if end >= length:
                break
            if rng.random() >= 0.15 + 0.35 * frac:  # else the bead dried out, leaving a longer bridge
                k = min(int(end / TRAIL_STEP_MM), len(s) - 1)
                pieces.append(Point(*centre[k]).buffer(bead / 2, quad_segs=CIRCLE_QUAD_SEGS))
        else:
            start = edge + width[i] / 2
            i, j = int(start / TRAIL_STEP_MM), int((start + dash) / TRAIL_STEP_MM)
            pieces.append(_stroke(centre[i : j + 1], width[i : j + 1]))
            end, reach = s[j], width[j] / 2
    for piece in pieces:
        packer.place(packer.clean(piece))
    wiped = _stroke(centre[::4], width[::4] + 2 * TRAIL_CLEAR_MM)
    return wiped.union(body.buffer(TRAIL_CLEAR_MM))


def _window(p: DropsParams, packer: _Packer, rng: np.random.Generator) -> None:
    top, floor = size_mm(p), smallest_drop_mm(p)
    x0, y0, x1, y1 = packer.inner.bounds
    count = max(1, round((x1 - x0) / TRAIL_PITCH_MM))
    pitch = (x1 - x0) / count
    wiped = []
    for k in range(count):
        drop = rng.uniform(0.6, 1.0) * top
        x = x0 + (k + 0.5 + rng.uniform(-0.25, 0.25)) * pitch
        y = rng.uniform(y0 + 0.5 * (y1 - y0), y1 - 0.6 * drop)
        length = rng.uniform(0.7, 1.2) * (y - y0)
        wiped.append(_trail(packer, x, y, drop, length, p, rng))
    for zone in wiped:
        for part in getattr(zone, "geoms", [zone]):
            packer.add(ShapelyPolygon(part.exterior), hole=False)
    for grade in WINDOW_GRADES:
        packer.fill(grade, top, floor, lambda w, x, y: _lumpy(packer, w, top, x, y, rng), rng)


def _streak(x: float, y: float, length: float, head: float, angle: float, floor: float) -> ShapelyPolygon:
    """A rain streak: a round head of width ``head`` at ``(x, y)`` and a thinner tail ``length`` long up the fall line."""
    u, v = _rotate(np.array([0.0]), np.array([-1.0]), angle)
    tail = max(floor, STREAK_TAIL * head)
    end = (x + (length - head / 2) * u[0], y + (length - head / 2) * v[0])
    body = affinity.rotate(
        affinity.scale(Point(x, y).buffer(head / 2, quad_segs=CIRCLE_QUAD_SEGS), 1.0, 1.3), -math.degrees(angle), origin=(x, y)
    )
    return body.union(LineString([(x, y), end]).buffer(tail / 2, quad_segs=CIRCLE_QUAD_SEGS))


def _crown(packer: _Packer, x: float, ground: float, p: DropsParams, rng: np.random.Generator) -> ShapelyPolygon:
    """A splash crown on the water line at ``ground``: bowl, spikes and beads; returns its keep-out zone."""
    floor = smallest_drop_mm(p)
    half = rng.uniform(*CROWN_MM)
    depth = 0.45 * half
    cy = ground - LINE_MM / 2 - p.gap_mm - LINE_MM / 2 - depth  # centre of the bowl's ellipse
    t = np.linspace(math.radians(15), math.radians(165), 40)
    bowl = LineString(np.column_stack([x + half * np.cos(t), cy + depth * np.sin(t)])).buffer(LINE_MM / 2)
    shapes = [bowl]
    spikes = min(int(rng.integers(*CROWN_SPIKES)), 1 + int(2 * CROWN_SPREAD * half / (floor + p.gap_mm + CROWN_ROOM_MM)))
    for k in range(spikes):
        u = CROWN_SPREAD * (2 * k / max(1, spikes - 1) - 1)  # root across the rim, -1 left .. 1 right
        root = np.array([x + u * half, cy + depth * math.sin(math.radians(15)) - LINE_MM / 2 - p.gap_mm - 0.65 * floor - CROWN_ROOM_MM])
        d = np.array([CROWN_FAN * u, -1.0])
        d /= np.hypot(*d)
        tip = root + d * rng.uniform(0.5, 0.8) * half * (1 - 0.3 * abs(u))
        steps = np.linspace(0, 1, 12)[:, None]
        shapes.append(_stroke(root + (tip - root) * steps, floor * (1 + 0.3 * steps[:, 0])))  # the tip swells into a drop
        bead = rng.uniform(1.0, 1.4) * floor
        flight = p.gap_mm + bead / 2 + 0.65 * floor + rng.uniform(0.3, 3.0)
        shapes.append(Point(*(tip + d * flight)).buffer(bead / 2, quad_segs=CIRCLE_QUAD_SEGS))
    for shape in shapes:
        packer.place(packer.clean(shape))
    return shapely.union_all(shapes).convex_hull.buffer(2.0)


def _rainfall(p: DropsParams, packer: _Packer, rng: np.random.Generator) -> None:
    top, floor = size_mm(p), smallest_drop_mm(p)
    slant = math.radians(p.slant_deg)
    x0, y0, x1, y1 = packer.inner.bounds
    ground = y1 - max(GROUND * (y1 - y0), LINE_MM)
    at = x0 + rng.uniform(0, WATER_DASH_MM[0])  # dashed water line
    while at < x1:
        dash = rng.uniform(*WATER_DASH_MM)
        packer.place(packer.clean(LineString([(at, ground), (at + dash, ground)]).buffer(LINE_MM / 2)))
        at += dash + rng.uniform(1.0, 2.0) * max(p.gap_mm, BRIDGE_MM)
    count = max(1, round((x1 - x0) / CROWN_PITCH_MM))
    pitch = (x1 - x0) / count
    for k in range(count):
        zone = _crown(packer, x0 + (k + 0.5 + rng.uniform(-0.25, 0.25)) * pitch, ground, p, rng)
        packer.add(ShapelyPolygon(zone.exterior), hole=False)
    sky = ground - LINE_MM / 2 - p.gap_mm
    phase = rng.uniform(0, 2 * math.pi)
    tries = round(STREAK_TRIES * (x1 - x0) * (sky - y0))
    xs, ys = rng.uniform(x0, x1, tries), rng.uniform(y0, sky, tries)
    lengths = np.sort(np.array([_power(STREAK_SIZE[0] * top, top, 1.0, rng) for _ in range(tries)]))[::-1]
    across = xs * math.cos(slant) - ys * math.sin(slant)  # distance across the fall lines
    wobble = CURTAIN_WOBBLE * np.sin(2 * math.pi * ys / (CURTAIN_SWAY * CURTAIN_MM) + phase)
    density = CURTAIN_FLOOR + (1 - CURTAIN_FLOOR) * (0.5 + 0.5 * np.sin(2 * math.pi * across / CURTAIN_MM + phase + wobble)) ** 2
    keep = rng.random(tries) < density
    heads = rng.uniform(*STREAK_WIDTH_MM, tries)
    jitter = np.radians(rng.uniform(-TEAR_JITTER_DEG / 2, TEAR_JITTER_DEG / 2, tries))
    for k in np.flatnonzero(keep).tolist():
        y = float(ys[k])
        streak = _streak(float(xs[k]), y, float(lengths[k]), float(heads[k]), slant + float(jitter[k]), floor)
        if streak.bounds[3] > sky:
            continue
        packer.place(packer.clean(streak))


def _apollo(ci: np.ndarray, ri: float, cj: np.ndarray, rj: float, reach: float) -> ShapelyPolygon | None:
    """Where the ripples of set ``j`` win over those of ``i``: ``d_j - r_j < d_i - r_i``, star-shaped about ``c_j``.

    Along a ray ``c_j + t u`` the difference ``d_j - d_i`` never decreases, so the region ends at
    ``t* = (|D|^2 - delta^2) / (2 (u . D - delta))`` with ``D = c_i - c_j`` and ``delta = r_j - r_i``
    (unbounded when ``u . D <= delta``; capped at ``reach``). ``None`` when the region is empty.
    """
    d = ci - cj
    dist, delta = float(np.hypot(*d)), rj - ri
    if delta <= -dist:
        return None
    phi = np.linspace(0, 2 * math.pi, 360, endpoint=False)
    u = np.column_stack([np.cos(phi), np.sin(phi)])
    dot = u @ d - delta
    with np.errstate(divide="ignore"):
        t = np.where(dot > 0, (dist**2 - delta**2) / (2 * np.where(dot > 0, dot, 1.0)), reach)
    t = np.minimum(t, reach)
    return ShapelyPolygon(cj + u * t[:, None]).buffer(0)


def _ring_arcs(cx: float, cy: float, radius: float, width: float, dash: float, bridge: float, rng: np.random.Generator) -> list[ShapelyPolygon]:
    """A ripple ring of centre radius ``radius`` cut into dashes about ``dash`` long by radial bridges ``bridge`` wide at the inner edge."""
    inner, outer = radius - width / 2, radius + width / 2
    n = max(RING_MIN_DASHES, math.ceil(2 * math.pi * radius / dash))
    gap = bridge / inner
    step = 2 * math.pi / n
    start = rng.uniform(0, step)
    arcs = []
    for k in range(n):
        a0 = start + k * step + gap / 2
        a1 = start + (k + 1) * step - gap / 2
        m = max(4, math.ceil((a1 - a0) * outer / ARC_POINTS_MM))
        a = np.linspace(a0, a1, m)
        ring = np.concatenate([np.column_stack([np.cos(a), np.sin(a)]) * outer, np.column_stack([np.cos(a[::-1]), np.sin(a[::-1])]) * inner])
        arcs.append(ShapelyPolygon(ring + (cx, cy)))
    return arcs


def _puddle(p: DropsParams, packer: _Packer, rng: np.random.Generator) -> None:
    top, floor = size_mm(p), smallest_drop_mm(p)
    x0, y0, x1, y1 = packer.inner.bounds
    area = (x1 - x0) * (y1 - y0)
    sets: list[tuple[np.ndarray, float]] = []
    covered = 0.0
    for _ in range(4000):
        if covered >= RIPPLE_COVER * area:
            break
        r = _power(RIPPLE_SIZE[0] * top, top, 1.0, rng)
        c = np.array([rng.uniform(x0 - 0.2 * r, x1 + 0.2 * r), rng.uniform(y0 - 0.2 * r, y1 + 0.2 * r)])
        if any(np.hypot(*(c - q)) < RIPPLE_SPACING * (r + s) for q, s in sets):
            continue
        sets.append((c, r))
        covered += math.pi * r * r
    sets.sort(key=lambda s: -s[1])
    gap = max(p.gap_mm, RING_GAP_MM)
    bridge = max(p.gap_mm, BRIDGE_MM)
    for i, (c, r) in enumerate(sets):
        rivals = [
            _apollo(c, r, q, s, 2 * (r + s) + 10.0)
            for j, (q, s) in enumerate(sets)
            if j != i and np.hypot(*(c - q)) < r + s + p.gap_mm
        ]
        lost = shapely.union_all([z for z in rivals if z is not None])
        if not lost.is_empty and lost.contains(Point(*c)):
            continue
        lost = lost.buffer(p.gap_mm / 2 + DISTANCE_SLACK_MM) if not lost.is_empty else None
        shapes: list[ShapelyPolygon] = []
        d = rng.uniform(*RIPPLE_DROP_MM)  # the drop, or the room left where it already sank
        if rng.random() < RIPPLE_DROP:
            shapes.append(Point(*c).buffer(d / 2, quad_segs=CIRCLE_QUAD_SEGS))
        first = d / 2 + gap + RING_WIDTH_MM[0] / 2
        n = max(1, math.floor((r - first - RING_WIDTH_MM[1] / 2) / (gap + sum(RING_WIDTH_MM) / 2)) + 1)
        at = first
        for k in range(n):
            f = k / max(1, n - 1)
            width = RING_WIDTH_MM[0] + (RING_WIDTH_MM[1] - RING_WIDTH_MM[0]) * f
            dash = RING_DASH_MM[0] + (RING_DASH_MM[1] - RING_DASH_MM[0]) * f
            shapes += _ring_arcs(float(c[0]), float(c[1]), at, width, dash, bridge, rng)
            next_width = RING_WIDTH_MM[0] + (RING_WIDTH_MM[1] - RING_WIDTH_MM[0]) * (k + 1) / max(1, n - 1)
            at += width / 2 + gap + next_width / 2
        for shape in shapes:
            if lost is not None:
                shape = shape.difference(lost)
            if shape.is_empty or not shape.intersects(packer.inner):
                continue
            for part in getattr(shape, "geoms", [shape]):
                packer.place(packer.clean(part))
    raindrops = _Grade((0.0, 1.0), 0.02, 2.0)
    packer.fill(raindrops, RIPPLE_DROP_MM[1], floor, lambda w, x, y: packer.circle(x, y, w), rng)


STYLES: dict[Style, Callable[[DropsParams, _Packer, np.random.Generator], None]] = {
    "condensation": _condensation,
    "window": _window,
    "teardrops": _teardrops,
    "rainfall": _rainfall,
    "puddle": _puddle,
}


def generate(params: DropsParams) -> Pattern:
    """Build the water drops pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    packer = _Packer(p)
    STYLES[p.style](p, packer, rng)
    holes: list[Polygon] = [coords(h) for h in packer.holes]
    meta: dict[str, object] = {
        "style": p.style,
        "size_mm": round(size_mm(p), 4),
        "gap_mm": round(p.gap_mm, 4),
        "slant_deg": round(p.slant_deg, 4),
        "seed": p.seed,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "drops", meta)
