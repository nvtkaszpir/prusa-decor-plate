"""Forest seen from the air: white tree crowns packed on the black forest floor, their shadows and gaps.

Each crown is one white hole; the black around and between the crowns is the shaded ground. Every
canopy packs crowns of a few size grades, largest first, so the smaller grades fill the room left
between the larger ones, the way saplings and understorey fill the gaps of a real canopy:

- ``mixed``: mixed woodland: lumpy broadleaf crowns of the largest grade, star-shaped conifers of the
  middle grade, both kinds among the small trees, and a few clearings, black glades holding only a
  few bushes.
- ``conifer``: a dense spruce and fir stand: every crown is a star whose white branch tips radiate from
  the leader, sizes ranging from saplings to old trees, packed tightly.
- ``deciduous``: a broadleaf canopy: cauliflower crowns, each a ring of round lobes about a centre
  lobe, packed edge to edge.
- ``plantation``: a managed forest: round, finely serrated young spruce crowns in straight rows on a
  slightly rotated grid, black lanes between the rows, now and then a missing tree, and a white forest
  track crossing the stand with the trees beside it felled.
- ``river``: mixed woodland cut by a winding white river with meadows on its banks; the crowns pack
  right up to the water.

Crown outlines (looked at from above, https://en.wikipedia.org/wiki/Crown_(botany)): a conifer is a
star of branch tips around valleys (more tips on larger trees), a few valleys continuing into black
creases towards the leader, the gaps between branch whorls; a broadleaf crown is the union of a centre
lobe and a ring of lobes touching its circle, and some of the cusps between two lobes continue into a
black crease.

Packing: candidate centres come from a raster of the room each pixel centre has (the exact distance to
the nearest placed core circle, updated around every new core); a core is placed at a candidate with a
radius drawn from its grade and capped by the room there, then every core grows into the room left
around it. A crown reaches beyond its core (``SPREAD``), so neighbouring crowns overlap; each crown is
then trimmed back from the crowns placed before it, so the larger trees keep their outline and the
smaller ones fill the gaps around them, the way a closed canopy looks from above.

Why the contest rules hold:

* black width: every crown loses everything within ``gap_mm >= min_feature`` of the crowns placed
  before it and of the river or track, so crowns stay at least ``gap_mm`` apart; creases are capsules
  wider than ``gap_mm`` with round ends; every crown outline, the river and the track are closed by
  half the minimum feature before creases and trims are cut, so no black wedge between two lobes, two
  star tips or the banks of a tight bend is thinner than the minimum; where a crease or a trim crosses
  an outline, the white keeps the convex corner (rounded by the opening) and the black the reflex one;
* white width: every crown, the river and the track go through ``open_holes`` with a disk of radius
  >= min_gap / 2, which drops white slivers and splits pinched parts apart by at least min_feature;
* connectivity: holes are disjoint, simply connected and inside the inner rectangle; every crease
  starts outside its crown, so the black detail inside a crown is a peninsula of the forest floor,
  never an island. The river and the track may run from one side of the sheet to the other: the
  black on both banks stays tied to the frame.

Implemented from scratch for this project.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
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
    Polygon,
)

Canopy = Literal["mixed", "conifer", "deciduous", "plantation", "river"]
Kind = Literal["conifer", "broadleaf", "either"]
Crown = Literal["conifer", "broadleaf", "spruce"]
Outline = tuple[ShapelyPolygon, list[ShapelyPolygon]]
"""A crown outline and the crease capsules to cut into it."""


@dataclass(frozen=True)
class _Grade:
    kind: Kind  # crown outline; either picks a conifer with probability CONIFER_SHARE
    size: tuple[float, float]  # core diameter range, fractions of crown_mm
    budget: float  # share of the inner area this grade's cores may cover; math.inf fills all room left


GRADES: dict[Canopy, tuple[_Grade, ...]] = {
    "mixed": (
        _Grade("broadleaf", (0.9, 1.3), 0.3),
        _Grade("conifer", (0.6, 0.9), 0.12),
        _Grade("either", (0.35, 0.6), math.inf),
    ),
    "conifer": (
        _Grade("conifer", (0.9, 1.3), 0.3),
        _Grade("conifer", (0.55, 0.9), 0.15),
        _Grade("conifer", (0.35, 0.55), math.inf),
    ),
    "deciduous": (
        _Grade("broadleaf", (1.0, 1.4), 0.4),
        _Grade("broadleaf", (0.6, 1.0), 0.12),
        _Grade("broadleaf", (0.35, 0.6), math.inf),
    ),
    "river": (
        _Grade("broadleaf", (0.9, 1.3), 0.25),
        _Grade("conifer", (0.6, 0.9), 0.12),
        _Grade("either", (0.35, 0.6), math.inf),
    ),
}
"""Packing grades per canopy, largest first (``plantation`` plants a grid instead)."""

CONIFER_SHARE = 0.4
"""Probability that a crown of an ``either`` grade is a conifer."""

SPREAD: dict[Crown, float] = {"conifer": 0.6, "broadleaf": 0.75, "spruce": 1.0}
"""Core radius over crown radius: conifer tips reach between their neighbours' tips, broadleaf lobes press
into their neighbours' cusps; plantation spruces stand on their own grid."""

GROW = 1.6
"""Largest factor a core grows by into the room left around it once all grades are packed."""

HOLE_MARGIN_MM = 0.1
"""Extra width of the smallest crown beyond the minimum gap and the opening's fillet margin."""

PACK_MM = 0.5
"""Pixel size of the room raster that proposes crown centres (exact at the pixel centres)."""

ROUND_SITES = 400
"""Candidate centres tried per packing round before the candidate list is refreshed."""

TRIM_KEEP = 0.3
"""A part of a crown left after trimming it back from earlier crowns is kept only when it covers at least
this share of the crown; smaller scraps (a tree hidden under its neighbours) stay black."""

SLACK_MM = 1e-3
"""Extra gap demanded between crowns: absorbs rounding hole coordinates to 4 decimals."""

CREASE_MARGIN_MM = 0.2
"""Creases are this much wider than ``gap_mm``, so a rasterized crease never drops below the minimum."""

CREASE_LEAST_MM = 1.0
"""A crease is only cut when it reaches at least this far into its crown."""

CONIFER_TIP_MM = 5.5
"""Spacing of the branch tips of a conifer along its crown circle (sets the tip count)."""

CONIFER_TIPS = (5, 14)
"""Branch tip count range of a conifer star (end exclusive)."""

CONIFER_TIP = (0.75, 1.0)
"""Branch tip radius range, fractions of the crown radius."""

CONIFER_VALLEY = (0.45, 0.62)
"""Valley radius range between two branch tips, fractions of the crown radius."""

CONIFER_JITTER = 0.15
"""Angular jitter of branch tips, as a fraction of the tip spacing."""

CONIFER_HUB = 0.3
"""Creases of a conifer stop at this fraction of the crown radius from the leader."""

CONIFER_CREASES = (2, 6)
"""Crease count range of a conifer (end exclusive), fewer when the white between their inner ends would
be too narrow."""

SPRUCE_TIPS = (12, 17)
"""Branch tip count range of a plantation spruce (end exclusive)."""

SPRUCE_TIP = (0.9, 1.0)
"""Branch tip radius range of a plantation spruce, fractions of the crown radius."""

SPRUCE_VALLEY = (0.7, 0.8)
"""Valley radius range of a plantation spruce, fractions of the crown radius."""

LOBES = (5, 9)
"""Outer lobe count range of a broadleaf crown (end exclusive)."""

LOBE_RADIUS = (0.3, 0.42)
"""Outer lobe radius range, fractions of the crown radius."""

LOBE_JITTER = 0.2
"""Angular jitter of the outer lobes, as a fraction of their spacing."""

LOBE_CREASE = 0.5
"""Probability that the cusp between two neighbouring lobes continues into a crease."""

LOBE_CREASE_DEPTH = (0.45, 0.65)
"""Inner end of a broadleaf crease, fractions of the crown radius from its centre."""

QUAD_SEGS = 8
"""Segments per quarter circle of a lobe."""

CLEARING_AREA_MM2 = 15000.0
"""Inner area per clearing of the ``mixed`` canopy (at least one clearing on any sheet)."""

CLEARING_RADIUS = (0.7, 1.1)
"""Clearing radius range, fractions of ``crown_mm``."""

MEADOWS = 2
"""Meadows on the banks of the ``river`` canopy."""

MEADOW_RADIUS = (1.0, 1.4)
"""Meadow radius range, fractions of ``crown_mm``."""

GLADE_SHARE = 0.15
"""A clearing or meadow radius is at most this fraction of the shorter inner side."""

GLADE_POINTS = 24
"""Outline points of a clearing or meadow."""

GLADE_LUMP = 0.2
"""Largest relative radial wobble of a clearing or meadow outline."""

BUSHES = (2, 6)
"""Bushes tried per clearing or meadow (range, end exclusive)."""

BUSH_SIZE = (0.3, 0.45)
"""Bush diameter range, fractions of ``crown_mm``."""

BUSH_TRIES = 60
"""Random spots tried per bush."""

SMALLEST = min(BUSH_SIZE[0], *(g.size[0] for grades in GRADES.values() for g in grades))
"""Smallest crown (or core) diameter of any tree, as a fraction of ``crown_mm`` (sets the least ``crown_mm``)."""

RIVER_WAVES = (0.12, 0.05)
"""Amplitudes of the river's two meanders, fractions of the inner width."""

RIVER_WAVELENGTH = (0.9, 0.4)
"""Wavelengths of the river's two meanders, fractions of the inner height."""

RIVER_POINTS = 200
"""Points along the river (or track) centreline."""

ROW_TILT = (math.radians(4), math.radians(12))
"""Plantation grid rotation range (either sign)."""

ROW_TREE_PITCH = 0.75
"""Distance between two plantation trees of a row beyond the gap, as a fraction of ``crown_mm``."""

ROW_PITCH = 1.45
"""Distance between plantation rows, as a multiple of the tree pitch along a row."""

ROW_TREE = (1.05, 1.2)
"""Plantation crown diameter range, fractions of the tree pitch along a row."""

MISSING = 0.06
"""Share of plantation trees missing (felled or dead)."""

TRACK_ANGLE = (math.radians(50), math.radians(75))
"""Angle between the plantation track and the rows."""

TRACK_BEND = 0.08
"""Sideways bend of the plantation track, as a fraction of the inner diagonal."""


@dataclass(frozen=True)
class ForestParams:
    canopy: Canopy = "mixed"  # mixed (broadleaf, conifers, clearings) | conifer (spruce stars) | deciduous (lobed crowns) | plantation (spruce rows, track) | river (river and meadows)
    crown_mm: float = 16.0  # typical diameter of a large crown; smaller trees scale with it
    gap_mm: float = 1.5  # least black gap between crowns, the river and the track; creases are a little wider
    river_mm: float = 14.0  # river width (river)
    track_mm: float = 6.0  # forest track width (plantation)
    seed: int = 0  # random seed of crown sizes, shapes and placement, clearings, river and track
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Tree:
    x: float
    y: float
    r: float  # radius of the circle holding the whole crown
    crown: Crown


def smallest_crown_mm(p: ForestParams) -> float:
    """Diameter of the smallest crown: the minimum gap plus the opening's fillet margin and a hole margin."""
    return p.min_gap_mm + 2 * FILLET_MARGIN_MM + HOLE_MARGIN_MM


def _round_up(value: float) -> float:
    return math.ceil(value * 10 - 1e-9) / 10


def _validate(p: ForestParams) -> None:
    if p.gap_mm < p.min_feature_mm:
        raise ValueError(
            f"gap_mm {p.gap_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use gap_mm >= {p.min_feature_mm:g}"
        )
    least = smallest_crown_mm(p) / SMALLEST
    if p.crown_mm < least:
        raise ValueError(
            f"crown_mm {p.crown_mm:g} leaves the smallest trees narrower than {smallest_crown_mm(p):g} mm;"
            f" use crown_mm >= {_round_up(least):g}"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    short = min(x1 - x0, y1 - y0)
    if p.crown_mm > short / 2:
        raise ValueError(
            f"crown_mm {p.crown_mm:g} is too large for the {x1 - x0:g} x {y1 - y0:g} mm inner area;"
            f" use crown_mm <= {short / 2:g}"
        )
    band_min = 2 * fillet_radius(0.0, p.min_gap_mm)
    for name, value in (("river_mm", p.river_mm), ("track_mm", p.track_mm)):
        if value < band_min:
            raise ValueError(
                f"{name} {value:g} is narrower than the min gap {p.min_gap_mm:g} mm plus fillet margin;"
                f" use {name} >= {_round_up(band_min):g}"
            )
    if p.river_mm > short / 3:
        raise ValueError(
            f"river_mm {p.river_mm:g} leaves no room for the forest on its banks; use river_mm <= {short / 3:g}"
        )


class _Packer:
    """Places crown cores, each more than ``gap`` from the others, at centres proposed by a room raster.

    A crown reaches beyond its core (``SPREAD``), so neighbouring crowns overlap; they are trimmed
    apart exactly afterwards (``_crown_holes``).
    """

    def __init__(self, bounds: tuple[float, float, float, float], gap: float, reach: float) -> None:
        x0, y0, x1, y1 = bounds
        self.x = np.arange(x0 + PACK_MM / 2, x1, PACK_MM)
        self.y = np.arange(y0 + PACK_MM / 2, y1, PACK_MM)
        self.gap = gap + SLACK_MM
        self.reach = reach  # rooms beyond this never matter: no core is wider
        self.room = np.full((self.y.size, self.x.size), reach, np.float32)
        self.block = self.room.copy()
        self.xs: list[float] = []
        self.ys: list[float] = []
        self.rs: list[float] = []
        self.crowns: list[Crown] = []

    def keep_off(self, geom: BaseGeometry) -> None:
        """Keep cores off ``geom`` (the river, glades): rooms shrink to the raster distance from it."""
        X, Y = np.meshgrid(self.x, self.y)
        blocked = shapely.contains_xy(geom, X, Y)
        self.block = np.minimum(self.block, ndimage.distance_transform_edt(~blocked) * PACK_MM - PACK_MM)
        np.minimum(self.room, self.block, out=self.room)

    def add(self, x: float, y: float, r: float, crown: Crown) -> None:
        self.xs.append(x)
        self.ys.append(y)
        self.rs.append(r)
        self.crowns.append(crown)
        span = r + self.reach
        i0, i1 = np.searchsorted(self.y, [y - span, y + span])
        j0, j1 = np.searchsorted(self.x, [x - span, x + span])
        dist = np.hypot(self.x[j0:j1][None, :] - x, self.y[i0:i1][:, None] - y) - r
        np.minimum(self.room[i0:i1, j0:j1], dist, out=self.room[i0:i1, j0:j1])

    def clearance(self, x: float, y: float, skip: int = -1) -> float:
        """Exact distance from ``(x, y)`` to the nearest placed core (other than ``skip``), minus the gap."""
        d = np.hypot(np.asarray(self.xs) - x, np.asarray(self.ys) - y) - np.asarray(self.rs)
        if skip >= 0:
            d[skip] = np.inf
        return float(d.min(initial=np.inf)) - self.gap

    def fill(self, grade: _Grade, crown_mm: float, area: float, rng: np.random.Generator) -> None:
        lo, hi = (s * crown_mm / 2 for s in grade.size)
        covered = 0.0
        while covered < grade.budget * area:
            sites = np.flatnonzero(self.room >= lo + self.gap)
            if sites.size == 0:
                return
            for site in rng.permutation(sites)[:ROUND_SITES].tolist():
                room = float(self.room.flat[site])
                if room < lo + self.gap:
                    continue
                r = min(float(rng.uniform(lo, hi)), room - self.gap)
                conifer = grade.kind == "conifer" or (grade.kind == "either" and rng.random() < CONIFER_SHARE)
                crown: Crown = "conifer" if conifer else "broadleaf"
                i, j = divmod(site, self.x.size)
                self.add(float(self.x[j]), float(self.y[i]), r, crown)
                covered += math.pi * r * r
                if covered >= grade.budget * area:
                    return

    def grow(self, rng: np.random.Generator) -> None:
        """Grow every core, in random order, into the room around it (by at most ``GROW``)."""
        for k in rng.permutation(len(self.rs)).tolist():
            x, y = self.xs[k], self.ys[k]
            i = min(int(np.searchsorted(self.y, y)), self.y.size - 1)
            j = min(int(np.searchsorted(self.x, x)), self.x.size - 1)
            room = min(self.clearance(x, y, k), float(self.block[i, j]))
            self.rs[k] = max(self.rs[k], min(self.rs[k] * GROW, room))

    def trees(self) -> list[_Tree]:
        return [
            _Tree(x, y, r / SPREAD[c], c) for x, y, r, c in zip(self.xs, self.ys, self.rs, self.crowns, strict=True)
        ]


def _capsule(a: tuple[float, float], b: tuple[float, float], width: float) -> ShapelyPolygon:
    return LineString([a, b]).buffer(width / 2, quad_segs=QUAD_SEGS)


def _polar(t: _Tree, angle: float, radius: float) -> tuple[float, float]:
    return t.x + radius * math.cos(angle), t.y + radius * math.sin(angle)


def _apart(angles: np.ndarray, least: float, most: int, rng: np.random.Generator) -> list[int]:
    """Up to ``most`` of ``angles``, drawn in random order, each at least ``least`` radians from those kept."""
    kept: list[int] = []
    for k in rng.permutation(angles.size).tolist():
        gaps = np.abs((angles[kept] - angles[k] + math.pi) % (2 * math.pi) - math.pi)
        if len(kept) < most and (gaps >= least).all():
            kept.append(k)
    return kept


def _star(
    t: _Tree, n: int, tip: tuple[float, float], valley: tuple[float, float], rng: np.random.Generator
) -> tuple[ShapelyPolygon, np.ndarray, np.ndarray]:
    """A star of ``n`` branch tips around valleys; also returns the valley angles and radii."""
    step = 2 * math.pi / n
    angles = rng.uniform(0, step) + step * (np.arange(n) + rng.uniform(-CONIFER_JITTER, CONIFER_JITTER, n))
    valleys = angles + step / 2
    tip_r = t.r * rng.uniform(*tip, n)
    valley_r = t.r * rng.uniform(*valley, n)
    points = [_polar(t, a, r) for k in range(n) for a, r in ((angles[k], tip_r[k]), (valleys[k], valley_r[k]))]
    return ShapelyPolygon(points), valleys, valley_r


def _conifer(t: _Tree, crease: float, min_gap: float, rng: np.random.Generator) -> Outline:
    """A star of branch tips; a few valleys continue into creases towards the leader."""
    n = min(max(round(2 * math.pi * t.r / CONIFER_TIP_MM), CONIFER_TIPS[0]), CONIFER_TIPS[1] - 1)
    star, valleys, valley_r = _star(t, n, CONIFER_TIP, CONIFER_VALLEY, rng)
    hub = CONIFER_HUB * t.r
    room = (crease + min_gap + HOLE_MARGIN_MM) / (2 * hub)
    if room >= 1:
        return star, []
    picked = _apart(valleys, 2 * math.asin(room), int(rng.integers(*CONIFER_CREASES)), rng)
    creases = [
        _capsule(_polar(t, valleys[k], t.r), _polar(t, valleys[k], hub), crease)
        for k in picked
        if valley_r[k] - hub >= CREASE_LEAST_MM + crease / 2
    ]
    return star, creases


def _spruce(t: _Tree, crease: float, min_gap: float, rng: np.random.Generator) -> Outline:
    """A young spruce: a round crown serrated by many short branch tips, no creases."""
    star, _, _ = _star(t, int(rng.integers(*SPRUCE_TIPS)), SPRUCE_TIP, SPRUCE_VALLEY, rng)
    return star, []


def _broadleaf(t: _Tree, crease: float, min_gap: float, rng: np.random.Generator) -> Outline:
    """A centre lobe ringed by lobes touching the crown circle; some cusps continue into creases."""
    n = int(rng.integers(*LOBES))
    step = 2 * math.pi / n
    angles = rng.uniform(0, step) + step * (np.arange(n) + rng.uniform(-LOBE_JITTER, LOBE_JITTER, n))
    radii = t.r * rng.uniform(*LOBE_RADIUS, n)
    lobes = [
        Point(_polar(t, a, t.r - r)).buffer(r, quad_segs=QUAD_SEGS)
        for a, r in zip(angles.tolist(), radii.tolist(), strict=True)
    ]
    centre = Point(t.x, t.y).buffer(t.r - float(radii.max()), quad_segs=QUAD_SEGS)
    crown = shapely.union_all([centre, *lobes])
    depth = rng.uniform(*LOBE_CREASE_DEPTH, n) * t.r
    least = n * (crease + min_gap + HOLE_MARGIN_MM) / (2 * math.pi) + crease / 2
    cusps = (angles + np.diff(angles, append=angles[0] + 2 * math.pi) / 2).tolist()
    keep = rng.random(n) < LOBE_CREASE
    creases = [
        _capsule(_polar(t, a, t.r), _polar(t, a, max(d, least)), crease)
        for a, d, k in zip(cusps, depth.tolist(), keep.tolist(), strict=True)
        if k and t.r - max(d, least) >= 2 * CREASE_LEAST_MM + crease
    ]
    return crown, creases


CROWNS = {"conifer": _conifer, "broadleaf": _broadleaf, "spruce": _spruce}
"""Outline builder per crown kind: the crown and the creases to cut into it."""


def _glade(x: float, y: float, radius: float, rng: np.random.Generator) -> ShapelyPolygon:
    """A lumpy round clearing."""
    a = np.linspace(0, 2 * math.pi, GLADE_POINTS, endpoint=False)
    k = np.arange(2, 5)[:, None]
    wobble = (rng.uniform(-1, 1, (3, 1)) * np.cos(k * a + rng.uniform(0, 2 * math.pi, (3, 1)))).sum(axis=0)
    r = radius * (1 + GLADE_LUMP * wobble / 3)
    return ShapelyPolygon(np.column_stack([x + r * np.cos(a), y + r * np.sin(a)]))


def _clearings(p: ForestParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[ShapelyPolygon]:
    x0, y0, x1, y1 = inner.bounds
    count = max(1, round(inner.area / CLEARING_AREA_MM2))
    cap = GLADE_SHARE * min(x1 - x0, y1 - y0)
    glades: list[ShapelyPolygon] = []
    for _ in range(count):
        radius = min(cap, p.crown_mm * rng.uniform(*CLEARING_RADIUS))
        x, y = rng.uniform(x0 + radius, x1 - radius), rng.uniform(y0 + radius, y1 - radius)
        glades.append(_glade(x, y, radius, rng))
    return glades


def _band(line: LineString, width: float, p: ForestParams, inner: ShapelyPolygon) -> BaseGeometry:
    """A river or track of ``width`` along ``line``, closed so tight bends leave no sharp black spur."""
    close = p.min_feature_mm / 2 + FILLET_MARGIN_MM
    band = line.buffer(width / 2, quad_segs=QUAD_SEGS).buffer(close, quad_segs=QUAD_SEGS).buffer(-close, quad_segs=QUAD_SEGS)
    return band.intersection(inner)


def _river(p: ForestParams, inner: ShapelyPolygon, rng: np.random.Generator) -> tuple[BaseGeometry, list[ShapelyPolygon]]:
    """A meandering river from the top to the bottom of the sheet and meadows on its banks."""
    x0, y0, x1, y1 = inner.bounds
    w, h = x1 - x0, y1 - y0
    t = np.linspace(-0.1, 1.1, RIVER_POINTS)
    phases = rng.uniform(0, 2 * math.pi, 2)
    shift = rng.uniform(-0.15, 0.15) * w
    lean = rng.uniform(-0.15, 0.15) * w
    x = x0 + w / 2 + shift + lean * (t - 0.5)
    for amp, wave, phase in zip(RIVER_WAVES, RIVER_WAVELENGTH, phases.tolist(), strict=True):
        x = x + amp * w * np.sin(2 * math.pi * t / wave + phase)
    line = LineString(np.column_stack([x, y0 + t * h]))
    river = _band(line, p.river_mm, p, inner)
    cap = GLADE_SHARE * min(w, h)
    meadows: list[ShapelyPolygon] = []
    for k in range(MEADOWS):
        radius = min(cap, p.crown_mm * rng.uniform(*MEADOW_RADIUS))
        side = 1 if k % 2 == 0 else -1
        at = line.length * (0.1 + (k + 0.5) / MEADOWS + rng.uniform(-0.1, 0.1)) / 1.2
        point, ahead = line.interpolate(at), line.interpolate(at + 1.0)
        dx, dy = ahead.x - point.x, ahead.y - point.y
        norm = math.hypot(dx, dy) or 1.0
        offset = p.river_mm / 2 + radius * 0.8
        meadows.append(_glade(point.x - side * dy / norm * offset, point.y + side * dx / norm * offset, radius, rng))
    return river, meadows


def _bushes(
    packer: _Packer, glades: list[ShapelyPolygon], crown_mm: float, keep_out: BaseGeometry | None, rng: np.random.Generator
) -> None:
    """A few bushes standing alone in each clearing or meadow."""
    lo, hi = (s * crown_mm / 2 for s in BUSH_SIZE)
    for glade in glades:
        gx0, gy0, gx1, gy1 = glade.bounds
        for _ in range(int(rng.integers(*BUSHES))):
            for _ in range(BUSH_TRIES):
                x, y, r = rng.uniform(gx0, gx1), rng.uniform(gy0, gy1), rng.uniform(lo, hi)
                spot = Point(x, y)
                if not glade.contains(spot) or packer.clearance(x, y) < r:
                    continue
                if keep_out is not None and keep_out.distance(spot) < r + packer.gap:
                    continue
                packer.add(x, y, r * SPREAD["broadleaf"], "broadleaf")
                break


def _plantation(p: ForestParams, inner: ShapelyPolygon, rng: np.random.Generator) -> tuple[list[_Tree], ShapelyPolygon]:
    """Young spruces on a rotated grid of rows with a few gaps, and a track crossing the rows."""
    x0, y0, x1, y1 = inner.bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    tilt = rng.choice([-1, 1]) * rng.uniform(*ROW_TILT)
    pitch = p.crown_mm * ROW_TREE_PITCH + p.gap_mm
    row = pitch * ROW_PITCH
    reach = math.hypot(x1 - x0, y1 - y0) / 2 + pitch
    c, s = math.cos(tilt), math.sin(tilt)
    trees: list[_Tree] = []
    for v in np.arange(-math.floor(reach / row), math.floor(reach / row) + 1) * row:
        offset = rng.uniform(-0.5, 0.5) * pitch
        for u in np.arange(-math.floor(reach / pitch), math.floor(reach / pitch) + 1) * pitch + offset:
            x, y = cx + u * c - v * s, cy + u * s + v * c
            r = pitch / 2 * rng.uniform(*ROW_TREE)
            if rng.random() < MISSING or not (x0 - r < x < x1 + r and y0 - r < y < y1 + r):
                continue
            trees.append(_Tree(x, y, r, "spruce"))
    angle = tilt + rng.choice([-1, 1]) * rng.uniform(*TRACK_ANGLE)
    d = math.hypot(x1 - x0, y1 - y0)
    t = np.linspace(-0.6, 0.6, RIVER_POINTS)
    bend = TRACK_BEND * d * np.sin(math.pi * (t + 0.6) / 1.2 + rng.uniform(-0.5, 0.5))
    shift = rng.uniform(-0.2, 0.2) * min(x1 - x0, y1 - y0)
    ca, sa = math.cos(angle), math.sin(angle)
    along, across = t * d, bend + shift
    line = LineString(np.column_stack([cx + along * ca - across * sa, cy + along * sa + across * ca]))
    track = _band(line, p.track_mm, p, inner)
    verge = track.buffer(p.gap_mm + SLACK_MM)  # the track runs between the rows: trees reaching it are felled
    return [t for t in trees if verge.distance(Point(t.x, t.y)) > t.r], track


def _crown_holes(
    trees: list[_Tree], p: ForestParams, inner: ShapelyPolygon, keep_out: BaseGeometry | None, rng: np.random.Generator
) -> list[BaseGeometry]:
    """Crown outlines closed against thin black wedges, creases cut in, trimmed clear of earlier crowns and of
    the river or track."""
    crease = p.gap_mm + CREASE_MARGIN_MM
    close = p.min_feature_mm / 2 + FILLET_MARGIN_MM
    fence = p.gap_mm + SLACK_MM
    # Circumscribed polygons: every crown lies inside its circle, so none sticks out of its polygon.
    radii = [t.r / math.cos(math.pi / (4 * QUAD_SEGS)) for t in trees]
    circles = shapely.buffer(shapely.points([(t.x, t.y) for t in trees]), radii, quad_segs=QUAD_SEGS)
    tree_index = shapely.STRtree(circles)
    fences: list[BaseGeometry] = []
    shapes: list[BaseGeometry] = []
    for k, t in enumerate(trees):
        crown, creases = CROWNS[t.crown](t, crease, p.min_gap_mm, rng)
        crown = crown.buffer(close, quad_segs=QUAD_SEGS).buffer(-close, quad_segs=QUAD_SEGS)
        if creases:
            crown = crown.difference(shapely.union_all(creases))
        crown = crown.intersection(inner)
        whole = crown.area
        near = [fences[j] for j in tree_index.query(circles[k], predicate="dwithin", distance=fence).tolist() if j < k]
        if keep_out is not None and keep_out.distance(circles[k]) < fence:
            near.append(keep_out.buffer(fence, quad_segs=QUAD_SEGS))
        if near:
            crown = crown.difference(shapely.union_all(near))
        # A tree mostly hidden under its neighbours shows no more than scraps: those stay black.
        parts = shapely.get_parts(crown)
        crown = shapely.union_all(parts[shapely.area(parts) >= TRIM_KEEP * whole])
        fences.append(crown.buffer(fence, quad_segs=QUAD_SEGS))
        if not crown.is_empty:
            shapes.append(crown)
    return shapes


def generate(params: ForestParams) -> Pattern:
    """Build the forest pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    keep_out: BaseGeometry | None = None
    if p.canopy == "plantation":
        trees, keep_out = _plantation(p, inner, rng)
    else:
        glades: list[ShapelyPolygon] = []
        if p.canopy == "mixed":
            glades = _clearings(p, inner, rng)
        elif p.canopy == "river":
            keep_out, glades = _river(p, inner, rng)
        grades = GRADES[p.canopy]
        reach = max(g.size[1] for g in grades) * p.crown_mm / 2 * GROW + p.gap_mm + SLACK_MM
        packer = _Packer(inner.bounds, p.gap_mm, reach)
        blocked = shapely.union_all([*glades, *([keep_out] if keep_out is not None else [])])
        if not blocked.is_empty:
            packer.keep_off(blocked)
        for grade in grades:
            packer.fill(grade, p.crown_mm, inner.area, rng)
        packer.grow(rng)
        _bushes(packer, glades, p.crown_mm, keep_out, rng)
        trees = packer.trees()
    shapes = _crown_holes(trees, p, inner, keep_out, rng)
    holes: list[Polygon] = open_holes(
        [*([keep_out] if keep_out is not None else []), *shapes],
        inset_mm=0.0,
        radius_mm=fillet_radius(0.0, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
        min_gap_mm=p.min_gap_mm,
    )
    meta: dict[str, object] = {
        "canopy": p.canopy,
        "crown_mm": round(p.crown_mm, 4),
        "gap_mm": round(p.gap_mm, 4),
        "river_mm": round(p.river_mm, 4),
        "track_mm": round(p.track_mm, 4),
        "seed": p.seed,
        "trees": len(trees),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "forest", meta)
