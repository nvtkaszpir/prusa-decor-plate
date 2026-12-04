"""Pond ice: crack networks, impact stars, frost feathers, bubble stacks and pancake ice.

Generic procedures after the descriptions of lake and sea ice on Wikipedia
(https://en.wikipedia.org/wiki/Ice_on_lakes, https://en.wikipedia.org/wiki/Pancake_ice,
https://en.wikipedia.org/wiki/Frost#Window_frost, https://en.wikipedia.org/wiki/Fracture):

* ``cracked``: sheet-ice fracture network. Long primary cracks (``PRIMARY_WIDTH`` times
  ``crack_mm`` wide) grow both ways from the emptiest spot of the sheet as persistent random
  walks; secondary cracks then branch from the crack nearest the emptiest remaining spot, aim
  across it and run on until they meet another crack (a T junction, as tensile cracks meet at
  right angles), until no spot is farther than ``SECONDARY_STOP * scale_mm`` from a crack. Black
  cracks, white ice plates.
* ``impact``: a few long background cracks, then many radial/concentric crack stars (the
  "spider web" left by a stone thrown on ice) centred one after another in the emptiest spots.
  Rays run until they meet another star's cracks, so neighbouring stars interfere; concentric
  rings join neighbouring rays at geometrically growing radii. Gaps left between the stars get
  ordinary branching cracks.
* ``frost``: a sparse crack network whose cracks sprout feathery frost dendrites: stems at about
  60 degrees to the crack, each with side barbs at 60 degrees to it (ice's hexagonal habit),
  barbs carrying smaller barbs, every branch stopping before it crowds another one.
* ``bubbles``: clear black ice holding white methane-bubble stacks: vertical columns of round
  bubbles whose sizes swell and shrink along the stack, flat sheets of small bubbles, and a few
  short white hairline cracks.
* ``pancake``: pancake ice: rounded black plates (rounded Voronoi cells) floating in white slush,
  jostling neighbours touching at one contact each; every plate shows its raised rim as a white
  groove just inside its edge, broken by ``RIM_BRIDGES`` black ties to the plate centre.

Crack growth works on a ``GRID_MM`` occupancy grid of crack centre lines (each pixel remembers its
segment), so a growing crack finds the first crack within its clearance in constant time.

Why the contest rules hold:

* ``cracked``, ``impact``, ``frost``: every crack is a black stroke >= ``crack_mm`` >= min feature
  wide; the holes are the white regions between strokes opened with a disk of radius
  >= min_gap / 2 (``geometry.strokes_to_holes``), simply connected and separated by whole strokes,
  so the black is one region with the frame (an impact star whose rays all miss other cracks runs its
  longest ray on until it meets one; any stroke part still not reaching the frame is dropped, since
  it would be filled in with its hole and the holes inside it would overlap that hole);
* ``bubbles``: bubbles are disks of radius >= min_gap / 2 and cracks are ``crack_mm`` wide opened
  lines; every hole keeps >= min feature from every other one (dart throwing, then
  ``geometry.separated``), so the black between them is wide enough and connected;
* ``pancake``: the black is the frame plus plates plus contacts; slush pieces and rim grooves
  are the white regions left, opened by ``geometry.open_holes``; rim and ties are >= ``crack_mm``
  wide, so distinct white pieces stay >= min feature apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString, MultiLineString, MultiPoint
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import (
    coords,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    open_holes,
    separated,
    strokes_to_holes,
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

GRID_MM = 0.5
"""Pixel size of the crack occupancy grid."""

COARSE = 2
"""Grid pixels per side of a distance-field pixel when looking for the emptiest spot."""

MIN_SCALE = 4.0
"""Smallest ``scale_mm`` per ``crack_mm + min_gap_mm``."""

STEP_FACTOR = 0.08
"""Crack walk step per ``scale_mm`` (at least ``GRID_MM``, at most the clearance)."""

PRIMARY_WIDTH = 1.75
"""Primary (and frost base) crack width per ``crack_mm``."""

PRIMARY_SPAN = 2.5
"""Sheet half-perimeter per primary crack, in ``scale_mm``."""

PRIMARY_TURN = 0.06
"""Heading noise (radians per step) of primary cracks."""

SECONDARY_TURN = 0.14
"""Heading noise of secondary cracks."""

SECONDARY_STOP = 0.38
"""Secondary cracks stop once no spot is farther than this times ``scale_mm`` from a crack."""

EMPTIEST_SHARE = 0.85
"""A crack or star starts at a random spot at least this share of the largest crack distance."""

MAX_CRACKS = 5000
"""Safety bound on grown cracks."""

FRAME_TOUCH_MM = 0.02
"""A stroke part within this distance of the inner edge is joined to the frame (snapped strokes touch it)."""

IMPACT_SPAN = 6.0
"""``impact``: sheet half-perimeter per background crack, in ``scale_mm``."""

IMPACT_STOP = 0.55
"""``impact``: stars (at least one) are placed while some spot is this times ``scale_mm`` from every crack."""

IMPACT_RAYS = (7, 11)
"""``impact``: ray count range per star."""

IMPACT_REACH = (1.0, 2.0)
"""``impact``: ray length range per ``scale_mm``."""

IMPACT_RING_START = 0.22
"""``impact``: first ring radius per ``scale_mm``."""

IMPACT_RING_GROWTH = 1.55
"""``impact``: ratio of consecutive ring radii."""

IMPACT_RING_SAG = 0.07
"""``impact``: ring chords bow in by up to this share of their radius."""

IMPACT_RING_KEEP = 0.8
"""``impact``: probability of drawing each ring chord."""

FROST_STOP = 0.9
"""``frost``: base cracks stop once no spot is farther than this times ``scale_mm`` from a crack."""

FROST_SPACING = 0.28
"""``frost``: stem spacing along a base crack per ``scale_mm``."""

FROST_LENGTH = (0.35, 0.75)
"""``frost``: stem length range per ``scale_mm``."""

FROST_ANGLE = math.radians(60)
"""``frost``: branching angle of stems and barbs."""

FROST_BARB = 0.55
"""``frost``: barb length per stem length left beyond the barb root."""

FROST_DEPTH = 3
"""``frost``: branch generations (stem, barbs, barblets)."""

BUBBLE_COLUMN_SHARE = 0.7
"""``bubbles``: share of clusters that are columns (the rest are flat bubble sheets)."""

BUBBLE_MAX = 0.15
"""``bubbles``: largest bubble radius per ``scale_mm``."""

BUBBLE_PITCH = 0.75
"""``bubbles``: cluster spacing per ``scale_mm``."""

BUBBLE_SHEET_DENSITY = 0.5
"""``bubbles``: dart throws per mm^2 of a bubble sheet."""

BUBBLE_CRACK_SPAN = 4.0
"""``bubbles``: sheet half-perimeter per hairline crack, in ``scale_mm``."""

PANCAKE_PLATE = 0.85
"""``pancake``: plate seed spacing per ``scale_mm``."""

PANCAKE_JITTER = 0.5
"""``pancake``: share of the seed pitch over which each plate seed is randomly placed."""

PANCAKE_ROUND = 0.32
"""``pancake``: plate corner rounding radius per ``scale_mm``."""

PANCAKE_SLUSH = 1.4
"""``pancake``: slush gap between plates per ``crack_mm + min_gap_mm``."""

PANCAKE_CONTACT = 2.0
"""``pancake``: contact width between neighbouring plates per ``crack_mm``."""

PANCAKE_INSCRIBED = 0.85
"""``pancake``: largest corner rounding radius per plate inradius (keeps every plate)."""

RIM_BRIDGES = 3
"""``pancake``: ties across each rim groove."""

Ice = Literal["cracked", "impact", "frost", "bubbles", "pancake"]


@dataclass(frozen=True)
class PondiceParams:
    ice: Ice = "cracked"  # cracked sheet ice | impact stars | frost feathers on cracks | bubble stacks | pancake ice
    scale_mm: float = 30.0  # ice plate / star / cluster / pancake size
    crack_mm: float = 1.6  # crack width (black; white hairlines in bubbles) and pancake rim/groove width
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: PondiceParams) -> None:
    least = max(p.min_feature_mm, p.min_gap_mm)
    if p.crack_mm < least:
        raise ValueError(
            f"crack_mm {p.crack_mm:g} is below the min feature/gap {least:g} mm; use crack_mm >= {least:g}"
        )
    smallest = MIN_SCALE * (p.crack_mm + p.min_gap_mm)
    if p.scale_mm < smallest:
        raise ValueError(
            f"scale_mm {p.scale_mm:g} is too small for {p.crack_mm:g} mm cracks and {p.min_gap_mm:g} mm gaps;"
            f" use scale_mm >= {math.ceil(smallest * 10) / 10:g}"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    need = 4 * (p.crack_mm + p.min_gap_mm)
    if min(x1 - x0, y1 - y0) < need:
        raise ValueError(
            f"inner area {x1 - x0:g} x {y1 - y0:g} mm is too small for ice;"
            f" use width_mm and height_mm >= {need + 2 * p.frame_mm:g}"
        )


def _closest_on_segment(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((q - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
    return a + t[..., None] * ab


class _Net:
    """Crack centre lines with an occupancy grid; the frame is a ring of segments ``offset`` outside the inner edge."""

    def __init__(self, p: PondiceParams, offset: float) -> None:
        self.bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
        self.nx, self.ny = math.ceil(p.width_mm / GRID_MM), math.ceil(p.height_mm / GRID_MM)
        self.ids = np.full((self.ny, self.nx), -1, dtype=np.int32)
        self.a = np.empty((256, 2))
        self.b = np.empty((256, 2))
        self.group = np.empty(256, dtype=np.int64)
        self.n = 0
        self.groups = 0
        self.lines: list[tuple[np.ndarray, float, int]] = []
        x0, y0, x1, y1 = self.bounds
        x0, y0, x1, y1 = x0 - offset, y0 - offset, x1 + offset, y1 + offset
        self.add(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]), 0.0, record=False)

    def new_group(self) -> int:
        self.groups += 1
        return self.groups

    def add(self, pts: np.ndarray, width: float, group: int = 0, *, record: bool = True) -> None:
        """Add a polyline as segments of ``group`` and rasterize it; ``record`` keeps it for stroking."""
        pts = np.asarray(pts, dtype=float)
        if len(pts) < 2:
            return
        if record:
            self.lines.append((pts, width, group))
        for a, b in pairwise(pts):
            if self.n == len(self.a):
                self.a = np.resize(self.a, (2 * self.n, 2))
                self.b = np.resize(self.b, (2 * self.n, 2))
                self.group = np.resize(self.group, 2 * self.n)
            self.a[self.n], self.b[self.n], self.group[self.n] = a, b, group
            k = max(2, math.ceil(np.hypot(*(b - a)) / (GRID_MM / 2)) + 1)
            t = np.linspace(0.0, 1.0, k)[:, None]
            xy = a + t * (b - a)
            ix = np.clip((xy[:, 0] / GRID_MM).astype(int), 0, self.nx - 1)
            iy = np.clip((xy[:, 1] / GRID_MM).astype(int), 0, self.ny - 1)
            self.ids[iy, ix] = self.n
            self.n += 1

    def hit(
        self, p: np.ndarray, q: np.ndarray, clearance: float, centre: np.ndarray, radius: float, ignore: int = -1
    ) -> tuple[int, np.ndarray] | None:
        """First crack (along ``p -> q``) within ``clearance`` of the segment, and its point closest to ``p``.

        Crack pixels within ``radius`` of ``centre`` and segments of group ``ignore`` do not count.
        """
        lo = np.floor((np.minimum(p, q) - clearance) / GRID_MM).astype(int)
        hi = np.ceil((np.maximum(p, q) + clearance) / GRID_MM).astype(int) + 1
        i0, j0 = max(lo[0], 0), max(lo[1], 0)
        window = self.ids[j0 : min(hi[1], self.ny), i0 : min(hi[0], self.nx)]
        ys, xs = np.nonzero(window >= 0)
        if not len(ys):
            return None
        sid = window[ys, xs]
        c = (np.column_stack([xs + i0, ys + j0]) + 0.5) * GRID_MM
        keep = ((c - centre) ** 2).sum(1) > radius * radius
        if ignore >= 0:
            keep &= self.group[sid] != ignore
        near = _closest_on_segment(c, p, q)
        keep &= ((c - near) ** 2).sum(1) < clearance * clearance
        if not keep.any():
            return None
        pq = q - p
        along = ((c[keep] - p) * pq).sum(1)
        s = int(sid[keep][np.argmin(along)])
        return s, _closest_on_segment(p, self.a[s], self.b[s])

    def emptiest(self, rng: np.random.Generator) -> tuple[np.ndarray, float, np.ndarray]:
        """A random spot nearly as far from every crack as possible, the largest crack distance (mm) and the
        crack point closest to the spot, measured on a ``COARSE``-times coarser grid for speed."""
        ny, nx = -(-self.ny // COARSE) * COARSE, -(-self.nx // COARSE) * COARSE
        ids = np.pad(self.ids, ((0, ny - self.ny), (0, nx - self.nx)), constant_values=-1)
        ids = ids.reshape(ny // COARSE, COARSE, nx // COARSE, COARSE).max(axis=(1, 3))
        cell = GRID_MM * COARSE
        dist, (near_y, near_x) = ndimage.distance_transform_edt(ids < 0, return_indices=True)
        x0, y0, x1, y1 = self.bounds
        i0, i1 = math.ceil(x0 / cell), int(x1 / cell)
        j0, j1 = math.ceil(y0 / cell), int(y1 / cell)
        inner = dist[j0:j1, i0:i1]
        top = float(inner.max())
        ys, xs = np.nonzero(inner >= EMPTIEST_SHARE * top)
        k = int(rng.integers(len(ys)))
        j, i = ys[k] + j0, xs[k] + i0
        spot = (np.array([i, j]) + 0.5) * cell
        s = ids[near_y[j, i], near_x[j, i]]
        return spot, top * cell, _closest_on_segment(spot, self.a[s], self.b[s])

    def walk(
        self,
        start: np.ndarray,
        heading: float,
        rng: np.random.Generator,
        *,
        step: float,
        turn: float,
        max_len: float,
        clearance: float,
        snap: bool,
        ignore: int = -1,
    ) -> tuple[np.ndarray, bool]:
        """Grow a persistent random walk until it meets a crack (``snap`` joins it) or reaches ``max_len``.

        Returns the points and whether the walk met a crack (the frame included).
        """
        pts = [np.asarray(start, dtype=float)]
        cur, length = pts[0], 0.0
        while length < max_len - 1e-9:
            heading += rng.normal(0.0, turn)
            ds = min(step, max_len - length)
            q = cur + ds * np.array([math.cos(heading), math.sin(heading)])
            found = self.hit(cur, q, clearance, pts[0], clearance, ignore)
            if found is not None:
                if snap:
                    pts.append(found[1])
                return np.array(pts), True
            pts.append(q)
            cur, length = q, length + ds
        return np.array(pts), False


def _step(p: PondiceParams, clearance: float) -> float:
    return min(max(STEP_FACTOR * p.scale_mm, 2 * GRID_MM), clearance)


def _primaries(net: _Net, p: PondiceParams, rng: np.random.Generator, count: int, width: float, clearance: float) -> None:
    """Long straightish cracks grown both ways from the emptiest spots."""
    x0, y0, x1, y1 = net.bounds
    diag = math.hypot(x1 - x0, y1 - y0)
    step = _step(p, clearance)
    for _ in range(count):
        start, _top, _root = net.emptiest(rng)
        heading = rng.uniform(0, math.pi)
        for h in (heading, heading + math.pi):
            group = net.new_group()
            pts, _met = net.walk(start, h, rng, step=step, turn=PRIMARY_TURN, max_len=2 * diag, clearance=clearance,
                                 snap=True)
            net.add(pts, width, group)


def _secondaries(net: _Net, p: PondiceParams, rng: np.random.Generator, stop: float, width: float, clearance: float) -> int:
    """Branching cracks across the emptiest spots until no spot is farther than ``stop`` from a crack."""
    x0, y0, x1, y1 = net.bounds
    diag = math.hypot(x1 - x0, y1 - y0)
    step = _step(p, clearance)
    count = 0
    for _ in range(MAX_CRACKS):
        target, top, root = net.emptiest(rng)
        if top < stop:
            break
        heading = math.atan2(*(target - root)[::-1])
        pts, _met = net.walk(root, heading, rng, step=step, turn=SECONDARY_TURN, max_len=2 * diag, clearance=clearance,
                             snap=True)
        net.add(pts, width, net.new_group())
        count += 1
    return count


def _stroke_holes(net: _Net, p: PondiceParams) -> list:
    """White regions between the strokes; stroke parts not reaching the frame are dropped first, since a
    floating black island would be filled in with its hole and the holes inside it would overlap that hole."""
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    by_width: dict[float, list[np.ndarray]] = {}
    for pts, width, _group in net.lines:
        by_width.setdefault(width, []).append(pts)
    parts = shapely.get_parts(shapely.union_all(
        [shapely.buffer(MultiLineString(lines), w / 2, quad_segs=8) for w, lines in by_width.items()]
    ))
    strokes = shapely.union_all(parts[shapely.dwithin(parts, inner.exterior, FRAME_TOUCH_MM)])
    return strokes_to_holes(strokes, inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)


def _cracked(p: PondiceParams, rng: np.random.Generator) -> tuple[_Net, dict[str, object]]:
    wp, ws = PRIMARY_WIDTH * p.crack_mm, p.crack_mm
    net = _Net(p, wp / 2)
    x0, y0, x1, y1 = net.bounds
    count = max(1, round((x1 - x0 + y1 - y0) / (PRIMARY_SPAN * p.scale_mm)))
    _primaries(net, p, rng, count, wp, (wp + ws) / 2 + p.min_gap_mm)
    secondary = _secondaries(net, p, rng, SECONDARY_STOP * p.scale_mm, ws, (wp + ws) / 2 + p.min_gap_mm)
    return net, {"primary_cracks": count, "secondary_cracks": secondary}


def _ray_point(ray: np.ndarray, centre: np.ndarray, r: float) -> np.ndarray | None:
    """Where ``ray`` first gets ``r`` from ``centre`` (interpolated), or None if it never does."""
    d = np.hypot(*(ray - centre).T)
    k = np.flatnonzero(d >= r)
    if not len(k) or k[0] == 0:
        return None
    i = int(k[0])
    t = (r - d[i - 1]) / max(d[i] - d[i - 1], 1e-12)
    return ray[i - 1] + t * (ray[i] - ray[i - 1])


def _impact(p: PondiceParams, rng: np.random.Generator) -> tuple[_Net, dict[str, object]]:
    w = p.crack_mm
    clearance = w + p.min_gap_mm
    net = _Net(p, w / 2)
    x0, y0, x1, y1 = net.bounds
    count = round((x1 - x0 + y1 - y0) / (IMPACT_SPAN * p.scale_mm))
    _primaries(net, p, rng, count, w, clearance)
    step = _step(p, clearance)
    stars = 0
    for _ in range(MAX_CRACKS):
        centre, top, _root = net.emptiest(rng)
        if stars and top < IMPACT_STOP * p.scale_mm:
            break
        stars += 1
        group = net.new_group()
        k = int(rng.integers(IMPACT_RAYS[0], IMPACT_RAYS[1] + 1))
        angles = np.sort(rng.uniform(0, 2 * math.pi) + (np.arange(k) + rng.uniform(-0.25, 0.25, k)) * 2 * math.pi / k)
        reach = rng.uniform(*IMPACT_REACH) * p.scale_mm
        rays = []
        met = False
        for a in angles:
            ray, hit = net.walk(centre, float(a), rng, step=step, turn=PRIMARY_TURN,
                                max_len=reach * rng.uniform(0.7, 1.0), clearance=clearance, snap=True, ignore=group)
            rays.append(ray)
            met |= hit
        for ray in rays:
            net.add(ray, w, group)
        if not met:
            # no ray met another crack: run the longest one on until it does, so the star is not a floating island
            ray = max(rays, key=lambda r: float(np.hypot(*(r[-1] - centre))))
            heading = math.atan2(*(ray[-1] - ray[-2])[::-1])
            diag = math.hypot(x1 - x0, y1 - y0)
            tail, _met = net.walk(ray[-1], heading, rng, step=step, turn=PRIMARY_TURN, max_len=2 * diag,
                                  clearance=clearance, snap=True, ignore=group)
            net.add(tail, w, group)
        r = IMPACT_RING_START * p.scale_mm
        while r < reach:
            for i in range(k):
                if rng.random() > IMPACT_RING_KEEP:
                    continue
                a, b = _ray_point(rays[i], centre, r), _ray_point(rays[(i + 1) % k], centre, r)
                if a is None or b is None:
                    continue
                mid = (a + b) / 2
                mid = centre + (mid - centre) * (1 - rng.uniform(0, IMPACT_RING_SAG) * r / max(np.hypot(*(mid - centre)), 1e-9))
                chord = np.array([a, mid, b])
                if all(net.hit(s, e, clearance, a, 0.0, group) is None for s, e in pairwise(chord)):
                    net.add(chord, w, group)
            r *= IMPACT_RING_GROWTH * rng.uniform(0.9, 1.1)
    secondary = _secondaries(net, p, rng, IMPACT_STOP * p.scale_mm, w, clearance)
    return net, {"stars": stars, "background_cracks": count, "secondary_cracks": secondary}


def _feather(
    net: _Net, p: PondiceParams, rng: np.random.Generator, start: np.ndarray, heading: float, length: float,
    parent: int, depth: int,
) -> int:
    """A frost branch grown straight from ``start`` until it crowds another branch, then its barbs; returns branches."""
    w = p.crack_mm
    clearance = w + p.min_gap_mm
    if length < clearance:
        return 0
    group = net.new_group()
    pts, _met = net.walk(start, heading, rng, step=_step(p, clearance), turn=0.03, max_len=length,
                         clearance=clearance, snap=False, ignore=parent)
    if len(pts) < 2:
        return 0
    net.add(pts, w, group)
    branches = 1
    if depth <= 1:
        return branches
    spacing = 1.25 * clearance / math.sin(FROST_ANGLE)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    grown = float(seg.sum())
    line = LineString(pts)
    side = 1 if rng.random() < 0.5 else -1
    pos = spacing * rng.uniform(0.6, 1.0)
    while pos < grown - clearance:
        at = np.array(line.interpolate(pos).coords[0])
        ahead = np.array(line.interpolate(min(pos + 0.5, grown)).coords[0])
        h = math.atan2(*(ahead - at)[::-1])
        branches += _feather(net, p, rng, at, h + side * FROST_ANGLE, FROST_BARB * (grown - pos), group, depth - 1)
        side = -side
        pos += spacing / 2 * rng.uniform(0.9, 1.2)
    return branches


def _frost(p: PondiceParams, rng: np.random.Generator) -> tuple[_Net, dict[str, object]]:
    wb, w = PRIMARY_WIDTH * p.crack_mm, p.crack_mm
    clearance = (wb + w) / 2 + p.min_gap_mm
    net = _Net(p, wb / 2)
    x0, y0, x1, y1 = net.bounds
    count = max(1, round((x1 - x0 + y1 - y0) / (PRIMARY_SPAN * 1.5 * p.scale_mm)))
    _primaries(net, p, rng, count, wb, clearance)
    _secondaries(net, p, rng, FROST_STOP * p.scale_mm, wb, clearance)
    sites = []
    for pts, _width, group in list(net.lines):
        line = LineString(pts)
        pos = rng.uniform(0, FROST_SPACING * p.scale_mm)
        while pos < line.length:
            at = np.array(line.interpolate(pos).coords[0])
            ahead = np.array(line.interpolate(min(pos + 0.5, line.length)).coords[0])
            behind = np.array(line.interpolate(max(pos - 0.5, 0.0)).coords[0])
            sites.append((at, math.atan2(*(ahead - behind)[::-1]), group))
            pos += FROST_SPACING * p.scale_mm * rng.uniform(0.7, 1.3)
    branches = 0
    for i in rng.permutation(len(sites)):
        at, h, group = sites[i]
        side = 1 if rng.random() < 0.5 else -1
        angle = h + side * (FROST_ANGLE + rng.uniform(-0.2, 0.2))
        length = rng.uniform(*FROST_LENGTH) * p.scale_mm
        branches += _feather(net, p, rng, at, angle, length, group, FROST_DEPTH)
    return net, {"base_cracks": len(net.lines) - branches, "branches": branches}


def _bubbles(p: PondiceParams, rng: np.random.Generator) -> tuple[list, dict[str, object]]:
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    gap, feat = p.min_gap_mm, p.min_feature_mm
    r_min = fillet_radius(0.0, gap) + 0.05
    r_max = max(BUBBLE_MAX * p.scale_mm, 1.5 * r_min)
    # hairline cracks first: short wiggly white lines
    radius = fillet_radius(0.0, gap)
    cracks: list[BaseGeometry] = []
    n_cracks = max(1, round((x1 - x0 + y1 - y0) / (BUBBLE_CRACK_SPAN * p.scale_mm)))
    for _ in range(n_cracks):
        start = rng.uniform((x0, y0), (x1, y1))
        heading = rng.uniform(0, 2 * math.pi)
        pts = [start]
        for _ in range(int(rng.uniform(1.5, 3.0) * p.scale_mm / 2)):
            heading += rng.normal(0, 0.12)
            pts.append(pts[-1] + 2.0 * np.array([math.cos(heading), math.sin(heading)]))
        cracks.append(LineString(pts).buffer(p.crack_mm / 2, quad_segs=8))
    area = shapely.box(x0, y0, x1, y1).buffer(-feat)
    crack_holes = open_holes([shapely.intersection(c, area) for c in cracks], inset_mm=0.0, radius_mm=radius,
                             min_feature_mm=feat)
    crack_geoms = [shapely.Polygon(h) for h in crack_holes]
    blocked = shapely.union_all(crack_geoms).buffer(feat) if crack_geoms else None
    if blocked is not None:
        shapely.prepare(blocked)

    cell = 2 * r_max + feat
    grid: dict[tuple[int, int], list[int]] = {}
    centres: list[np.ndarray] = []
    radii: list[float] = []

    def place(c: np.ndarray, r: float) -> bool:
        if not (x0 + r + feat <= c[0] <= x1 - r - feat and y0 + r + feat <= c[1] <= y1 - r - feat):
            return False
        gx, gy = int(c[0] // cell), int(c[1] // cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((gx + dx, gy + dy), ()):
                    if np.hypot(*(centres[j] - c)) < radii[j] + r + feat + 0.02:
                        return False
        if blocked is not None and blocked.intersects(shapely.Point(c).buffer(r, quad_segs=4)):
            return False
        grid.setdefault((gx, gy), []).append(len(centres))
        centres.append(c)
        radii.append(r)
        return True

    pitch = BUBBLE_PITCH * p.scale_mm
    nx, ny = max(1, round((x1 - x0) / pitch)), max(1, round((y1 - y0) / pitch))
    cluster_centres = [
        np.array([x0 + (i + rng.uniform(0.2, 0.8)) * (x1 - x0) / nx, y0 + (j + rng.uniform(0.2, 0.8)) * (y1 - y0) / ny])
        for j in range(ny) for i in range(nx)
    ]
    columns = sheets = 0
    for c in (cluster_centres[i] for i in rng.permutation(len(cluster_centres))):
        if rng.random() < BUBBLE_COLUMN_SHARE:
            columns += 1
            heading = math.pi / 2 + rng.normal(0, 0.2)
            d = np.array([math.cos(heading), math.sin(heading)])
            n = int(rng.integers(5, 11))
            phase = rng.uniform(0, math.pi)
            sizes = r_min + (r_max - r_min) * np.abs(np.sin(phase + np.linspace(0, math.pi, n))) * rng.uniform(0.6, 1.0, n)
            total = 2 * sizes.sum() + (n - 1) * feat * 1.15
            pos = c - d * total / 2
            prev = 0.0
            for r in sizes:
                pos = pos + d * (prev + r + feat * 1.15) + np.array([-d[1], d[0]]) * rng.normal(0, 0.3 * r)
                place(pos, float(r))
                prev = float(r)
        else:
            sheets += 1
            a, b = rng.uniform(0.35, 0.5) * pitch, rng.uniform(0.12, 0.2) * pitch
            theta = rng.normal(0, 0.3)
            rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
            for _ in range(int(BUBBLE_SHEET_DENSITY * math.pi * a * b)):
                u = rng.uniform(-1, 1, 2)
                if (u**2).sum() > 1:
                    continue
                r = rng.uniform(r_min, max(r_min, 0.45 * r_max))
                place(c + rot @ (u * (a, b)), float(r))
    bubble_holes = [shapely.Point(c).buffer(r, quad_segs=8) for c, r in zip(centres, radii, strict=True)]
    geoms = crack_geoms + bubble_holes
    keep = separated(geoms, feat)

    holes = [coords(geoms[i]) for i in keep]
    meta = {"bubbles": sum(1 for i in keep if i >= len(crack_geoms)), "columns": columns, "sheets": sheets,
            "cracks": sum(1 for i in keep if i < len(crack_geoms))}
    return holes, meta


def _pancake(p: PondiceParams, rng: np.random.Generator) -> tuple[list, dict[str, object]]:
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    w, gap, feat = p.crack_mm, p.min_gap_mm, p.min_feature_mm
    pitch = PANCAKE_PLATE * p.scale_mm
    ext = inner.buffer(pitch, join_style="mitre")
    ex0, ey0, ex1, ey1 = ext.bounds
    nx, ny = max(1, round((ex1 - ex0) / pitch)), max(1, round((ey1 - ey0) / pitch))
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny))
    grid = np.column_stack([ix.ravel(), iy.ravel()]).astype(float)
    grid[:, 0] += 0.5 * (iy.ravel() % 2)  # staggered rows: roughly hexagonal packing
    seeds = np.array([ex0, ey0]) + (grid + 0.5 + PANCAKE_JITTER * (rng.random(grid.shape) - 0.5)) * [(ex1 - ex0) / nx, (ey1 - ey0) / ny]
    cells = np.array(shapely.voronoi_polygons(MultiPoint(seeds), extend_to=ext, ordered=True).geoms)
    cells = shapely.intersection(cells, ext)
    slush = PANCAKE_SLUSH * (w + gap)
    rounding = PANCAKE_ROUND * p.scale_mm
    shrunk = shapely.buffer(cells, -slush / 2, join_style="mitre")
    inradius = np.zeros(len(shrunk))
    solid = ~shapely.is_empty(shrunk)
    inradius[solid] = shapely.length(shapely.maximum_inscribed_circle(shrunk[solid], tolerance=0.1))
    rounding = np.minimum(rounding, PANCAKE_INSCRIBED * inradius)
    plates = shapely.buffer(shapely.buffer(shrunk, -rounding, join_style="mitre"), rounding, quad_segs=16)
    # contacts: black ties where neighbouring plates nearly touch, plus a spanning tree so none floats
    tree = shapely.STRtree(cells)
    left, right = tree.query(cells, predicate="touches")
    solid = ~shapely.is_empty(plates) & shapely.intersects(plates, ext)
    pairs = [(i, j) for i, j in zip(left.tolist(), right.tolist(), strict=True) if i < j and solid[i] and solid[j]]
    gaps = shapely.distance(plates[[i for i, _ in pairs]], plates[[j for _, j in pairs]]) if pairs else np.empty(0)
    frame = len(plates)
    parent = list(range(frame + 1))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in np.flatnonzero(solid & ~shapely.within(plates, inner)).tolist():
        parent[root(i)] = root(frame)
    contacts = []
    for k in np.argsort(gaps, kind="stable").tolist():
        i, j = pairs[k]
        joined = root(i) == root(j)
        if joined and gaps[k] > slush * 1.15:
            continue
        parent[root(i)] = root(j)
        a, b = (np.array(pt) for pt in shapely.shortest_line(plates[i], plates[j]).coords)
        d = (b - a) / max(np.hypot(*(b - a)), 1e-9)
        contacts.append(LineString([a - d * w, b + d * w]).buffer(PANCAKE_CONTACT * w / 2, cap_style="flat"))
    grooves = []
    tie = max(w, feat) + 0.2
    for plate in plates:
        if plate.is_empty or not plate.intersects(inner):
            continue
        outer = plate.buffer(-w, quad_segs=16)
        core = outer.buffer(-w, quad_segs=16)
        if core.is_empty or core.area < (4 * w) ** 2:
            continue
        ring = outer.difference(core)
        c = np.array(core.centroid.coords[0])
        base = rng.uniform(0, 2 * math.pi)
        big = 2 * p.scale_mm
        cuts = [
            LineString([c, c + big * np.array([math.cos(a), math.sin(a)])]).buffer(tie / 2, cap_style="flat")
            for a in base + np.arange(RIM_BRIDGES) * 2 * math.pi / RIM_BRIDGES + rng.uniform(-0.3, 0.3, RIM_BRIDGES)
        ]
        grooves.append(ring.difference(shapely.union_all(cuts)))
    black = shapely.union_all([*plates, *contacts])
    white = inner.difference(black)
    if grooves:
        white = shapely.union(white, shapely.intersection(shapely.union_all(grooves), inner.buffer(-feat)))
    pieces = shapely.get_parts(white)
    holes = open_holes(pieces, inset_mm=0.0, radius_mm=fillet_radius(0.0, gap), min_feature_mm=feat)
    return holes, {"plates": int(sum(1 for pl in plates if pl.intersects(inner))), "contacts": len(contacts)}


def generate(params: PondiceParams) -> Pattern:
    """Build the pond-ice pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    match p.ice:
        case "cracked":
            net, extra = _cracked(p, rng)
            holes = _stroke_holes(net, p)
        case "impact":
            net, extra = _impact(p, rng)
            holes = _stroke_holes(net, p)
        case "frost":
            net, extra = _frost(p, rng)
            holes = _stroke_holes(net, p)
        case "bubbles":
            holes, extra = _bubbles(p, rng)
        case "pancake":
            holes, extra = _pancake(p, rng)
        case _:
            raise ValueError(f"unknown ice {p.ice!r}; use one of cracked, impact, frost, bubbles, pancake")
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    white = sum(shapely.Polygon(h).area for h in holes)
    material = 1 - white / ((x1 - x0) * (y1 - y0))
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"{p.ice} ice covers {material:.1%} of the inner area with material, outside {low:.0%}-{high:.0%};"
            f" use a {'smaller' if material < low else 'larger'} scale_mm than {p.scale_mm:g}"
            f" or a {'wider' if material < low else 'narrower'} crack_mm than {p.crack_mm:g}"
        )
    meta: dict[str, object] = {"ice": p.ice, "scale_mm": p.scale_mm, "crack_mm": p.crack_mm, "seed": p.seed, **extra}
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "pondice", meta)
