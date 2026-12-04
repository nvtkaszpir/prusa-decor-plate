"""Snowflake: white six-fold snow crystals scattered over a black sheet.

Sources: K. G. Libbrecht, "Guide to Snowflakes" (https://www.its.caltech.edu/~atomic/snowcrystals/class/class-old.htm)
and "The physics of snow crystals" (https://www.its.caltech.edu/~atomic/publist/rpp5_4_R03.pdf),
after the Magono-Lee classification: stellar plates, stellar and fernlike dendrites, sectored
plates and hollow columns seen end-on. Side branches grow at 60 degrees to their arm, i.e.
parallel to the neighbouring arm, because every facet of the ice lattice is a hexagon side.

Each flake is built in its fundamental 1/12 wedge (arm along +x, mirror line at 30 degrees) as
straight centre-line segments whose directions are multiples of 60 degrees, then expanded by the
12 elements of the dihedral group D6, so every flake is exactly six-fold and mirror symmetric.

Crystals:

* ``stellar``: a hexagonal hub plate with six arms carrying one or two V-shaped branch pairs.
* ``dendrite``: bare arms with irregularly spaced side branches of random, decaying lengths, the
  longer ones carrying their own sub-branches (thinner twigs).
* ``fern``: arms with twigs at the densest pitch the minimum widths allow, lengths following one
  tapered envelope, like the dense fronds of a fernlike stellar dendrite.
* ``plate``: a sectored hexagonal plate: black ridge slits run in from the six corners and the
  edges carry symmetric ridge notches, deepest at the edge middle.
* ``column``: a hollow hexagonal column seen end-on: a hub hexagon inside concentric hexagonal
  rings held by six spokes; each ring breaks at its edge middles so the black between rings
  reaches the outside.
* ``centric``: one large flake centred on the sheet, its arms running to ``min_feature`` short of
  the frame; branches, sub-branches and twigs (``CENTRIC_DEPTH`` generations, each at +-60
  degrees to its parent) grow as long as they fit inside the inner rectangle.
* ``centric_plate``: one large sectored plate centred on the sheet: a white hub hexagon and
  concentric white hexagonal bands, separated by black ridges and cut into cells by black radial
  ribs from every corner and at equal steps along each side.

The two centric crystals are a single centred motif, so contest rule 4.4 (pattern covering the
whole area, repeating/continuous) is at risk; the sheet corners left around them get small
``dendrite`` / ``plate`` flakes, filled in one quadrant and mirrored, so the whole sheet stays
mirror symmetric about both centre lines and the centre motif stays exactly six-fold.

Layout: large flakes (``LARGE_RANGE`` of ``size_mm``) sit on a jittered hexagonal lattice with
random orientations, shrinking until they keep ``min_feature`` to every placed flake; smaller
flakes (``FILL_RANGE``) are then dart-thrown into the gaps, each as large as its clearance allows.

Why the contest rules hold:

* feature width: a segment is accepted only if its centre line keeps ``(w_i + w_j) / 2 +
  min_feature + CLOSING_CLEARANCE_MM`` to every image of every other segment (and ``w / 2`` plus
  that spacing to the hub), except at its own root where it joins a non-parallel segment at >= 60
  degrees. Those 60 degree black wedges are rounded by closing the white with a disc of
  ``min_feature / 2`` (a sharper tip would hold a residue the width check flags), which the extra
  clearance keeps from bridging any gap. Flakes keep ``min_feature`` to each other (polygon
  distance or circle clearance);
* gap width: strokes are >= ``arm_mm`` or the twig width, both > ``2 * fillet_radius``, and every
  flake passes ``open_holes``; plate cuts keep ``min_gap`` of white between each other (same test
  with the roles swapped), slit tips sit ``>= min_feature + min_gap`` apart;
* connectivity: strokes grow from their parents (a tree), plate cuts reach the plate edge, so
  every flake is one simply connected hole (each centric plate cell is a convex band piece
  bounded by black ridges and ribs that all run into the outer black); disjoint simply connected holes leave the black as one
  region with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, get_args

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    QUAD_SEGS,
    coords,
    fillet_radius,
    hole_pattern,
    inner_bounds,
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

Crystal = Literal["dendrite", "plate", "stellar", "fern", "column", "centric", "centric_plate"]

CENTRIC = {"centric": "dendrite", "centric_plate": "plate"}
"""Centred crystals and the crystal of the small flakes that fill the sheet corners around them."""

CENTRIC_DEPTH = 4
"""Branching generations of the centric snowflake (arm, branch, sub-branch, twig)."""

PLATE_BAND = 2.0
"""White band width of the centric plate relative to ``arm_mm`` (black ridges are ``arm_mm`` wide)."""

PLATE_HUB = 2.0
"""Hub hexagon apothem of the centric plate in white bands."""

PLATE_CELL = 4.0
"""Target length of one white ring cell of the centric plate in white bands."""

SIXTH = np.exp(1j * np.pi / 3 * np.arange(6))
"""Unit vectors of the six arm directions."""

SIN60 = math.sin(math.pi / 3)
EPS = 1e-6

LARGE_RANGE = (0.75, 1.0)
"""Diameters of the lattice flakes relative to ``size_mm``."""

FILL_RANGE = (0.3, 0.55)
"""Diameters of the gap-filling flakes relative to ``size_mm``."""

LATTICE_JITTER = 0.08
"""Random offset of a lattice site relative to ``size_mm``."""

LATTICE_TRIES = 4
"""Attempts per lattice site; each one shrinks the flake by ``SHRINK`` and turns it anew."""

SHRINK = 0.85
"""Size (or branch length) factor between successive attempts."""

FILL_DARTS = 6
"""Fill darts thrown per smallest-flake area of the inner rectangle."""

MIN_FLAKE_PITCHES = 3.0
"""Smallest flake diameter in stroke pitches ``arm_mm + min_feature``."""

TWIG_RATIO = 0.7
"""Width of dendrite sub-branches and fern twigs relative to ``arm_mm`` (never below the minimum stroke)."""

STELLAR_HUB = (0.4, 0.55)
"""Hub hexagon radius of a stellar plate relative to its arm length."""

COLUMN_HUB = (0.3, 0.4)
"""Hub hexagon radius of a column relative to its arm length."""

PLATE_SLIT = (0.35, 0.6)
"""Radius where a plate's corner slit ends, relative to the plate radius."""

PLATE_NOTCH = (0.08, 0.18)
"""Depth of a plate's middle edge notch relative to the plate radius."""

RIDGE_TAPER = 0.5
"""Depth lost by the plate edge notches from the edge middle to its corners."""

CLOSING_CLEARANCE_MM = 0.1
"""Extra black kept between strokes so the closing that rounds the black corners never bridges them."""

HOLE_TOLERANCE_MM = 1e-3
"""Simplification tolerance that drops the micron-short edges ``open_holes`` leaves on shallow rounded corners."""


@dataclass(frozen=True)
class SnowflakeParams:
    crystal: Crystal = "stellar"  # dendrite / sectored plate / stellar plate / fernlike / hollow column
    size_mm: float = 30.0  # diameter of the largest flakes
    arm_mm: float = 2.2  # arm width
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _images(z: np.ndarray) -> np.ndarray:
    """Images of points ``z`` under the 12 elements of D6, shape ``(12, n)``, identity first."""
    return np.concatenate([np.outer(SIXTH, z), np.outer(SIXTH, np.conj(z))])


def _cross(u: np.ndarray | complex, v: np.ndarray | complex) -> np.ndarray:
    return (np.conj(u) * v).imag


def _point_seg(p: np.ndarray | complex, a: np.ndarray | complex, b: np.ndarray | complex) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) * np.conj(ab)).real / np.abs(ab) ** 2, 0.0, 1.0)
    return np.abs(p - a - t * ab)


def _seg_dist(p0: complex, p1: complex, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances from segment ``p0 p1`` to the segments ``a b``."""
    d = np.minimum.reduce([_point_seg(p0, a, b), _point_seg(p1, a, b), _point_seg(a, p0, p1), _point_seg(b, p0, p1)])
    u, v = p1 - p0, b - a
    crossing = (_cross(u, a - p0) * _cross(u, b - p0) < 0) & (_cross(v, p0 - a) * _cross(v, p1 - a) < 0)
    return np.where(crossing, 0.0, d)


@dataclass
class _Crystal:
    """Segments of one flake's fundamental wedge; ``spacing`` is kept between the strokes' edges."""

    spacing: float
    reach: float = math.inf
    hub: float = 0.0
    box: complex | None = None
    starts: list[complex] = field(default_factory=list)
    ends: list[complex] = field(default_factory=list)
    widths: list[float] = field(default_factory=list)

    def add(self, root: complex, end: complex, width: float) -> None:
        self.starts.append(root)
        self.ends.append(end)
        self.widths.append(width)

    def pitch(self, w0: float, w1: float) -> float:
        """Centre-line distance of two parallel strokes."""
        return (w0 + w1) / 2 + self.spacing

    def fits(self, root: complex, end: complex, width: float) -> bool:
        if abs(end) > self.reach + EPS:
            return False
        if self.box is not None:
            ends = _images(np.array([end]))[:, 0]
            if np.any(np.abs(ends.real) > self.box.real + EPS) or np.any(np.abs(ends.imag) > self.box.imag + EPS):
                return False
        own_a, own_b = _images(np.array([root]))[1:, 0], _images(np.array([end]))[1:, 0]
        distinct = (np.abs(own_a - root) > EPS) | (np.abs(own_b - end) > EPS)
        a = np.concatenate([_images(np.array(self.starts)).ravel(), own_a[distinct]])
        b = np.concatenate([_images(np.array(self.ends)).ravel(), own_b[distinct]])
        w = np.concatenate([np.tile(self.widths, 12), np.full(np.count_nonzero(distinct), width)])
        close = _seg_dist(root, end, a, b) < (w + width) / 2 + self.spacing - EPS
        joined = (_point_seg(root, a, b) < EPS) & (np.abs(_cross(end - root, b - a)) > EPS)
        if np.any(close & ~joined):
            return False
        if self.hub:
            corners = self.hub * SIXTH
            return bool(_seg_dist(root, end, corners, np.roll(corners, -1)).min() >= width / 2 + self.spacing - EPS)
        return True

    def grow(self, root: complex, angle_deg: float, length: float, width: float) -> float:
        """Add the longest of ``length * SHRINK**k`` (>= ``width``) that fits; returns it, or 0."""
        direction = complex(math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg)))
        while length >= width:
            end = root + length * direction
            if self.fits(root, end, width):
                self.add(root, end, width)
                return length
            length *= SHRINK
        return 0.0

    def strokes(self) -> shapely.Geometry:
        """Union of all D6 images of the segments buffered to their widths."""
        a, b = _images(np.array(self.starts)), _images(np.array(self.ends))
        widths = np.array(self.widths)
        parts = []
        for w in np.unique(widths):
            sa, sb = a[:, widths == w].ravel(), b[:, widths == w].ravel()
            lines = np.stack([np.stack([sa.real, sa.imag], -1), np.stack([sb.real, sb.imag], -1)], 1)
            parts.append(shapely.multilinestrings(lines).buffer(w / 2, quad_segs=QUAD_SEGS))
        return shapely.union_all(parts)


def _hexagon(radius: float) -> ShapelyPolygon:
    corners = radius * SIXTH
    return ShapelyPolygon(np.stack([corners.real, corners.imag], -1))


def _stellar(c: _Crystal, w: float, rng: np.random.Generator) -> None:
    c.hub = c.reach * rng.uniform(*STELLAR_HUB)
    c.add(0j, c.reach, w)
    t = max(c.reach * rng.uniform(0.4, 0.6), c.hub + w / 2 + c.spacing)
    for _ in range(rng.integers(1, 3)):
        c.grow(t, 60, c.reach * rng.uniform(0.3, 0.45), w)
        t += c.pitch(w, w) / SIN60 * rng.uniform(1.0, 1.5)


def _dendrite(c: _Crystal, w: float, twig: float, rng: np.random.Generator) -> None:
    c.add(0j, c.reach, w)
    step = c.pitch(w, w) / SIN60
    t = max(c.pitch(w, w) + 1.5 * w, c.reach * rng.uniform(0.4, 0.6))
    while t < c.reach - w:
        length = c.grow(t, 60, (c.reach - t) * rng.uniform(0.8, 1.2), w)
        s = c.pitch(w, twig) / SIN60 * rng.uniform(1.0, 1.3)
        while s < length - twig:
            q = t + s * SIXTH[1]
            c.grow(q, 0, (length - s) * rng.uniform(0.3, 0.8), twig)
            if rng.random() < 0.5:
                c.grow(q, 120, (length - s) * rng.uniform(0.3, 0.8), twig)
            s += c.pitch(twig, twig) / SIN60 * rng.uniform(1.0, 1.5)
        t += step * rng.uniform(1.1, 1.6)


def _fern(c: _Crystal, w: float, twig: float, rng: np.random.Generator) -> None:
    c.add(0j, c.reach, w)
    taper = rng.uniform(0.6, 0.9)
    t = max(c.pitch(w, twig) / SIN60, c.pitch(twig, twig) + 1.5 * twig)
    while t < c.reach - twig:
        c.grow(t, 60, taper * (c.reach - t), twig)
        t += c.pitch(twig, twig) / SIN60


def _column(c: _Crystal, w: float, rng: np.random.Generator) -> None:
    c.hub = c.reach * rng.uniform(*COLUMN_HUB)
    innermost = max(c.hub + (w / 2 + c.spacing) / SIN60, c.pitch(w, w) + 2 * w)
    rings: list[float] = []
    r = c.reach
    while r >= innermost:
        rings.append(r)
        r -= c.pitch(w, w) / SIN60 * rng.uniform(1.0, 1.3)
    c.add(0j, c.reach, w)
    for r in rings:
        c.grow(r, 120, (r - c.pitch(w, w)) / 2, w)


def _plate(radius: float, feature: float, gap: float, rng: np.random.Generator) -> ShapelyPolygon:
    """A hexagon (corners on the arms) minus black corner slits and edge notches."""
    cuts = _Crystal(spacing=gap)
    cuts.add(max(radius * rng.uniform(*PLATE_SLIT), feature + gap), radius, feature)
    middle = radius * SIN60 * SIXTH[1] ** 0.5
    pitch = cuts.pitch(feature, feature) * rng.uniform(1.0, 1.4)
    depth = radius * rng.uniform(*PLATE_NOTCH)
    offset = pitch * rng.choice((0.0, 0.5))
    while offset < radius / 2:
        root = middle + offset * np.conj(SIXTH[1])
        cuts.grow(root, 210, depth * (1 - RIDGE_TAPER * offset / (radius / 2)), feature)
        offset += pitch
    # Cuts are rooted on the outline, so the difference leaves zero-length edges there; drop them.
    return _hexagon(radius).difference(cuts.strokes()).simplify(EPS)


def _flake(p: SnowflakeParams, diameter: float, twig: float, rng: np.random.Generator) -> shapely.Geometry:
    """White shape of one ``p.crystal`` flake centred on the origin with an arm along +x."""
    if p.crystal == "plate":
        return _plate(diameter / 2, p.min_feature_mm, p.min_gap_mm, rng)
    w = p.arm_mm
    c = _Crystal(spacing=p.min_feature_mm + CLOSING_CLEARANCE_MM, reach=diameter / 2 - w / 2)
    match p.crystal:
        case "stellar":
            _stellar(c, w, rng)
        case "dendrite":
            _dendrite(c, w, twig, rng)
        case "fern":
            _fern(c, w, twig, rng)
        case "column":
            _column(c, w, rng)
    white = shapely.union(c.strokes(), _hexagon(c.hub)) if c.hub else c.strokes()
    corner = p.min_feature_mm / 2 + FILLET_MARGIN_MM
    return white.buffer(corner, quad_segs=QUAD_SEGS).buffer(-corner, quad_segs=QUAD_SEGS)


@dataclass
class _Layout:
    """Placed flake holes with their bounding circles, and the recipe for new flakes."""

    p: SnowflakeParams
    bounds: tuple[float, float, float, float]
    radius: float
    twig: float
    rng: np.random.Generator
    holes: list[ShapelyPolygon] = field(default_factory=list)
    centres: list[complex] = field(default_factory=list)
    radii: list[float] = field(default_factory=list)

    def build(self, centre: complex, diameter: float) -> list[ShapelyPolygon]:
        white = _flake(self.p, diameter, self.twig, self.rng)
        turn = SIXTH[1] ** self.rng.uniform(0.0, 1.0)
        shapes = open_holes([white], inset_mm=0.0, radius_mm=self.radius, min_feature_mm=self.p.min_feature_mm)

        def place(xy: np.ndarray) -> np.ndarray:
            z = (xy[:, 0] + 1j * xy[:, 1]) * turn + centre
            return np.stack([z.real, z.imag], -1)

        # Runs of edges a few microns long make polygonal buffers of the hole leave spurious specks.
        return [shapely.transform(ShapelyPolygon(s).simplify(HOLE_TOLERANCE_MM), place) for s in shapes]

    def commit(self, centre: complex, diameter: float, flake: list[ShapelyPolygon]) -> None:
        self.holes.extend(flake)
        self.centres.extend([centre] * len(flake))
        self.radii.extend([diameter / 2] * len(flake))

    def near(self, centre: complex, reach: float) -> np.ndarray:
        """Indices of placed holes whose bounding circle comes within ``reach`` of ``centre``."""
        if not self.holes:
            return np.zeros(0, dtype=int)
        return np.flatnonzero(np.abs(np.array(self.centres) - centre) - np.array(self.radii) < reach)

    def lattice(self, size: float) -> None:
        x0, y0, x1, y1 = self.bounds
        row = size * SIN60
        dx, dy = self.rng.uniform(0.0, size, 2)
        for j in range(int((y1 - y0) / row) + 2):
            for i in range(int((x1 - x0) / size) + 2):
                site = complex(x0 + (i + (j % 2) / 2) * size - dx, y0 + j * row - dy)
                site += size * LATTICE_JITTER * complex(*self.rng.uniform(-1.0, 1.0, 2))
                diameter = size * self.rng.uniform(*LARGE_RANGE)
                for _ in range(LATTICE_TRIES):
                    if self._fits_box(site, diameter / 2):
                        flake = self.build(site, diameter)
                        if self._clear(site, diameter, flake):
                            self.commit(site, diameter, flake)
                            break
                    diameter *= SHRINK

    def _fits_box(self, centre: complex, r: float) -> bool:
        x0, y0, x1, y1 = self.bounds
        return x0 + r <= centre.real <= x1 - r and y0 + r <= centre.imag <= y1 - r

    def _clear(self, centre: complex, diameter: float, flake: list[ShapelyPolygon]) -> bool:
        others = [self.holes[i] for i in self.near(centre, diameter / 2 + self.p.min_feature_mm)]
        return not others or not shapely.dwithin(shapely.union_all(flake), others, self.p.min_feature_mm).any()

    def fill(self, smallest: float, size: float) -> None:
        x0, y0, x1, y1 = self.bounds
        darts = int(FILL_DARTS * (x1 - x0) * (y1 - y0) / smallest**2)
        for x, y in zip(self.rng.uniform(x0, x1, darts), self.rng.uniform(y0, y1, darts), strict=True):
            centre = complex(x, y)
            free = min(x - x0, x1 - x, y - y0, y1 - y)
            near = self.near(centre, free + self.p.min_feature_mm)
            if near.size:
                dist = shapely.distance(shapely.Point(x, y), [self.holes[i] for i in near]).min()
                free = min(free, dist - self.p.min_feature_mm)
            diameter = min(max(smallest, size * self.rng.uniform(*FILL_RANGE)), 2 * free)
            if diameter >= smallest:
                self.commit(centre, diameter, self.build(centre, diameter))


def _check(p: SnowflakeParams, smallest: float, inner_w: float, inner_h: float, radius: float) -> None:
    if p.crystal not in get_args(Crystal):
        raise ValueError(f"unknown crystal {p.crystal!r}; use {', '.join(get_args(Crystal))}")
    min_arm = math.ceil(200 * radius + 1) / 100
    if p.arm_mm < min_arm:
        raise ValueError(
            f"arm_mm {p.arm_mm:g} is too thin for min_gap {p.min_gap_mm:g} mm; use arm_mm >= {min_arm:g}"
        )
    if p.size_mm < smallest:
        raise ValueError(
            f"size_mm {p.size_mm:g} leaves no room for branches; use size_mm >= {math.ceil(smallest * 100) / 100:g}"
            " or a thinner arm_mm"
        )
    largest = min(inner_w, inner_h)
    if p.size_mm > largest:
        raise ValueError(f"size_mm {p.size_mm:g} does not fit the inner area; use size_mm <= {largest:g}")

def _branch(c: _Crystal, root: complex, angle: int, length: float, w: float, twig: float, depth: int,
            rng: np.random.Generator) -> None:
    """Grow a stroke, then side branches at +-60 degrees along it, recursively for ``depth`` generations."""
    got = c.grow(root, angle, length, w) if depth < CENTRIC_DEPTH else length
    if depth <= 1 or not got:
        return
    child = w if depth == CENTRIC_DEPTH else twig
    direction = SIXTH[angle // 60 % 6]
    sides = (60,) if depth == CENTRIC_DEPTH else (60, -60)
    s = c.pitch(w, child) / SIN60 * rng.uniform(1.0, 1.3)
    while s < got - child:
        for side in sides:
            _branch(c, root + s * direction, angle + side, (got - s) * rng.uniform(0.6, 1.0), child, twig,
                    depth - 1, rng)
        s += c.pitch(child, child) / SIN60 * rng.uniform(1.0, 1.4)


def _centric_flake(p: SnowflakeParams, half: complex, twig: float, rng: np.random.Generator) -> shapely.Geometry:
    """A recursively branched flake whose arms and branches reach the rectangle of half size ``half``."""
    w = p.arm_mm
    edge = p.min_feature_mm + w / 2
    c = _Crystal(spacing=p.min_feature_mm + CLOSING_CLEARANCE_MM, box=half - complex(edge, edge))
    arm = min(c.box.real, c.box.imag / SIN60)
    c.add(0j, arm, w)
    _branch(c, 0j, 0, arm, w, twig, CENTRIC_DEPTH, rng)
    corner = p.min_feature_mm / 2 + FILLET_MARGIN_MM
    return c.strokes().buffer(corner, quad_segs=QUAD_SEGS).buffer(-corner, quad_segs=QUAD_SEGS)


def _centric_plate(p: SnowflakeParams, half: complex) -> list[shapely.Geometry]:
    """Sectored plate: a white hub and concentric white hexagonal bands cut into cells by radial ribs."""
    ridge, band = p.arm_mm, PLATE_BAND * p.arm_mm
    top = min(half.real * SIN60, half.imag) - p.min_feature_mm
    pieces: list[shapely.Geometry] = [_hexagon(PLATE_HUB * band / SIN60)]
    inner = PLATE_HUB * band + ridge
    while inner + band <= top:
        outer = inner + band
        ring = _hexagon(outer / SIN60).difference(_hexagon(inner / SIN60))
        cells = max(1, round(outer / SIN60 / (PLATE_CELL * band)))
        # Ribs from every corner and dividing each side into ``cells`` equal parts, symmetric about its middle.
        points = [SIXTH[k] + (SIXTH[(k + 1) % 6] - SIXTH[k]) * j / cells for k in range(6) for j in range(cells)]
        far = 2 * outer
        ribs = shapely.multilinestrings([[(0.0, 0.0), (far * q.real, far * q.imag)] for q in points])
        pieces.append(ring.difference(ribs.buffer(ridge / 2, quad_segs=QUAD_SEGS)))
        inner = outer + ridge
    return pieces


def _centric(p: SnowflakeParams, bounds: tuple[float, float, float, float], radius: float, twig: float,
             smallest: float) -> list[ShapelyPolygon]:
    """One centred crystal plus mirrored small flakes in the four corners around it."""
    x0, y0, x1, y1 = bounds
    centre = complex((x0 + x1) / 2, (y0 + y1) / 2)
    half = complex((x1 - x0) / 2, (y1 - y0) / 2)
    rng = np.random.default_rng(p.seed)
    white = [_centric_flake(p, half, twig, rng)] if p.crystal == "centric" else _centric_plate(p, half)
    shapes = open_holes(white, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    middle = [shapely.affinity.translate(ShapelyPolygon(s), centre.real, centre.imag) for s in shapes]
    # Fill one quadrant, kept min_feature / 2 off the mirror axes, and mirror it to the other three.
    m = p.min_feature_mm / 2
    fill = SnowflakeParams(**{**p.__dict__, "crystal": CENTRIC[p.crystal]})
    layout = _Layout(fill, (centre.real + m, centre.imag + m, x1, y1), radius, twig, rng)
    layout.commit(centre, 2 * abs(half), middle)
    layout.fill(smallest, p.size_mm)
    corner = layout.holes[len(middle):]
    mirrored = [
        shapely.affinity.scale(h, sx, sy, origin=(centre.real, centre.imag))
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1))
        for h in corner
    ]
    return middle + [shapely.orient_polygons(h) for h in mirrored]


def generate(params: SnowflakeParams) -> Pattern:
    """Build the snowflake pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    inner_w, inner_h = bounds[2] - bounds[0], bounds[3] - bounds[1]
    radius = fillet_radius(0.0, p.min_gap_mm)
    smallest = MIN_FLAKE_PITCHES * (p.arm_mm + p.min_feature_mm)
    _check(p, smallest, inner_w, inner_h, radius)
    twig = max(TWIG_RATIO * p.arm_mm, math.ceil(200 * radius + 1) / 100)
    if p.crystal in CENTRIC:
        placed = _centric(p, bounds, radius, twig, smallest)
    else:
        layout = _Layout(p, bounds, radius, twig, np.random.default_rng(p.seed))
        layout.lattice(p.size_mm)
        layout.fill(smallest, p.size_mm)
        placed = layout.holes

    white = sum(h.area for h in placed) / (inner_w * inner_h)
    low, high = COVERAGE_RANGE
    if not low <= 1 - white <= high:
        raise ValueError(
            f"{p.crystal} flakes leave {1 - white:.0%} material, outside {COVERAGE_RANGE}; use a wider arm_mm"
            " or a smaller size_mm"
        )
    meta: dict[str, object] = {
        "crystal": p.crystal,
        "size_mm": round(p.size_mm, 4),
        "arm_mm": round(p.arm_mm, 4),
        "seed": p.seed,
        "flakes": len(placed),
    }
    holes = [coords(h) for h in placed]
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "snowflake", meta)
