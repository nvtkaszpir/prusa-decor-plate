"""Granite: polished crystalline igneous rock slabs, light grains as white holes in black mafic matrix.

Every rock is a set of candidate white shapes; the contest rules hold by construction:

* each shape lies inside its own region shrunk by half the black line: a power-diagram cell
  (``granite`` grains, ``diorite`` speckles), a lath region one line wider than the lath
  (``porphyry``), a disc kept a line away from every other disc (``porphyry`` groundmass), or a
  lattice box inside a crystal domain (``graphic`` runes). The regions are disjoint, so two holes are
  always at least ``line_mm`` apart, and at least half a line from the inner edge (the solid frame
  lies beyond);
* every shape is opened with a disk of radius ``min_gap / 2`` (plus margin) by ``open_holes``, so each
  hole is at least ``min_gap`` wide everywhere; pieces it splits off stay ``min_feature`` apart;
* holes are disjoint and hole-free (open_holes drops interior rings), so the black is one region tied
  to the frame; a shape too small for a hole simply stays black. Black corners poking into a hole are
  never sharp: convex shapes have none, rune corners are at least 90 degrees, and a fused granite
  grain that would wrap a black needle (``notch_free``) is kept as its two grains.

Rocks (``rock``):

* ``granite``: coarse interlocking grains. The power diagram of a Poisson point process with
  log-uniform weights gives convex, angular grains of irregular, widely graded size (a disc packing
  would give a too regular mosaic). About a third of the grains are fused with a neighbour into
  larger interlocking non-convex grains, and large grains may be cleaved along a straight line (one
  half sometimes left black). Mafic clusters (biotite, hornblende) are a few random nucleus grains
  plus some of their neighbours left black; some small grains are left black as single flecks. Each
  grain is shrunk by a random extra inset, so the black seams between grains vary in width.
* ``porphyry``: large euhedral feldspar phenocrysts in a fine groundmass. Laths (rectangles of aspect
  2-3.5, random orientation, some with chamfered corners, some stepped or split lengthwise like
  Carlsbad twins) are placed by dart throwing, each in its own region one line wider than the lath;
  the groundmass is a sparse speckle of small dart-thrown angular grains outside those regions.
* ``graphic``: graphic granite (pegmatite). The sheet is split into a few large Voronoi crystal
  domains, each with one orientation; within a domain, runic quartz shapes (wedges, right triangles,
  L and chevron shapes, slanted rods) sit on rows of a staggered lattice, each inside its own lattice
  box shrunk by half the line and all rotated the same way, so a domain reads as one crystal of
  aligned cuneiform.
* ``diorite``: salt and pepper. Angular speckles of nearly equal size are dart-thrown with a random
  extra gap, enlarged and cut back to their power cells, so the white speckles are dense, small,
  angular and irregularly spaced, neighbours meeting along straight black seams.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiPoint
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_box, notch_free, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.stonewall import power_cells

Rock = Literal["granite", "porphyry", "graphic", "diorite"]

HOLE_MARGIN_MM = 0.1
"""Extra cell width beyond the line and two fillet radii so the smallest designed grain keeps a hole."""

GRANITE_SPACING = 1.1
"""``granite`` grain point spacing (one random point per this squared), per ``grain_mm``."""

GRANITE_WEIGHT = (0.5, 1.0)
"""``granite`` power weight radius range, per ``grain_mm`` (log-uniform: heavy points grow coarse grains)."""

GRANITE_SPLIT_AREA = 1.5
"""``granite`` grains larger than this (per ``grain_mm`` squared) may be cleaved in two."""

GRANITE_SPLIT = 0.5
"""Chance that a large ``granite`` grain is cleaved along a straight line through its middle third."""

GRANITE_SPLIT_DARK = 0.3
"""Chance that one half of a cleaved grain is left black (a mica flake against a feldspar face)."""

GRANITE_MERGE = 0.3
"""Chance that a ``granite`` grain is fused with a free neighbour into one interlocking grain."""

GRANITE_MERGE_EDGE = 0.4
"""Shortest shared edge (per ``grain_mm``) along which two grains may fuse."""

GRANITE_MAFIC = 0.07
"""Share of ``granite`` grains that nucleate a mafic cluster (left black)."""

GRANITE_MAFIC_SPREAD = 0.35
"""Chance that each neighbour of a mafic nucleus is left black too (clusters of a few grains)."""

GRANITE_FLECK = 0.1
"""Chance that a small ``granite`` grain (area below the median) is left black as a single fleck."""

FUSE_GRID_MM = 1e-6
"""Precision grid for fusing two grains, so float noise along their shared edge cannot leave a zero-width slit."""

GRANITE_JITTER = 0.1
"""Maximum extra inset of a ``granite`` grain, per ``grain_mm`` (uneven seams)."""

DIORITE_SPECKLE = (0.3, 0.6)
"""``diorite`` speckle circumradius range, per ``grain_mm``."""

DIORITE_GAP = 0.15
"""Maximum extra black gap between ``diorite`` speckles beyond the line, per ``grain_mm`` (irregular spacing)."""

DIORITE_GROW = 1.5
"""``diorite`` speckle enlargement before it is cut back to its power cell (denser, interlocking speckle)."""

SPECKLE_ATTEMPTS = 6.0
"""Speckle placement attempts per smallest-speckle disc area."""

SPECKLE_SIDES = (4, 7)
"""Speckle corner count range (upper bound exclusive)."""

SPECKLE_ELONGATION = (1.0, 1.4)
"""Speckle squash range: the polygon is compressed by this factor across a random direction."""

LATH_LENGTH = (1.6, 3.0)
"""``porphyry`` phenocryst length range, per ``grain_mm``."""

LATH_ASPECT = (2.0, 3.5)
"""``porphyry`` phenocryst length / width range."""

LATH_MIN_WIDTH = 0.8
"""Narrowest phenocryst, per ``grain_mm`` (narrower laths would open into rounded pills)."""

LATH_COVER = 0.18
"""Target share of the inner area covered by ``porphyry`` phenocrysts (dart throwing may stop short of it)."""

LATH_ATTEMPTS = 6.0
"""Placement attempts per phenocryst needed to reach ``LATH_COVER``."""

LATH_CHAMFER = 0.4
"""Chance that a phenocryst has its corners chamfered (six-sided euhedral outline)."""

LATH_CHAMFER_LEG = 0.2
"""Chamfer leg per lath width."""

LATH_TWIN = 0.25
"""Chance that a phenocryst is twinned: split lengthwise by a black line when wide enough, else stepped."""

LATH_SPLIT_HALF = 0.45
"""Narrowest half of a split twin, per ``grain_mm``."""

LATH_STEP = (0.15, 0.3)
"""Lengthwise offset range of the two halves of a stepped twin, per lath length."""

GROUNDMASS_SPECKLE = (0.3, 0.4)
"""``porphyry`` groundmass speckle circumradius range, per ``grain_mm``."""

GROUNDMASS_GAP = 0.5
"""Maximum extra black gap between groundmass speckles beyond the line, per ``grain_mm`` (sparser than diorite)."""

DOMAIN = 16.0
"""``graphic`` crystal domain size (Voronoi seed spacing), per ``grain_mm``."""

RUNE_PITCH = (2.2, 1.6)
"""``graphic`` lattice pitch along and across the domain orientation, per ``grain_mm``."""

RUNE_SCALE = (0.75, 1.0)
"""Rune size range, per its lattice box shrunk by the line."""

RUNE_ARM = (0.38, 0.5)
"""Rune arm thickness range, per ``grain_mm``."""

RUNE_TILT_DEG = 4.0
"""Maximum rune rotation off its domain orientation."""

RUNE_STAGGER = 0.5
"""Shift of every other lattice row, per along-pitch (plus a random jitter of up to a quarter pitch)."""

TYPICAL_CELL: dict[str, float] = {
    "granite": GRANITE_SPACING,
    "porphyry": LATH_MIN_WIDTH,
    "graphic": RUNE_ARM[0],
    "diorite": DIORITE_SPECKLE[1],
}
"""Width of each rock's typical white shape per unit ``grain_mm``: the grain spacing (before the line inset),
the narrowest lath or rune arm, the largest speckle.

Narrower shapes stay black; ``_validate`` requires the typical one to keep a hole."""


@dataclass(frozen=True)
class GraniteParams:
    rock: Rock = "granite"  # granite (coarse grain mosaic) | porphyry (feldspar laths in speckled groundmass) | graphic (runic quartz in crystal domains) | diorite (salt and pepper)
    grain_mm: float = 5.0  # grain size: granite grain spacing; porphyry laths are 1.6-3x long, graphic rune boxes 2.2 x 1.6, diorite speckles 0.5-0.9x across
    line_mm: float = 1.5  # narrowest black seam between grains
    seed: int = 0  # random seed
    width_mm: float = SHEET_WIDTH_MM  # sheet width
    height_mm: float = SHEET_HEIGHT_MM  # sheet height
    frame_mm: float = FRAME_MM  # solid frame width
    min_feature_mm: float = MIN_FEATURE_MM  # narrowest allowed black feature
    min_gap_mm: float = MIN_GAP_MM  # narrowest allowed white gap


def _radius(p: GraniteParams) -> float:
    return fillet_radius(0.0, p.min_gap_mm)


def _validate(p: GraniteParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    inset = p.line_mm if p.rock == "granite" else 0.0  # only granite grains are tiled cells inset by the line
    required = (inset + 2 * _radius(p) + HOLE_MARGIN_MM) / TYPICAL_CELL[p.rock]
    if p.grain_mm < required:
        raise ValueError(
            f"grain_mm {p.grain_mm:g} is too small: typical {p.rock} grains would not keep a {p.min_gap_mm:g} mm hole"
            f" beside the {p.line_mm:g} mm line; use grain_mm >= {math.ceil(required * 10) / 10:g}"
        )


def _grains(inner: ShapelyPolygon, p: GraniteParams, rng: np.random.Generator) -> list[ShapelyPolygon]:
    """Power cells of a Poisson point process (one point per ``GRANITE_SPACING`` squared grain), clipped to ``inner``.

    Each point gets a log-uniform weight radius in ``GRANITE_WEIGHT``. Unlike a disc packing, random
    points give cells of irregular size and shape, some sliver-thin (they stay black).
    """
    s = GRANITE_SPACING * p.grain_mm
    x0, y0, x1, y1 = inner.bounds
    bx0, by0, bx1, by1 = x0 - 2 * s, y0 - 2 * s, x1 + 2 * s, y1 + 2 * s
    n = rng.poisson((bx1 - bx0) * (by1 - by0) / (s * s))
    centres = np.column_stack([rng.uniform(bx0, bx1, n), rng.uniform(by0, by1, n)])
    rmin, rmax = (f * p.grain_mm for f in GRANITE_WEIGHT)
    radii = rmin * (rmax / rmin) ** rng.random(n)
    clipped = (cell.intersection(inner) for _, cell in power_cells(centres, radii, (bx0 - s, by0 - s, bx1 + s, by1 + s)))
    return [cell for cell in clipped if not cell.is_empty]


def _shrunk(cell: BaseGeometry, extra: float, line_mm: float) -> BaseGeometry:
    """``cell`` inset by half the line plus ``extra`` (sharp mitred corners stay angular)."""
    return cell.buffer(-(line_mm / 2 + extra), join_style="mitre")


def _cleaved(cell: ShapelyPolygon, rng: np.random.Generator) -> list[ShapelyPolygon]:
    """``cell`` cut in two along a random straight line through its middle third (polygon parts only)."""
    x0, y0, x1, y1 = cell.bounds
    size = 2 * math.hypot(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2 + (x1 - x0) * rng.uniform(-1, 1) / 6, (y0 + y1) / 2 + (y1 - y0) * rng.uniform(-1, 1) / 6
    half = affinity.rotate(ShapelyPolygon([(0, -size), (size, -size), (size, size), (0, size)]), rng.uniform(0, 180),
                           origin=(0, 0))
    half = affinity.translate(half, cx, cy)
    return [g for piece in (cell.intersection(half), cell.difference(half)) for g in _polygons(piece)]


def _polygons(geom: BaseGeometry) -> list[ShapelyPolygon]:
    return [g for g in getattr(geom, "geoms", [geom]) if isinstance(g, ShapelyPolygon) and not g.is_empty]


def _granite(p: GraniteParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """Graded power-diagram grains, some fused in pairs or cleaved, mafic clusters and flecks left black."""
    cells = _grains(inner, p, rng)
    n = len(cells)
    left, right = shapely.STRtree(cells).query(cells, predicate="intersects")
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for a, b in zip(left.tolist(), right.tolist(), strict=True):
        if a < b:
            neighbours[a].append(b)
            neighbours[b].append(a)
    areas = shapely.area(np.array(cells, dtype=object))
    nuclei = np.flatnonzero(rng.random(n) < GRANITE_MAFIC)
    dark = (areas < np.median(areas)) & (rng.random(n) < GRANITE_FLECK)
    dark[nuclei] = True
    for i in nuclei.tolist():
        for j in neighbours[i]:
            if rng.random() < GRANITE_MAFIC_SPREAD:
                dark[j] = True
    partner = [-1] * n
    min_edge = GRANITE_MERGE_EDGE * p.grain_mm
    for i in rng.permutation(n).tolist():
        if partner[i] >= 0 or dark[i] or rng.random() >= GRANITE_MERGE:
            continue
        free = [j for j in neighbours[i] if partner[j] < 0 and not dark[j]]
        for j in rng.permutation(free).tolist():
            if cells[i].intersection(cells[j]).length >= min_edge:
                partner[i], partner[j] = j, i
                break
    split_area = GRANITE_SPLIT_AREA * p.grain_mm**2
    shapes: list[BaseGeometry] = []
    for i in range(n):
        if dark[i] or 0 <= partner[i] < i:
            continue
        extra = rng.uniform(0.0, GRANITE_JITTER * p.grain_mm)
        if partner[i] >= 0:
            fused = shapely.union(cells[i], cells[partner[i]], grid_size=FUSE_GRID_MM)
            fused = _shrunk(fused, extra, p.line_mm)
            # where a third grain meets the fused pair at a sharp angle, the black would form a needle
            if notch_free([fused], p.min_feature_mm):
                shapes.append(fused)
                continue
            grains = [cells[i], cells[partner[i]]]
        elif areas[i] > split_area and rng.random() < GRANITE_SPLIT:
            grains = _cleaved(cells[i], rng)
            if len(grains) == 2 and rng.random() < GRANITE_SPLIT_DARK:
                grains.pop(int(rng.integers(2)))
        else:
            grains = [cells[i]]
        shapes.extend(_shrunk(g, extra, p.line_mm) for g in grains)
    return shapes


def _speckle(r: float, rng: np.random.Generator) -> np.ndarray:
    """Angular convex polygon inside the disc of radius ``r`` at the origin (jittered corners, squashed)."""
    n = int(rng.integers(*SPECKLE_SIDES))
    angles = (np.arange(n) + rng.uniform(-0.35, 0.35, n)) * (2 * math.pi / n) + rng.uniform(0, 2 * math.pi)
    radii = r * rng.uniform(0.8, 1.0, n)
    xy = np.column_stack([radii * np.cos(angles), radii * np.sin(angles) / rng.uniform(*SPECKLE_ELONGATION)])
    turn = rng.uniform(0, 2 * math.pi)
    c, s = math.cos(turn), math.sin(turn)
    return xy @ np.array([[c, s], [-s, c]])


def _speckles(
    room: BaseGeometry,
    radius: tuple[float, float],
    gap: float,
    p: GraniteParams,
    rng: np.random.Generator,
    grow: float = 1.0,
) -> list[BaseGeometry]:
    """Dart-thrown angular speckles clipped to ``room``.

    Each speckle is drawn inside its disc (radius drawn from ``radius`` per ``grain_mm``); two discs are
    at least ``line_mm`` plus a random extra of up to ``gap`` (per ``grain_mm``) apart, so the holes are
    separated by the line by construction while the spacing stays irregular. With ``grow > 1`` each
    speckle is enlarged by that factor and cut back to its power cell inset by half the line, so close
    neighbours meet along straight seams one line wide (dense, interlocking speckle).
    """
    rmin, rmax = (f * p.grain_mm for f in radius)
    extra = gap * p.grain_mm
    x0, y0, x1, y1 = room.bounds
    n = int(SPECKLE_ATTEMPTS * (x1 - x0) * (y1 - y0) / (math.pi * rmin * rmin))
    size = 2 * rmax + p.line_mm + extra
    grid: dict[tuple[int, int], list[int]] = {}
    xs: list[float] = []
    ys: list[float] = []
    rs: list[float] = []
    for x, y, r, g in zip(rng.uniform(x0, x1, n).tolist(), rng.uniform(y0, y1, n).tolist(),
                          rng.uniform(rmin, rmax, n).tolist(), rng.uniform(0, extra, n).tolist(), strict=True):
        gi, gj = int((x - x0) // size), int((y - y0) // size)
        if any((x - xs[k]) ** 2 + (y - ys[k]) ** 2 < (r + rs[k] + p.line_mm + g) ** 2
               for di in (-1, 0, 1) for dj in (-1, 0, 1) for k in grid.get((gi + di, gj + dj), ())):
            continue
        grid.setdefault((gi, gj), []).append(len(xs))
        xs.append(x)
        ys.append(y)
        rs.append(r)
    speckles = [ShapelyPolygon(grow * _speckle(r, rng) + (x, y)) for x, y, r in zip(xs, ys, rs, strict=True)]
    if grow > 1.0 and xs:
        # three far sites close the lifted hull even when only a few speckles fit (a coarse grain on a small
        # sheet); their bisectors with the real sites lie far outside the room, and their cells are dropped
        far = 10 * (x1 - x0 + y1 - y0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        sites = np.array([*zip(xs, ys), (cx - far, cy - far), (cx + 2 * far, cy), (cx, cy + 3 * far)])
        reach = 2 * size
        cells = power_cells(sites, np.array([*rs, 0.0, 0.0, 0.0]), (x0 - reach, y0 - reach, x1 + reach, y1 + reach))
        speckles = [speckles[i].intersection(_shrunk(cell, 0.0, p.line_mm)) for i, cell in cells if i < len(xs)]
    return [s.intersection(room) for s in speckles]


def _diorite(p: GraniteParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """Dense, nearly uniform, irregularly spaced angular speckles meeting along straight seams."""
    room = inner.buffer(-p.line_mm / 2, join_style="mitre")
    return _speckles(room, DIORITE_SPECKLE, DIORITE_GAP, p, rng, DIORITE_GROW)


def _lath(length: float, width: float, p: GraniteParams, rng: np.random.Generator) -> list[ShapelyPolygon]:
    """One phenocryst centred on the origin along x: plain, chamfered, stepped twin or split twin (two parts)."""
    a, b = length / 2, width / 2
    if rng.random() < LATH_TWIN:
        if (width - p.line_mm) / 2 >= LATH_SPLIT_HALF * p.grain_mm:
            return [ShapelyPolygon([(-a, -b), (a, -b), (a, -p.line_mm / 2), (-a, -p.line_mm / 2)]),
                    ShapelyPolygon([(-a, p.line_mm / 2), (a, p.line_mm / 2), (a, b), (-a, b)])]
        if b >= LATH_SPLIT_HALF * p.grain_mm:
            s = rng.uniform(*LATH_STEP) * length / 2
            return [ShapelyPolygon([(-a + s, -b), (a + s, -b), (a + s, 0), (a - s, 0), (a - s, b), (-a - s, b),
                                    (-a - s, 0), (-a + s, 0)])]
    if rng.random() < LATH_CHAMFER:
        c = LATH_CHAMFER_LEG * width
        return [ShapelyPolygon([(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b),
                                (-a, b - c), (-a, -b + c)])]
    return [ShapelyPolygon([(-a, -b), (a, -b), (a, b), (-a, b)])]


def _porphyry(p: GraniteParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """Dart-thrown phenocryst laths, each in its own region one line wider, in a sparse groundmass speckle."""
    x0, y0, x1, y1 = inner.bounds
    lo, hi = (f * p.grain_mm for f in LATH_LENGTH)
    min_width = LATH_MIN_WIDTH * p.grain_mm
    mean_area = (lo + hi) ** 2 / 4 / (sum(LATH_ASPECT) / 2)
    attempts = int(LATH_ATTEMPTS * LATH_COVER * inner.area / mean_area)
    room = inner.buffer(-p.line_mm / 2, join_style="mitre")
    size = 1.5 * hi + 2 * p.line_mm  # beyond any lath region's diameter, so only adjacent buckets can clash
    grid: dict[tuple[int, int], list[ShapelyPolygon]] = {}
    regions: list[ShapelyPolygon] = []
    shapes: list[BaseGeometry] = []
    covered, target = 0.0, LATH_COVER * inner.area
    for _ in range(attempts):
        if covered >= target:
            break
        length = rng.uniform(lo, hi)
        width = max(length / rng.uniform(*LATH_ASPECT), min_width)
        cx, cy, angle = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0.0, 180.0)
        parts = [affinity.translate(affinity.rotate(part, angle, origin=(0, 0)), cx, cy)
                 for part in _lath(length, width, p, rng)]
        region = shapely.union_all(parts).buffer(p.line_mm / 2, join_style="mitre")
        gi, gj = int((cx - x0) // size), int((cy - y0) // size)
        if any(region.intersects(other) for di in (-1, 0, 1) for dj in (-1, 0, 1)
               for other in grid.get((gi + di, gj + dj), ())):
            continue
        grid.setdefault((gi, gj), []).append(region)
        regions.append(region)
        covered += length * width
        shapes.extend(part.intersection(room) for part in parts)
    tree = shapely.STRtree(regions)
    for speckle in _speckles(room, GROUNDMASS_SPECKLE, GROUNDMASS_GAP, p, rng):
        if not len(tree.query(speckle.buffer(p.line_mm / 2), predicate="intersects")):
            shapes.append(speckle)
    return shapes


def _rune(kind: str, a: float, b: float, arm: float) -> BaseGeometry:
    """Rune ``kind`` filling the box ``[-a, a] x [-b, b]``, pointing along +x; arms ``arm`` thick."""
    h = arm / 2
    match kind:
        case "wedge":
            return ShapelyPolygon([(-a, -b), (a, 0), (-a, b)])
        case "corner":
            return ShapelyPolygon([(-a, -b), (a, -b), (-a, b)])
        case "ell":
            return LineString([(-a + h, b), (-a + h, -b + h), (a, -b + h)]).buffer(h, cap_style="flat", join_style="mitre")
        case "chevron":
            d = b - h * math.sqrt(2)
            tip = a - h * math.sqrt(2)
            return LineString([(tip - d, d), (tip, 0), (tip - d, -d)]).buffer(h, cap_style="flat", join_style="mitre")
        case _:
            return LineString([(-a + h, -b + h), (a - h, b - h)]).buffer(h, cap_style="flat")


RUNES = ("wedge", "corner", "ell", "chevron", "rod")
RUNE_WEIGHTS = (0.25, 0.25, 0.3, 0.1, 0.1)
"""Rune kinds of ``graphic`` and their draw weights."""


def _domains(inner: ShapelyPolygon, p: GraniteParams, rng: np.random.Generator) -> list[BaseGeometry]:
    """Voronoi crystal domains of a jittered grid of seeds about ``DOMAIN * grain_mm`` apart, clipped to ``inner``."""
    x0, y0, x1, y1 = inner.bounds
    pitch = DOMAIN * p.grain_mm
    nx, ny = max(1, round((x1 - x0) / pitch)), max(1, round((y1 - y0) / pitch))
    if nx * ny == 1:
        return [inner]
    gx, gy = np.meshgrid((np.arange(nx) + 0.5) * (x1 - x0) / nx + x0, (np.arange(ny) + 0.5) * (y1 - y0) / ny + y0)
    jitter = rng.uniform(-0.35, 0.35, (2, ny, nx)) * np.array([(x1 - x0) / nx, (y1 - y0) / ny])[:, None, None]
    seeds = np.column_stack([(gx + jitter[0]).ravel(), (gy + jitter[1]).ravel()])
    diagram = shapely.voronoi_polygons(MultiPoint(seeds), extend_to=inner)
    return [cell.intersection(inner) for cell in diagram.geoms]


def _graphic(p: GraniteParams, inner: ShapelyPolygon, rng: np.random.Generator) -> list[BaseGeometry]:
    """Runes on a staggered lattice per crystal domain, all of a domain turned the same way."""
    pu, pv = (f * p.grain_mm for f in RUNE_PITCH)
    a, b = (pu - p.line_mm) / 2, (pv - p.line_mm) / 2
    box = ShapelyPolygon([(-a, -b), (a, -b), (a, b), (-a, b)])
    shapes: list[BaseGeometry] = []
    for domain in _domains(inner, p, rng):
        room = domain.buffer(-p.line_mm / 2, join_style="mitre")
        if room.is_empty:
            continue
        angle = rng.uniform(0.0, 180.0)
        c = domain.centroid
        u0, v0, u1, v1 = affinity.rotate(domain, -angle, origin=c).bounds
        for j in range(math.ceil((v1 - v0) / pv) + 1):
            shift = ((j % 2) * RUNE_STAGGER + rng.uniform(-0.25, 0.25)) * pu
            for i in range(-1, math.ceil((u1 - u0) / pu) + 1):
                s = rng.uniform(*RUNE_SCALE)
                arm = min(rng.uniform(*RUNE_ARM) * p.grain_mm, s * b)
                kind = RUNES[rng.choice(len(RUNES), p=RUNE_WEIGHTS)]
                du, dv = rng.uniform(-1, 1, 2) * (1 - s) * np.array([a, b])
                rune = affinity.rotate(_rune(kind, s * a, s * b, arm), rng.uniform(-RUNE_TILT_DEG, RUNE_TILT_DEG))
                rune = affinity.translate(rune, du, dv).intersection(box)
                rune = affinity.translate(rune, u0 + shift + i * pu, v0 + j * pv)
                rune = affinity.rotate(rune, angle, origin=c).intersection(room)
                if not rune.is_empty:
                    shapes.append(rune)
    return shapes


ROCKS: dict[str, Callable[[GraniteParams, ShapelyPolygon, np.random.Generator], list[BaseGeometry]]] = {
    "granite": _granite,
    "porphyry": _porphyry,
    "graphic": _graphic,
    "diorite": _diorite,
}


def generate(params: GraniteParams) -> Pattern:
    """Build the granite pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    shapes = ROCKS[p.rock](p, inner, np.random.default_rng(p.seed))
    holes = open_holes(
        [s for s in shapes if not s.is_empty],
        inset_mm=0.0,
        radius_mm=_radius(p),
        min_feature_mm=p.min_feature_mm,
        min_gap_mm=p.min_gap_mm,
    )
    meta: dict[str, object] = {
        "rock": p.rock,
        "grain_mm": round(p.grain_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "granite", meta)
