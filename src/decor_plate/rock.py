"""Hard rocks: breccia, travertine, veined marble, gneiss and vesicular basalt as white holes in black.

Every kind draws candidate white shapes from its own construction:

* ``breccia``: a sedimentary/fault rock of broken, angular clasts cemented in a fine matrix
  (https://en.wikipedia.org/wiki/Breccia). Discs of clast size (4 to 20 mm at the default
  ``scale_mm``) are packed largest first, at least ``line_mm`` plus a random matrix width apart; each
  disc holds a random convex polygon with a few sharp corners that may overhang the disc. Larger clasts
  are cracked along jagged lines across a black seam of at least ``line_mm``, then every fragment is
  trimmed back from the larger ones before it, so neighbours fit together like the pieces of a
  shattered rock; small angular chips fill the matrix between them.
* ``travertine``: banded limestone from hot springs (https://en.wikipedia.org/wiki/Travertine). Gently
  wavy bedding planes carry lenticular pores, much longer than tall and bent along the bedding; the
  pore density follows noise that is thin across the bedding and long along it, so porous layers
  alternate with nearly solid ones and pinch out sideways.
* ``marble``: veined black marble (Nero Marquina, https://en.wikipedia.org/wiki/Marble). A few main
  veins cross the sheet diagonally as meandering, crack-like random walks that fork into thinner branches
  and splinters. A branch stops before it would come closer than ``line_mm`` to another vein, so every
  vein system is a tree (the acute crotches of its forks are filled by a closing); black bridges cut it
  into dashes, so forks stay inside single holes while the black between veins stays tied to the frame.
* ``gneiss``: foliated banded gneiss with augen (https://en.wikipedia.org/wiki/Augen_gneiss). The bands
  are level lines of a folded field; around every lens-shaped porphyroblast (augen) the field is
  deflected like a stream around an obstacle, so the bands wrap the eye. Band widths and gaps vary from
  level to level for the light/dark rhythm, spaced for the typical slope of the field; where folds or
  augen squeeze them closer, later bands are trimmed back from earlier ones and pinch out. Bands are
  dashed, the augen are separate holes.
* ``vesicular``: vesicular basalt / scoria (https://en.wikipedia.org/wiki/Vesicular_texture). Gas
  bubbles of very mixed sizes are stretched and bent along a curving flow field; a smooth zone field
  makes them denser and larger in some patches than in others.

Why the contest rules hold:

* black width: candidates are drawn at least ``line_mm >= min_feature`` apart: disc packing with
  gaps, crack seams buffered to ``line_mm``, bridges ``line_mm`` long, vein growth that stops short of
  other veins, and sequential trimming (``_trimmed``: every breccia fragment and gneiss band or augen
  loses whatever lies within ``line_mm`` of the shapes before it); colliding candidates (travertine
  pores, vesicles) are thinned greedily, larger first (``separated``), and after the opening every pair
  closer than ``min_feature`` loses its smaller hole;
* white width: every candidate is clipped to the inner rectangle and opened with a disk of radius
  >= min_gap / 2 (``open_holes``), so every hole is a union of wide enough disks;
* thin tongues: holes that wrap a too-thin black notch or curl around black behind a narrow neck are
  dropped (``notch_free``, ``_unwrapped``);
* connectivity: the holes are disjoint, simply connected and inside the inner rectangle, so the black
  is one region with the frame.

Implemented from scratch for this project.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from contourpy import LineType, contour_generator
from scipy import ndimage
from shapely import affinity
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring

from decor_plate.geometry import (
    QUAD_SEGS,
    fillet_radius,
    hole_pattern,
    inner_bounds,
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
from decor_plate.validate import PENINSULA_AREA_FLOOR_MM2

Kind = Literal["breccia", "travertine", "marble", "gneiss", "vesicular"]

MARGIN_MM = 0.05
"""Extra distance added to every constructed black gap: buffered arcs are polygons slightly inside the true circle."""

MIN_SCALE_BANDS = 4.0
"""``scale_mm`` must hold at least this many ``band_mm``: smaller clasts, pores or augen would not survive the opening."""

BRECCIA_SIZE = (0.2, 1.0)
"""Clast diameter range as a fraction of ``scale_mm`` (4 to 20 mm by default)."""

BRECCIA_SHRINK = 0.9
"""Ratio between successive clast size classes of the largest-first disc packing."""

BRECCIA_TRIES = 2.0
"""Random positions tried per size class, per disc area of that class that fits into the inner area."""

BRECCIA_MATRIX_MM = (0.0, 1.2)
"""Extra black matrix between clasts beyond ``line_mm``."""

BRECCIA_VERTICES = (4, 8)
"""Corner count range of a clast (upper bound exclusive)."""

BRECCIA_GAP = 0.7 * math.pi
"""Largest angle between neighbouring clast corners seen from the disc centre (keeps clasts chunky)."""

BRECCIA_RADIUS = (0.8, 1.0)
"""Clast corner distance from the disc centre as a fraction of the disc radius."""

BRECCIA_SQUASH = (0.7, 1.0)
"""Clast flattening along a random axis."""

BRECCIA_GROW = 1.35
"""Largest overhang of a clast beyond its packing disc (radius factor); overlaps are trimmed off."""

BRECCIA_CRACK = 0.45
"""Probability that a clast of at least ``BRECCIA_CRACK_MIN`` of the largest size is cracked (twice when large)."""

BRECCIA_CRACK_MIN = 0.45
"""Smallest cracked clast diameter as a fraction of ``scale_mm``; above twice this a second crack may follow."""

BRECCIA_KINK = 0.2
"""Sideways jitter of the two inner crack vertices, as a fraction of the clast radius."""

BRECCIA_SEAM_MM = (0.0, 0.6)
"""Extra crack seam width beyond ``line_mm``."""

CHIP_SIZE = (1.5, 2.4)
"""Chip circumradius range in units of ``band_mm`` (chips are triangles to pentagons)."""

CHIP_TRIES = 0.6
"""Random chip positions tried per chip disc area of the inner area."""

CHIP_MATRIX_MM = (0.0, 1.2)
"""Extra black between a chip and its neighbours beyond ``line_mm``."""

TRAVERTINE_LENGTH = (0.2, 1.5)
"""Pore length range as a fraction of ``scale_mm`` (4 to 30 mm by default)."""

TRAVERTINE_ASPECT = (4.0, 12.0)
"""Pore length / height range."""

TRAVERTINE_HEIGHT = 0.2
"""Largest pore height as a fraction of ``scale_mm``."""

TRAVERTINE_WAVES = ((0.5, 2.5), (80.0, 300.0))
"""Bedding undulation: amplitude range (mm) and wavelength range (mm) of each of three sinusoids."""

TRAVERTINE_LAYER_MM = (2.5, 80.0)
"""Feature size (Gaussian sigma) of the pore density noise across and along the bedding: porous layers
are thin and pinch out sideways."""

TRAVERTINE_DENSITY = (0.02, -0.2, 1.0)
"""Pore acceptance probability floor, and the density noise values (in standard deviations) where acceptance
starts and saturates."""

TRAVERTINE_CANDIDATES_MM2 = 4.0
"""Inner area per pore candidate."""

TRAVERTINE_RIPPLE = 0.18
"""Relative waviness of the pore walls."""

TRAVERTINE_POINTS = 24
"""Outline points along each side of a pore."""

MARBLE_VEINS_MM = 45.0
"""One main vein per this many millimetres across the vein direction."""

MARBLE_MAINS = 3
"""Fewest main veins, so small sheets are veined too."""

MARBLE_ANGLE_DEG = (20.0, 65.0)
"""Main vein direction range from horizontal (either diagonal)."""

MARBLE_STEP_MM = 1.0
"""Random-walk step of a vein centreline."""

MARBLE_WANDER = 0.05
"""Standard deviation (rad) of the per-step direction change."""

MARBLE_PULL = 0.04
"""Per-step pull of a vein's direction back to its course (crack-like but going somewhere)."""

MARBLE_KINK = (0.06, 0.35)
"""Per-step probability and size (rad) of a sudden crack kink."""

MARBLE_SWERVE = np.array([0.3, -0.3, 0.6, -0.6, 0.9, -0.9])
"""Direction changes (rad, sign randomised) a blocked main vein tries before it stops."""

MARBLE_FORK_MM = (18.0, 14.0, 10.0)
"""Mean vein length between forks for main veins, branches and splinters."""

MARBLE_FORK_DEG = (25.0, 60.0)
"""Fork angle range."""

MARBLE_LENGTH = ((1.0, 4.0), (0.3, 1.5), (0.2, 0.7))
"""Length range (fractions of ``scale_mm``) of branches, splinters and twigs (depths 1, 2, 3)."""

MARBLE_WIDTH = (1.7, 1.25, 1.0, 1.0)
"""Vein width per depth in units of ``band_mm`` (main vein, branch, splinter, twig)."""

MARBLE_SWELL = 0.3
"""Relative pinch-and-swell of main vein width."""

MARBLE_CHUNK_MM = 4.0
"""Length of the constant-width pieces a vein is drawn with."""

MARBLE_DASH = (1.0, 2.0)
"""Dash length range between bridges as a fraction of ``scale_mm``."""

BRIDGE_EXTRA_MM = 0.4
"""Bridges between dashes (marble, gneiss) are ``line_mm`` plus this long."""

GRID_MM = 0.5
"""Field sampling step (gneiss bands, travertine and vesicle noise)."""

GNEISS_FOLDS = ((6.0, 14.0, 110.0, 220.0), (1.5, 4.0, 30.0, 70.0))
"""Fold sinusoids: amplitude range (mm) and wavelength range (mm)."""

GNEISS_FOLD_DRIFT_MM = 120.0
"""Fold phase drifts by a full turn over this many millimetres across the bands (inclined fold axes)."""

GNEISS_AUGEN_MM2 = 3200.0
"""Inner area per augen (porphyroblast)."""

GNEISS_AUGEN = (0.35, 0.7)
"""Augen half-length range as a fraction of ``scale_mm``."""

GNEISS_AUGEN_ASPECT = (0.35, 0.55)
"""Augen half-height / half-length range."""

GNEISS_REACH = 4.0
"""Band deflection around an augen fades to zero at this many augen radii."""

GNEISS_EYE = 0.85
"""Augen hole size relative to the deflection ellipse (the rest is the keep-out of the wrapping bands)."""

GNEISS_SHEAR = 0.6
"""Largest sigma-clast shear of the augen tips, as a fraction of their half-height."""

GNEISS_WIDTHS = (1.0, 1.0, 1.5, 2.2, 3.0)
"""Band width choices in units of ``band_mm`` (drawn uniformly per band)."""

GNEISS_GAPS_MM = (0.0, 0.0, 0.0, 0.5, 1.5, 3.0)
"""Extra black choices between neighbouring bands beyond ``line_mm`` (drawn uniformly per gap)."""

GNEISS_SLOPE_PERCENTILE = 75.0
"""Band levels are spaced for this percentile of the field slope; where folds or augen squeeze the bands
closer, later bands are trimmed back from earlier ones (``_trimmed``), so bands pinch out as in real gneiss."""

GNEISS_DASH = (1.5, 2.5)
"""Band dash length range as a fraction of ``scale_mm``."""

VESICLE_LENGTH = (0.12, 1.0)
"""Vesicle length range as a fraction of ``scale_mm``."""

VESICLE_SIZE_POWER = 2.0
"""Vesicle lengths are ``u ** power`` between the bounds: many small bubbles, few large ones."""

VESICLE_ELONGATION = (1.2, 3.0)
"""Vesicle length / width range."""

VESICLE_TURN = 0.9
"""Largest flow-direction deviation (rad) from the main flow direction."""

VESICLE_FLOW_MM = 30.0
"""Feature size (Gaussian sigma) of the flow-direction noise."""

VESICLE_ZONE_MM = 18.0
"""Feature size (Gaussian sigma) of the zone noise (bubble density and size)."""

VESICLE_DENSITY = (0.04, 3.0)
"""Vesicle acceptance probability floor and the exponent sharpening dense zones."""

VESICLE_CANDIDATES_MM2 = 6.0
"""Inner area per vesicle candidate."""

VESICLE_POINTS = 32
"""Outline points per vesicle."""


@dataclass(frozen=True)
class RockParams:
    kind: Kind = "breccia"  # breccia (angular clasts) | travertine (layered pores) | marble (branching veins) | gneiss (folded bands round augen) | vesicular (stretched gas bubbles)
    scale_mm: float = 20.0  # largest feature: breccia clast, marble vein dash, gneiss augen, vesicle (travertine pores reach 1.5x)
    line_mm: float = 1.6  # narrowest black: matrix between clasts, crack seams, bridges, gaps between bands, pores and bubbles
    band_mm: float = 1.8  # narrowest white: chips, pore and bubble height, thin veins, gneiss bands
    seed: int = 0  # random seed
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


Shapes = tuple[list[BaseGeometry], int]
"""Candidate white shapes and the number of bodies behind them: breccia clasts, travertine pore candidates,
marble main veins, gneiss augen or vesicle candidates (pores and vesicles before thinning)."""

Bounds = tuple[float, float, float, float]


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise such as 1.8 + 1.5 = 3.3000000000000003."""
    return math.ceil(round(value * 10, 9)) / 10


def _validate(p: RockParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    min_band = 2 * fillet_radius(0.0, p.min_gap_mm)
    if p.band_mm < min_band:
        raise ValueError(
            f"band_mm {p.band_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm plus arc margin;"
            f" use band_mm >= {_round_up(min_band):g}"
        )
    if p.scale_mm < MIN_SCALE_BANDS * p.band_mm:
        raise ValueError(
            f"scale_mm {p.scale_mm:g} is too small for {p.band_mm:g} mm bands; use scale_mm >= "
            f"{_round_up(MIN_SCALE_BANDS * p.band_mm):g} or a smaller band_mm"
        )


def _noise(shape: tuple[int, ...], sigma_px: float | tuple[float, ...], rng: np.random.Generator) -> np.ndarray:
    """Smooth noise with Gaussian feature size ``sigma_px`` and largest magnitude 1."""
    n = ndimage.gaussian_filter(rng.standard_normal(shape), sigma_px, mode="wrap")
    return n / np.abs(n).max()


def _grid(bounds: Bounds) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = bounds
    x = np.linspace(x0, x1, max(2, round((x1 - x0) / GRID_MM) + 1))
    y = np.linspace(y0, y1, max(2, round((y1 - y0) / GRID_MM) + 1))
    return x, y


def _sample(field: np.ndarray, bounds: Bounds, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Nearest grid values of ``field`` (sampled by ``_grid(bounds)``) at points ``px``, ``py``."""
    x0, y0, _, _ = bounds
    i = np.clip(np.rint((py - y0) / GRID_MM).astype(int), 0, field.shape[0] - 1)
    j = np.clip(np.rint((px - x0) / GRID_MM).astype(int), 0, field.shape[1] - 1)
    return field[i, j]


def _pack(
    bounds: Bounds,
    radii: list[float],
    tries: float,
    gap: tuple[float, float],
    rng: np.random.Generator,
    placed: list[tuple[float, float, float]],
) -> list[tuple[float, float, float]]:
    """Discs ``(cx, cy, r)`` of the given size classes, largest first, kept ``gap`` (random range) apart.

    Every class tries ``tries`` random positions per disc area that fits into ``bounds``; ``placed``
    discs (earlier packings) are obstacles too. Centres lie inside ``bounds``, so discs overhang it.
    """
    x0, y0, x1, y1 = bounds
    xs, ys, rs = (np.array([d[i] for d in placed]) for i in range(3))
    new: list[tuple[float, float, float]] = []
    for r in radii:
        n = max(1, round(tries * (x1 - x0) * (y1 - y0) / (math.pi * r * r)))
        cx, cy = rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)
        cr = r * rng.uniform(0.92, 1.08, n)
        cg = rng.uniform(*gap, n)
        for px, py, pr, pg in zip(cx, cy, cr, cg, strict=True):
            if xs.size and (np.hypot(xs - px, ys - py) - rs - pr < pg).any():
                continue
            xs, ys, rs = np.append(xs, px), np.append(ys, py), np.append(rs, pr)
            new.append((float(px), float(py), float(pr)))
    return new


def _shard(cx: float, cy: float, r: float, vertices: tuple[int, int], rng: np.random.Generator) -> ShapelyPolygon:
    """A random convex polygon with sharp corners inside the disc ``(cx, cy, r)``."""
    k = int(rng.integers(*vertices))
    while True:
        angles = np.sort(rng.uniform(0, 2 * math.pi, k))
        if np.diff(np.r_[angles, angles[0] + 2 * math.pi]).max() <= BRECCIA_GAP:
            break
    rho = r * rng.uniform(*BRECCIA_RADIUS, k)
    shard = ShapelyPolygon(np.column_stack([rho * np.cos(angles), rho * np.sin(angles)])).convex_hull
    shard = affinity.scale(shard, rng.uniform(*BRECCIA_SQUASH), 1.0, origin=(0, 0))
    shard = affinity.rotate(shard, rng.uniform(0, 180), origin=(0, 0))
    return affinity.translate(shard, cx, cy)


def _crack(shard: BaseGeometry, r: float, p: RockParams, rng: np.random.Generator) -> BaseGeometry:
    """``shard`` minus a jagged seam at least ``line_mm`` wide running across it near its centre."""
    c = shard.centroid
    angle = rng.uniform(0, math.pi)
    d = np.array([math.cos(angle), math.sin(angle)])
    n = np.array([-d[1], d[0]])
    origin = np.array([c.x, c.y]) + n * rng.uniform(-0.3, 0.3) * r
    along = np.array([-1.5, rng.uniform(-0.6, -0.1), rng.uniform(0.1, 0.6), 1.5]) * r
    across = np.r_[0.0, rng.uniform(-BRECCIA_KINK, BRECCIA_KINK, 2) * r, 0.0]
    points = origin + np.outer(along, d) + np.outer(across, n)
    width = p.line_mm + MARGIN_MM + rng.uniform(*BRECCIA_SEAM_MM)
    return shard.difference(LineString(points).buffer(width / 2, join_style="mitre", cap_style="flat"))


def _breccia(p: RockParams, bounds: Bounds, rng: np.random.Generator) -> Shapes:
    lo, hi = (s * p.scale_mm / 2 for s in BRECCIA_SIZE)
    radii = [hi * BRECCIA_SHRINK**k for k in range(math.floor(math.log(lo / hi, BRECCIA_SHRINK)) + 1)]
    gap = (p.line_mm + MARGIN_MM + BRECCIA_MATRIX_MM[0], p.line_mm + MARGIN_MM + BRECCIA_MATRIX_MM[1])
    clasts = _pack(bounds, radii, BRECCIA_TRIES, gap, rng, [])
    # Shards overhang their discs and are cracked; each fragment is then trimmed back from the larger
    # shards placed before it, so neighbours fit together like the pieces of one shattered rock.
    grown = [(cx, cy, r * rng.uniform(1.0, BRECCIA_GROW)) for cx, cy, r in clasts]
    crack_min = BRECCIA_CRACK_MIN * p.scale_mm / 2
    shards: list[BaseGeometry] = []
    for (cx, cy, r), (_, _, r0) in zip(grown, clasts, strict=True):
        shard: BaseGeometry = _shard(cx, cy, r, BRECCIA_VERTICES, rng)
        if r0 >= crack_min and rng.random() < BRECCIA_CRACK:
            shard = _crack(shard, r, p, rng)
            if r0 >= 2 * crack_min and rng.random() < BRECCIA_CRACK:
                shard = _crack(shard, r, p, rng)
        shards.extend(getattr(shard, "geoms", [shard]))
    shapes = _trimmed(shards, p.line_mm + MARGIN_MM + BRECCIA_MATRIX_MM[1] / 2)
    chip_radii = [s * p.band_mm for s in np.linspace(CHIP_SIZE[1], CHIP_SIZE[0], 4)]
    chip_gap = (p.line_mm + MARGIN_MM + CHIP_MATRIX_MM[0], p.line_mm + MARGIN_MM + CHIP_MATRIX_MM[1])
    chips = _pack(bounds, chip_radii, CHIP_TRIES, chip_gap, rng, grown)
    shapes += [_shard(cx, cy, r, (3, 6), rng) for cx, cy, r in chips]
    return shapes, len(clasts)


def _bedding(rng: np.random.Generator) -> Callable[[np.ndarray], np.ndarray]:
    """Bedding undulation ``w(x)``: bedding planes are the curves ``y + w(x) = const``."""
    (a_lo, a_hi), (l_lo, l_hi) = TRAVERTINE_WAVES
    amp = rng.uniform(a_lo, a_hi, 3)
    k = 2 * math.pi / rng.uniform(l_lo, l_hi, 3)
    phase = rng.uniform(0, 2 * math.pi, 3)
    return lambda x: (amp * np.sin(np.multiply.outer(x, k) + phase)).sum(axis=-1)


def _travertine(p: RockParams, bounds: Bounds, rng: np.random.Generator) -> Shapes:
    x0, y0, x1, y1 = bounds
    wave = _bedding(rng)
    reach = 3 * TRAVERTINE_WAVES[0][1]
    v = np.arange(y0 - reach, y1 + reach + GRID_MM, GRID_MM)
    x = np.arange(x0, x1 + GRID_MM, GRID_MM)
    layers = ndimage.gaussian_filter(
        rng.standard_normal((v.size, x.size)), (TRAVERTINE_LAYER_MM[0] / GRID_MM, TRAVERTINE_LAYER_MM[1] / GRID_MM), mode="wrap"
    )
    layers /= layers.std()
    floor, start, full = TRAVERTINE_DENSITY
    t = np.clip((layers - start) / (full - start), 0.0, 1.0)
    density = floor + (1 - floor) * t * t * (3 - 2 * t)
    n = round((x1 - x0) * (y1 - y0) / TRAVERTINE_CANDIDATES_MM2)
    cx, cy = rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)
    row = np.clip(np.rint((cy + wave(cx) - v[0]) / GRID_MM).astype(int), 0, v.size - 1)
    col = np.clip(np.rint((cx - x0) / GRID_MM).astype(int), 0, x.size - 1)
    keep = rng.random(n) < density[row, col]
    cx, cy = cx[keep], cy[keep]
    lo, hi = TRAVERTINE_LENGTH
    length = p.scale_mm * (lo + (hi - lo) * rng.random(cx.size) ** 2)
    least = p.band_mm + 2 * MARGIN_MM
    height = np.clip(length / rng.uniform(*TRAVERTINE_ASPECT, cx.size), least, max(least, TRAVERTINE_HEIGHT * p.scale_mm))
    s = np.linspace(-1, 1, TRAVERTINE_POINTS)
    shapes: list[BaseGeometry] = []
    for px, py, ln, h in zip(cx, cy, length, height, strict=True):
        xs = px + s * ln / 2
        mid = py + wave(np.array([px]))[0] - wave(xs)
        q_top, q_bottom = rng.uniform(1.5, 4.0, 2)
        split = rng.uniform(0.3, 0.7)
        ripple = 1 + TRAVERTINE_RIPPLE * np.sin(np.outer(rng.uniform(4, 12, 2), s) + rng.uniform(0, 2 * math.pi, (2, 1)))
        top = mid - split * h * (1 - np.abs(s) ** q_top) ** 0.6 * ripple[0]
        bottom = mid + (1 - split) * h * (1 - np.abs(s) ** q_bottom) ** 0.6 * ripple[1]
        pore = ShapelyPolygon(np.r_[np.column_stack([xs, top]), np.column_stack([xs, bottom])[::-1]])
        shapes.append(pore if pore.is_valid else pore.buffer(0))
    return shapes, len(shapes)


class _Hash:
    """Spatial hash of vein centreline points ``(x, y, half width, branch, index)``."""

    def __init__(self, cell: float) -> None:
        self.cell = cell
        self.cells: dict[tuple[int, int], list[tuple[float, float, float, int, int]]] = {}

    def add(self, x: float, y: float, w: float, branch: int, index: int) -> None:
        key = (math.floor(x / self.cell), math.floor(y / self.cell))
        self.cells.setdefault(key, []).append((x, y, w, branch, index))

    def near(self, x: float, y: float) -> list[tuple[float, float, float, int, int]]:
        i, j = math.floor(x / self.cell), math.floor(y / self.cell)
        return [q for di in (-1, 0, 1) for dj in (-1, 0, 1) for q in self.cells.get((i + di, j + dj), ())]


@dataclass
class _Branch:
    points: list[tuple[float, float]]  # centreline, MARBLE_STEP_MM apart
    widths: list[float]  # vein width at every point
    depth: int  # 0 main vein, 1 branch, 2 splinter, 3 twig
    root: int  # main vein the branch grows from


@dataclass
class _Sprout:
    start: np.ndarray  # first centreline point (the fork point on the parent)
    angle: float  # initial direction (rad)
    course: float  # direction the walk is pulled back to (rad)
    depth: int
    parent: int  # index of the parent branch, -1 for main veins
    root: int


def _collides(grid: _Hash, pos: np.ndarray, w: float, p: RockParams, bid: int, idx: int, sprout: _Sprout, base: float) -> bool:
    """Whether a vein point of width ``w`` at ``pos`` comes closer than ``line_mm`` to another vein.

    Exempt are the branch's own recent points (two hash cells of path length) and, close to the fork,
    its parent: that is where it grows from. Everything else stops the branch, so vein systems stay trees.
    """
    x, y = float(pos[0]), float(pos[1])
    fork_sin = math.sin(math.radians(MARBLE_FORK_DEG[0]))
    near_fork = sprout.parent >= 0 and math.hypot(x - sprout.start[0], y - sprout.start[1]) < (2 * base + p.line_mm) / fork_sin
    recent = 2 * grid.cell / MARBLE_STEP_MM
    for qx, qy, qw, qb, qi in grid.near(x, y):
        if (qb == sprout.parent and near_fork) or (qb == bid and idx - qi <= recent):
            continue
        if math.hypot(x - qx, y - qy) < w / 2 + qw + p.line_mm + MARGIN_MM:
            return True
    return False


def _veins(p: RockParams, bounds: Bounds, rng: np.random.Generator) -> list[_Branch]:
    """Crack-like vein trees: meandering random walks that fork and stop short of other veins."""
    x0, y0, x1, y1 = bounds
    w_max = max(MARBLE_WIDTH) * p.band_mm * (1 + MARBLE_SWELL) / 2
    grid = _Hash(2 * w_max + p.line_mm + MARGIN_MM)
    lo, hi = math.radians(MARBLE_ANGLE_DEG[0]), math.radians(MARBLE_ANGLE_DEG[1])
    course = rng.uniform(lo, hi) * rng.choice([-1, 1])
    d, n = np.array([math.cos(course), math.sin(course)]), np.array([-math.sin(course), math.cos(course)])
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) - centre
    span_n, span_d = np.abs(corners @ n).max(), np.abs(corners @ d).max()
    mains = max(MARBLE_MAINS, round(2 * span_n / MARBLE_VEINS_MM))
    # Veins through the far corners would only clip them; keep the main veins on the central 80 %.
    offsets = ((np.arange(mains) + 0.5 + rng.uniform(-0.3, 0.3, mains)) / mains * 2 - 1) * 0.8 * span_n
    queue = [_Sprout(centre + n * o - d * (span_d + 2 * w_max), course, course, 0, -1, root) for root, o in enumerate(offsets)]
    branches: list[_Branch] = []
    while queue:
        sprout = queue.pop(0)
        bid, depth = len(branches), sprout.depth
        base = MARBLE_WIDTH[depth] * p.band_mm
        if depth == 0:
            limit = 2 * span_d + 4 * w_max
            swell = 1 + MARBLE_SWELL * _noise((round(limit / MARBLE_STEP_MM) + 2,), 8.0, rng)
        else:
            limit = p.scale_mm * rng.uniform(*MARBLE_LENGTH[depth - 1])
            swell = np.ones(round(limit / MARBLE_STEP_MM) + 2)
        fork_mm = MARBLE_FORK_MM[min(depth, len(MARBLE_FORK_MM) - 1)]
        pos, angle = sprout.start.astype(float), sprout.angle
        branch = _Branch([], [], depth, sprout.root)
        for idx in range(round(limit / MARBLE_STEP_MM)):
            w = max(base * swell[idx], p.band_mm)
            inside = x0 - w <= pos[0] <= x1 + w and y0 - w <= pos[1] <= y1 + w
            if not inside and (depth > 0 or branch.points):
                break
            if not inside:  # a main vein still approaching the sheet from its start outside
                angle += rng.normal(0, MARBLE_WANDER) + MARBLE_PULL * (sprout.course - angle)
                pos = pos + MARBLE_STEP_MM * np.array([math.cos(angle), math.sin(angle)])
                continue
            if _collides(grid, pos, w, p, bid, idx, sprout, base):
                if depth or not branch.points:
                    break
                # Main veins swerve around an obstacle instead of stopping, so they cross the whole sheet.
                last = np.array(branch.points[-1])
                for turn in MARBLE_SWERVE * rng.choice([-1, 1]):
                    step = MARBLE_STEP_MM * np.array([math.cos(angle + turn), math.sin(angle + turn)])
                    if not _collides(grid, last + step, w, p, bid, idx, sprout, base):
                        angle, pos = angle + turn, last + step
                        break
                else:
                    break
            branch.points.append((float(pos[0]), float(pos[1])))
            branch.widths.append(w)
            grid.add(float(pos[0]), float(pos[1]), w / 2, bid, idx)
            if depth < 3 and rng.random() < MARBLE_STEP_MM / fork_mm:
                turn = math.radians(rng.uniform(*MARBLE_FORK_DEG)) * rng.choice([-1, 1])
                pull = angle + turn * 0.6 if depth else course + turn * 0.4
                queue.append(_Sprout(pos.copy(), angle + turn, pull, depth + 1, bid, sprout.root))
            if rng.random() < MARBLE_KINK[0]:
                angle += rng.normal(0, MARBLE_KINK[1])
            angle += rng.normal(0, MARBLE_WANDER) + MARBLE_PULL * (sprout.course - angle)
            pos = pos + MARBLE_STEP_MM * np.array([math.cos(angle), math.sin(angle)])
        branches.append(branch)
    return [b for b in branches if len(b.points) >= 2]


def _vein_shapes(branches: list[_Branch], p: RockParams, rng: np.random.Generator) -> list[BaseGeometry]:
    """Dashed vein trees: each tree's union of buffered centrelines minus bridge bars across every branch."""
    w_max = max(max(b.widths) for b in branches)
    trees: dict[int, list[BaseGeometry]] = {}
    bars: dict[int, list[BaseGeometry]] = {}
    bridge = p.line_mm + BRIDGE_EXTRA_MM
    for b in branches:
        pts = np.array(b.points)
        chunk = max(1, round(MARBLE_CHUNK_MM / MARBLE_STEP_MM))
        for i in range(0, len(pts) - 1, chunk):
            seg = pts[i : i + chunk + 1]
            if len(seg) >= 2:
                trees.setdefault(b.root, []).append(LineString(seg).buffer(float(np.mean(b.widths[i : i + chunk + 1])) / 2))
        line = LineString(pts)
        s = rng.uniform(*MARBLE_DASH) * p.scale_mm * rng.uniform(0.2, 1.0)
        while s + bridge < line.length:
            piece = substring(line, s, s + bridge)
            if piece.length > 0:
                a, c = np.array(piece.coords[0]), np.array(piece.coords[-1])
                t = (c - a) / max(np.hypot(*(c - a)), 1e-9)
                nrm = np.array([-t[1], t[0]]) * (w_max + 2 * MARGIN_MM)
                bars.setdefault(b.root, []).append(ShapelyPolygon([a - nrm, c - nrm, c + nrm, a + nrm]))
            s += bridge + rng.uniform(*MARBLE_DASH) * p.scale_mm
    shapes: list[BaseGeometry] = []
    for root, parts in trees.items():
        # Fill the acute crotches of the forks: a black wedge there would be thinner than min_feature.
        crotch = p.min_feature_mm / 2 + MARGIN_MM
        white = shapely.union_all(parts).buffer(crotch).buffer(-crotch)
        if root in bars:
            white = white.difference(shapely.union_all(bars[root]))
        shapes.extend(getattr(white, "geoms", [white]))
    return shapes


def _marble(p: RockParams, bounds: Bounds, rng: np.random.Generator) -> Shapes:
    branches = _veins(p, bounds, rng)
    return _vein_shapes(branches, p, rng), len({b.root for b in branches})


def _augen(bounds: Bounds, p: RockParams, rng: np.random.Generator) -> list[tuple[float, float, float, float]]:
    """``(cx, cy, a, b)`` of augen ellipses whose deflection reaches do not overlap much."""
    x0, y0, x1, y1 = bounds
    count = max(1, round((x1 - x0) * (y1 - y0) / GNEISS_AUGEN_MM2))
    placed: list[tuple[float, float, float, float]] = []
    for _ in range(count * 200):
        if len(placed) == count:
            break
        a = p.scale_mm * rng.uniform(*GNEISS_AUGEN)
        b = a * rng.uniform(*GNEISS_AUGEN_ASPECT)
        if x1 - x0 <= 2 * a or y1 - y0 <= 4 * b:
            continue
        cx, cy = rng.uniform(x0 + a, x1 - a), rng.uniform(y0 + 2 * b, y1 - 2 * b)
        if all(math.hypot((cx - qx) / (a + qa), (cy - qy) / (2 * (b + qb))) >= 1 for qx, qy, qa, qb in placed):
            placed.append((cx, cy, a, b))
    return placed


def _eye(cx: float, cy: float, a: float, b: float, tilt: float, shear: float) -> ShapelyPolygon:
    """Lens-shaped augen hole with pointed, slightly sheared (sigma-clast) tips."""
    u = np.linspace(-1, 1, 41)
    half = b * GNEISS_EYE * (1 - u * u)
    lift = shear * b * GNEISS_EYE * u**3
    upper = np.column_stack([u * a * GNEISS_EYE, lift - half])
    lower = np.column_stack([u * a * GNEISS_EYE, lift + half])[::-1][1:-1]
    eye = ShapelyPolygon(np.r_[upper, lower])
    return affinity.translate(affinity.rotate(eye, tilt, origin=(0, 0), use_radians=True), cx, cy)


def _gneiss_levels(lo: float, hi: float, slope: float, p: RockParams, rng: np.random.Generator) -> list[tuple[float, float]]:
    """``(level, band width)`` pairs; neighbouring level lines are >= their half widths + ``line_mm`` apart."""
    levels: list[tuple[float, float]] = []
    width = rng.choice(GNEISS_WIDTHS) * p.band_mm
    z = lo + rng.uniform(0, 1) * slope * (width + p.line_mm)
    while z < hi:
        levels.append((z, width))
        nxt = rng.choice(GNEISS_WIDTHS) * p.band_mm
        z += slope * ((width + nxt) / 2 + p.line_mm + MARGIN_MM + rng.choice(GNEISS_GAPS_MM))
        width = nxt
    return levels


def _dashes(line: LineString, closed: bool, dash_mm: float, bridge_mm: float, min_mm: float) -> list[LineString]:
    """Split ``line`` into dashes close to ``dash_mm`` separated by ``bridge_mm`` (closed loops get as many bridges as dashes)."""
    length = line.length
    period = dash_mm + bridge_mm
    if closed:
        n = max(1, round(length / period))
        dash = length / n - bridge_mm
    else:
        n = max(1, round((length + bridge_mm) / period))
        dash = (length - (n - 1) * bridge_mm) / n
    if dash < min_mm:
        return []
    step = dash + bridge_mm
    return [substring(line, i * step, i * step + dash) for i in range(n)]


def _gneiss(p: RockParams, bounds: Bounds, rng: np.random.Generator) -> Shapes:
    x, y = _grid(bounds)
    X, Y = np.meshgrid(x, y)
    z = Y.copy()
    for a_lo, a_hi, l_lo, l_hi in GNEISS_FOLDS:
        amp = rng.uniform(a_lo, a_hi)
        k = 2 * math.pi / rng.uniform(l_lo, l_hi)
        drift = 2 * math.pi / GNEISS_FOLD_DRIFT_MM * rng.uniform(-1, 1)
        z += amp * np.sin(k * X + drift * Y + rng.uniform(0, 2 * math.pi))
    gy, gx = np.gradient(z, y, x)
    augen = _augen(bounds, p, rng)
    eyes: list[ShapelyPolygon] = []
    for cx, cy, a, b in augen:
        gcx, gcy = (float(_sample(g, bounds, np.array([cx]), np.array([cy]))[0]) for g in (gx, gy))
        g = math.hypot(gcx, gcy)
        tilt = math.atan2(gcx, -gcy)  # along the bands: perpendicular to the gradient
        c, s = math.cos(tilt), math.sin(tilt)
        along = ((X - cx) * c + (Y - cy) * s) * (b / a)
        across = (Y - cy) * c - (X - cx) * s
        r = np.maximum(np.hypot(along, across), 1e-9)
        t = np.clip((r - b) / ((GNEISS_REACH - 1) * b), 0.0, 1.0)
        window = 1 - t * t * (3 - 2 * t)
        z -= g * np.where(r < b, across, across * (b / r) * window)
        eyes.append(_eye(cx, cy, a, b, tilt, rng.uniform(-GNEISS_SHEAR, GNEISS_SHEAR)))
    slope = float(np.percentile(np.hypot(*np.gradient(z, y, x)), GNEISS_SLOPE_PERCENTILE))
    levels = _gneiss_levels(float(z.min()), float(z.max()), slope, p, rng)
    generator = contour_generator(x, y, z, line_type=LineType.Separate)
    bridge = p.line_mm + BRIDGE_EXTRA_MM
    bands: list[BaseGeometry] = []
    for level, width in levels:
        for points in generator.lines(float(level)):
            if len(points) < 2:
                continue
            closed = len(points) > 2 and bool(np.array_equal(points[0], points[-1]))
            dash_mm = p.scale_mm * rng.uniform(*GNEISS_DASH)
            bands += [dash.buffer(width / 2, cap_style="flat") for dash in _dashes(LineString(points), closed, dash_mm, bridge, width)]
    return _trimmed([*eyes, *bands], p.line_mm + MARGIN_MM), len(eyes)


def _trimmed(shapes: list[BaseGeometry], gap: float) -> list[BaseGeometry]:
    """``shapes`` in order, each minus everything within ``gap`` of the ones before it (empty ones dropped)."""
    kept: list[BaseGeometry] = []
    grown: list[BaseGeometry] = []
    boxes = np.empty((0, 4))
    for shape in shapes:
        x0, y0, x1, y1 = shape.bounds
        near = np.flatnonzero((boxes[:, 0] < x1) & (boxes[:, 2] > x0) & (boxes[:, 1] < y1) & (boxes[:, 3] > y0))
        if near.size:
            shape = shape.difference(shapely.union_all([grown[j] for j in near]))
        if shape.is_empty:
            continue
        kept.append(shape)
        grown.append(shape.buffer(gap, quad_segs=QUAD_SEGS))
        boxes = np.vstack([boxes, grown[-1].bounds])
    return kept


def _vesicular(p: RockParams, bounds: Bounds, rng: np.random.Generator) -> Shapes:
    x0, y0, x1, y1 = bounds
    x, y = _grid(bounds)
    course = rng.uniform(-math.pi / 2, math.pi / 2)
    theta = course + VESICLE_TURN * _noise((y.size, x.size), VESICLE_FLOW_MM / GRID_MM, rng)
    zone = _noise((y.size, x.size), VESICLE_ZONE_MM / GRID_MM, rng)
    zone = (zone - zone.min()) / max(float(zone.max() - zone.min()), 1e-9)
    ty, tx = np.gradient(theta, y, x)
    curvature = np.cos(theta) * tx + np.sin(theta) * ty  # turning rate along the flow (rad / mm)
    n = round((x1 - x0) * (y1 - y0) / VESICLE_CANDIDATES_MM2)
    cx, cy = rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)
    floor, power = VESICLE_DENSITY
    dens = _sample(zone, bounds, cx, cy)
    keep = rng.random(n) < floor + (1 - floor) * dens**power
    cx, cy, dens = cx[keep], cy[keep], dens[keep]
    lo, hi = VESICLE_LENGTH
    length = p.scale_mm * (lo + (hi - lo) * rng.random(cx.size) ** VESICLE_SIZE_POWER) * (0.45 + 0.55 * dens)
    width = np.maximum(length / rng.uniform(*VESICLE_ELONGATION, cx.size), p.band_mm + 2 * MARGIN_MM)
    length = np.maximum(length, width)
    angle = _sample(theta, bounds, cx, cy)
    bend = _sample(curvature, bounds, cx, cy)
    t = np.linspace(0, 2 * math.pi, VESICLE_POINTS, endpoint=False)
    shapes: list[BaseGeometry] = []
    for px, py, ln, wd, ang, k in zip(cx, cy, length, width, angle, bend, strict=True):
        u = ln / 2 * np.cos(t)
        taper = 1 - 0.25 * rng.uniform(-1, 1) * np.cos(t)  # egg-shaped: one end blunter
        v = wd / 2 * np.sin(t) * taper + k / 2 * u * u
        c, s = math.cos(ang), math.sin(ang)
        bubble = ShapelyPolygon(np.column_stack([px + u * c - v * s, py + u * s + v * c]))
        shapes.append(bubble if bubble.is_valid else bubble.buffer(0))
    return shapes, len(shapes)


KINDS: dict[str, Callable[[RockParams, Bounds, np.random.Generator], Shapes]] = {
    "breccia": _breccia,
    "travertine": _travertine,
    "marble": _marble,
    "gneiss": _gneiss,
    "vesicular": _vesicular,
}


def _unwrapped(holes: list[ShapelyPolygon], min_feature_mm: float) -> list[int]:
    """Indices of holes that do not enclose black behind a neck thinner than ``min_feature_mm``.

    Dilating such a hole by ``min_feature_mm / 2`` closes the neck and traps the black as an interior ring.
    """
    if not holes:
        return []
    dilated = shapely.buffer(np.array(holes, dtype=object), min_feature_mm / 2, quad_segs=16)
    return [
        i
        for i, d in enumerate(dilated)
        if all(ShapelyPolygon(ring).area <= PENINSULA_AREA_FLOOR_MM2 for ring in d.interiors)
    ]


def generate(params: RockParams) -> Pattern:
    """Build the rock pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    shapes, bodies = KINDS[p.kind](p, bounds, np.random.default_rng(p.seed))
    clipped = [c for c in (s.intersection(inner) for s in shapes if not s.is_empty) if not c.is_empty]
    # Colliding candidates (pores, bubbles) keep the larger one; constructed gaps are >= line_mm already.
    candidates = [clipped[i] for i in separated(clipped, p.line_mm)]
    cut = open_holes(candidates, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    polys = [ShapelyPolygon(c) for c in cut]
    keep = set(notch_free(polys, p.min_feature_mm)) & set(_unwrapped(polys, p.min_feature_mm))
    cut = [c for i, c in enumerate(cut) if i in keep]
    holes: list[Polygon] = [cut[i] for i in separated([ShapelyPolygon(c) for c in cut], p.min_feature_mm)]
    meta: dict[str, object] = {
        "kind": p.kind,
        "scale_mm": round(p.scale_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "band_mm": round(p.band_mm, 4),
        "seed": p.seed,
        "bodies": bodies,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "rock", meta)
