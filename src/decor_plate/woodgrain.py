"""Wood grain: the growth-ring lines of a cut log as dashed white bands on black.

A tree adds one growth ring per year, so wood is a stack of nested shells; any cut through the
log shows those shells as lines, distorted wherever the tree grew unevenly.  Procedural wood
textures model exactly that: a smooth "ring distance" field whose level sets are the grain,
wobbled by noise and deflected around knots (https://arxiv.org/abs/1511.04224, Liu et al.,
"Procedural wood textures"; https://kindatechnical.com/computer-graphics/lesson-42-noise-functions.html).
``cut`` picks the face of the log:

* ``plank``: a flat board along the trunk, long nearly parallel grain lines with slow waves;
* ``knots``: the same board with a few branch knots; the grain flows around each knot like a
  stream around a stone and the knot shows its own rings
  (https://www.woodreview.com.au/how-to/wood-reading-the-grain);
* ``endgrain``: the log sawn across, concentric growth rings around an off-centre pith, split
  by radial drying checks that run from the bark towards the pith
  (https://eri.nau.edu/wp-content/uploads/2021/12/Air-Drying-of-Lumber.pdf, "End checks");
* ``burl``: a burl's swirling grain, many small rings ("eyes") twisted by local vortices
  (https://canadianwoodworking.com/techniques_and_tips/beauty-of-burls);
* ``knotty``: nearly straight, calm grain flowing around many small eye-shaped knots, each an
  elliptical pupil hole between an upper and a lower lid arc that stay open at both corners.

The field is measured in mm across the grain.  A knot of across-grain radius ``b`` adds the
perturbation ``-Y b / r`` outside its (stretched) circle, making the field ``Y (1 - b / r)``:
zero on the knot outline, and its gradient ``sin t r^ + cos t (1 - b / r) t^`` never exceeds 1,
so the knot deflects the grain without crowding it.  Inside the knot the field is ``±(b - r)``:
concentric rings.

Why the contest rules hold (as in the topographic pattern):

* spacing: the bilinear interpolant of the sampled field has Lipschitz constant ``L`` (max over
  grid cells of the hypot of the larger parallel edge slopes), so levels ``interval = L * spacing``
  apart lie >= ``spacing`` apart, leaving >= spacing - band >= min_feature of black between bands;
* gap width: every dash is clipped to the inner rectangle and opened with a disk of radius
  >= min_gap / 2; the end-grain checks and pith are at least ``band`` wide before the opening;
* feature width: ring bands are cut back to ``min_feature`` from checks and pith; holes wrapping
  too-thin black are dropped by a closing test, and of two holes closer than min_feature only the
  larger one is kept;
* connectivity: closed rings are broken by black bridges, holes are disjoint, simply connected and
  inside the inner rectangle, so the material is one region together with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from contourpy import LineType, contour_generator
from scipy import ndimage
from shapely import affinity, unary_union
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring

from decor_plate.geometry import (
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

GRID_MM = 0.5
"""Field sampling step."""

PLANK_TILT = 0.08
"""Largest angle (rad) between the grain and the sheet's horizontal."""

PLANK_WAVE_MM = 5.0
"""Amplitude of the long, slow waves of the grain."""

PLANK_WAVE_SIGMA_MM = (14.0, 50.0)
"""Smoothing (across, along the grain) of the slow waves."""

PLANK_RIPPLE_MM = 0.8
"""Amplitude of the short ripples of the grain."""

PLANK_RIPPLE_SIGMA_MM = (4.0, 16.0)
"""Smoothing (across, along the grain) of the ripples."""

KNOT_AREA_MM2 = 15000.0
"""One knot per this much inner area (at least one)."""

KNOT_RADIUS_MM = (9.0, 16.0)
"""Range of the knot radius across the grain."""

KNOT_ELONGATION = (1.3, 1.9)
"""Range of the knot's along-grain to across-grain radius ratio."""

KNOT_CLEARANCE = 1.6
"""Knot centres are more than this times the sum of their along-grain radii apart."""

KNOT_ATTEMPTS = 500
"""Random placements tried before settling for fewer knots."""

KNOTTY_AREA_MM2 = 2200.0
"""Knotty cut: one eye knot per this much inner area (at least one)."""

KNOTTY_RADIUS_MM = (4.0, 6.5)
"""Knotty cut: range of the knot radius across the grain."""

KNOTTY_ELONGATION = (1.6, 2.4)
"""Knotty cut: range of the knot's along-grain to across-grain radius ratio."""

KNOTTY_ATTEMPTS = 2000
"""Knotty cut: random placements tried before settling for fewer knots."""

KNOTTY_REACH = 8.0
"""Knotty cut: the knot's deflection of the grain fades to zero at this many radii."""

KNOTTY_PUPIL = 0.3
"""Knotty cut: pupil radii as a fraction of the knot radii."""

KNOTTY_WAVE_MM = 1.5
"""Knotty cut: slow-wave amplitude, calmer than ``PLANK_WAVE_MM``."""

KNOTTY_LID_MARGIN_MM = 0.1
"""Knotty cut: extra opening between the two lid arcs at the eye corners."""

LID_POINTS = 33
"""Points sampled along one eye lid arc."""

EYE_QUAD_SEGS = 16
"""Quarter-circle segments of the eye pupil outline."""

PITH_OFFSET = 0.25
"""Largest pith offset from the centre, as a fraction of the inner width/height."""

RING_LOBES = 4
"""Harmonics of the angular ring distortion (an off-round trunk)."""

RING_ECCENTRICITY = 0.07
"""Amplitude of the first harmonic of the ring distortion; harmonic ``k`` has ``1 / k`` of it."""

RING_NOISE_MM = 2.0
"""Amplitude of the noise wobbling the growth rings."""

RING_NOISE_SIGMA_MM = 12.0
"""Smoothing of the ring noise."""

CHECKS = (3, 5)
"""Inclusive range of the number of radial drying checks."""

CHECK_JITTER = 0.3
"""Angular jitter of the checks, as a fraction of their even angular spacing."""

CHECK_START = (0.2, 0.5)
"""Range of where a check ends towards the pith, as a fraction of the pith-to-farthest-corner distance."""

CHECK_MOUTH_BANDS = 2.5
"""Check width at the farthest corner distance, in bands; it narrows to one band at its tip."""

PITH_BANDS = 1.0
"""Pith disk radius in bands."""

KEEP_OUT_MARGIN_MM = 0.05
"""Extra clearance between ring bands and the end-grain checks and pith."""

BURL_EYE_CELL_MM = 25.0
"""The burl has one eye jittered inside each cell of a grid about this size."""

BURL_EYE_HEIGHT_MM = 40.0
"""Eye cone heights are uniform in [0, this]; taller eyes grow more rings."""

BURL_SWIRL_AREA_MM2 = 8000.0
"""One swirl per this much inner area (at least one)."""

BURL_SWIRL_SIGMA_MM = 25.0
"""Gaussian radius of a swirl."""

BURL_TWIST = 0.8
"""Largest rotation (rad) at a swirl centre."""

BURL_SOFTNESS_MM = 5.0
"""Temperature of the log-sum-exp smooth maximum of the eye cones; rounds the creases where rings meet."""

GOLDEN = (math.sqrt(5) - 1) / 2
"""Dash phase step between consecutive open grain lines, so bridges never line up."""

Cut = Literal["plank", "knots", "endgrain", "burl", "knotty"]


@dataclass(frozen=True)
class WoodgrainParams:
    cut: Cut = "plank"  # plank (long grain) | knots (grain around knots) | endgrain (rings and checks) | burl (swirls) | knotty (many small eye knots)
    spacing_mm: float = 4.0  # minimum distance between neighbouring grain-line centrelines
    band_mm: float = 1.8  # white grain band width
    dash_mm: float = 60.0  # length of each white dash along a grain line
    bridge_mm: float = 2.0  # black bridge between dashes
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise such as 1.8 + 1.5 = 3.3000000000000003."""
    return math.ceil(round(value * 10, 9)) / 10


def _validate(p: WoodgrainParams) -> None:
    min_band = 2 * fillet_radius(0.0, p.min_gap_mm)
    if p.band_mm < min_band:
        raise ValueError(
            f"band_mm {p.band_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm plus arc margin;"
            f" use band_mm >= {_round_up(min_band):g}"
        )
    if p.spacing_mm < p.band_mm + p.min_feature_mm:
        raise ValueError(
            f"spacing_mm {p.spacing_mm:g} leaves less than min_feature {p.min_feature_mm:g} mm of black between"
            f" {p.band_mm:g} mm bands; use spacing_mm >= {_round_up(p.band_mm + p.min_feature_mm):g}"
        )
    if p.bridge_mm < p.min_feature_mm:
        raise ValueError(f"bridge_mm {p.bridge_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm")
    if p.dash_mm < p.band_mm:
        raise ValueError(f"dash_mm {p.dash_mm:g} is shorter than the band; use dash_mm >= {p.band_mm:g}")


def _noise(shape: tuple[int, ...], sigma_mm: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """Smooth periodic noise of unit peak magnitude; ``sigma_mm`` is (along y, along x)."""
    z = ndimage.gaussian_filter(rng.standard_normal(shape), (sigma_mm[0] / GRID_MM, sigma_mm[1] / GRID_MM), mode="wrap")
    return z / np.abs(z).max()


def _plank(
    X: np.ndarray, Y: np.ndarray, tilt: float, rng: np.random.Generator, wave_mm: float = PLANK_WAVE_MM
) -> np.ndarray:
    """Distance across a slightly tilted grain, wobbled by slow waves and short ripples."""
    across = Y * math.cos(tilt) - X * math.sin(tilt)
    waves = wave_mm * _noise(X.shape, PLANK_WAVE_SIGMA_MM, rng)
    return across + waves + PLANK_RIPPLE_MM * _noise(X.shape, PLANK_RIPPLE_SIGMA_MM, rng)


def _knot_sites(
    bounds: tuple[float, float, float, float],
    rng: np.random.Generator,
    *,
    area_mm2: float = KNOT_AREA_MM2,
    radius_mm: tuple[float, float] = KNOT_RADIUS_MM,
    elongation: tuple[float, float] = KNOT_ELONGATION,
    attempts: int = KNOT_ATTEMPTS,
) -> list[tuple[float, float, float, float]]:
    """Non-overlapping knots ``(cx, cy, along-grain radius, across-grain radius)`` inside ``bounds``."""
    x0, y0, x1, y1 = bounds
    count = max(1, round((x1 - x0) * (y1 - y0) / area_mm2))
    knots: list[tuple[float, float, float, float]] = []
    for _ in range(attempts):
        if len(knots) == count:
            break
        b = rng.uniform(*radius_mm)
        a = b * rng.uniform(*elongation)
        if x1 - x0 <= 2 * a or y1 - y0 <= 2 * b:
            continue
        cx, cy = rng.uniform(x0 + a, x1 - a), rng.uniform(y0 + b, y1 - b)
        if all(math.hypot(cx - kx, cy - ky) > KNOT_CLEARANCE * (a + ka) for kx, ky, ka, _ in knots):
            knots.append((cx, cy, a, b))
    return knots


def _knots(
    X: np.ndarray, Y: np.ndarray, tilt: float, bounds: tuple[float, float, float, float], rng: np.random.Generator
) -> np.ndarray:
    """Sum of knot perturbations of the across-grain distance: grain flowing around, rings inside."""
    c, s = math.cos(tilt), math.sin(tilt)
    z = np.zeros_like(X)
    for cx, cy, a, b in _knot_sites(bounds, rng):
        along = ((X - cx) * c + (Y - cy) * s) * (b / a)
        across = (Y - cy) * c - (X - cx) * s
        r = np.maximum(np.hypot(along, across), 1e-9)
        rings = rng.choice((-1.0, 1.0)) * (b - r) - across
        z += np.where(r < b, rings, -across * b / r)
    return z


def _lid(cx: float, cy: float, a: float, b: float, tilt: float, sign: int, p: WoodgrainParams) -> ShapelyPolygon:
    """One eye lid: a band along the upper (``sign`` 1) or lower (-1) half of the knot ellipse.

    The arc stops short of the ellipse's ends so the two lids leave a bridge-wide opening of
    material at both eye corners.
    """
    t0 = math.asin(min(1.0, (p.bridge_mm + p.band_mm + KNOTTY_LID_MARGIN_MM) / (2 * b)))
    theta = np.linspace(t0, math.pi - t0, LID_POINTS)
    c, s = math.cos(tilt), math.sin(tilt)
    along, across = a * np.cos(theta), sign * b * np.sin(theta)
    points = np.column_stack([cx + along * c - across * s, cy + along * s + across * c])
    return LineString(points).buffer(p.band_mm / 2, cap_style="flat")


def _knotty(
    X: np.ndarray,
    Y: np.ndarray,
    tilt: float,
    bounds: tuple[float, float, float, float],
    p: WoodgrainParams,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[ShapelyPolygon]]:
    """Grain deflection around many small eye knots, and the eyes (pupil, upper lid, lower lid per knot).

    Unlike ``_knots``, each deflection is windowed by a smoothstep that fades to zero at
    ``KNOTTY_REACH`` radii, so far knots do not add up, and the field is flat inside the knot:
    the eye holds only its pupil and lids, no rings.
    """
    c, s = math.cos(tilt), math.sin(tilt)
    z = np.zeros_like(X)
    eyes: list[ShapelyPolygon] = []
    sites = _knot_sites(
        bounds,
        rng,
        area_mm2=KNOTTY_AREA_MM2,
        radius_mm=KNOTTY_RADIUS_MM,
        elongation=KNOTTY_ELONGATION,
        attempts=KNOTTY_ATTEMPTS,
    )
    for cx, cy, a, b in sites:
        along = ((X - cx) * c + (Y - cy) * s) * (b / a)
        across = (Y - cy) * c - (X - cx) * s
        r = np.maximum(np.hypot(along, across), 1e-9)
        t = np.clip((r - b) / ((KNOTTY_REACH - 1) * b), 0.0, 1.0)
        window = 1 - t * t * (3 - 2 * t)
        z += np.where(r < b, -across, -across * (b / r) * window)
        pupil = Point(cx, cy).buffer(1.0, quad_segs=EYE_QUAD_SEGS)
        pupil = affinity.rotate(affinity.scale(pupil, KNOTTY_PUPIL * a, KNOTTY_PUPIL * b), math.degrees(tilt))
        eyes += [pupil, _lid(cx, cy, a, b, tilt, 1, p), _lid(cx, cy, a, b, tilt, -1, p)]
    return z, eyes


def _pith(bounds: tuple[float, float, float, float], rng: np.random.Generator) -> tuple[float, float]:
    x0, y0, x1, y1 = bounds
    dx, dy = rng.uniform(-PITH_OFFSET, PITH_OFFSET, 2)
    return (x0 + x1) / 2 + dx * (x1 - x0), (y0 + y1) / 2 + dy * (y1 - y0)


def _rings(X: np.ndarray, Y: np.ndarray, pith: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """Distance from the pith, stretched by a few angular harmonics and wobbled by noise."""
    dx, dy = X - pith[0], Y - pith[1]
    theta = np.arctan2(dy, dx)
    k = np.arange(1, RING_LOBES + 1)
    phases = rng.uniform(0, 2 * math.pi, RING_LOBES)
    stretch = 1 + (RING_ECCENTRICITY / k * np.cos(k * theta[..., None] - phases)).sum(axis=-1)
    noise = RING_NOISE_MM * _noise(X.shape, (RING_NOISE_SIGMA_MM, RING_NOISE_SIGMA_MM), rng)
    return np.hypot(dx, dy) * stretch + noise


def _checks(
    pith: tuple[float, float], bounds: tuple[float, float, float, float], band_mm: float, rng: np.random.Generator
) -> list[ShapelyPolygon]:
    """Radial wedges from beyond the farthest corner towards the pith, one band wide at the tip."""
    x0, y0, x1, y1 = bounds
    reach = max(math.hypot(x - pith[0], y - pith[1]) for x in (x0, x1) for y in (y0, y1))
    count = int(rng.integers(CHECKS[0], CHECKS[1] + 1))
    start = rng.uniform(0, 2 * math.pi)
    jitter = rng.uniform(-CHECK_JITTER, CHECK_JITTER, count)
    checks: list[ShapelyPolygon] = []
    for i in range(count):
        angle = start + 2 * math.pi * (i + jitter[i]) / count
        ux, uy = math.cos(angle), math.sin(angle)
        tip, mouth = rng.uniform(*CHECK_START) * reach, reach
        corners = [
            (pith[0] + r * ux - side * w / 2 * uy, pith[1] + r * uy + side * w / 2 * ux)
            for r, w, side in ((tip, band_mm, 1), (mouth, CHECK_MOUTH_BANDS * band_mm, 1),
                               (mouth, CHECK_MOUTH_BANDS * band_mm, -1), (tip, band_mm, -1))
        ]
        checks.append(ShapelyPolygon(corners))
    return checks


def _swirled(
    X: np.ndarray, Y: np.ndarray, bounds: tuple[float, float, float, float], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Grid points rotated about a few random centres by angles fading as gaussians of the distance."""
    x0, y0, x1, y1 = bounds
    U, V = X.copy(), Y.copy()
    for _ in range(max(1, round((x1 - x0) * (y1 - y0) / BURL_SWIRL_AREA_MM2))):
        cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
        dx, dy = X - cx, Y - cy
        twist = rng.choice((-1.0, 1.0)) * rng.uniform(0.5, 1.0) * BURL_TWIST
        angle = twist * np.exp(-(dx**2 + dy**2) / (2 * BURL_SWIRL_SIGMA_MM**2))
        U += dx * np.cos(angle) - dy * np.sin(angle) - dx
        V += dx * np.sin(angle) + dy * np.cos(angle) - dy
    return U, V


def _burl(X: np.ndarray, Y: np.ndarray, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> np.ndarray:
    """Smooth upper envelope of unit-slope cones ("eyes") of random height, one per jittered grid cell, swirled.

    The log-sum-exp maximum has gradient a convex combination of the cones' unit gradients, so it
    stays 1-Lipschitz before the swirl while rounding the creases between neighbouring eyes.
    """
    x0, y0, x1, y1 = bounds
    U, V = _swirled(X, Y, bounds, rng)
    cols = max(1, round((x1 - x0) / BURL_EYE_CELL_MM))
    rows = max(1, round((y1 - y0) / BURL_EYE_CELL_MM))
    acc = np.full(X.shape, -np.inf)
    for row in range(rows):
        for col in range(cols):
            cx = x0 + (col + rng.uniform(0.2, 0.8)) * (x1 - x0) / cols
            cy = y0 + (row + rng.uniform(0.2, 0.8)) * (y1 - y0) / rows
            cone = rng.uniform(0, BURL_EYE_HEIGHT_MM) - np.hypot(U - cx, V - cy)
            acc = np.logaddexp(acc, cone / BURL_SOFTNESS_MM)
    return BURL_SOFTNESS_MM * acc


def _field(
    p: WoodgrainParams, X: np.ndarray, Y: np.ndarray, bounds: tuple[float, float, float, float]
) -> tuple[np.ndarray, list[ShapelyPolygon]]:
    """Grain field of the requested cut in mm, and the extra holes (pith, checks) the grain must avoid."""
    rng = np.random.default_rng(p.seed)
    match p.cut:
        case "plank":
            return _plank(X, Y, rng.uniform(-PLANK_TILT, PLANK_TILT), rng), []
        case "knots":
            tilt = rng.uniform(-PLANK_TILT, PLANK_TILT)
            return _plank(X, Y, tilt, rng) + _knots(X, Y, tilt, bounds, rng), []
        case "endgrain":
            pith = _pith(bounds, rng)
            core = Point(pith).buffer(PITH_BANDS * p.band_mm)
            return _rings(X, Y, pith, rng), [core, *_checks(pith, bounds, p.band_mm, rng)]
        case "burl":
            return _burl(X, Y, bounds, rng), []
        case "knotty":
            tilt = rng.uniform(-PLANK_TILT, PLANK_TILT)
            base = _plank(X, Y, tilt, rng, KNOTTY_WAVE_MM)
            z, eyes = _knotty(X, Y, tilt, bounds, p, rng)
            return base + z, eyes


def _max_slope(z: np.ndarray, dx: float, dy: float) -> float:
    """Lipschitz constant of the bilinear interpolant of ``z`` (per mm)."""
    slope_x = np.abs(np.diff(z, axis=1)) / dx
    slope_y = np.abs(np.diff(z, axis=0)) / dy
    cell_x = np.maximum(slope_x[:-1], slope_x[1:])
    cell_y = np.maximum(slope_y[:, :-1], slope_y[:, 1:])
    return float(np.hypot(cell_x, cell_y).max())


def _contours(x: np.ndarray, y: np.ndarray, z: np.ndarray, levels: np.ndarray) -> list[tuple[LineString, bool]]:
    """Contour lines in mm with a flag telling whether each one is a closed loop."""
    generator = contour_generator(x, y, z, line_type=LineType.Separate)
    lines: list[tuple[LineString, bool]] = []
    for level in levels:
        for points in generator.lines(float(level)):
            if len(points) >= 2:
                lines.append((LineString(points), len(points) > 2 and bool(np.array_equal(points[0], points[-1]))))
    return lines


def _dashes(line: LineString, closed: bool, phase: float, p: WoodgrainParams) -> list[LineString]:
    """Split ``line`` into dashes of ``dash_mm`` separated by ``bridge_mm``.

    A closed loop gets as many bridges as dashes, spread evenly.  An open line repeats the dash period
    from ``phase`` (a fraction of it) before its start; clipped end dashes shorter than a third of a
    dash (and the band) are dropped.
    """
    length = line.length
    period = p.dash_mm + p.bridge_mm
    if closed:
        n = max(1, round(length / period))
        dash = length / n - p.bridge_mm
        if dash < p.band_mm:
            return []
        step = dash + p.bridge_mm
        return [substring(line, i * step, i * step + dash) for i in range(n)]
    shortest = max(p.band_mm, p.dash_mm / 3)
    starts = period * (np.arange(math.ceil(length / period) + 1) - phase)
    spans = [(max(s, 0.0), min(s + p.dash_mm, length)) for s in starts.tolist()]
    return [substring(line, a, b) for a, b in spans if b - a >= shortest]


def _curls(band: BaseGeometry, min_feature_mm: float) -> bool:
    """Whether ``band`` wraps material through a mouth narrower than ``min_feature_mm``."""
    closed = band.buffer(min_feature_mm / 2)
    return any(len(part.interiors) for part in getattr(closed, "geoms", [closed]))


def generate(params: WoodgrainParams) -> Pattern:
    """Build the wood grain pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = bounds
    x = np.linspace(x0, x1, max(2, round((x1 - x0) / GRID_MM) + 1))
    y = np.linspace(y0, y1, max(2, round((y1 - y0) / GRID_MM) + 1))
    X, Y = np.meshgrid(x, y)
    z, extra = _field(p, X, Y, bounds)

    interval = _max_slope(z, x[1] - x[0], y[1] - y[0]) * p.spacing_mm
    levels = interval * np.arange(math.ceil(z.min() / interval), math.floor(z.max() / interval) + 1)
    lines = _contours(x, y, z, levels)
    dashes = [dash for i, (line, closed) in enumerate(lines) for dash in _dashes(line, closed, i * GOLDEN % 1, p)]

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    bands = [dash.buffer(p.band_mm / 2, cap_style="flat").intersection(inner) for dash in dashes]
    # A dash curling round a tight eye or swirl leaves its bridge too narrow on the inside of the
    # curve: the band then hugs a material tongue through a sub-minimum mouth. Drop such bands.
    bands = [band for band in bands if not _curls(band, p.min_feature_mm)]
    if extra:
        keep_out = unary_union(extra).buffer(p.min_feature_mm + KEEP_OUT_MARGIN_MM)
        bands = [band.difference(keep_out) for band in bands] + [shape.intersection(inner) for shape in extra]
    cut = open_holes(bands, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    shapes = [ShapelyPolygon(c) for c in cut]
    sound = notch_free(shapes, p.min_feature_mm)
    holes: list[Polygon] = [cut[sound[i]] for i in separated([shapes[i] for i in sound], p.min_feature_mm)]

    meta: dict[str, object] = {
        "interval": round(interval, 4),
        "levels": len(levels),
        "holes": len(holes),
        "cut": p.cut,
        "spacing_mm": p.spacing_mm,
        "band_mm": p.band_mm,
        "dash_mm": p.dash_mm,
        "bridge_mm": p.bridge_mm,
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "woodgrain", meta)
