"""Strange attractors as a stipple/halftone screen: white circular dots on a hexagonal lattice.

A two-dimensional chaotic map (or fractal-flame IFS) is iterated about a million times (a
thousand orbits advanced together with numpy); the visited points are binned into a density
histogram, as in Paul Bourke's renderings, and the log density drives a dot screen. The attractor
is drawn in a grid of ``tiles`` copies per row (rows follow the sheet's aspect), so the sheet
carries a repeating wallpaper rather than one centred motif (rule 4.4).

Systems (``system``), with ``x, y`` the current point:

* ``clifford`` (Clifford Pickover): ``x' = sin(a y) + c cos(a x)``, ``y' = sin(b x) + d cos(b y)``;
* ``de_jong`` (Peter de Jong, Scientific American, July 1987):
  ``x' = sin(a y) - cos(b x)``, ``y' = sin(c x) - cos(d y)``;
* ``de_jong_swapped``: the de Jong map with sine and cosine exchanged (not a published map),
  ``x' = cos(a y) - sin(b x)``, ``y' = cos(c x) - sin(d y)`` (a quarter-period phase shift of
  every term, which folds the plane differently);
* ``svensson`` (Johnny Svensson's de Jong variation):
  ``x' = d sin(a x) - sin(b y)``, ``y' = c cos(a x) + cos(b y)``;
* ``bedhead`` (Ivan Emrich): ``x' = sin(x y / b) y + cos(a x - y)``, ``y' = x + sin(y) / b``;
* ``hopalong`` (Barry Martin): ``x' = y - sign(x) sqrt(|b x - c|)``, ``y' = a - x``;
* ``flame_sinusoidal``, ``flame_swirl``, ``flame_horseshoe``, ``flame_spherical_julia``: fractal
  flames (Scott Draves & Erik Reckase, The Fractal Flame Algorithm, 2003/2008), an IFS of 2-4
  maps ``F_i(x, y) = w_i V(u, v) + (1 - w_i) W(u, v)`` with the affine part
  ``u = a_i x + b_i y + c_i``, ``v = d_i x + e_i y + f_i`` and the paper's variations ``V``
  sinusoidal (V1, ``(sin u, sin v)``), swirl (V3, ``(u sin r^2 - v cos r^2, u cos r^2 + v sin r^2)``),
  horseshoe (V4, ``((u - v)(u + v), 2 u v) / r``) blended with linear (V0) ``W``, or spherical (V2,
  ``(u, v) / r^2``) blended with julia (V13, ``sqrt(r) (cos(t/2 + o), sin(t/2 + o))`` with
  ``t = arctan(u / v)`` and ``o`` randomly 0 or pi). They run the chaos game: every orbit starts
  at a random point of the bi-unit square and applies, per iteration, a map picked with
  probability proportional to its weight (no colour, symmetry, final or post transforms; the log
  density below plays the role of the paper's log-density display).

Random coefficients mostly give fixed points, cycles or escaping orbits, so ``seed`` picks one of
a curated set of coefficient tuples per system (``COEFFICIENTS``; published sets where available,
the rest found by a search for bounded orbits with a positive Lyapunov exponent that fill a
roughly square box, then chosen by eye). Flame sets come from a random search over affine
coefficients in ``[-1, 1]`` (as in the paper's random flames) for orbits that fill a roughly square
box with pronounced filaments, chosen by eye with rotationally symmetric pinwheels and letter-like
shapes left out. ``seed // len(set)`` additionally mirrors the motif (none, horizontal, vertical,
both).

References:

* Generative Art Index, Strange Attractor: https://generative-art-index.vercel.app/algorithm/strange-attractor/
* Paul Bourke, Clifford attractors: https://paulbourke.net/fractals/clifford/
* Paul Bourke, Peter de Jong attractors (incl. Johnny Svensson's variation):
  https://paulbourke.net/fractals/peterdejong/
* Jason Rampe, 2D Strange Attractors (Bedhead, Hopalong, Svensson sets):
  https://softologyblog.wordpress.com/2017/03/04/2d-strange-attractors
* A. K. Dewdney, Computer Recreations, Scientific American 257(1), 1987 (de Jong's map);
  A. K. Dewdney, Computer Recreations, Scientific American 255(3), 1986 (Martin's hopalong).
* Scott Draves, Erik Reckase, The Fractal Flame Algorithm (2003, revised 2008):
  https://flam3.com/flame_draves.pdf
* Generative Art Index, Fractal Flame: https://generative-art-index.vercel.app/algorithm/fractal-flame/

Rendering: the orbit's robust bounding box (0.05 % trimmed per side) is fitted into a tile with a
small margin (axes may stretch by at most ``MAX_STRETCH`` relative to each other), histogrammed on
a grid of half the dot pitch and lightly blurred. At every lattice centre the log density, sampled
from the tile it falls in, is normalised to a tone ``t`` in ``[0, 1]`` between two percentiles, so
faint veils drop out and the filaments stand out. Sparse attractors are brightened with a gamma
``t ** g`` (``g <= 1``, the largest that still cuts ``TARGET_CUT`` of the inner area). Serpentine
error diffusion on the hexagonal lattice turns tones into a stipple (dense filaments get every
dot, faint parts every few), and each drawn dot gets diameter ``d_min + t (pitch - line - d_min)``.

Why the contest rules hold:

* feature width: neighbouring lattice centres are ``pitch`` apart and every dot is at most
  ``pitch - min_feature`` wide, so the true circles are >= ``min_feature`` apart; each dot is a
  polygon inscribed in its circle, so the bridges are at least as wide; every circle lies inside
  the inner rectangle, so the frame stays whole;
* gap width: the narrowest width of a dot polygon, ``d cos(pi / (4 * QUAD_SEGS))``, is kept
  >= ``min_gap``;
* connectivity: dots are disjoint convex holes inside the solid inner rectangle, so the material
  stays one region together with the frame;
* coverage: the cut fraction is checked against ``COVERAGE_RANGE`` (a ``ValueError`` names the fix).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from scipy import ndimage

from decor_plate.geometry import QUAD_SEGS, coords, hole_pattern, inner_bounds
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

System = Literal[
    "clifford",
    "de_jong",
    "de_jong_swapped",
    "svensson",
    "bedhead",
    "hopalong",
    "flame_sinusoidal",
    "flame_swirl",
    "flame_horseshoe",
    "flame_spherical_julia",
]

COEFFICIENTS: dict[str, tuple[tuple[float, ...], ...]] = {
    "clifford": (  # Paul Bourke's gallery
        (-1.4, 1.6, 1.0, 0.7),
        (1.6, -0.6, -1.2, 1.6),
        (1.7, 1.7, 0.6, 1.2),
        (-1.7, 1.3, -0.1, -1.2),
        (-1.7, 1.8, -1.9, -0.4),
    ),
    "de_jong": (  # Dewdney 1987 and Paul Bourke's gallery
        (0.970, -1.899, 1.381, -1.506),
        (2.01, -2.53, 1.61, -0.33),
        (-2.7, -0.09, -0.86, -2.2),
        (-0.827, -1.637, 1.659, -0.943),
        (-2.24, 0.43, -0.65, -2.43),
    ),
    "de_jong_swapped": (  # searched
        (1.183, 1.539, -1.222, 0.816),
        (-1.033, -2.974, -2.789, 0.3),
        (-0.911, 0.657, 0.539, -2.075),
        (2.386, 0.816, -2.441, -1.092),
        (-2.161, -2.634, 1.524, 0.387),
    ),
    "svensson": (  # Jason Rampe's set first, then searched
        (0.799, -2.397, -2.065, 2.417),
        (-2.538, 1.362, 1.315, 0.513),
        (-1.438, 0.502, 2.713, 1.903),
        (2.108, 2.866, -1.535, 2.196),
        (-1.225, 0.941, -1.961, 2.44),
    ),
    "bedhead": (  # Jason Rampe's sets, the last searched
        (-0.81, -0.92),
        (-0.64, 0.76),
        (0.06, 0.98),
        (-0.67, 0.83),
        (-0.372, 0.946),
    ),
    "hopalong": (  # Jason Rampe's sets, the last searched
        (7.7867514709942, 0.132189802825451, 8.14610984409228),
        (7.16878197155893, 8.43659746693447, 2.55983412731439),
        (9.74546888144687, 1.56320227775723, 7.86818214459345),
        (9.8724800767377, 8.66862616268918, 8.66950439289212),
        (0.3, 9.945, 6.049),
    ),
    "flame_sinusoidal": (  # searched; one (weight, a, b, c, d, e, f, blend) map per line
        (
            0.78, -0.58, 0.82, -0.29, 0.72, -0.11, -0.54, 0.75,
            0.45, 0.43, -0.92, 0.22, 0.43, -0.58, -0.88, 0.74,
            0.95, 0.87, -0.55, 0.94, -0.64, 0.02, -0.68, 0.85,
            0.95, -0.35, 0.91, 0.33, 0.49, 0.57, 0.91, 0.77,
        ),
        (
            0.7, -0.99, 0.9, 0.69, -0.85, -0.67, 0.18, 0.41,
            0.52, 0.57, 0.38, 0.28, -0.92, -0.58, -0.76, 0.69,
            0.82, -0.04, 0.61, -0.85, -0.7, -0.87, -0.19, 0.44,
        ),
        (
            0.95, 0.53, 0.86, 0.59, 0.97, -0.65, 0.41, 0.36,
            0.63, 0.86, 0.76, 0.22, -0.16, 0.71, -0.18, 0.31,
            0.45, 0.1, -0.08, 0.93, -0.18, 0.0, -0.42, 0.47,
        ),
        (
            0.34, -0.68, 0.93, 0.11, -0.88, -0.94, 0.75, 0.55,
            0.46, -0.11, 0.26, -0.48, -0.84, -0.76, 0.81, 0.55,
        ),
        (
            0.98, -0.89, -0.5, -0.8, 0.47, 0.79, 0.91, 0.73,
            0.59, -0.76, -0.61, -0.26, -0.54, 0.95, -0.58, 0.33,
            0.41, -0.94, -0.94, -0.75, 0.57, 0.38, -0.85, 0.66,
            0.69, 0.67, 0.1, 0.93, 0.88, 0.34, 0.47, 0.83,
        ),
    ),
    "flame_swirl": (  # searched; one (weight, a, b, c, d, e, f, blend) map per line
        (
            0.36, -0.13, 0.8, 0.84, -0.48, -0.22, 0.21, 0.6,
            0.74, -0.7, -0.03, -0.3, 0.02, 0.08, 0.32, 0.7,
            0.77, -0.39, 0.56, -0.35, -0.55, -0.34, -0.68, 0.66,
            0.36, 0.6, 0.4, -0.66, -0.72, 0.57, -0.92, 0.51,
        ),
        (
            0.51, 0.92, -0.26, -0.46, -0.65, -0.9, -0.15, 0.45,
            0.95, -0.3, -0.51, -0.3, 0.71, 0.52, 0.96, 0.75,
        ),
        (
            0.65, -0.03, -0.89, -0.26, -0.29, -0.36, 0.08, 0.68,
            0.99, -0.62, 0.8, -0.85, 0.9, -0.18, -0.18, 0.82,
            0.55, -0.81, 0.19, 0.79, 0.55, -0.07, -0.18, 0.84,
            0.76, 0.1, 0.05, -0.98, -0.23, 0.44, -0.54, 0.63,
        ),
        (
            0.72, 0.73, -0.43, -0.41, 0.87, 0.24, 0.6, 0.76,
            0.39, -0.95, -0.32, 0.12, 0.36, 0.6, -0.28, 0.97,
        ),
        (
            1.0, -0.95, 0.46, -0.75, -0.59, -0.77, -0.23, 0.52,
            0.38, 0.65, 0.75, -0.19, -0.7, -0.92, -0.62, 0.81,
            0.94, -0.21, 0.17, 0.42, -0.03, 0.32, -0.06, 0.74,
        ),
    ),
    "flame_horseshoe": (  # searched; one (weight, a, b, c, d, e, f, blend) map per line
        (
            0.32, 0.68, 0.56, -0.62, 0.08, -0.7, -0.98, 0.86,
            0.6, -0.7, 0.64, -0.46, -0.26, 0.64, 0.67, 0.57,
            0.35, 0.12, -0.07, -0.52, -0.61, -0.33, 0.42, 0.9,
        ),
        (
            0.48, 0.04, -0.48, -0.4, 0.23, 0.75, -0.09, 0.48,
            0.64, 0.35, -0.22, 0.81, -0.47, -0.56, -0.83, 1.0,
            0.64, 0.76, 0.51, 0.1, -0.28, 0.94, -0.39, 0.39,
        ),
        (
            0.56, -0.4, -0.77, -0.08, -0.9, 0.9, -0.62, 0.58,
            0.59, 0.3, 0.15, -0.65, 0.27, 0.51, -0.61, 0.53,
            0.44, 0.06, -0.03, -0.75, 0.94, 0.72, 0.32, 0.93,
            0.98, 0.04, 0.81, 0.1, -0.3, 0.29, -0.3, 0.5,
        ),
        (
            0.71, 0.3, 0.34, 0.9, 0.58, -0.93, 0.98, 0.95,
            0.39, 0.99, -0.74, 0.18, 0.54, -0.06, -0.77, 0.42,
            0.9, -0.3, -0.14, -0.44, -0.72, -0.65, -0.03, 0.71,
            0.59, 0.02, -0.32, -0.41, -0.22, 0.96, -0.98, 0.65,
        ),
        (
            0.72, 0.25, -0.02, -0.82, -0.2, 0.28, -0.86, 0.88,
            0.76, 0.31, 0.01, -0.63, 0.89, -0.56, -0.32, 0.87,
            0.42, -0.3, 0.94, 0.67, 0.8, 0.71, -0.45, 0.98,
            0.91, 0.13, -0.39, 0.32, -0.21, 0.46, 0.73, 0.84,
        ),
    ),
    "flame_spherical_julia": (  # searched; one (weight, a, b, c, d, e, f, blend) map per line
        (
            0.8, 0.79, 0.51, -0.73, 0.4, 0.55, -0.12, 0.09,
            0.63, -0.23, 0.93, -0.4, 0.02, -0.77, 0.59, 0.85,
        ),
        (
            0.75, 0.67, -0.29, -0.31, 0.87, 0.89, 0.98, 0.52,
            0.51, -0.31, 0.88, -0.37, 0.05, 0.16, 0.28, 0.78,
            0.95, 0.1, 0.92, 0.82, -0.22, 0.53, 0.75, 0.41,
            0.59, 0.93, -0.69, -0.75, 0.12, -0.07, 0.1, 0.67,
        ),
        (
            0.79, -0.22, -0.3, -0.15, -0.57, 0.62, -0.89, 0.8,
            0.51, 0.9, 0.71, -0.66, -0.07, -0.63, 0.39, 0.13,
        ),
        (
            0.87, 0.89, -0.88, -0.07, -0.27, -0.19, 0.79, 0.54,
            0.98, -0.81, 0.99, -0.48, -0.88, 0.21, -0.58, 0.17,
        ),
        (
            0.82, -0.02, 0.84, -0.81, 0.53, 0.89, -0.43, 0.81,
            0.44, 0.54, -0.05, -0.1, -0.68, -0.28, -0.98, 0.08,
        ),
    ),
}
"""Curated coefficient tuples per system; ``seed`` indexes them cyclically."""

FLAMES: dict[str, tuple[str, str]] = {
    "flame_sinusoidal": ("sinusoidal", "linear"),
    "flame_swirl": ("swirl", "linear"),
    "flame_horseshoe": ("horseshoe", "linear"),
    "flame_spherical_julia": ("spherical", "julia"),
}
"""Fractal-flame systems: the variation each map applies after its affine part, and its blend partner."""

FLAME_MAP = 8
"""Numbers per flame map: ``(weight, a, b, c, d, e, f, blend)``."""

EPS = 1e-10
"""Added to ``r**2`` in the flame variations (as in flam3) so the origin maps to a finite point."""

START: dict[str, tuple[float, float]] = {"bedhead": (1.0, 1.0), "hopalong": (0.0, 0.0)}
"""Orbit start point per map system (``(0.1, 0.1)`` otherwise; flames start in the bi-unit square)."""

ORBITS = 1000
"""Orbits iterated side by side."""

STEPS = 1000
"""Recorded iterations per orbit (``ORBITS * STEPS`` density samples)."""

WARMUP = 200
"""Iterations discarded per orbit while its jittered start settles onto the attractor."""

JITTER = 1e-6
"""Start points are consecutive points of one orbit, jittered by this much so they decorrelate."""

TRIM_PERCENT = 0.05
"""Percent of points ignored on each side when fitting the orbit's bounding box."""

MARGIN = 0.03
"""Fraction of the tile left empty on each side around the attractor."""

MAX_STRETCH = 1.25
"""Largest ratio between the x and y scale when fitting the attractor into a tile."""

BLUR_BINS = 0.7
"""Gaussian blur of the density histogram, in bins of half the dot pitch."""

TONE_QUANTILES = (20.0, 90.0)
"""Percentiles of the sampled log density (over visited lattice centres) mapped to tone 0 and 1."""

TARGET_CUT = 0.08
"""Cut fraction of the inner area that sparse attractors are brightened to (by a tone gamma)."""

MIN_GAMMA = 0.25
"""Strongest brightening gamma."""

MIN_TILE_PITCHES = 8
"""A tile must be at least this many dot pitches wide and tall to show its attractor."""

COVERAGE_MARGIN = 0.005
"""Extra cut fraction kept above the lower coverage limit."""

INSCRIBED_WIDTH = math.cos(math.pi / (4 * QUAD_SEGS))
"""Narrowest width of a buffered circle polygon relative to the true diameter."""


@dataclass(frozen=True)
class AttractorParams:
    system: System = "clifford"  # chaotic map or fractal flame drawn in each tile
    pitch_mm: float = 3.6  # distance between dot centres on the hexagonal lattice
    tiles: int = 2  # attractor copies per row (no single centred motif)
    seed: int = 0  # picks coefficients from a curated stable set (and the motif's mirroring)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def coefficients(system: str, seed: int) -> tuple[float, ...]:
    """The curated coefficient tuple ``seed`` selects for ``system``."""
    if system not in COEFFICIENTS:
        raise ValueError(f"unknown system {system!r}; use one of {', '.join(COEFFICIENTS)}")
    sets = COEFFICIENTS[system]
    return sets[seed % len(sets)]


def step(system: str, k: tuple[float, ...], x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One iteration of ``system`` with coefficients ``k`` applied to every point."""
    match system:
        case "clifford":
            a, b, c, d = k
            return np.sin(a * y) + c * np.cos(a * x), np.sin(b * x) + d * np.cos(b * y)
        case "de_jong":
            a, b, c, d = k
            return np.sin(a * y) - np.cos(b * x), np.sin(c * x) - np.cos(d * y)
        case "de_jong_swapped":
            a, b, c, d = k
            return np.cos(a * y) - np.sin(b * x), np.cos(c * x) - np.sin(d * y)
        case "svensson":
            a, b, c, d = k
            return d * np.sin(a * x) - np.sin(b * y), c * np.cos(a * x) + np.cos(b * y)
        case "bedhead":
            a, b = k
            return np.sin(x * y / b) * y + np.cos(a * x - y), x + np.sin(y) / b
        case "hopalong":
            a, b, c = k
            return y - np.sign(x) * np.sqrt(np.abs(b * x - c)), a - x
    raise ValueError(f"unknown system {system!r}; use one of {', '.join(COEFFICIENTS)}")


def variation(name: str, x: np.ndarray, y: np.ndarray, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Draves & Reckase variation ``name`` at every point; ``omega`` (0 or pi) picks the julia branch."""
    r2 = x * x + y * y + EPS
    match name:
        case "linear":  # V0
            return x, y
        case "sinusoidal":  # V1
            return np.sin(x), np.sin(y)
        case "spherical":  # V2
            return x / r2, y / r2
        case "swirl":  # V3
            s, c = np.sin(r2), np.cos(r2)
            return x * s - y * c, x * c + y * s
        case "horseshoe":  # V4
            r = np.sqrt(r2)
            return (x - y) * (x + y) / r, 2 * x * y / r
        case "julia":  # V13, theta = arctan(x / y) as in the paper
            r = np.sqrt(np.sqrt(r2))
            theta = np.arctan2(x, y) / 2 + omega
            return r * np.cos(theta), r * np.sin(theta)
    raise ValueError(f"unknown variation {name!r}")


def _flame_orbit(system: str, k: tuple[float, ...], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Chaos game of the flame IFS ``k``: every orbit applies a weight-picked map per iteration."""
    maps = np.reshape(k, (-1, FLAME_MAP))
    weights = maps[:, 0] / maps[:, 0].sum()
    first, second = FLAMES[system]
    rng = np.random.default_rng(seed)
    xs, ys = rng.uniform(-1.0, 1.0, (2, ORBITS))
    picks = rng.choice(len(maps), size=(WARMUP + STEPS, ORBITS), p=weights)
    omegas = np.pi * rng.integers(0, 2, size=(WARMUP + STEPS, ORBITS))
    px, py = np.empty((STEPS, ORBITS)), np.empty((STEPS, ORBITS))
    for i in range(WARMUP + STEPS):
        a, b, c, d, e, f, blend = maps[picks[i], 1:].T
        u, v = a * xs + b * ys + c, d * xs + e * ys + f
        x1, y1 = variation(first, u, v, omegas[i])
        x2, y2 = variation(second, u, v, omegas[i])
        xs, ys = blend * x1 + (1 - blend) * x2, blend * y1 + (1 - blend) * y2
        if i >= WARMUP:
            px[i - WARMUP], py[i - WARMUP] = xs, ys
    return px.ravel(), py.ravel()


def orbit(system: str, k: tuple[float, ...], seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``ORBITS * STEPS`` points of the attractor (x and y arrays)."""
    if system in FLAMES:
        return _flame_orbit(system, k, seed)
    xs, ys = np.empty(ORBITS), np.empty(ORBITS)
    x, y = (np.float64(v) for v in START.get(system, (0.1, 0.1)))
    for i in range(ORBITS):
        x, y = step(system, k, x, y)
        xs[i], ys[i] = x, y
    rng = np.random.default_rng(seed)
    xs += rng.normal(0.0, JITTER, ORBITS)
    ys += rng.normal(0.0, JITTER, ORBITS)
    for _ in range(WARMUP):
        xs, ys = step(system, k, xs, ys)
    px, py = np.empty((STEPS, ORBITS)), np.empty((STEPS, ORBITS))
    for i in range(STEPS):
        xs, ys = step(system, k, xs, ys)
        px[i], py[i] = xs, ys
    return px.ravel(), py.ravel()


def _validate(p: AttractorParams) -> None:
    if p.tiles < 2:
        raise ValueError(f"tiles {p.tiles} draws a single centred attractor (rule 4.4); use tiles >= 2")
    line = p.min_feature_mm
    if p.pitch_mm - line < _min_dot(p):
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} minus the {line:g} mm bridge leaves no dot of min_gap {p.min_gap_mm:g} mm;"
            f" use pitch_mm >= {line + _min_dot(p):.2f}"
        )


def _min_dot(p: AttractorParams) -> float:
    """Smallest drawn dot diameter: its inscribed polygon is still ``min_gap`` wide."""
    return p.min_gap_mm / INSCRIBED_WIDTH


def _lattice(bounds: tuple[float, float, float, float], pitch: float, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """``(rows, cols)`` x and y of a hexagonal lattice whose disks of radius ``reach`` fit in ``bounds``."""
    x0, y0, x1, y1 = bounds
    row = pitch * math.sqrt(3) / 2
    w, h = x1 - x0 - 2 * reach, y1 - y0 - 2 * reach
    nj = int(h // row) + 1
    ni = int((w - pitch / 2) // pitch) + 1
    ox = x0 + reach + (w - pitch / 2 - (ni - 1) * pitch) / 2
    oy = y0 + reach + (h - (nj - 1) * row) / 2
    jj, ii = np.mgrid[0:nj, 0:ni]
    return ox + (ii + (jj % 2) / 2) * pitch, oy + jj * row


def _density(p: AttractorParams, tile: tuple[float, float], bin_mm: float) -> np.ndarray:
    """Blurred histogram of the attractor fitted into one tile, normalised to mean 1 where visited."""
    k = coefficients(p.system, p.seed)
    x, y = orbit(p.system, k, p.seed)
    tw, th = tile
    trim = [TRIM_PERCENT, 100 - TRIM_PERCENT]
    (xl, xh), (yl, yh) = np.percentile(x, trim), np.percentile(y, trim)
    sx, sy = tw * (1 - 2 * MARGIN) / (xh - xl), th * (1 - 2 * MARGIN) / (yh - yl)
    sx, sy = min(sx, sy * MAX_STRETCH), min(sy, sx * MAX_STRETCH)
    flip = p.seed // len(COEFFICIENTS[p.system]) % 4
    sx *= -1 if flip & 1 else 1
    sy *= -1 if flip & 2 else 1
    u = (x - (xl + xh) / 2) * sx + tw / 2
    v = (y - (yl + yh) / 2) * sy + th / 2
    nx, ny = math.ceil(tw / bin_mm), math.ceil(th / bin_mm)
    hist, _, _ = np.histogram2d(v, u, bins=(ny, nx), range=((0, ny * bin_mm), (0, nx * bin_mm)))
    hist = ndimage.gaussian_filter(hist, BLUR_BINS)
    return hist / hist[hist > 0].mean()


def _tone(p: AttractorParams, xs: np.ndarray, ys: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    """Tone in ``[0, 1]`` at every lattice centre from the log density of its tile's attractor."""
    x0, y0, x1, y1 = bounds
    cols = p.tiles
    rows = max(1, round(cols * (y1 - y0) / (x1 - x0)))
    tw, th = (x1 - x0) / cols, (y1 - y0) / rows
    if min(tw, th) < MIN_TILE_PITCHES * p.pitch_mm:
        raise ValueError(
            f"{cols} x {rows} tiles of {tw:.1f} x {th:.1f} mm are under {MIN_TILE_PITCHES} dot pitches;"
            f" use fewer tiles or pitch_mm <= {min(tw, th) / MIN_TILE_PITCHES:.2f}"
        )
    bin_mm = p.pitch_mm / 2
    density = _density(p, (tw, th), bin_mm)
    u = np.mod(xs - x0, tw)
    v = np.mod(ys - y0, th)
    value = ndimage.map_coordinates(density, [v / bin_mm - 0.5, u / bin_mm - 0.5], order=1, mode="constant")
    visited = value > 1e-3
    logs = np.log(np.where(visited, value, 1.0))
    lo, hi = np.percentile(logs[visited], TONE_QUANTILES)
    return np.where(visited, np.clip((logs - lo) / (hi - lo), 0.0, 1.0), 0.0)


def _brighten(tone: np.ndarray, d_min: float, d_max: float, area: float) -> np.ndarray:
    """``tone ** g`` with the largest ``g`` in ``[MIN_GAMMA, 1]`` whose expected cut reaches ``TARGET_CUT``.

    Error diffusion draws a fraction ``t`` of the dots around a tone ``t``, so the expected cut
    area is the sum of ``t`` times the dot area of tone ``t``; it grows as ``g`` shrinks.
    """

    def cut(g: float) -> float:
        t = tone**g
        return float((t * (d_min + t * (d_max - d_min)) ** 2).sum()) * math.pi / 4 / area

    if cut(1.0) >= TARGET_CUT:
        return tone
    if cut(MIN_GAMMA) <= TARGET_CUT:
        return tone**MIN_GAMMA
    lo, hi = MIN_GAMMA, 1.0
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cut(mid) >= TARGET_CUT else (lo, mid)
    return tone**lo


def _stipple(tone: np.ndarray) -> np.ndarray:
    """Serpentine error diffusion of ``tone`` on the hexagonal lattice (rows offset by half a pitch)."""
    t = tone.astype(float).copy()
    nj, ni = t.shape
    on = np.zeros(t.shape, dtype=bool)
    for j in range(nj):
        forward = j % 2 == 0
        below = (-1, 0) if forward else (0, 1)  # lower neighbours of an even / odd row
        ahead = 1 if forward else -1
        for i in range(ni) if forward else range(ni - 1, -1, -1):
            value = t[j, i]
            on[j, i] = value >= 0.5
            error = value - on[j, i]
            if 0 <= i + ahead < ni:
                t[j, i + ahead] += 0.5 * error
            if j + 1 < nj:
                for di in below:
                    if 0 <= i + di < ni:
                        t[j + 1, i + di] += 0.25 * error
    return on


def dots(p: AttractorParams) -> tuple[np.ndarray, np.ndarray]:
    """``(centres (N, 2), diameters (N,))`` of the drawn dots."""
    _validate(p)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    d_min, d_max = _min_dot(p), p.pitch_mm - p.min_feature_mm
    xs, ys = _lattice(bounds, p.pitch_mm, d_max / 2)
    x0, y0, x1, y1 = bounds
    tone = _brighten(_tone(p, xs, ys, bounds), d_min, d_max, (x1 - x0) * (y1 - y0))
    on = _stipple(tone)
    return np.column_stack([xs[on], ys[on]]), d_min + tone[on] * (d_max - d_min)


def generate(params: AttractorParams) -> Pattern:
    """Build the attractor stipple; raises ``ValueError`` if the rules cannot be met."""
    p = params
    centres, diameters = dots(p)
    circles = shapely.buffer(shapely.points(centres), diameters / 2, quad_segs=QUAD_SEGS)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    cut = float(shapely.area(circles).sum()) / ((x1 - x0) * (y1 - y0))
    if cut < 1 - COVERAGE_RANGE[1] + COVERAGE_MARGIN:
        raise ValueError(
            f"{p.system} seed {p.seed} cuts only {cut:.1%} of the inner area;"
            " use a larger pitch_mm, fewer tiles or another seed"
        )
    meta: dict[str, object] = {
        "system": p.system,
        "pitch_mm": round(p.pitch_mm, 4),
        "tiles": p.tiles,
        "seed": p.seed,
        "coefficients": tuple(round(c, 4) for c in coefficients(p.system, p.seed)),
        "dots": len(circles),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, (coords(c) for c in circles), "attractor", meta)
