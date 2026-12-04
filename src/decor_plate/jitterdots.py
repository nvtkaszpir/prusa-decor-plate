"""Jitter dots: white round dots on a regular lattice, each nudged by a small random offset.

Sources: point lattices (https://en.wikipedia.org/wiki/Lattice_(group)), the hexagonal lattice
(https://en.wikipedia.org/wiki/Hexagonal_lattice), running bond brickwork
(https://en.wikipedia.org/wiki/Brickwork) and jittered (stratified) sampling
(https://en.wikipedia.org/wiki/Stratified_sampling, as used for anti-aliasing in Cook 1986,
"Stochastic sampling in computer graphics").

Lattices (``pitch`` is the distance between neighbouring sites):

* ``square``: sites ``pitch`` apart along x and y;
* ``hex``: equilateral triangles, every other row shifted by ``pitch / 2``;
* ``brick``: rows ``pitch`` apart, every other row shifted by ``pitch / 2`` (running bond);
* ``diagonal``: the square lattice turned by 45 degrees;
* ``gradient``: the hex lattice with dots growing along the diagonal from the smallest
  cuttable dot (top left) to ``dot_mm`` (bottom right), the dot area rising linearly.

The lattice is centred on the inner rectangle. Each dot centre moves from its site by ``dx, dy``
drawn independently and uniformly from ``[-jitter, +jitter]``; each diameter shrinks by a random
fraction up to ``size_jitter`` (``dot_mm`` is the largest diameter). Sites whose dot does not fit
``min_feature`` inside the inner rectangle are dropped, and a displacement that would push a dot
closer to the frame is clamped there (it stays within ``[-jitter, +jitter]`` of the site).

Why the contest rules hold:

* feature width: two sites a lattice vector ``v`` apart can approach each other by at most
  ``2 * jitter`` in x and in y, so their centres stay at least
  ``hypot(max(|vx| - 2 jitter, 0), max(|vy| - 2 jitter, 0))`` apart; the minimum of this over the
  lattice (the *clearance*) minus the largest diameter is checked to be >= ``min_feature``. Each
  dot is a polygon inscribed in its circle, so the material bridges are at least as wide. The
  clamp keeps every dot ``min_feature`` away from the frame and only moves it back towards its
  site, so the clearance bound still holds;
* gap width: every diameter is >= ``min_gap / cos(pi / (4 * QUAD_SEGS))``, the narrowest width
  of the inscribed polygon;
* connectivity: dots are disjoint convex holes inside the solid inner rectangle, so the material
  stays one region together with the frame;
* coverage: the material fraction of the inner rectangle is checked against ``COVERAGE_RANGE``
  (with ``COVERAGE_MARGIN`` for rasterization); sparse or small dots raise a ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely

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

INSCRIBED_WIDTH = math.cos(math.pi / (4 * QUAD_SEGS))
"""Narrowest width of a dot polygon relative to its circle's diameter."""

COVERAGE_MARGIN = 0.005
"""Distance kept from the ``COVERAGE_RANGE`` limits, absorbing rasterization of the dot outlines."""

BISECT_STEPS = 40
"""Bisection steps for the parameter values suggested by a ``ValueError``."""

Lattice = Literal["square", "hex", "brick", "diagonal", "gradient"]


@dataclass(frozen=True)
class JitterdotsParams:
    lattice: Lattice = "square"  # site layout: square / hex / brick / diagonal / hex with growing dots
    pitch_mm: float = 10.5  # distance between neighbouring lattice sites
    dot_mm: float = 4.5  # largest dot diameter
    jitter_mm: float = 1.5  # max |dx|, |dy| displacement of a dot from its site
    size_jitter: float = 0.0  # relative dot size variation: each dot shrinks by a random fraction up to this
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _basis(lattice: str, pitch: float) -> np.ndarray:
    """Rows are the two lattice basis vectors."""
    match lattice:
        case "square":
            return np.array([(pitch, 0.0), (0.0, pitch)])
        case "hex" | "gradient":
            return np.array([(pitch, 0.0), (pitch / 2, pitch * math.sqrt(3) / 2)])
        case "brick":
            return np.array([(pitch, 0.0), (pitch / 2, pitch)])
        case "diagonal":
            s = pitch / math.sqrt(2)
            return np.array([(s, s), (s, -s)])
        case _:
            raise ValueError(f"unknown lattice {lattice!r}; use square, hex, brick, diagonal or gradient")


def clearance(lattice: str, pitch: float, jitter: float) -> float:
    """Smallest possible distance between two jittered dot centres of different sites."""
    # Lattice vectors longer than pitch + 2 * sqrt(2) * jitter cannot beat the nearest neighbour;
    # their coefficients stay below 1.5 + 4.3 * jitter / pitch for every basis above.
    k = 3 + math.ceil(5 * jitter / pitch)
    ii, jj = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    keep = (ii != 0) | (jj != 0)
    v = np.column_stack([ii[keep], jj[keep]]) @ _basis(lattice, pitch)
    gap = np.maximum(np.abs(v) - 2 * jitter, 0.0)
    return float(np.hypot(gap[:, 0], gap[:, 1]).min())


def _smallest_dot(p: JitterdotsParams) -> float:
    return p.min_gap_mm / INSCRIBED_WIDTH


def _bisect(ok: Callable[[float], bool], lo: float, hi: float) -> float:
    """Boundary between ``ok(lo)`` and ``not ok(hi)`` (or the reverse), returned on the ``ok`` side."""
    for _ in range(BISECT_STEPS):
        mid = (lo + hi) / 2
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


def _down(value: float) -> float:
    """``value`` rounded down to 0.01, ignoring float noise below 1e-6 (bisection lands just short of round bounds)."""
    return math.floor(round(value * 100, 4)) / 100


def _up(value: float) -> float:
    return math.ceil(round(value * 100, 4)) / 100


def _suggestions(p: JitterdotsParams) -> str:
    def fits(pitch: float, jitter: float) -> bool:
        return clearance(p.lattice, pitch, jitter) - p.dot_mm >= p.min_feature_mm

    hints = []
    if fits(p.pitch_mm, 0.0):
        hints.append(f"jitter_mm <= {_down(_bisect(lambda j: fits(p.pitch_mm, j), 0.0, p.jitter_mm)):g}")
    hi = p.pitch_mm
    while not fits(hi, p.jitter_mm):
        hi *= 2
    hints.append(f"pitch_mm >= {_up(_bisect(lambda q: fits(q, p.jitter_mm), hi, p.pitch_mm)):g}")
    dot_max = _down(clearance(p.lattice, p.pitch_mm, p.jitter_mm) - p.min_feature_mm)
    if dot_max * (1 - p.size_jitter) >= _smallest_dot(p):
        hints.append(f"dot_mm <= {dot_max:g}")
    return " or ".join(hints)


def _validate(p: JitterdotsParams) -> None:
    _basis(p.lattice, 1.0)
    if p.pitch_mm <= 0:
        raise ValueError(f"pitch_mm {p.pitch_mm:g} must be positive; use pitch_mm >= {p.dot_mm + p.min_feature_mm:g}")
    if p.jitter_mm < 0:
        raise ValueError(f"jitter_mm {p.jitter_mm:g} is negative; use jitter_mm >= 0")
    if not 0 <= p.size_jitter < 1:
        raise ValueError(f"size_jitter {p.size_jitter:g} is outside [0, 1); use 0 <= size_jitter < 1")
    smallest = _smallest_dot(p)
    if p.dot_mm * (1 - p.size_jitter) < smallest:
        fix = f"dot_mm >= {_up(smallest / (1 - p.size_jitter)):g}"
        if p.dot_mm >= smallest:
            fix += f" or size_jitter <= {_down(1 - smallest / p.dot_mm):g}"
        raise ValueError(
            f"dot_mm {p.dot_mm:g} shrunk by size_jitter {p.size_jitter:g} cuts dots narrower than min_gap {p.min_gap_mm:g} mm;"
            f" use {fix}"
        )
    bridge = clearance(p.lattice, p.pitch_mm, p.jitter_mm) - p.dot_mm
    if bridge < p.min_feature_mm:
        raise ValueError(
            f"{p.lattice} lattice with pitch_mm {p.pitch_mm:g}, dot_mm {p.dot_mm:g} and jitter_mm {p.jitter_mm:g}"
            f" can leave a {max(bridge, 0):.2f} mm bridge between dots, thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use {_suggestions(p)}"
        )


def lattice_sites(params: JitterdotsParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(sites (N, 2), nominal diameters (N,), centre limits (N, 2))`` of the dots, in hole order (rows top to bottom, then x).

    The nominal diameter is the dot size before ``size_jitter`` shrinks it. A dot centre must stay within
    its limit of the inner rectangle's centre along x and along y (half width, half height), which keeps
    the dot ``min_feature`` away from the frame; sites outside their limits are dropped.
    """
    p = params
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    basis = _basis(p.lattice, p.pitch_mm)
    corners = np.array([(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)])
    k = math.ceil(np.abs(corners @ np.linalg.inv(basis)).max()) + 1
    ii, jj = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    xy = np.column_stack([ii.ravel(), jj.ravel()]) @ basis + (cx, cy)
    if p.lattice == "gradient":
        lo = _smallest_dot(p) / (1 - p.size_jitter)
        t = np.clip((xy[:, 0] - x0 + xy[:, 1] - y0) / (x1 - x0 + y1 - y0), 0.0, 1.0)
        d = np.sqrt(lo**2 + (p.dot_mm**2 - lo**2) * t)
    else:
        d = np.full(len(xy), p.dot_mm)
    limit = np.column_stack([hw - d / 2, hh - d / 2]) - p.min_feature_mm
    keep = (np.abs(xy - (cx, cy)) <= limit).all(axis=1)
    xy, d, limit = xy[keep], d[keep], limit[keep]
    order = np.lexsort((xy[:, 0], np.round(xy[:, 1], 6)))
    return xy[order], d[order], limit[order]


def generate(params: JitterdotsParams) -> Pattern:
    """Build the jitter-dot pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    sites, nominal, limit = lattice_sites(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if not len(sites):
        raise ValueError(
            f"inner area {x1 - x0:g} x {y1 - y0:g} mm cannot hold a dot_mm {p.dot_mm:g} dot {p.min_feature_mm:g} mm from the frame;"
            f" use dot_mm <= {max(min(x1 - x0, y1 - y0) - 2 * p.min_feature_mm, 0):g} or a larger sheet"
        )
    rng = np.random.default_rng(p.seed)
    centre = ((x0 + x1) / 2, (y0 + y1) / 2)
    offsets = sites + rng.uniform(-p.jitter_mm, p.jitter_mm, sites.shape) - centre
    centres = centre + np.clip(offsets, -limit, limit)
    diameters = nominal * (1 - p.size_jitter * rng.uniform(0.0, 1.0, len(sites)))
    dots = shapely.buffer(shapely.points(centres), diameters / 2, quad_segs=QUAD_SEGS)
    material = 1 - float(shapely.area(dots).sum()) / ((x1 - x0) * (y1 - y0))
    low, high = COVERAGE_RANGE
    if not low + COVERAGE_MARGIN <= material <= high - COVERAGE_MARGIN:
        raise ValueError(
            f"dots leave {material:.1%} material, outside {low:.0%}-{high:.0%};"
            f" use larger dot_mm, smaller pitch_mm or size_jitter, or a larger sheet"
        )
    holes = [coords(dot) for dot in dots]
    meta: dict[str, object] = {
        "lattice": p.lattice,
        "pitch_mm": round(p.pitch_mm, 4),
        "dot_mm": round(p.dot_mm, 4),
        "jitter_mm": round(p.jitter_mm, 4),
        "size_jitter": round(p.size_jitter, 4),
        "seed": p.seed,
        "bridge_mm": round(clearance(p.lattice, p.pitch_mm, p.jitter_mm) - p.dot_mm, 4),
        "dots": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "jitterdots", meta)
