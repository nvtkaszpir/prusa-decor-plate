"""Flow field: evenly spaced streamlines of a smooth direction field as white bands on black.

The direction field (``field``) is one of the classic flow-field choices (Tyler Hobbs, "Flow
Fields", https://www.tylerxhobbs.com/words/flow-fields; dipole lines as in
https://en.wikipedia.org/wiki/Magnetic_dipole): ``noise`` maps a gaussian-filtered random field
to an angle; ``vortex`` sums a few seeded swirls (point vortices with a soft core); ``dipole`` is
the field of a north and a south pole (bar magnet); ``waves`` is a sinusoidal angle giving
parallel wavy streams.  Streamlines are traced with the Jobard-Lefer algorithm: starting from a
seed, a line is integrated in both directions (midpoint RK2, ``STEP_MM`` per step) until it leaves
the inner rectangle, comes within the test distance of another line, comes back near its own
earlier points (beyond a short window along the line), or turns back on itself within one step
(it ran into a pole or a saddle).  New seeds are placed beside every accepted line at a little
more than the spacing; a shuffled grid of seeds fills regions the flow never reaches.  Each
streamline becomes a round-capped white band of width ``band``.

Why the contest rules hold:

* spacing: all centreline vertices of different lines (and of distant parts of one line) are at
  least ``hypot(spacing, STEP_MM / 2)`` apart, so the centreline segments are >= spacing apart
  and the bands leave >= spacing - band >= min_feature of black between them;
* gap width: every band is clipped to the inner rectangle and opened with a disk of radius
  >= min_gap / 2, so each white opening is at least min_gap wide;
* feature width: a band that wraps around too-thin black (a tight curl) grows under a closing by
  min_feature / 2 and is dropped; of two holes closer than min_feature only the larger is kept;
* connectivity: holes are disjoint, simply connected and inside the inner rectangle, so the
  material is one region together with the frame.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from itertools import count
from typing import Literal

import numpy as np
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon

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

STEP_MM = 0.5
"""Integration step along a streamline."""

FIELD_GRID_MM = 1.0
"""Sampling step of the direction field."""

FIELD_SIGMA = 0.25
"""Gaussian filter sigma as a fraction of ``scale_mm``."""

FIELD_PAD_SIGMAS = 3.0
"""Noise extends this many sigmas beyond the inner rectangle so the field has no edge artefacts."""

TWIST_RAD = 2.0
"""Angle swing per standard deviation of the smoothed noise."""

MIN_SCALE_FACTOR = 8.0
"""``scale_mm`` must be at least this many spacings, so streamlines bend gently between neighbours."""

VORTEX_AREA = 1.5
"""Inner area per vortex centre in units of ``scale_mm`` squared (at least two centres)."""

VORTEX_CORE = 0.25
"""Soft core radius of a vortex as a fraction of ``scale_mm``."""

DIPOLE_SPAN = 0.5
"""Pole distance is at most this fraction of the shorter inner side."""

WAVE_SWING_RAD = 0.8
"""Amplitude of the angle oscillation of ``waves``."""

SEED_FACTOR = 1.3
"""New seeds sit this many test distances beside an accepted line."""

SEED_STRIDE_MM = 2.0
"""Arc length between seed attempts along an accepted line."""

SELF_WINDOW = 1.5
"""Arc length (in test distances) of a line's own recent points exempt from the distance test."""

Cell = tuple[int, int]
Point = tuple[float, float]
Field = Literal["noise", "vortex", "dipole", "waves"]


@dataclass(frozen=True)
class FlowfieldParams:
    field: Field = "noise"  # noise | vortex (swirls) | dipole (bar magnet) | waves (parallel)
    band_mm: float = 1.8  # white streamline width
    spacing_mm: float = 4.0  # min distance between streamline centrelines (>= band + min_feature)
    scale_mm: float = 80.0  # field feature size: noise blob, vortex spread, pole distance, wavelength
    min_length_mm: float = 12.0  # drop shorter streamlines
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise such as 1.8 + 1.5 = 3.3000000000000003."""
    return math.ceil(round(value * 10, 9)) / 10


def _validate(p: FlowfieldParams) -> None:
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
    if p.scale_mm < MIN_SCALE_FACTOR * p.spacing_mm:
        raise ValueError(
            f"scale_mm {p.scale_mm:g} curls the field too tightly for {p.spacing_mm:g} mm spacing;"
            f" use scale_mm >= {_round_up(MIN_SCALE_FACTOR * p.spacing_mm):g}"
        )


def _noise_angle(p: FlowfieldParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    sigma = FIELD_SIGMA * p.scale_mm / FIELD_GRID_MM
    pad = math.ceil(FIELD_PAD_SIGMAS * sigma)
    ny, nx = x.shape
    noise = gaussian_filter(rng.standard_normal((ny + 2 * pad, nx + 2 * pad)), sigma)[pad:-pad, pad:-pad]
    return TWIST_RAD * noise / noise.std() + rng.uniform(0.0, 2 * math.pi)


def _vortex_angle(p: FlowfieldParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sum of soft point vortices ``s * perp(d) / (|d|^2 + core^2)`` at seeded centres inside the grid."""
    x0, y0, x1, y1 = x.min(), y.min(), x.max(), y.max()
    n = max(2, round((x1 - x0) * (y1 - y0) / (VORTEX_AREA * p.scale_mm**2)))
    cx, cy = rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)
    strength = np.resize([1.0, -1.0], n) * rng.uniform(0.6, 1.4, n)  # alternating spins: swirls stay local
    core2 = (VORTEX_CORE * p.scale_mm) ** 2
    u, v = np.zeros_like(x), np.zeros_like(x)
    for a, b, s in zip(cx, cy, strength, strict=True):
        dx, dy = x - a, y - b
        w = s / (dx**2 + dy**2 + core2)
        u -= w * dy
        v += w * dx
    return np.arctan2(v, u)


def _dipole_angle(p: FlowfieldParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Field of a north and a south pole (``d / |d|^3`` each) on a seeded axis through the centre."""
    span = min(p.scale_mm, DIPOLE_SPAN * min(x.max() - x.min(), y.max() - y.min()))
    tilt = rng.uniform(0.0, math.pi)
    ox, oy = span / 2 * math.cos(tilt), span / 2 * math.sin(tilt)
    mx, my = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    u, v = np.zeros_like(x), np.zeros_like(x)
    for q, a, b in ((1.0, mx + ox, my + oy), (-1.0, mx - ox, my - oy)):
        dx, dy = x - a, y - b
        w = q / np.maximum(np.hypot(dx, dy), FIELD_GRID_MM / 4) ** 3
        u += w * dx
        v += w * dy
    return np.arctan2(v, u)


def _waves_angle(p: FlowfieldParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Angle swinging sinusoidally along a seeded heading: every streamline is the same wavy curve."""
    heading = rng.uniform(0.0, math.pi)
    along = x * math.cos(heading) + y * math.sin(heading)
    return heading + WAVE_SWING_RAD * np.sin(2 * math.pi * along / p.scale_mm + rng.uniform(0.0, 2 * math.pi))


ANGLES = {"noise": _noise_angle, "vortex": _vortex_angle, "dipole": _dipole_angle, "waves": _waves_angle}


class _Field:
    """Unit direction vectors on a grid with bilinear interpolation (plain lists: fast scalar lookups)."""

    def __init__(self, p: FlowfieldParams, bounds: tuple[float, float, float, float], rng: np.random.Generator):
        x0, y0, x1, y1 = bounds
        nx = math.ceil((x1 - x0) / FIELD_GRID_MM) + 3
        ny = math.ceil((y1 - y0) / FIELD_GRID_MM) + 3
        self.x0, self.y0 = x0 - FIELD_GRID_MM, y0 - FIELD_GRID_MM
        x, y = np.meshgrid(self.x0 + FIELD_GRID_MM * np.arange(nx), self.y0 + FIELD_GRID_MM * np.arange(ny))
        angle = ANGLES[p.field](p, x, y, rng)
        self.u: list[list[float]] = np.cos(angle).tolist()
        self.v: list[list[float]] = np.sin(angle).tolist()

    def direction(self, x: float, y: float) -> Point:
        fx, fy = (x - self.x0) / FIELD_GRID_MM, (y - self.y0) / FIELD_GRID_MM
        i, j = int(fx), int(fy)
        tx, ty = fx - i, fy - j
        u0, u1, v0, v1 = self.u[j], self.u[j + 1], self.v[j], self.v[j + 1]
        dx = (1 - ty) * ((1 - tx) * u0[i] + tx * u0[i + 1]) + ty * ((1 - tx) * u1[i] + tx * u1[i + 1])
        dy = (1 - ty) * ((1 - tx) * v0[i] + tx * v0[i + 1]) + ty * ((1 - tx) * v1[i] + tx * v1[i + 1])
        n = math.hypot(dx, dy)
        return dx / n, dy / n


class _Tracer:
    """Jobard-Lefer streamline placement with a spatial hash of accepted centreline vertices."""

    def __init__(self, p: FlowfieldParams, bounds: tuple[float, float, float, float], field: _Field):
        self.bounds = bounds
        self.field = field
        self.test = math.hypot(p.spacing_mm, STEP_MM / 2)
        self.test2 = self.test**2
        self.window = math.ceil(SELF_WINDOW * self.test / STEP_MM)
        self.min_points = math.ceil(p.min_length_mm / STEP_MM) + 1
        self.grid: dict[Cell, list[Point]] = {}

    def _cell(self, x: float, y: float) -> Cell:
        return int(math.floor(x / self.test)), int(math.floor(y / self.test))

    def _inside(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.bounds
        return x0 <= x <= x1 and y0 <= y <= y1

    def _blocked(self, x: float, y: float, own: dict[Cell, list[tuple[float, float, int]]], k: int) -> bool:
        cx, cy = self._cell(x, y)
        for c in ((cx + a, cy + b) for a in (-1, 0, 1) for b in (-1, 0, 1)):
            for px, py in self.grid.get(c, ()):
                if (px - x) ** 2 + (py - y) ** 2 < self.test2:
                    return True
            for px, py, i in own.get(c, ()):
                if abs(i - k) > self.window and (px - x) ** 2 + (py - y) ** 2 < self.test2:
                    return True
        return False

    def _march(self, seed: Point, sign: int, own: dict[Cell, list[tuple[float, float, int]]]) -> list[Point]:
        """Points after ``seed`` going along ``sign`` times the field, registering them in ``own``."""
        x, y = seed
        points: list[Point] = []
        h = sign * STEP_MM
        px, py = self.field.direction(x, y)
        for k in count(1):  # ends: every new point keeps the test distance from all but recent points
            dx, dy = self.field.direction(x, y)
            mx, my = self.field.direction(x + h / 2 * dx, y + h / 2 * dy)
            nx, ny = x + h * mx, y + h * my
            turned_back = mx * px + my * py < 0  # stepped past a pole or saddle: the field points back
            if turned_back or not self._inside(nx, ny) or self._blocked(nx, ny, own, sign * k):
                break
            own.setdefault(self._cell(nx, ny), []).append((nx, ny, sign * k))
            points.append((nx, ny))
            x, y, px, py = nx, ny, mx, my
        return points

    def trace(self, seed: Point) -> list[Point] | None:
        """The streamline through ``seed``, or ``None`` if the seed is blocked or the line is too short."""
        if not self._inside(*seed) or self._blocked(*seed, {}, 0):
            return None
        own = {self._cell(*seed): [(seed[0], seed[1], 0)]}
        forward = self._march(seed, 1, own)
        backward = self._march(seed, -1, own)
        line = backward[::-1] + [seed] + forward
        return line if len(line) >= self.min_points else None

    def accept(self, line: list[Point]) -> None:
        for x, y in line:
            self.grid.setdefault(self._cell(x, y), []).append((x, y))

    def side_seeds(self, line: list[Point]) -> list[Point]:
        """Candidate seeds beside ``line`` on both sides, every ``SEED_STRIDE_MM`` of arc."""
        offset = SEED_FACTOR * self.test
        stride = max(1, round(SEED_STRIDE_MM / STEP_MM))
        seeds: list[Point] = []
        for i in range(1, len(line) - 1, stride):
            (ax, ay), (x, y), (bx, by) = line[i - 1], line[i], line[i + 1]
            tx, ty = bx - ax, by - ay
            n = math.hypot(tx, ty)
            nx, ny = -ty / n * offset, tx / n * offset
            seeds += [(x + nx, y + ny), (x - nx, y - ny)]
        return seeds


def _streamlines(p: FlowfieldParams, rng: np.random.Generator) -> list[list[Point]]:
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    tracer = _Tracer(p, bounds, _Field(p, bounds, rng))
    x0, y0, x1, y1 = bounds
    pitch = SEED_FACTOR * tracer.test
    gx, gy = np.meshgrid(np.arange(x0 + pitch / 2, x1, pitch), np.arange(y0 + pitch / 2, y1, pitch))
    grid_seeds = np.column_stack([gx.ravel(), gy.ravel()])[rng.permutation(gx.size)].tolist()
    lines: list[list[Point]] = []
    for gx_seed, gy_seed in grid_seeds:
        queue: deque[Point] = deque([(gx_seed, gy_seed)])
        while queue:
            line = tracer.trace(queue.popleft())
            if line is not None:
                tracer.accept(line)
                lines.append(line)
                queue.extend(tracer.side_seeds(line))
    return lines


def generate(params: FlowfieldParams) -> Pattern:
    """Build the flow-field pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    lines = _streamlines(p, np.random.default_rng(p.seed))

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    bands = [LineString(line).buffer(p.band_mm / 2).intersection(inner) for line in lines]
    cut = open_holes(bands, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    shapes = [ShapelyPolygon(c) for c in cut]
    sound = notch_free(shapes, p.min_feature_mm)
    holes: list[Polygon] = [cut[sound[i]] for i in separated([shapes[i] for i in sound], p.min_feature_mm)]

    meta: dict[str, object] = {
        "bands": len(holes),
        "field": p.field,
        "band_mm": p.band_mm,
        "spacing_mm": p.spacing_mm,
        "scale_mm": p.scale_mm,
        "min_length_mm": p.min_length_mm,
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "flowfield", meta)
