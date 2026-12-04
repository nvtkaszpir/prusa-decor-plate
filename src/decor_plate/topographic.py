"""Topographic map: contour lines of a random terrain as dashed white bands on black.

The terrain is a sum of random gaussian hills (and valleys) in a few octaves over the inner
rectangle, sampled on a fine grid and normalised to [0, 1].  ``terrain`` shapes that noise into
one of the classic landforms of procedural terrain and topographic maps: rolling ``hills``,
``ridges`` (Musgrave's ridged noise ``1 - |noise|`` of stretched hills: parallel mountain chains), ``islands``
(a few tall peaks rising from a flat sea, an archipelago) and ``crater`` (a volcano whose rim
drops into a caldera floor), see https://heredragonsabound.blogspot.com/2016/10/mountains.html.
Contour lines at multiples of ``interval`` become white bands of width ``band``; closed bands
would cut black islands out of the sheet, so every contour is broken into dashes separated by
black bridges (stencil style).

Why the contest rules hold:

* spacing: on each grid cell the bilinear interpolant's slope is bounded by the larger of the
  two parallel edge differences per axis, so ``L`` = max over cells of their hypot is a Lipschitz
  constant of the whole field.  Points on two levels ``interval = L * spacing`` apart are
  therefore >= ``spacing`` apart, and bands of neighbouring levels leave >= spacing - band
  >= min_feature of black between them;
* gap width: every dash is clipped to the inner rectangle and opened with a disk of radius
  >= min_gap / 2, so each white opening is at least min_gap wide;
* feature width: a hole that wraps around too-thin black (both arms of a dash on a hairpin bend)
  grows under a closing by min_feature / 2 and is dropped, and so is a hole whose dilation by
  min_feature / 2 (plus a small margin) encloses black (a dash curled around a small hilltop, its
  ends closer than min_feature: a peninsula on a thin neck); of two holes closer than min_feature
  (dashes of the same level near a saddle or on a tight curve) only the larger one is kept;
* connectivity: holes are disjoint, simply connected and inside the inner rectangle, so the
  material is one region together with the frame; bridges keep the black inside closed
  contours attached.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from contourpy import LineType, contour_generator
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import substring

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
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

GRID_MM = 0.5
"""Terrain sampling step."""

OCTAVES = 3
"""Hill layers; each has half the hill size of the previous one."""

PERSISTENCE = 0.4
"""Amplitude ratio between consecutive octaves."""

MIN_SIGMA_MM = 4 * GRID_MM
"""Smallest hill sigma the grid resolves well."""

HILL_PAD_SIGMAS = 3.0
"""Hill centres extend this many sigmas beyond the inner rectangle so edges look like the middle."""

MIN_SCALE_MM = 2 * 2 ** (OCTAVES - 1) * MIN_SIGMA_MM
"""Smallest ``scale_mm`` whose finest octave still has hills of ``MIN_SIGMA_MM``."""

RIDGE_STRETCH = 3.0
"""``ridges`` hills are this many times longer along the strike than across it."""

RIDGE_PERSISTENCE = 0.25
"""Weight ratio between consecutive folded octaves of ``ridges``; keeps the fine crests as subtle detail."""

ISLAND_SEA = 0.2
"""Sea level of ``islands``: the terrain is flat below it."""

ISLAND_NOISE = 0.15
"""Amplitude of the noise roughening the ``islands`` coastlines."""

ISLAND_CELL_SCALES = 1.5
"""``islands`` puts one peak in each cell of a grid about this many ``scale_mm`` on a side (at least two cells)."""

CRATER_RIM = 0.28
"""``crater`` rim radius as a fraction of the shorter inner side."""

CRATER_FLANK = 0.6
"""``crater`` outer flank run from the rim (height 1) down to 0, as a fraction of the shorter inner side."""

CRATER_WALL = 0.3
"""``crater`` inner wall run from the rim (height 1) down to 0, as a fraction of the shorter inner side."""

CRATER_FLOOR = 0.55
"""``crater`` flat caldera floor height relative to the rim."""

CRATER_NOISE = 0.06
"""Amplitude of the noise roughening the ``crater`` slopes."""

Terrain = Literal["hills", "ridges", "islands", "crater"]


@dataclass(frozen=True)
class TopographicParams:
    spacing_mm: float = 5.0  # minimum distance between neighbouring contour centrelines
    band_mm: float = 1.8  # white contour band width
    dash_mm: float = 40.0  # length of each white dash along the contour
    bridge_mm: float = 2.0  # black bridge between dashes
    scale_mm: float = 70.0  # feature size of the terrain
    seed: int = 0
    terrain: Terrain = "hills"  # hills | ridges (mountain chains) | islands (archipelago) | crater (caldera)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise such as 1.8 + 1.5 = 3.3000000000000003."""
    return math.ceil(round(value * 10, 9)) / 10


def _sigmas(scale_mm: float) -> list[float]:
    return [scale_mm / 2 / 2**k for k in range(OCTAVES)]


def _validate(p: TopographicParams) -> None:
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
    if p.scale_mm < MIN_SCALE_MM:
        raise ValueError(f"scale_mm {p.scale_mm:g} is too fine for the {GRID_MM:g} mm grid; use scale_mm >= {MIN_SCALE_MM:g}")


def _noise(p: TopographicParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(len(y), len(x)) signed sum of random gaussian hills and valleys over a few octaves."""
    z = np.zeros((y.size, x.size))
    for k, sigma in enumerate(_sigmas(p.scale_mm)):
        pad = HILL_PAD_SIGMAS * sigma
        lo_x, hi_x, lo_y, hi_y = x[0] - pad, x[-1] + pad, y[0] - pad, y[-1] + pad
        n = max(1, round((hi_x - lo_x) * (hi_y - lo_y) / (2 * sigma) ** 2))
        cx, cy = rng.uniform(lo_x, hi_x, n), rng.uniform(lo_y, hi_y, n)
        amplitude = rng.normal(0.0, PERSISTENCE**k, n)
        gx = np.exp(-((x[None, :] - cx[:, None]) ** 2) / (2 * sigma**2))
        gy = np.exp(-((y[:, None] - cy[None, :]) ** 2) / (2 * sigma**2))
        z += (gy * amplitude) @ gx
    return z


def _unit_noise(p: TopographicParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``_noise`` scaled so its largest magnitude is 1."""
    noise = _noise(p, x, y, rng)
    return noise / np.abs(noise).max()


def _ridges(p: TopographicParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Musgrave ridged noise over hills stretched ``RIDGE_STRETCH`` times along a random strike direction.

    Each octave is folded to ``1 - |noise|`` so its zero lines become sharp crests: long parallel mountain chains.
    """
    angle = rng.uniform(0.0, math.pi)
    dx, dy = x[None, :] - (x[0] + x[-1]) / 2, y[:, None] - (y[0] + y[-1]) / 2
    u = dx * math.cos(angle) + dy * math.sin(angle)
    v = dy * math.cos(angle) - dx * math.sin(angle)
    half = math.hypot(x[-1] - x[0], y[-1] - y[0]) / 2
    z = np.zeros((y.size, x.size))
    for k, sigma in enumerate(_sigmas(p.scale_mm)):
        sigma_u = RIDGE_STRETCH * sigma
        reach_u, reach_v = half + HILL_PAD_SIGMAS * sigma_u, half + HILL_PAD_SIGMAS * sigma
        n = max(1, round(reach_u * reach_v / (sigma_u * sigma)))
        cu, cv = rng.uniform(-reach_u, reach_u, n), rng.uniform(-reach_v, reach_v, n)
        amplitude = rng.normal(0.0, 1.0, n)
        octave = np.zeros_like(z)
        for a, c_u, c_v in zip(amplitude, cu, cv, strict=True):
            octave += a * np.exp(-((u - c_u) ** 2) / (2 * sigma_u**2) - (v - c_v) ** 2 / (2 * sigma**2))
        z += RIDGE_PERSISTENCE**k * (1 - np.abs(octave) / np.abs(octave).max())
    return z


def _peaks(p: TopographicParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Upper envelope of equally steep cones of height in [0.6, 1], one jittered inside each cell of a coarse grid.

    Equal steepness keeps the contour spacing even on every island instead of crowding on the steepest one;
    the grid (at least two cells, along the longer side) spreads the islands over the whole sheet.
    """
    w, h = x[-1] - x[0], y[-1] - y[0]
    cell = ISLAND_CELL_SCALES * p.scale_mm
    cols = max(2 if w >= h else 1, round(w / cell))
    rows = max(2 if h > w else 1, round(h / cell))
    col, row = np.meshgrid(np.arange(cols), np.arange(rows))
    cx = x[0] + (col.ravel() + rng.uniform(0.2, 0.8, cols * rows)) * w / cols
    cy = y[0] + (row.ravel() + rng.uniform(0.2, 0.8, cols * rows)) * h / rows
    height = rng.uniform(0.6, 1.0, cols * rows)
    d = np.hypot(x[None, None, :] - cx[:, None, None], y[None, :, None] - cy[:, None, None])
    return (height[:, None, None] - d / p.scale_mm).max(axis=0)


def _caldera(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Radial volcano: a straight outer flank up to a rim of height 1 and a steeper wall down to a flat floor."""
    w, h = x[-1] - x[0], y[-1] - y[0]
    side = min(w, h)
    cx = rng.uniform(x[0] + 0.4 * w, x[-1] - 0.4 * w)
    cy = rng.uniform(y[0] + 0.4 * h, y[-1] - 0.4 * h)
    r = np.hypot(x[None, :] - cx, y[:, None] - cy) - CRATER_RIM * side
    flank = np.maximum(1 - r / (CRATER_FLANK * side), 0.0)
    wall = np.maximum(1 + r / (CRATER_WALL * side), CRATER_FLOOR)
    return np.where(r > 0, flank, wall)


def _terrain(p: TopographicParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(len(y), len(x)) terrain of the requested landform, scaled to [0, 1]."""
    match p.terrain:
        case "hills":
            z = _noise(p, x, y, rng)
        case "ridges":
            z = _ridges(p, x, y, rng)
        case "islands":
            z = np.maximum(_peaks(p, x, y, rng) + ISLAND_NOISE * _unit_noise(p, x, y, rng), ISLAND_SEA)
        case "crater":
            z = _caldera(x, y, rng) + CRATER_NOISE * _unit_noise(p, x, y, rng)
    return (z - z.min()) / (z.max() - z.min())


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


def _dashes(line: LineString, closed: bool, p: TopographicParams) -> list[LineString]:
    """Split ``line`` into dashes close to ``dash_mm`` separated by ``bridge_mm``, evenly over its length.

    A closed loop gets as many bridges as dashes; an open line starts and ends with a dash.
    """
    length = line.length
    period = p.dash_mm + p.bridge_mm
    if closed:
        n = max(1, round(length / period))
        dash = length / n - p.bridge_mm
    else:
        n = max(1, round((length + p.bridge_mm) / period))
        dash = (length - (n - 1) * p.bridge_mm) / n
    if dash < p.band_mm:
        return []
    step = dash + p.bridge_mm
    return [substring(line, i * step, i * step + dash) for i in range(n)]


def _neck_free(shapes: list[ShapelyPolygon], min_feature_mm: float) -> list[int]:
    """Indices of ``shapes`` whose dilation by ``min_feature / 2`` (plus margin) encloses no black.

    A dash curled around a small hilltop whose ends come closer than ``min_feature`` leaves the black
    inside the curl hanging on a thin neck; the area-based ``notch_free`` closing misses it when the
    neck is only slightly too thin, since the closing then barely bridges the mouth.
    """
    if not shapes:
        return []
    dilated = shapely.buffer(np.array(shapes, dtype=object), min_feature_mm / 2 + FILLET_MARGIN_MM, quad_segs=QUAD_SEGS)
    return np.flatnonzero(shapely.get_num_interior_rings(dilated) == 0).tolist()


def generate(params: TopographicParams) -> Pattern:
    """Build the topographic pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    x = np.linspace(x0, x1, max(2, round((x1 - x0) / GRID_MM) + 1))
    y = np.linspace(y0, y1, max(2, round((y1 - y0) / GRID_MM) + 1))
    z = _terrain(p, x, y, np.random.default_rng(p.seed))

    interval = _max_slope(z, x[1] - x[0], y[1] - y[0]) * p.spacing_mm
    levels = interval * np.arange(1, math.ceil(1 / interval))
    dashes = [dash for line, closed in _contours(x, y, z, levels) for dash in _dashes(line, closed, p)]

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    bands = [dash.buffer(p.band_mm / 2, cap_style="flat").intersection(inner) for dash in dashes]
    cut = open_holes(bands, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    shapes = [ShapelyPolygon(c) for c in cut]
    neck_free = set(_neck_free(shapes, p.min_feature_mm))
    sound = [i for i in notch_free(shapes, p.min_feature_mm) if i in neck_free]
    holes: list[Polygon] = [cut[sound[i]] for i in separated([shapes[i] for i in sound], p.min_feature_mm)]

    meta: dict[str, object] = {
        "interval": round(interval, 4),
        "levels": len(levels),
        "dashes": len(holes),
        "spacing_mm": p.spacing_mm,
        "band_mm": p.band_mm,
        "dash_mm": p.dash_mm,
        "bridge_mm": p.bridge_mm,
        "scale_mm": p.scale_mm,
        "terrain": p.terrain,
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "topographic", meta)
