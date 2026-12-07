"""Flowing water: a stream around boulders, vortex streets, braided and meandering rivers, a waterfall.

Every flow paints a white (cut) mask on the ``fieldholes`` raster over the inner rectangle; ``flow``
picks the scene:

* ``stream``: black flow lines of a stream running left to right, parting around black boulders,
  with small spiral eddies standing in the wake of each boulder. The lines are the contours, ``pitch_mm``
  apart in the free stream, of the stream function of a uniform flow past circular cylinders (one
  doublet ``-r^2 dy / d^2`` per boulder and per eddy, faded out far away so distant bodies do not add
  up; https://en.wikipedia.org/wiki/Potential_flow_around_a_circular_cylinder). A pixel is black
  within half a line of a contour, measured as the level offset over the gradient. Where the flow
  speeds up and contours would crowd closer than a line plus the minimum gap, only every second
  (fourth, ...) contour is drawn, so lines merge the way evenly spaced streamlines do. Each eddy is an
  Archimedean spiral line inside a white moat; the flow parts around the moat as around a boulder.
  Two eddies sit behind each boulder, on alternate sides of its axis, as eddies are shed alternately.
* ``karman``: a von Karman vortex street (https://en.wikipedia.org/wiki/K%C3%A1rm%C3%A1n_vortex_street)
  behind a few small black bluff bodies: spiral vortices of alternating sense in two staggered rows
  (spacing ``a`` = ``STREET_PITCH`` body diameters, row distance ``h = 0.281 a``, von Karman's stable
  ratio), growing downstream. Each vortex is a spinning cylinder in the flow (a doublet plus a point
  vortex), so the flow lines weave between the rows, crowding on the side each vortex turns along.
* ``braided``: an aerial view of a braided river: a belt winding across the sheet, its banks just
  off the sheet, carries a bundle of white channel threads of varied width; each thread wanders
  across the belt (smooth noise about one gravel bar length, ``size_mm``, long), so neighbouring
  threads cross, split and rejoin around lens-shaped black gravel bars.
* ``meander``: meandering rivers drawn as white channels along Kinoshita curves
  (https://en.wikipedia.org/wiki/Meander, Kinoshita 1961) whose amplitude and wavelength drift from
  bend to bend. Wherever a loop's neck closes the loop is cut off: the river runs straight through the
  neck and the loop stays beside it as a crescent oxbow lake. The inner bank of every older bend
  carries point-bar scroll lines: white bands parallel to the channel, ``pitch_mm`` apart, as many as
  the bend is sharp, so they fade out towards the inflection points. The floodplain around the
  rivers is filled with older abandoned bends: horseshoe and arc scars of varied width (age) bulging
  across the valley, some with their own scroll lines, each placed on the emptiest spot left and
  sized to the room there, until no spot is farther than ``SCAR_EMPTY_MM`` from a feature.
* ``waterfall``: a falling curtain of vertical white strands of varied width, broken into dashes
  that grow shorter (and the breaks longer) lower down, dissolving at different heights into
  droplets that spread sideways as they fall, above a band of foam bubbles; the river above the lip
  is drawn as rows of ripple dashes.

Why the contest rules hold: the mask is cleaned as in ``metaballs``: the white is opened with a disk
of min_gap / 2, the black with a disk of min_feature / 2 (both plus the contour smoothing margin;
lines and bands are drawn ``LINE_MARGIN_MM`` wider than the minimum so they survive), and every
black component is joined to the frame by the bridges of a minimum spanning tree (spirals, bars,
the banks a channel splits apart). The cores of the black (farther than min_feature / 2 from the
white) are joined the same way, which widens every waist where two thick black parts meet at a
slant. The white is opened again, which only adds black. The white regions are vectorised (exteriors
only), clipped to the inner rectangle, opened with a disk of radius >= min_gap / 2, and holes closer
than min_feature are trimmed, larger first. So the holes are disjoint, simply connected, at least
min_gap wide, >= min_feature apart and inside the inner rectangle, and the material is one region
together with the frame.

Implemented from scratch for this project.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree

from decor_plate.fieldholes import RASTER_MM, join_black, opening, radius_px, regions, separate_holes
from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Flow = Literal["stream", "karman", "braided", "meander", "waterfall"]

DEFAULT_SIZE_MM: dict[Flow, float] = {
    "stream": 26.0,
    "karman": 14.0,
    "braided": 30.0,
    "meander": 9.0,
    "waterfall": 4.0,
}
"""Key size per flow when ``size_mm`` is 0: largest boulder, bluff body, gravel bar length, channel
width, widest strand."""

MIN_SIZE_PITCHES: dict[Flow, float] = {"stream": 2.0, "karman": 2.0, "braided": 2.0, "meander": 0.0, "waterfall": 0.0}
"""Smallest ``size_mm`` per flow in pitches, so the flow lines visibly part around a body and the braided
threads do not zigzag; never below the narrowest white band."""

LINE_MARGIN_MM = 0.3
"""Black lines and white bands are drawn this much wider than the minimum so they survive the raster cleanup."""

NOISE_MM = 1.0
"""Cell size of the coarse grids smooth noise is drawn on before it is interpolated onto the raster."""

WOBBLE_MM = 1.0
"""Amplitude of the slow wobble added to the stream function of ``stream`` and ``karman``."""

WOBBLE_SIGMA_MM = 30.0
"""Smoothing of the wobble."""

OCTAVE_SIGMA_MM = 2.0
"""Smoothing of the flow speed that decides where flow lines merge or split."""

BOULDER_AREA = 13.0
"""Inner area per boulder, in squared ``size_mm``."""

BOULDER_RADIUS = (0.55, 1.0)
"""Boulder radius range as a fraction of ``size_mm / 2``."""

BOULDER_ATTEMPTS = 3000
"""Random boulder placements tried before settling for fewer boulders."""

WAKE_LENGTH = 3.5
"""Boulders keep out of each other's wakes: this many summed radii downstream."""

DOUBLET_REACH = 4.0
"""A boulder's doublet fades out between this many and twice this many radii."""

EDDIES = ((2.1, 0.6, 0.8), (3.7, -0.55, 0.65))
"""Wake eddies behind a boulder: centre (downstream, off the axis) and spiral radius, in boulder radii.

The first eddy sits on a random side of the axis, the second on the other one, a little further and
smaller, as eddies are shed alternately."""

STREET_SPACING_MM = 110.0
"""Inner height per vortex street of ``karman``."""

STREET_JITTER = 0.1
"""Street centre jitter as a share of the band each street runs in."""

STREET_START = 0.12
"""Bluff body position range, as a share of the inner width from the left edge."""

STREET_LEAD = 1.3
"""First vortex distance behind the body centre, in body diameters."""

STREET_PITCH = 5.5
"""Vortex spacing ``a`` along a street, in body diameters."""

STREET_RATIO = 0.281
"""Von Karman's stable row spacing ``h / a``."""

VORTEX_CORE = 0.13
"""Spiral radius of the first vortex, in vortex spacings ``a``."""

VORTEX_GROWTH = 0.1
"""Spiral radius growth per vortex downstream."""

VORTEX_SPIN = 0.5
"""Rim speed of the circulation around a ``karman`` vortex cylinder, relative to the free stream (wake eddies
of ``stream`` do not spin: their pairs would add up to a drift across the sheet)."""

BELT_SHARE = 1.2
"""Braided belt width as a share of the inner height: the banks run off the sheet, so the channels fill it."""

BELT_WAVE = (0.07, 1.3)
"""Braided belt centreline amplitude (share of the inner height) and wavelength (share of the inner width)."""

BAR_SIGMA = 0.75
"""Smoothing of the threads' wander in bar lengths (``size_mm``): neighbouring threads cross about once per bar length."""

THREAD_SPACING_MM = 9.0
"""Belt width per channel thread."""

THREAD_WANDER = 1.3
"""Largest thread wander across the belt, in thread spacings: neighbouring threads cross, split and rejoin."""

THREAD_WIDE_MM = 10.0
"""Widest channel thread (the narrowest is the minimum gap plus the drawing margin)."""

MEANDER_SPACING_MM = 120.0
"""Inner height per meandering river."""

MEANDER_WAVE = 1.6
"""Channel length of one meander wave (two bends), in the heights of the band each river winds in."""

MEANDER_STRETCH = (0.75, 1.25)
"""Range of the wave-to-wave wavelength factor."""

MEANDER_ANGLE = (1.4, 2.1)
"""Range of the Kinoshita amplitude ``theta_0`` (radians): above about 1.6 the loops nearly close."""

KINOSHITA = (1 / 64, 1 / 32)
"""Kinoshita skewness and flatness coefficients ``J_s``, ``J_f``."""

MEANDER_STEP_MM = 0.2
"""Sampling step along a river centreline."""

CUTOFF_NECK = 2.2
"""A loop is cut off where two centreline points this many channel widths apart (or closer) are far apart along the river."""

OXBOW_TRIM = (1.4, 0.15)
"""Each oxbow end is trimmed by this many channel widths plus this share of the loop, leaving a crescent lake
apart from the new channel."""

OXBOW_WIDTH = 0.8
"""Oxbow lake width relative to the channel."""

SCROLL_LINES = 6
"""Most scroll lines on the inner bank of a bend."""

SCROLL_SIGMA = 0.08
"""Smoothing of the centreline curvature that sizes the scroll bars, in meander wavelengths."""

SCROLL_FULL = 0.6
"""Share of a river's peak (smoothed) curvature from which a bend carries all its scroll lines."""

FLOOD_GRID_MM = 1.0
"""Cell size of the coarse occupancy grid that finds empty floodplain for abandoned channel scars."""

SCAR_EMPTY_MM = 10.5
"""Scars are added until no floodplain point is farther than this from a river feature."""

SCAR_ATTEMPTS = 300
"""Most empty spots tried for scars."""

SCAR_MIN_MM = 4.5
"""Smallest scar radius (centreline); emptier spots too small for one are left black."""

SCAR_WIDTH = (0.25, 0.6)
"""Scar (abandoned channel) width range relative to the channel (never below the narrowest white band)."""

SCAR_SPAN = (2.6, 4.6)
"""Angular span range (radians) of a scar: an abandoned bend, from a shallow arc to a horseshoe."""

SCAR_STRETCH = (1.2, 1.8)
"""Scar elongation along the valley (x)."""

SCAR_TILT = 0.3
"""Standard deviation (radians) of a scar's bulge direction from straight across the valley."""

SCAR_LINES = 4
"""Most scroll lines inside a scar."""

WATERFALL_LIP = 0.1
"""Lip height (share of the inner height) where the strands start; above it the river runs towards the edge."""

WATERFALL_SPRAY = (0.55, 0.78)
"""Range (share of the inner height) where a strand breaks up into droplets."""

WATERFALL_FOAM = 0.87
"""Share of the inner height where the foam band at the bottom starts."""

STRAND_DASH_MM = (12.0, 90.0)
"""Strand dash length at the bottom and at the top of the curtain (each drawn times 0.5 to 1.5)."""

STRAND_BREAK_MM = 1.5
"""Mean extra black, beyond a line, between two dashes of a strand."""

STRAND_SWAY = (1.2, 90.0)
"""Amplitude and wavelength (mm) of the slow sideways sway of the curtain."""

RIPPLE_DASH_MM = (8.0, 30.0)
"""Length range of the ripple dashes on the river above the lip."""

DROPS_PER_STRAND = 6
"""Droplets each strand sheds into the spray."""

DROP_SPREAD = 0.25
"""Sideways spread of the droplets per mm of fall below the strand's end."""

DROP_STRETCH = (1.2, 2.2)
"""Droplet height over width."""

FOAM_COVER = 0.7
"""Bubbles per foam band area, as the summed bubble area over the band area."""

FOAM_RADIUS_MM = (1.0, 2.8)
"""Foam bubble radius range."""


Disk = tuple[float, float, float]
"""Boulder or bluff body ``(cx, cy, r)``."""

Vortex = tuple[float, float, float, float]
"""Spiral eddy or vortex ``(cx, cy, reach, sense)``; ``sense`` +1 or -1 sets the way the spiral winds."""


@dataclass(frozen=True)
class WaterflowParams:
    flow: Flow = "stream"  # stream (flow lines around boulders, wake eddies) | karman (vortex street) | braided (channels around gravel bars) | meander (river loops, oxbows, scroll bars) | waterfall (strands breaking into spray and foam)
    pitch_mm: float = 5.0  # flow line spacing (stream, karman), scroll line spacing (meander), mean strand spacing (waterfall)
    line_mm: float = 1.5  # black line between flow lines, scroll lines and strand dashes (drawn at least min_feature + 0.3 wide)
    size_mm: float = 0.0  # key size; 0 picks the flow default (largest boulder 26, bluff body 14, gravel bar length 30, channel width 9, widest strand 4)
    seed: int = 0  # random seed of boulders, bodies, rivers, threads and strands
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def size_mm(p: WaterflowParams) -> float:
    """Effective key size: ``size_mm`` or the flow default."""
    return p.size_mm or DEFAULT_SIZE_MM[p.flow]


def drawn_line_mm(p: WaterflowParams) -> float:
    """Width the black lines are drawn at: ``line_mm``, at least the minimum feature plus the cleanup margin."""
    return max(p.line_mm, p.min_feature_mm + LINE_MARGIN_MM)


def _round_up(value: float) -> float:
    return math.ceil(value * 10 - 1e-9) / 10


def _validate(p: WaterflowParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    least = drawn_line_mm(p) + p.min_gap_mm + LINE_MARGIN_MM
    if p.pitch_mm < least:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves less than the min gap {p.min_gap_mm:g} mm of white between"
            f" {drawn_line_mm(p):g} mm lines; use pitch_mm >= {_round_up(least):g} or a thinner line_mm"
        )
    if p.size_mm < 0:
        raise ValueError(f"size_mm must be >= 0 (0 picks the flow default), got {p.size_mm:g}")
    smallest = max(MIN_SIZE_PITCHES[p.flow] * p.pitch_mm, p.min_gap_mm + LINE_MARGIN_MM)
    if p.size_mm and p.size_mm < smallest:
        raise ValueError(f"size_mm {p.size_mm:g} is too small for {p.flow}; use size_mm >= {_round_up(smallest):g}")


@dataclass(frozen=True)
class _Canvas:
    x: np.ndarray  # pixel centre x (mm) of the padded raster
    y: np.ndarray  # pixel centre y (mm) of the padded raster
    X: np.ndarray  # x as a row (broadcasts over the raster)
    Y: np.ndarray  # y as a column
    pad: int  # black pixels around the inner rectangle (the frame)
    bounds: tuple[float, float, float, float]  # inner rectangle


def _canvas(p: WaterflowParams) -> _Canvas:
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = bounds
    nx, ny = round((x1 - x0) / RASTER_MM), round((y1 - y0) / RASTER_MM)
    pad = math.ceil(radius_px(p.min_feature_mm)) + 2  # deep enough for the frame to survive the black opening
    x = (x0 + (np.arange(nx + 2 * pad) - pad + 0.5) * RASTER_MM).astype(np.float32)
    y = (y0 + (np.arange(ny + 2 * pad) - pad + 0.5) * RASTER_MM).astype(np.float32)
    return _Canvas(x, y, x[None, :], y[:, None], pad, bounds)


def _upsample(coarse: np.ndarray, gx: np.ndarray, gy: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of ``coarse`` (sampled at ``gx``, ``gy``) at the raster pixel centres ``x``, ``y``."""

    def weights(g: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        i = np.clip(np.searchsorted(g, t) - 1, 0, len(g) - 2)
        return i, ((t - g[i]) / (g[i + 1] - g[i])).astype(np.float32)

    ix, wx = weights(gx, x)
    rows = coarse[:, ix] * (1 - wx) + coarse[:, ix + 1] * wx
    iy, wy = weights(gy, y)
    return rows[iy] * (1 - wy)[:, None] + rows[iy + 1] * wy[:, None]


def _noise(c: _Canvas, sigma_mm: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """Smooth noise of unit peak magnitude on the raster; ``sigma_mm`` is (along y, along x)."""
    gx = np.arange(c.x[0] - NOISE_MM, c.x[-1] + 2 * NOISE_MM, NOISE_MM)
    gy = np.arange(c.y[0] - NOISE_MM, c.y[-1] + 2 * NOISE_MM, NOISE_MM)
    z = ndimage.gaussian_filter(rng.standard_normal((len(gy), len(gx))), (sigma_mm[0] / NOISE_MM, sigma_mm[1] / NOISE_MM), mode="wrap")
    return _upsample((z / np.abs(z).max()).astype(np.float32), gx, gy, c.x, c.y)


def _lines(psi: np.ndarray, p: WaterflowParams) -> np.ndarray:
    """White between contours of the stream function ``psi``; black within half a drawn line of a contour.

    In the free stream (unit speed) the contours are the multiples of ``pitch_mm``. Where the flow
    speeds up (the gradient grows) and contours would crowd closer than a line plus the minimum gap,
    only every second (fourth, ...) contour is drawn, so lines merge into one the way evenly spaced
    streamlines do.
    The distance to the nearest drawn contour is the level offset over the gradient magnitude.
    """
    gy, gx = np.gradient(psi, RASTER_MM)
    speed = np.maximum(np.hypot(gx, gy), np.float32(1e-6))
    tightest = drawn_line_mm(p) + p.min_gap_mm + LINE_MARGIN_MM
    smooth = ndimage.gaussian_filter(speed, OCTAVE_SIGMA_MM / RASTER_MM)  # steadier line ends
    crowd = np.ceil(np.log2(smooth * np.float32(tightest / p.pitch_mm)))
    octave = np.clip(crowd, 0, 12)
    unit = np.float32(p.pitch_mm) * np.exp2(octave)
    level = psi / unit
    offset = np.abs(level - np.round(level)) * unit
    return offset > np.float32(drawn_line_mm(p) / 2) * speed


def _boulders(p: WaterflowParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> list[Disk]:
    """Boulders ``(cx, cy, r)`` thrown at random, clear of each other and of each other's wakes."""
    x0, y0, x1, y1 = bounds
    big = size_mm(p) / 2
    target = max(1, round((x1 - x0) * (y1 - y0) / (BOULDER_AREA * size_mm(p) ** 2)))
    out: list[Disk] = []
    for _ in range(BOULDER_ATTEMPTS):
        if len(out) >= target:
            break
        r = big * rng.uniform(*BOULDER_RADIUS)
        lo, hi = x0 + r + p.pitch_mm, x1 - 2 * r
        top, bottom = y0 + r + p.pitch_mm, y1 - r - p.pitch_mm
        cx, cy = rng.uniform(lo, max(lo, hi)), rng.uniform(top, max(top, bottom))
        if hi < lo or bottom < top:
            continue
        clear = True
        for ox, oy, o in out:
            reach, dx, dy = r + o, cx - ox, cy - oy
            if math.hypot(dx, dy) < reach + 3 * p.pitch_mm or (abs(dy) < reach + p.pitch_mm and abs(dx) < WAKE_LENGTH * reach):
                clear = False
                break
        if clear:
            out.append((cx, cy, r))
    return out


def _window(c: _Canvas, cx: float, cy: float, reach: float) -> tuple[slice, slice]:
    """Raster rows and columns within ``reach`` of ``(cx, cy)`` (a square window)."""
    rows = slice(*np.searchsorted(c.y, (cy - reach, cy + reach)))
    cols = slice(*np.searchsorted(c.x, (cx - reach, cx + reach)))
    return rows, cols


def _psi(c: _Canvas, bodies: list[tuple[float, float, float, float]], rng: np.random.Generator) -> np.ndarray:
    """Stream function of a slowly wobbling uniform flow along x past spinning cylinders ``(cx, cy, r, spin)``.

    Each cylinder adds a doublet ``-r^2 dy / d^2``, faded out between ``DOUBLET_REACH`` and twice that
    many radii so far bodies do not add up, and a point vortex ``spin r log(d / r)`` whose speed at the
    rim is ``spin`` times the free stream (a rotating cylinder: the flow lines part around it, crowding
    on the side it turns along). Inside a cylinder the flow is held at its rim value.
    """
    psi = c.Y - np.float32(c.bounds[1]) + np.float32(WOBBLE_MM) * _noise(c, (WOBBLE_SIGMA_MM, WOBBLE_SIGMA_MM), rng)
    for cx, cy, r, spin in bodies:
        rows, cols = _window(c, cx, cy, 2 * DOUBLET_REACH * r)
        dx, dy = c.X[:, cols] - np.float32(cx), c.Y[rows] - np.float32(cy)
        d = np.maximum(np.hypot(dx, dy), np.float32(r))
        t = np.clip(d / np.float32(DOUBLET_REACH * r) - 1, 0, 1)
        psi[rows, cols] -= np.float32(r * r) * dy / (d * d) * (1 - t * t * (3 - 2 * t))
        if spin:
            d = np.maximum(np.hypot(c.X - np.float32(cx), c.Y - np.float32(cy)), np.float32(r))
            psi += np.float32(spin * r) * np.log(d / np.float32(r))
    return psi


def _spiral(c: _Canvas, white: np.ndarray, cx: float, cy: float, reach: float, sense: float, p: WaterflowParams) -> None:
    """Draw an Archimedean spiral line ``pitch_mm`` apart within ``reach`` of ``(cx, cy)``, ringed by a white moat.

    The moat is one white band (``pitch_mm`` less a line) wide; the spinning cylinder the flow lines
    part around is the spiral plus its moat, so the lines stay clear of the spiral.
    """
    rows, cols = _window(c, cx, cy, reach + _moat(p))
    dx, dy = c.X[:, cols] - np.float32(cx), c.Y[rows] - np.float32(cy)
    r = np.hypot(dx, dy)
    turn = np.float32(sense / (2 * math.pi)) * np.arctan2(dy, dx)
    phase = r / np.float32(p.pitch_mm) - turn
    offset = np.abs(phase - np.round(phase)) * np.float32(p.pitch_mm)
    spiral = (offset > np.float32(drawn_line_mm(p) / 2)) | (r >= np.float32(reach))
    white[rows, cols] = np.where(r < np.float32(reach + _moat(p)), spiral, white[rows, cols])


def _moat(p: WaterflowParams) -> float:
    return p.pitch_mm - drawn_line_mm(p)


def _flow(
    p: WaterflowParams,
    c: _Canvas,
    rocks: list[Disk],
    vortices: list[Vortex],
    spin: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Flow lines around black ``rocks`` ``(cx, cy, r)`` and spiral ``vortices`` ``(cx, cy, reach, sense)`` spinning at ``spin``."""
    moat = _moat(p)
    bodies = [(cx, cy, r, 0.0) for cx, cy, r in rocks]
    bodies += [(cx, cy, reach + moat, sense * spin) for cx, cy, reach, sense in vortices]
    white = _lines(_psi(c, bodies, rng), p)
    for vortex in vortices:
        _spiral(c, white, *vortex, p)
    for cx, cy, r in rocks:
        rows, cols = _window(c, cx, cy, r)
        white[rows, cols] &= (c.X[:, cols] - np.float32(cx)) ** 2 + (c.Y[rows] - np.float32(cy)) ** 2 >= np.float32(r * r)
    return white


def wake(p: WaterflowParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> tuple[list[Disk], list[Vortex]]:
    """Boulders of ``stream`` and the two spiral eddies behind each, on alternate sides of its axis."""
    boulders = _boulders(p, bounds, rng)
    eddies = []
    for cx, cy, r in boulders:
        side = rng.choice((-1.0, 1.0))
        eddies += [(cx + ex * r, cy + side * ey * r, er * r, math.copysign(side, ey)) for ex, ey, er in EDDIES]
    return boulders, eddies


def street(p: WaterflowParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> tuple[list[Disk], list[list[Vortex]]]:
    """Bluff bodies of ``karman`` and, per body, its vortex street in downstream order.

    Consecutive vortices of a street alternate between the rows (and their sense); neighbouring
    streets start on opposite rows.
    """
    x0, y0, x1, y1 = bounds
    d = size_mm(p)
    count = max(1, round((y1 - y0) / STREET_SPACING_MM))
    band = (y1 - y0) / count
    a = STREET_PITCH * d
    h = STREET_RATIO * a
    bodies, streets = [], []
    first = rng.choice((-1.0, 1.0))
    for i in range(count):
        cy = y0 + (i + 0.5 + rng.uniform(-STREET_JITTER, STREET_JITTER)) * band
        cx = x0 + d / 2 + p.pitch_mm + rng.uniform(0.0, STREET_START) * (x1 - x0)
        bodies.append((cx, cy, d / 2))
        side = first if i % 2 == 0 else -first
        vortices, k = [], 0
        while (vx := cx + STREET_LEAD * d + k * a / 2) < x1 + a / 2:
            vortices.append((vx, cy + side * h / 2, VORTEX_CORE * a * (1 + VORTEX_GROWTH * k), side))
            side, k = -side, k + 1
        streets.append(vortices)
    return bodies, streets


def _stream(p: WaterflowParams, c: _Canvas, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, object]]:
    boulders, eddies = wake(p, c.bounds, rng)
    return _flow(p, c, boulders, eddies, 0.0, rng), {"boulders": len(boulders), "eddies": len(eddies)}


def _karman(p: WaterflowParams, c: _Canvas, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, object]]:
    bodies, streets = street(p, c.bounds, rng)
    vortices = [v for s in streets for v in s]
    return _flow(p, c, bodies, vortices, VORTEX_SPIN, rng), {"streets": len(streets), "vortices": len(vortices)}


def _smooth_walk(n: int, sigma_px: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth 1-D noise of unit peak magnitude, ``n`` samples long."""
    z = ndimage.gaussian_filter1d(rng.standard_normal(n + int(6 * sigma_px)), sigma_px)[int(3 * sigma_px) : int(3 * sigma_px) + n]
    return (z / np.abs(z).max()).astype(np.float32)


def _braided(p: WaterflowParams, c: _Canvas, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, object]]:
    x0, y0, x1, y1 = c.bounds
    height, width = y1 - y0, x1 - x0
    amp, wave = BELT_WAVE
    phase = rng.uniform(0, 2 * math.pi)
    centre = np.float32((y0 + y1) / 2 + amp * height * math.sin(phase)) + np.float32(amp * height) * np.sin(
        (c.x - np.float32(x0)) / np.float32(wave * width) * np.float32(2 * math.pi) + np.float32(phase + math.pi)
    )
    half = BELT_SHARE * height / 2
    count = max(2, round(2 * half / THREAD_SPACING_MM))
    sigma_px = size_mm(p) * BAR_SIGMA / RASTER_MM
    spacing = 2 * half / count
    narrow, wide = p.min_gap_mm + LINE_MARGIN_MM, max(p.min_gap_mm + LINE_MARGIN_MM, THREAD_WIDE_MM)
    white = np.zeros((len(c.y), len(c.x)), bool)
    for base in np.linspace(-1, 1, count + 2)[1:-1]:
        wander = np.float32(half * base) + np.float32(THREAD_WANDER * spacing) * _smooth_walk(len(c.x), sigma_px, rng)
        line = centre + np.clip(wander, np.float32(-half), np.float32(half))  # threads reaching a bank run along it
        slope = np.gradient(line, RASTER_MM)
        grow = (1 + _smooth_walk(len(c.x), sigma_px, rng)) / 2
        reach = (narrow + (wide - narrow) * grow**2) / 2 * np.sqrt(1 + slope * slope)
        white |= np.abs(c.Y - line[None, :]) < reach[None, :]
    return white, {"belt_mm": round(2 * half, 4), "threads": count}


def _kinoshita(wavelength: float, length_mm: float, rng: np.random.Generator) -> np.ndarray:
    """Points ``MEANDER_STEP_MM`` apart along a Kinoshita meander of channel ``wavelength``, its ends on the x axis.

    The direction is ``theta = t0 sin(phi) + t0^3 (J_s cos(3 phi) - J_f sin(3 phi))`` with ``phi`` the
    arc length over the wavelength times 2 pi; ``t0`` (within ``MEANDER_ANGLE``) and the wavelength
    (times ``MEANDER_STRETCH``) drift from wave to wave. The curve is extended until it advances
    ``length_mm`` and turned so its ends lie on the x axis.
    """
    lo, hi = MEANDER_ANGLE
    js, jf = KINOSHITA
    phase = rng.uniform(0, 2 * math.pi)
    knots = rng.uniform(lo, hi, 2)
    stretch = rng.uniform(*MEANDER_STRETCH, 2)
    while True:
        waves = len(knots)
        s = np.arange(round(waves * wavelength / MEANDER_STEP_MM)) * MEANDER_STEP_MM
        t0 = np.interp(s / wavelength, np.arange(waves), knots)
        phi = np.cumsum(2 * math.pi * MEANDER_STEP_MM / (wavelength * np.interp(s / wavelength, np.arange(waves), stretch))) + phase
        theta = t0 * np.sin(phi) + t0**3 * (js * np.cos(3 * phi) - jf * np.sin(3 * phi))
        xy = np.column_stack([np.cumsum(np.cos(theta)), np.cumsum(np.sin(theta))]) * MEANDER_STEP_MM
        if np.hypot(*(xy[-1] - xy[0])) >= length_mm:
            break
        knots = np.append(knots, rng.uniform(lo, hi))
        stretch = np.append(stretch, rng.uniform(*MEANDER_STRETCH))
    turn = -math.atan2(*(xy[-1] - xy[0])[::-1])
    rot = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    return (xy - xy[0]) @ rot.T


def _cut_off(path: np.ndarray, neck_mm: float, loop_mm: float) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Cut off every loop whose neck closes to ``neck_mm``.

    Returns the shortened path, a mask of its new (cut-through) samples and the cut loops (oxbows).
    """
    oxbows = []
    fresh = np.zeros(len(path), bool)
    gap = round(loop_mm / MEANDER_STEP_MM)
    while True:
        pairs = cKDTree(path).query_pairs(neck_mm, output_type="ndarray")
        pairs = pairs[pairs[:, 1] - pairs[:, 0] > gap] if len(pairs) else pairs
        if not len(pairs):
            return path, fresh, oxbows
        i = int(pairs[:, 0].min())
        j = int(pairs[pairs[:, 0] == i, 1].max())
        oxbows.append(path[i : j + 1])
        bridge = np.linspace(path[i], path[j], max(2, round(np.hypot(*(path[j] - path[i])) / MEANDER_STEP_MM) + 1))
        path = np.concatenate([path[: i + 1], bridge[1:-1], path[j:]])
        fresh = np.concatenate([fresh[: i + 1], np.ones(len(bridge) - 2, bool), fresh[j:]])


def _curvature(path: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit tangents and curvature (smoothed over ``sigma`` samples) along ``path``."""
    d = np.gradient(path, axis=0)
    tangent = d / np.hypot(d[:, 0], d[:, 1])[:, None]
    heading = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    curvature = np.gradient(ndimage.gaussian_filter1d(heading, max(sigma, 1.0), mode="nearest")) / MEANDER_STEP_MM
    return tangent, curvature


def _channels(p: WaterflowParams, c: _Canvas, points: list[np.ndarray], tangents: list[np.ndarray], reach: list[np.ndarray]) -> np.ndarray:
    """White channels around the centrelines ``points`` and scroll lines on their inner banks.

    ``reach`` holds per point the channel half width and how far its scroll lines reach; ``tangents``
    are signed by the curvature, so the inner bank is the side they turn towards. Every pixel takes
    the centreline point nearest to it (one distance transform).
    """
    xy, turn, extent = np.concatenate(points), np.concatenate(tangents), np.concatenate(reach)
    col = np.round((xy[:, 0] - c.x[0]) / RASTER_MM).astype(int)
    row = np.round((xy[:, 1] - c.y[0]) / RASTER_MM).astype(int)
    keep = (col >= 0) & (col < len(c.x)) & (row >= 0) & (row < len(c.y))
    owner = np.full((len(c.y), len(c.x)), -1, np.int32)
    owner[row[keep], col[keep]] = np.flatnonzero(keep)
    distance, (ny, nx) = ndimage.distance_transform_edt(owner < 0, return_indices=True)
    nearest = owner[ny, nx]
    del ny, nx
    distance = distance.astype(np.float32) * np.float32(RASTER_MM)
    half, bars = extent[nearest, 0].astype(np.float32), extent[nearest, 1].astype(np.float32)
    t = turn[nearest].astype(np.float32)
    dx, dy = c.X - xy[nearest, 0].astype(np.float32), c.Y - xy[nearest, 1].astype(np.float32)
    inner = t[..., 0] * dy - t[..., 1] * dx > 0
    del t, dx, dy
    bank = distance - half
    level = bank / np.float32(p.pitch_mm)
    scroll = inner & (bank < bars) & (bank > 0) & ((level - np.floor(level)) * np.float32(p.pitch_mm) > np.float32(drawn_line_mm(p)))
    return (distance < half) | scroll


def _stamp(occupied: np.ndarray, origin: tuple[float, float], xy: np.ndarray, radius: np.ndarray) -> None:
    """Mark the coarse cells within ``radius`` of each point ``xy`` (mm) as occupied (in place)."""
    gx0, gy0 = origin
    h, w = occupied.shape
    for (x, y), r in zip(xy, radius, strict=True):
        i0, i1 = max(0, int((y - r - gy0) / FLOOD_GRID_MM)), min(h, int((y + r - gy0) / FLOOD_GRID_MM) + 1)
        j0, j1 = max(0, int((x - r - gx0) / FLOOD_GRID_MM)), min(w, int((x + r - gx0) / FLOOD_GRID_MM) + 1)
        if i0 >= i1 or j0 >= j1:
            continue
        cy = gy0 + (np.arange(i0, i1) + 0.5) * FLOOD_GRID_MM
        cx = gx0 + (np.arange(j0, j1) + 0.5) * FLOOD_GRID_MM
        occupied[i0:i1, j0:j1] |= (cx[None, :] - x) ** 2 + (cy[:, None] - y) ** 2 <= r * r


def _scars(p: WaterflowParams, c: _Canvas, white: np.ndarray, rng: np.random.Generator) -> list[tuple[np.ndarray, float, np.ndarray]]:
    """Abandoned channel scars ``(centreline, width, scroll reach)`` filling the empty floodplain around ``white``.

    The scars are horseshoe arcs of older, abandoned bends, each centred on the emptiest spot left
    (found on a coarse occupancy grid of the white drawn so far) and sized to the room there, of
    varied width (age) and with up to ``SCAR_LINES`` scroll lines on the inner bank, until no spot is
    farther than ``SCAR_EMPTY_MM`` from a feature. Spots inside a horseshoe take smaller, nested scars.
    """
    x0, y0, x1, y1 = c.bounds
    gap = drawn_line_mm(p) + p.min_gap_mm
    narrow = p.min_gap_mm + LINE_MARGIN_MM
    w = size_mm(p)
    k = round(FLOOD_GRID_MM / RASTER_MM)
    rows, cols = (len(c.y) - 2 * c.pad) // k, (len(c.x) - 2 * c.pad) // k
    inside = white[c.pad : c.pad + rows * k, c.pad : c.pad + cols * k]
    occupied = inside.reshape(rows, k, cols, k).any(axis=(1, 3))
    origin = (float(c.x[c.pad]) - RASTER_MM / 2, float(c.y[c.pad]) - RASTER_MM / 2)
    scars = []
    for _ in range(SCAR_ATTEMPTS):
        room = ndimage.distance_transform_edt(~occupied) * FLOOD_GRID_MM - gap
        best = int(np.argmax(room))
        free = float(room.flat[best])
        if free < SCAR_EMPTY_MM:
            break
        i, j = divmod(best, cols)
        cx, cy = origin[0] + (j + 0.5) * FLOOD_GRID_MM, origin[1] + (i + 0.5) * FLOOD_GRID_MM
        width = max(narrow, w * rng.uniform(*SCAR_WIDTH))
        stretch = rng.uniform(*SCAR_STRETCH)
        radius = (free * rng.uniform(0.8, 1.0) - width / 2) / stretch
        if radius < SCAR_MIN_MM:
            _stamp(occupied, origin, np.array([[cx, cy]]), np.array([free + gap]))
            continue
        span = rng.uniform(*SCAR_SPAN)
        t = np.linspace(0, 1, max(8, round(span * radius * stretch / MEANDER_STEP_MM)))
        bulge = rng.choice((-1.0, 1.0)) * math.pi / 2 + rng.normal(0, SCAR_TILT)  # bends bulge across the valley
        angle = bulge + span * (t - 0.5)
        unit = np.column_stack([stretch * np.cos(angle), np.sin(angle)])
        arc = np.array([cx, cy]) + radius * unit
        lines = min(int(rng.integers(0, SCAR_LINES + 1)) * p.pitch_mm, max(0.0, radius - width / 2 - p.pitch_mm))
        bars = lines * np.sqrt(np.sin(math.pi * t))
        scars.append((arc, width, bars))
        _stamp(occupied, origin, arc, np.full(len(arc), width / 2))
        inward = np.array([cx, cy]) + (radius - width / 2 - bars[:, None] / 2) * unit  # the scroll lines inside
        _stamp(occupied, origin, inward, bars / 2)
    return scars


def _meander(p: WaterflowParams, c: _Canvas, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, object]]:
    x0, y0, x1, y1 = c.bounds
    w = size_mm(p)
    rivers = max(1, round((y1 - y0) / MEANDER_SPACING_MM))
    band = (y1 - y0) / rivers
    margin = 2 * w + SCROLL_LINES * p.pitch_mm
    wavelength = MEANDER_WAVE * band
    sigma = SCROLL_SIGMA * wavelength / MEANDER_STEP_MM
    points, tangents, reach = [], [], []

    def add(line: np.ndarray, width: float, bars: np.ndarray, curvature: np.ndarray, tangent: np.ndarray) -> None:
        points.append(line)
        tangents.append(tangent * np.sign(curvature)[:, None])
        reach.append(np.column_stack([np.full(len(line), width / 2), bars]))

    cutoffs = 0
    for i in range(rivers):
        path = _kinoshita(wavelength, x1 - x0 + 2 * margin, rng)
        path = path + np.array([x0 - margin, y0 + (i + 0.5) * band - float(np.median(path[:, 1]))])
        path, fresh, oxbows = _cut_off(path, CUTOFF_NECK * w, wavelength / 2)
        path = ndimage.gaussian_filter1d(path, w / MEANDER_STEP_MM, axis=0, mode="nearest")  # rounds the cut-off kinks
        cutoffs += len(oxbows)
        tangent, curvature = _curvature(path, sigma)
        # A cut-through runs straight and young: no scroll bars on it or on the kinks at its ends.
        young = ndimage.binary_dilation(fresh, iterations=round(4 * sigma)) if fresh.any() else fresh
        bend = np.where(young, 0.0, np.abs(curvature))
        full = SCROLL_FULL * max(float(bend.max()), 1e-9)
        add(path, w, SCROLL_LINES * p.pitch_mm * np.clip(bend / full, 0, 1), curvature, tangent)
        for loop in oxbows:
            trim = round(OXBOW_TRIM[0] * w / MEANDER_STEP_MM + OXBOW_TRIM[1] * len(loop))
            if len(loop) > 2 * trim + 1:
                lake = loop[trim:-trim]
                tangent, curvature = _curvature(lake, sigma)
                add(lake, OXBOW_WIDTH * w, np.zeros(len(lake)), curvature, tangent)
    white = _channels(p, c, points, tangents, reach)
    scars = _scars(p, c, white, rng)
    for arc, width, bars in scars:
        tangent, curvature = _curvature(arc, sigma)
        add(arc, width, bars, curvature, tangent)
    if scars:
        white = _channels(p, c, points, tangents, reach)
    return white, {"rivers": rivers, "oxbows": cutoffs, "scars": len(scars)}


def _waterfall(p: WaterflowParams, c: _Canvas, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, object]]:
    x0, y0, x1, y1 = c.bounds
    height = y1 - y0
    line = drawn_line_mm(p)
    narrow, wide = p.min_gap_mm + LINE_MARGIN_MM, max(p.min_gap_mm + LINE_MARGIN_MM, size_mm(p))
    image = Image.new("1", (len(c.x), len(c.y)), 0)
    draw = ImageDraw.Draw(image)

    def px(x: float, y: float) -> tuple[float, float]:
        return (x - float(c.x[0])) / RASTER_MM, (y - float(c.y[0])) / RASTER_MM

    def ellipse(x: float, y: float, rx: float, ry: float) -> None:
        (ax, ay), (bx, by) = px(x - rx, y - ry), px(x + rx, y + ry)
        draw.ellipse((ax, ay, bx, by), fill=1)

    lip = y0 + WATERFALL_LIP * height
    # The river above the lip: rows of ripple dashes running towards the edge.
    y = y0 + p.pitch_mm / 2
    while y < lip - p.pitch_mm / 2:
        x = x0 - rng.uniform(0, RIPPLE_DASH_MM[1])
        while x < x1:
            length = rng.uniform(*RIPPLE_DASH_MM)
            ellipse(x + length / 2, y, length / 2, narrow / 2 + 0.2)
            x += length + line + rng.exponential(STRAND_BREAK_MM)
        y += p.pitch_mm

    amp, wave = STRAND_SWAY
    sway_phase = rng.uniform(0, 2 * math.pi)
    foam = y0 + WATERFALL_FOAM * height
    strands = 0
    x = x0 + rng.uniform(0, p.pitch_mm)
    while x < x1:
        w = narrow + (wide - narrow) * rng.random() ** 1.5
        x += w / 2
        strands += 1
        end = y0 + rng.uniform(*WATERFALL_SPRAY) * height
        y = lip + rng.uniform(0, line)
        while y < end:
            fall = (y - lip) / (end - lip)
            length = min(end - y, rng.uniform(0.5, 1.5) * (STRAND_DASH_MM[1] + (STRAND_DASH_MM[0] - STRAND_DASH_MM[1]) * fall))
            if length >= narrow:
                ts = np.linspace(0, 1, 24)
                ys = y + length * ts
                xs = x + amp * np.sin(2 * math.pi * ys / wave + sway_phase + x / wave)
                half = np.maximum(w / 2 * np.sin(math.pi * np.clip(ts, 0.08, 0.92)) ** 0.4, narrow / 2 + 0.1)
                outline = [px(a, b) for a, b in zip(np.r_[xs - half, (xs + half)[::-1]], np.r_[ys, ys[::-1]], strict=True)]
                draw.polygon(outline, fill=1)
            y += length + line + rng.exponential(STRAND_BREAK_MM * (1 + 2 * fall))
        for _ in range(DROPS_PER_STRAND):
            dy = rng.uniform(0, foam - end)
            rx = rng.uniform(narrow / 2 + 0.05, max(narrow / 2 + 0.05, 0.6 * w))
            ellipse(x + rng.normal(0, DROP_SPREAD * dy + 0.3), end + dy, rx, rx * rng.uniform(*DROP_STRETCH))
        x += w / 2 + max(line, (p.pitch_mm - (narrow + wide) / 2) * rng.uniform(0.8, 1.5))

    lo, hi = FOAM_RADIUS_MM
    bubbles = round(FOAM_COVER * (x1 - x0) * (y1 - foam) / (math.pi * (lo + hi) ** 2 / 4))
    for _ in range(bubbles):
        r = rng.uniform(lo, hi)
        ellipse(rng.uniform(x0, x1), foam + (y1 - foam) * rng.random() ** 0.7, r, r)
    return np.array(image, dtype=bool), {"strands": strands, "bubbles": bubbles}


def _thicken_necks(white: np.ndarray, radius: float) -> None:
    """Join the thick parts of the black with bridges of ``radius`` (in place), so no thin neck holds one on.

    The black opening keeps no part narrower than ``2 radius``, but two thick parts (two flow lines
    meeting at a slant) may still touch through a waist narrower than that, which the white wraps
    around. The cores of the black (farther than ``radius`` from the white) fall apart at such
    waists; joining every core component by the bridges of a minimum spanning tree widens each waist
    to a full bridge.
    """
    loose = ndimage.distance_transform_edt(~white) <= radius  # everything but the cores
    join_black(loose, radius)
    white &= loose


def _holes(white: np.ndarray, c: _Canvas, p: WaterflowParams) -> list[Polygon]:
    """Rule-abiding holes from the white mask (see the module docstring)."""
    pad = c.pad
    white[:pad] = white[-pad:] = False
    white[:, :pad] = white[:, -pad:] = False
    gap_px, feature_px = radius_px(p.min_gap_mm), radius_px(p.min_feature_mm)
    white = ~opening(~opening(white, gap_px), feature_px)
    join_black(white, feature_px)
    _thicken_necks(white, feature_px)
    white = opening(white, gap_px)  # only turns white into black, so the black stays in one piece
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = [region.intersection(inner) for region in regions(white, c.x, c.y)]
    radius = fillet_radius(0.0, p.min_gap_mm)
    cut = open_holes(clipped, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    return separate_holes(cut, radius, p.min_feature_mm)


def generate(params: WaterflowParams) -> Pattern:
    """Build the water flow pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    c = _canvas(p)
    build = {"stream": _stream, "karman": _karman, "braided": _braided, "meander": _meander, "waterfall": _waterfall}[p.flow]
    white, extra = build(p, c, rng)
    holes = _holes(white, c, p)
    meta: dict[str, object] = {
        "flow": p.flow,
        "pitch_mm": round(p.pitch_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "size_mm": round(size_mm(p), 4),
        **extra,
        "seed": p.seed,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "waterflow", meta)
