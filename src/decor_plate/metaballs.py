"""Metaballs: implicit blobs, cut out where a sum of soft kernels around scattered centres is high.

Every centre ``i`` (radius ``r_i``) radiates a smooth, compactly supported kernel of the scaled
distance ``q = d / r_i``: the "soft object" polynomial ``(1 - q^2 / 4)^3`` of Wyvill, McPheeters
and Wyvill (Data structure for soft objects, The Visual Computer 2, 1986), normalised to 1 at
``q = 1`` and zero beyond ``q = 2``.  Unlike Blinn's original ``r^2 / d^2`` falloff
(J. Blinn, A Generalization of Algebraic Surface Drawing, ACM TOG 1, 1982) it ignores far-away
centres, so a sheet full of blobs does not drown in their summed tails.  The white (cut) region is
where the summed field exceeds ``threshold``: a lone ball is a disk of radius ``r_i`` at
threshold 1 and two balls closer than about ``2.55 r`` melt together through a smooth neck -- the
metaball / blobby-object technique catalogued by the Generative Art Index
(https://generative-art-index.vercel.app/algorithm/metaballs/); see also Paul Bourke, Implicit
Surfaces (https://paulbourke.net/geometry/implicitsurf/) and J. Bloomenthal, Introduction to
Implicit Surfaces (1997) for skeleton (segment) primitives.

``style`` places the centres:

* ``bubbles``: dart-thrown balls of mixed sizes, kept far enough apart that they only bulge
  towards each other and never merge -- a foam of separate round blobs;
* ``lava``: lava-lamp blobs, each stretched vertically, packed closely so that neighbours melt
  together into wobbly clusters with necks;
* ``cells``: the inverse -- densely packed centres each claim the region where their own field
  beats the sum of all the others by ``threshold / 2``; the black is the network of membranes
  along the soft bisectors between centres, thickening at the junctions;
* ``grid_blobs``: a rectangular lattice of balls whose radii (jittered per ball) grow along the
  diagonal, from small separate dots to blobs melting into their horizontal neighbours as beads;
* ``drips``: paint drips running out of the top frame -- vertical segment primitives tapering to a
  neck, a drop blended onto the tip and smaller droplets falling below it.

The field is sampled on the ``fieldholes`` raster over the inner rectangle and thresholded; as in
the quasicrystal blobs the white is opened with a disk of min_gap / 2, the black with a disk of
min_feature / 2 (both plus a margin covering the contour smoothing), every black component is
joined to the frame by the bridges of a minimum spanning tree (where melted blobs enclose black)
and the white is opened again.  The white regions are vectorised (exteriors only), clipped to the
inner rectangle, opened with a disk of radius >= min_gap / 2, and holes closer than min_feature
across a black junction are trimmed, larger first.  So the holes are disjoint, simply connected, at
least min_gap wide, >= min_feature apart and inside the inner rectangle, and the material is one
region together with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fieldholes import RASTER_MM, join_black, opening, radius_px, regions, separate_holes
from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

Style = Literal["bubbles", "lava", "cells", "grid_blobs", "drips"]

REACH = 2.0
"""Kernel support in ball radii: a ball adds nothing beyond ``REACH * r``."""

KERNEL_NORM = (1 - 1 / REACH**2) ** 3
"""Raw kernel value at one radius; dividing by it makes a lone ball's threshold-1 contour its radius."""

MIN_THRESHOLD = 0.5
MAX_THRESHOLD = 1.8
"""Allowed ``threshold`` range: below, most blobs melt into one white sheet; above, they shrink to dots."""

SMALLEST = {"bubbles": 0.35, "lava": 0.5, "cells": 0.45, "grid_blobs": 0.38, "drips": 0.28}
"""Smallest white feature radius of each style in units of ``radius_mm`` (bubble, cell or drip neck)."""

MAX_RADIUS_FRACTION = 1 / 6
"""Largest ``radius_mm`` relative to the shorter inner side, so the blobs tile the sheet (rule 4.4)."""

CANDIDATES = 48
"""Random positions tried at once for each dart-thrown ball."""

BUBBLE_GAP = 0.35
"""Bubble clearance: centres at least ``(1 + BUBBLE_GAP) (r_i + r_j)`` apart, so neighbours never melt."""

LAVA_STRETCH = (1.5, 2.2)
"""Vertical stretch range of a lava blob."""

LAVA_SPACING = 1.4
"""Lava centres at least ``LAVA_SPACING (r_i + r_j)`` apart, with vertical distances scaled as below."""

LAVA_VERTICAL = 0.8
"""Lava centre distances count y divided by ``LAVA_VERTICAL`` times the blobs' stretch: below 1, blobs above
each other come close enough to melt into wobbly columns while side-by-side ones stay apart."""

CELL_SPACING = 2.0
"""Cell centres at least ``CELL_SPACING * radius_mm`` apart (shrinking to SMALLEST for the gap fillers)."""

CELL_MARGIN = 0.5
"""Cells are white where the own field beats the rivals' by ``CELL_MARGIN * threshold``."""

GRID_STEP = (2.2, 2.9)
"""Lattice steps (x, y) of grid_blobs in units of ``radius_mm``."""

GRID_SCALE = (0.4, 1.0)
"""Ball radius factor at the top-left and the bottom-right corner of grid_blobs."""

GRID_JITTER = 0.08
"""Relative radius jitter of grid_blobs."""

DRIP_STEP = 1.7
"""Spacing of the drips in units of ``radius_mm``."""

DRIP_JITTER = 0.12
"""Sideways jitter of a drip in units of ``radius_mm``."""

DRIP_LENGTH = (0.35, 0.95)
"""Range of the drip length as a fraction of the inner height."""

DRIP_TOP = (0.45, 0.6)
DRIP_NECK = (0.28, 0.36)
DRIP_DROP = (0.5, 0.72)
"""Ranges of the drip radius at the frame, at the neck and of its drop, in units of ``radius_mm``."""

DROP_STRETCH = 1.15
"""Vertical stretch of the drops."""


@dataclass(frozen=True)
class MetaballsParams:
    style: Style = "lava"  # centre layout: bubbles, lava, cells (inverted membranes), grid_blobs or drips
    radius_mm: float = 10.0  # typical blob radius (the contour radius of a lone ball at threshold 1)
    threshold: float = 1.0  # field level cut out; lower melts blobs together, higher shrinks them
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise such as 1.8 + 1.5 = 3.3000000000000003."""
    return math.ceil(round(value * 10, 9)) / 10


def _kernel(q2: np.ndarray) -> np.ndarray:
    """Normalised soft-object kernel of the squared scaled distance ``q2 = (d / r)^2``."""
    return np.maximum(1 - q2 / REACH**2, 0) ** 3 / KERNEL_NORM


def membrane(threshold: float) -> float:
    """Black membrane width (in radii) between two cell centres ``CELL_SPACING`` radii apart.

    Along the line joining them a point belongs to a cell where the own kernel beats the other's by
    ``CELL_MARGIN * threshold``; that difference falls monotonically towards the midpoint.
    """
    d = np.linspace(0, CELL_SPACING / 2, 4001)
    own_wins = _kernel(d * d) - _kernel((CELL_SPACING - d) ** 2) > CELL_MARGIN * threshold
    return float(CELL_SPACING - 2 * d[own_wins].max())


def _validate(p: MetaballsParams) -> None:
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if not MIN_THRESHOLD <= p.threshold <= MAX_THRESHOLD:
        raise ValueError(f"threshold {p.threshold:g} is outside [{MIN_THRESHOLD:g}, {MAX_THRESHOLD:g}]; try 1.0")
    smallest = SMALLEST[p.style]
    min_radius = max(p.min_gap_mm, p.min_feature_mm) / smallest
    if p.radius_mm < min_radius:
        raise ValueError(
            f"radius_mm {p.radius_mm:g} makes the smallest {p.style} features narrower than twice"
            f" min_gap {p.min_gap_mm:g} mm / min_feature {p.min_feature_mm:g} mm;"
            f" use radius_mm >= {_round_up(min_radius):g}"
        )
    if p.style == "cells":
        width = membrane(p.threshold)
        if width * p.radius_mm < p.min_feature_mm:
            raise ValueError(
                f"cells membranes of {width * p.radius_mm:.2f} mm at threshold {p.threshold:g} are thinner than"
                f" min_feature {p.min_feature_mm:g} mm; use radius_mm >= {_round_up(p.min_feature_mm / width):g}"
                " or a higher threshold"
            )
    max_radius = MAX_RADIUS_FRACTION * min(x1 - x0, y1 - y0)
    if p.radius_mm > max_radius:
        raise ValueError(
            f"radius_mm {p.radius_mm:g} is too large to tile the {x1 - x0:g} x {y1 - y0:g} mm inner area"
            f" with blobs; use radius_mm <= {math.floor(max_radius * 10) / 10:g} or a larger sheet"
        )


class _Field:
    """Summed kernel field (and, for cells, the largest single kernel) on the inner raster."""

    def __init__(self, x: np.ndarray, y: np.ndarray, track_max: bool) -> None:
        self.x, self.y = x, y
        self.total = np.zeros((y.size, x.size), np.float32)
        self.top = np.zeros_like(self.total) if track_max else None
        self.primitives = 0  # balls and stems reaching the raster

    def _window(self, cx0: float, cy0: float, cx1: float, cy1: float) -> tuple[slice, slice] | None:
        i0, i1 = np.searchsorted(self.x, (cx0, cx1))
        j0, j1 = np.searchsorted(self.y, (cy0, cy1))
        if i0 >= i1 or j0 >= j1:
            return None
        return slice(j0, j1), slice(i0, i1)

    def _add(self, rows: slice, cols: slice, q2: np.ndarray) -> None:
        self.primitives += 1
        value = _kernel(q2)
        self.total[rows, cols] += value
        if self.top is not None:
            np.maximum(self.top[rows, cols], value, out=self.top[rows, cols])

    def ball(self, cx: float, cy: float, r: float, stretch: float = 1.0) -> None:
        """A ball of radius ``r``, stretched vertically by ``stretch``."""
        rx, ry = REACH * r, REACH * r * stretch
        window = self._window(cx - rx, cy - ry, cx + rx, cy + ry)
        if window is None:
            return
        rows, cols = window
        dx = (self.x[cols] - cx)[None, :] / r
        dy = (self.y[rows] - cy)[:, None] / (r * stretch)
        self._add(rows, cols, (dx * dx + dy * dy).astype(np.float32))

    def stem(self, cx: float, y_top: float, y_tip: float, r_top: float, r_tip: float) -> None:
        """A vertical segment primitive whose radius tapers linearly from ``r_top`` to ``r_tip``."""
        reach = REACH * max(r_top, r_tip)
        window = self._window(cx - reach, y_top - REACH * r_top, cx + reach, y_tip + REACH * r_tip)
        if window is None:
            return
        rows, cols = window
        y = self.y[rows]
        nearest = np.clip(y, y_top, y_tip)
        r = r_top + (r_tip - r_top) * (nearest - y_top) / (y_tip - y_top)
        dx = (self.x[cols] - cx)[None, :]
        dy = (y - nearest)[:, None]
        self._add(rows, cols, ((dx * dx + dy * dy) / (r * r)[:, None]).astype(np.float32))


def _dart_throw(
    rng: np.random.Generator,
    bounds: tuple[float, float, float, float],
    radii: np.ndarray,
    clearance: float,
    stretch: np.ndarray | None = None,
    vertical: float = 1.0,
) -> list[tuple[float, float, float, float]]:
    """Place balls (largest first) at random where every pair is ``clearance * (r_i + r_j)`` apart.

    Distances are measured with y divided by ``vertical`` times the balls' mean vertical stretch.
    Returns ``(x, y, r, stretch)`` of the balls placed; a ball no candidate position fits is skipped.
    """
    x0, y0, x1, y1 = bounds
    stretch = np.ones_like(radii) if stretch is None else stretch
    xs, ys, rs, ss = (np.empty(radii.size) for _ in range(4))
    n = 0
    for r, s in zip(radii, stretch, strict=True):
        cx = rng.uniform(x0, x1, CANDIDATES)
        cy = rng.uniform(y0, y1, CANDIDATES)
        if n:
            dx = cx[:, None] - xs[None, :n]
            dy = (cy[:, None] - ys[None, :n]) * 2 / (vertical * (s + ss[None, :n]))
            fits = np.all(dx * dx + dy * dy >= (clearance * (r + rs[None, :n])) ** 2, axis=1)
            if not fits.any():
                continue
            k = int(np.argmax(fits))
        else:
            k = 0
        xs[n], ys[n], rs[n], ss[n] = cx[k], cy[k], r, s
        n += 1
    return list(zip(xs[:n].tolist(), ys[:n].tolist(), rs[:n].tolist(), ss[:n].tolist(), strict=True))


def _ball_count(area: float, radius: float) -> int:
    """Upper bound on the balls of radius >= ``radius`` that fit ``area``."""
    return math.ceil(area / (math.pi * radius * radius))


def _scattered(p: MetaballsParams, rng: np.random.Generator, field: _Field) -> None:
    """Dart-thrown balls of bubbles, lava or cells."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    r = p.radius_mm
    smallest = SMALLEST[p.style]
    bounds = (x0 - 0.5 * r, y0 - 0.5 * r, x1 + 0.5 * r, y1 + 0.5 * r)
    area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
    stretch, vertical = None, 1.0
    if p.style == "bubbles":
        radii = np.sort(rng.uniform(smallest, 1.0, _ball_count(area, smallest * r)))[::-1] * r
        clearance = 1 + BUBBLE_GAP
    elif p.style == "lava":
        radii = np.sort(rng.uniform(smallest, 1.0, _ball_count(area, smallest * r)))[::-1] * r
        stretch = rng.uniform(*LAVA_STRETCH, radii.size)
        clearance, vertical = LAVA_SPACING, LAVA_VERTICAL
    else:
        # Cells: radius_mm is the field radius of every centre, the dart radius shrinks to fill gaps.
        spacing = np.sort(rng.uniform(smallest * CELL_SPACING, CELL_SPACING, _ball_count(area, smallest * r)))
        radii = spacing[::-1] * r / 2
        clearance = 1.0
    balls = _dart_throw(rng, bounds, radii, clearance, stretch, vertical)
    for cx, cy, br, s in balls:
        field.ball(cx, cy, r if p.style == "cells" else br, s)


def _grid(p: MetaballsParams, rng: np.random.Generator, field: _Field) -> None:
    """A rectangular lattice of balls growing along the diagonal.

    The steps are stretched to fit whole cells into the inner rectangle, so no ball is cut by the frame.
    """
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    sides = (x1 - x0, y1 - y0)
    nx, ny = (max(1, round(side / (step * p.radius_mm))) for side, step in zip(sides, GRID_STEP, strict=True))
    u, v = (np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny
    gradient = (u[None, :] + v[:, None]) / 2
    small, large = GRID_SCALE
    radii = (small + (large - small) * gradient) * rng.uniform(1 - GRID_JITTER, 1 + GRID_JITTER, (ny, nx))
    for j in range(ny):
        for i in range(nx):
            field.ball(x0 + u[i] * (x1 - x0), y0 + v[j] * (y1 - y0), float(radii[j, i] * p.radius_mm))


def _drips(p: MetaballsParams, rng: np.random.Generator, field: _Field) -> None:
    """Tapering drips running out of the top frame, each with a drop and falling droplets."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    r = p.radius_mm
    step = DRIP_STEP * r
    n = math.ceil((x1 - x0) / step)
    columns = (x0 + x1) / 2 + (np.arange(n) - (n - 1) / 2) * step
    for cx in columns:
        cx = float(cx + rng.uniform(-DRIP_JITTER, DRIP_JITTER) * r)
        tip = y0 + float(rng.uniform(*DRIP_LENGTH)) * (y1 - y0)
        top, neck = (float(rng.uniform(*span)) * r for span in (DRIP_TOP, DRIP_NECK))
        drop = float(rng.uniform(*DRIP_DROP)) * r
        field.stem(cx, y0 - REACH * top, tip, top, neck)  # starts beyond the frame: no rounded top
        field.ball(cx, tip, drop, DROP_STRETCH)
        y, size = tip + 2.2 * drop + 0.6 * r, 0.7 * drop
        while y < y1 + DROP_STRETCH * size:  # droplets shrink to the neck size and fall to the bottom
            field.ball(cx, y, size, DROP_STRETCH)
            y += 2 * DROP_STRETCH * size + float(rng.uniform(0.5, 1.3)) * r
            size = max(0.88 * size, DRIP_NECK[0] * r)


def _white_mask(white: np.ndarray, pad_px: int, p: MetaballsParams) -> np.ndarray:
    """Cleaned ``white`` surrounded by ``pad_px`` of black (the frame), its black in one piece."""
    white = np.pad(white, pad_px, constant_values=False)
    gap_px, feature_px = radius_px(p.min_gap_mm), radius_px(p.min_feature_mm)
    white = ~opening(~opening(white, gap_px), feature_px)
    join_black(white, feature_px)
    return opening(white, gap_px)  # only turns white into black, so the black stays in one piece


def generate(params: MetaballsParams) -> Pattern:
    """Build the metaball pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    rng = np.random.default_rng(p.seed)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    nx, ny = round((x1 - x0) / RASTER_MM), round((y1 - y0) / RASTER_MM)
    pad_px = math.ceil(radius_px(p.min_feature_mm)) + 2  # deep enough for the frame to survive the black opening
    x = x0 + (np.arange(nx + 2 * pad_px) - pad_px + 0.5) * RASTER_MM
    y = y0 + (np.arange(ny + 2 * pad_px) - pad_px + 0.5) * RASTER_MM
    inside = slice(pad_px, -pad_px)
    field = _Field(x[inside], y[inside], track_max=p.style == "cells")
    if p.style == "grid_blobs":
        _grid(p, rng, field)
    elif p.style == "drips":
        _drips(p, rng, field)
    else:
        _scattered(p, rng, field)
    primitives = field.primitives
    if field.top is None:
        white = field.total > p.threshold
    else:
        white = 2 * field.top - field.total > CELL_MARGIN * p.threshold
    del field

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = [region.intersection(inner) for region in regions(_white_mask(white, pad_px, p), x, y)]
    radius = fillet_radius(0.0, p.min_gap_mm)
    cut = open_holes(clipped, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    holes = separate_holes(cut, radius, p.min_feature_mm)

    material = 1 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        hint = "raise" if material < low else "lower"
        raise ValueError(
            f"{p.style} metaballs leave {material:.1%} material inside the frame (allowed {low:.0%}-{high:.0%});"
            f" {hint} threshold"
        )

    meta: dict[str, object] = {
        "style": p.style,
        "radius_mm": round(p.radius_mm, 4),
        "threshold": round(p.threshold, 4),
        "primitives": primitives,
        "holes": len(holes),
        "material": round(material, 4),
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "metaballs", meta)
