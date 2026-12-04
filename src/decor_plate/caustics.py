"""Water caustics: the web of bright light a wavy water surface focuses onto a pool floor.

Sunlight falling straight down is refracted by the slopes of the water surface ``h``; to first
order a ray entering above the floor point ``x`` lands at ``x + depth * grad h(x)``.  Where the
surface curvature focuses neighbouring rays together, the floor brightens; past the focal
depth the folds of this map form the familiar network of sharp bright lines around dark cells
(GPU Gems ch. 2, "Rendering Water Caustics",
https://developer.nvidia.com/gpugems/gpugems/part-i-natural-effects/chapter-2-rendering-water-caustics;
Yuksel & Keyser, "Fast Real-time Caustics from Height Fields",
https://www.cemyuksel.com/research/heightfield_caustics/fastcaustics.pdf; Houdini's "Height to
Caustics" node, https://www.sidefx.com/docs/houdini/nodes/cop/heighttocaustics.html).

Here the surface is a sum of random plane waves (``WAVES`` per octave, Rayleigh-distributed
amplitudes, wavelengths about the style's ``wavelength`` times ``cell_mm``).  The floor intensity
is computed by photon splatting: a grid of rays ``PHOTONS``-times finer than the raster is
displaced by ``focus / rms(laplacian h) * grad h`` and binned, so ``focus`` is the depth in units
of the mean focal length (folds, and with them sharp lines, appear beyond about 1).  The bright
web becomes black material:

* dark cells: connected regions of the lightly smoothed intensity below its ``dark`` quantile
  are the markers of a watershed of the intensity, which grows them until they meet on the
  bright ridges, so the cell borders follow the caustic lines (and a faint line two cells do
  not reach stays open, merging them);
* each cell is contoured from its Gaussian-smoothed indicator; the smoothed indicators of all
  cells sum to one, so at most one exceeds 1/2 anywhere and the cell outlines are disjoint
  (they are simplified by ``SIMPLIFY_MM`` and inset that much further);
* knots: the brightest ``knots`` share of the floor (the cusps where lines meet and the most
  focused stretches) is cut out of the cells too, so lines swell into bright knots.

Styles (``style``) differ in wave spectrum, depth and line weight:

* ``pool``: an isotropic wind-wave spectrum at moderate depth, the classic swimming-pool web of
  rounded polygons with small knots at the junctions;
* ``ripples``: a swell whose waves all travel within ``RIPPLE_SPREAD`` of one direction, so the
  lines run as long wavy bands along the crests with short cross links;
* ``sunlit``: deep water under a swell with a second, finer octave of ripples riding on it, so
  the web mixes large and small cells and the brightest seventh of the floor turns black: thin
  lines taper into heavy knots and doubled lines;
* ``shallow``: shallow water short of the focal depth, where the light only gathers in soft
  ridges: rounded cells outlined by ``SHALLOW_WEIGHT`` times heavier lines without knots.

Why the contest rules hold:

* feature width: every hole stays ``line`` / 2 inside its own disjoint cell, so holes of
  different cells are >= line apart, and the pieces one cell splits into are trimmed apart by
  ``geometry.open_holes``; knots are opened with a disk of min_feature / 2 before they are cut
  out, so they only add black that is a union of wide-enough disks; finally every hole is
  closed with a disk of min_feature / 2, which blunts the sharp black tips a curved cell leaves
  where its hole wraps around a corner, and any hole that comes closer than min_feature to a
  larger one after that is dropped (``geometry.separated``);
* gap width: every hole is opened with a disk of radius >= min_gap / 2 (``cells_to_holes``),
  and the closing only widens it;
* connectivity: holes are disjoint, simply connected (interior rings are filled as cut, which
  drops knots floating inside a cell) and inside the inner rectangle, so the black web is one
  region together with the frame; a cell enclosed by another is merged into it, and cells are
  clipped ``line`` / 2 beyond the inner rectangle so edge holes run into the frame;
* coverage: if the web covers too little or too much of the inner area (huge cells with thin
  lines), ``generate`` raises with a suggestion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import shapely
from contourpy import FillType, contour_generator
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fieldholes import SIMPLIFY_MM
from decor_plate.geometry import (
    QUAD_SEGS,
    cells_to_holes,
    coords,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    separated,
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

Style = Literal["pool", "ripples", "sunlit", "shallow"]


class _Preset(NamedTuple):
    spread: float  # angular spread of the wave directions (radians, std of a normal); math.inf = isotropic
    octaves: int  # wave octaves, each half the wavelength of the previous (amplitudes per OCTAVE_GAIN)
    wavelength: float  # main wavelength per cell_mm
    focus: float  # floor depth per mean focal length of the surface
    dark: float  # intensity quantile below which the floor seeds a dark cell
    knots: float  # brightest share of the floor cut out as knots
    weight: float  # line width per line_mm


RIPPLE_SPREAD = 0.3
"""Angular spread (std, radians) of the ``ripples`` wave directions around the swell direction."""

SHALLOW_WEIGHT = 1.5
"""``shallow`` line width per ``line_mm``."""

PRESETS: dict[str, _Preset] = {
    "pool": _Preset(math.inf, 1, 1.15, 1.3, 0.65, 0.03, 1.0),
    "ripples": _Preset(RIPPLE_SPREAD, 1, 1.15, 1.4, 0.65, 0.03, 1.0),
    "sunlit": _Preset(math.inf, 2, 1.4, 1.6, 0.6, 0.15, 1.0),
    "shallow": _Preset(math.inf, 1, 1.0, 0.9, 0.6, 0.0, SHALLOW_WEIGHT),
}

WAVES = 16
"""Plane waves per octave."""

WAVELENGTH_JITTER = (0.8, 1.25)
"""Range of the random factor on each wave's wavelength."""

OCTAVE_GAIN = 0.25
"""Amplitude per wavelength of each octave relative to the previous one: its waves are half as steep and,
at half the wavelength, curve the surface half as much."""

PHOTONS = 2
"""Photon rays per raster pixel along each axis."""

RASTER_PER_CELL = 50
"""Raster pixels across one ``cell_mm``."""

RASTER_RANGE_MM = (0.25, 0.5)
"""Bounds of the raster pixel size."""

SMOOTH_PX = 2.0
"""Gaussian sigma of the intensity smoothing (photon noise) and of the cell indicators before contouring."""

SPREAD_SIGMAS = 3.0
"""Ray displacement bound in standard deviations: rays from this far outside still reach the raster."""

MARGIN_MM = 0.02
"""Extra knot opening radius covering buffer arcs that sit slightly inside the true circle."""

OUTPUT_GRID_MM = 1e-4
"""Grid of the rounded hole coordinates (``geometry.coords`` keeps 4 decimals)."""

MIN_CELL_LINES = 4.0
"""Smallest ``cell_mm`` per (line width + hole opening diameter); smaller cells close up into solid black."""

MAX_CELL_SHARE = 0.5
"""Largest ``cell_mm`` per short inner side, so the web repeats across the sheet."""


@dataclass(frozen=True)
class CausticsParams:
    style: Style = "pool"  # pool (isotropic web) | ripples (one swell direction) | sunlit (two octaves, knots) | shallow (soft, heavy lines)
    cell_mm: float = 20.0  # typical spacing of the dark cells between bright lines
    line_mm: float = 1.8  # width of the thinnest black (bright) line
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _round_down(value: float) -> float:
    return math.floor(round(value * 10, 9)) / 10


def _validate(p: CausticsParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use line_mm >= {p.min_feature_mm:g}"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    line = p.line_mm * PRESETS[p.style].weight
    smallest = MIN_CELL_LINES * (line + 2 * fillet_radius(0.0, p.min_gap_mm))
    if p.cell_mm < smallest:
        raise ValueError(
            f"cell_mm {p.cell_mm:g} is too small for {line:g} mm lines around {p.min_gap_mm:g} mm wide holes;"
            f" use cell_mm >= {_round_up(smallest):g} (or thinner lines)"
        )
    largest = MAX_CELL_SHARE * min(x1 - x0, y1 - y0)
    if p.cell_mm > largest:
        raise ValueError(
            f"cell_mm {p.cell_mm:g} is too large to repeat across the {x1 - x0:g} x {y1 - y0:g} mm inner area;"
            f" use cell_mm <= {_round_down(largest):g}"
        )


def _waves(preset: _Preset, cell_mm: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wave vectors (N, 2), amplitudes (N,) and phases (N,) of the surface; amplitude follows wavelength."""
    heading = rng.uniform(0, 2 * math.pi)
    n = WAVES * preset.octaves
    if math.isinf(preset.spread):
        angles = rng.uniform(0, 2 * math.pi, n)
    else:
        angles = heading + rng.normal(0, preset.spread, n)
    octave = np.repeat(np.arange(preset.octaves), WAVES)
    wavelength = preset.wavelength * cell_mm / 2.0**octave * rng.uniform(*WAVELENGTH_JITTER, n)
    amplitude = rng.rayleigh(1.0, n) * wavelength * OCTAVE_GAIN**octave
    k = 2 * math.pi / wavelength
    vectors = np.column_stack([k * np.cos(angles), k * np.sin(angles)])
    return vectors, amplitude, rng.uniform(0, 2 * math.pi, n)


def _intensity(
    preset: _Preset, vectors: np.ndarray, amplitude: np.ndarray, phase: np.ndarray, origin: tuple[float, float],
    shape: tuple[int, int], pixel_mm: float,
) -> np.ndarray:
    """Floor intensity (mean ~1) on the raster of ``shape`` pixels whose top-left corner is ``origin``."""
    k2 = (vectors**2).sum(axis=1)
    scale = preset.focus / math.sqrt((amplitude**2 * k2**2).sum() / 2)  # focus / rms laplacian
    reach = SPREAD_SIGMAS * scale * math.sqrt((amplitude**2 * k2).sum() / 2)  # rms displacement bound
    step = pixel_mm / PHOTONS
    pad = math.ceil(reach / step)
    xs = origin[0] + (np.arange(shape[1] * PHOTONS + 2 * pad) - pad + 0.5) * step
    ys = origin[1] + (np.arange(shape[0] * PHOTONS + 2 * pad) - pad + 0.5) * step
    dx = np.zeros((ys.size, xs.size), np.float32)
    dy = np.zeros_like(dx)
    for (kx, ky), a, phi in zip(vectors, amplitude, phase, strict=True):
        # sin(kx x + ky y + phi) as the imaginary part of an outer product of 1-D phasors
        y_phasor = np.exp(1j * (ky * ys)).astype(np.complex64)
        x_phasor = np.exp(1j * (kx * xs + phi)).astype(np.complex64)
        wave = np.outer(y_phasor, x_phasor).imag
        dx -= np.float32(scale * a * kx) * wave
        dy -= np.float32(scale * a * ky) * wave
    col = np.floor((xs[None, :] + dx - origin[0]) / pixel_mm).astype(np.int64)
    row = np.floor((ys[:, None] + dy - origin[1]) / pixel_mm).astype(np.int64)
    hit = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    counts = np.bincount(row[hit] * shape[1] + col[hit], minlength=shape[0] * shape[1])
    return ndimage.gaussian_filter(counts.reshape(shape) / np.float32(PHOTONS**2), SMOOTH_PX)


def _labels(light: np.ndarray, preset: _Preset) -> np.ndarray:
    """Watershed cells of ``light`` grown from its dark regions; cells enclosed by another are merged into it."""
    markers, _ = ndimage.label(light < np.quantile(light, preset.dark))
    levels = (np.clip(light / light.max(), 0.0, 1.0) * 65535).astype(np.uint16)
    labels = ndimage.watershed_ift(levels, markers.astype(np.int32), structure=np.ones((3, 3), dtype=bool))
    for label, region in enumerate(ndimage.find_objects(labels), start=1):
        if region is None:
            continue
        window = labels[region]
        own = window == label
        window[ndimage.binary_fill_holes(own) & ~own] = label
    return labels


def _filled_polygons(z: np.ndarray, x: np.ndarray, y: np.ndarray, level: float) -> list[ShapelyPolygon]:
    """Regions where ``z`` >= ``level``, interior rings included."""
    rings, offsets = contour_generator(x, y, z, fill_type=FillType.OuterOffset).filled(level, np.inf)
    return [
        ShapelyPolygon(points[: offset[1]], [points[a:b] for a, b in zip(offset[1:-1], offset[2:], strict=True)])
        for points, offset in zip(rings, offsets, strict=True)
    ]


def _cells(labels: np.ndarray, x: np.ndarray, y: np.ndarray) -> list[ShapelyPolygon]:
    """Outlines (exteriors) of the labelled cells from their smoothed indicators, disjoint as these sum to one."""
    reach = math.ceil(4 * SMOOTH_PX) + 1
    rows, cols = labels.shape
    cells: list[ShapelyPolygon] = []
    for label, region in enumerate(ndimage.find_objects(labels), start=1):
        if region is None:
            continue
        r0, r1 = max(region[0].start - reach, 0), min(region[0].stop + reach, rows)
        c0, c1 = max(region[1].start - reach, 0), min(region[1].stop + reach, cols)
        z = ndimage.gaussian_filter((labels[r0:r1, c0:c1] == label).astype(np.float32), SMOOTH_PX)
        regions = _filled_polygons(z, x[c0:c1], y[r0:r1], 0.5)
        cells.extend(ShapelyPolygon(region.exterior).simplify(SIMPLIFY_MM) for region in regions)
    return cells


def _knots(light: np.ndarray, share: float, x: np.ndarray, y: np.ndarray, radius_mm: float) -> list[ShapelyPolygon]:
    """The brightest ``share`` of the floor, opened with a disk of ``radius_mm``."""
    if share <= 0:
        return []
    level = float(np.quantile(light, 1 - share))
    bright = np.array([region.simplify(SIMPLIFY_MM) for region in _filled_polygons(light, x, y, level)], dtype=object)
    opened = shapely.buffer(shapely.buffer(bright, -radius_mm), radius_mm)
    return [part for part in shapely.get_parts(opened) if not part.is_empty]


def _carved(cells: list[ShapelyPolygon], knots: list[ShapelyPolygon]) -> list[ShapelyPolygon]:
    """Cells minus the knots overlapping them."""
    if not knots:
        return cells
    tree = shapely.STRtree(knots)
    carved = []
    for cell in cells:
        near = tree.query(cell, predicate="intersects")
        carved.append(cell.difference(shapely.union_all([knots[i] for i in near])) if near.size else cell)
    return carved


def _close(shape: ShapelyPolygon, radius_mm: float) -> ShapelyPolygon:
    """``shape`` closed with a disk of ``radius_mm``; material the dilation encloses is filled as cut.

    A plain closing keeps a material peninsula whose neck the dilation bridges (the erosion reopens
    the bridge from the enclosed side), so the dilation's interior rings are dropped before eroding.
    """
    dilated = shapely.get_parts(shape.buffer(radius_mm, quad_segs=QUAD_SEGS))
    filled = shapely.union_all([ShapelyPolygon(part.exterior) for part in dilated])
    return filled.buffer(-radius_mm, quad_segs=QUAD_SEGS)


def _closed(hole: ShapelyPolygon, radius_mm: float, gap_radius_mm: float, inner: ShapelyPolygon) -> list[ShapelyPolygon]:
    """``hole`` closed with a disk of ``radius_mm``, kept inside ``inner``, without interior rings.

    The closing (and the clip to ``inner``) can pinch the white region into a neck narrower than the
    min gap, so the result is opened again with a disk of ``gap_radius_mm``; every part it splits
    into is closed again on its own (blunting the black wedge left where a neck was severed) and
    kept (``separated`` later drops parts too close to a larger one).
    The outline is snapped to the grid the pattern's coordinates are rounded to, so rounding cannot
    fold the dense buffer arcs into a self-intersection.
    """
    closed = _close(hole, radius_mm).intersection(inner)
    opened = closed.buffer(-gap_radius_mm, quad_segs=QUAD_SEGS).buffer(gap_radius_mm, quad_segs=QUAD_SEGS)
    parts = [_close(part, radius_mm).intersection(inner) for part in shapely.get_parts(opened)]
    snapped = shapely.get_parts(shapely.set_precision(np.array(parts, dtype=object), OUTPUT_GRID_MM))
    return [ShapelyPolygon(part.exterior) for part in snapped if isinstance(part, ShapelyPolygon) and not part.is_empty]


def generate(params: CausticsParams) -> Pattern:
    """Build the caustics pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    preset = PRESETS[p.style]
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    pixel = min(max(p.cell_mm / RASTER_PER_CELL, RASTER_RANGE_MM[0]), RASTER_RANGE_MM[1])
    border = p.cell_mm / 2  # raster margin beyond the inner rectangle, so edge cells are caustic cells too
    shape = (math.ceil((y1 - y0 + 2 * border) / pixel), math.ceil((x1 - x0 + 2 * border) / pixel))
    origin = (x0 - border, y0 - border)
    x = origin[0] + (np.arange(shape[1]) + 0.5) * pixel
    y = origin[1] + (np.arange(shape[0]) + 0.5) * pixel

    rng = np.random.default_rng(p.seed)
    light = _intensity(preset, *_waves(preset, p.cell_mm, rng), origin, shape, pixel)
    cells = _cells(_labels(light, preset), x, y)

    line = p.line_mm * preset.weight
    reach = shapely.box(x0 - line / 2, y0 - line / 2, x1 + line / 2, y1 + line / 2)
    cells = [cell.intersection(reach) for cell in cells if cell.intersects(reach)]
    knots = _knots(light, preset.knots, x, y, p.min_feature_mm / 2 + MARGIN_MM)
    radius = fillet_radius(0.0, p.min_gap_mm)
    # cells were simplified by up to SIMPLIFY_MM each way, so they are inset that much further
    cut = cells_to_holes(
        _carved(cells, knots), line_mm=line + 2 * SIMPLIFY_MM, radius_mm=radius, min_feature_mm=p.min_feature_mm
    )
    # closing every hole with a disk of min_feature / 2 blunts the sharp black tips that the curved,
    # non-convex cells leave where the hole wraps around them (and fills hairpin notches)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    gap_radius = p.min_gap_mm / 2 + MARGIN_MM
    shapes = [
        part
        for hole in cut
        for part in _closed(ShapelyPolygon(hole), p.min_feature_mm / 2 + MARGIN_MM, gap_radius, inner)
    ]
    kept = separated(shapes, p.min_feature_mm)
    holes = [coords(shapes[i]) for i in kept]

    material = 1 - sum(shapes[i].area for i in kept) / ((x1 - x0) * (y1 - y0))
    low, high = COVERAGE_RANGE
    if material < low:
        raise ValueError(
            f"the web covers only {material:.1%} of the inner area (minimum {low:.0%});"
            f" use a smaller cell_mm or a thicker line_mm"
        )
    if material > high:
        raise ValueError(
            f"the web covers {material:.1%} of the inner area (maximum {high:.0%});"
            f" use a larger cell_mm or a thinner line_mm"
        )

    meta: dict[str, object] = {
        "style": p.style,
        "cell_mm": round(p.cell_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "stroke_mm": round(line, 4),
        "focus": preset.focus,
        "octaves": preset.octaves,
        "knots": preset.knots,
        "holes": len(holes),
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "caustics", meta)
