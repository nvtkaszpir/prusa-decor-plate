"""Banded minerals: concentric growth bands of polished stone slabs as dashed white bands on black.

Every stone is a scalar "growth" field sampled on a fine grid whose level lines are the bands:

* ``agate``: a few nodules (irregular blobs, low-harmonic radius noise) whose chalcedony bands
  follow the cavity wall inwards, i.e. level lines of the distance to the nodule outline with a
  little noise for the uneven band thickness of fortification agate
  (https://www.mdpi.com/2075-163X/10/11/1037,
  https://www.dnr.state.mn.us/snapshots/rocks_minerals/lakesuperioragate.html);
* ``malachite``: clusters of overlapping botryoidal bubbles; bands are level lines of the distance
  to the union of bubble cores (bullseyes inside each core) with a linear growth bias, so the fronts
  are eccentric and meet in pointed cusps: the flame-like cross sections of polished malachite
  (https://pubs.geoscienceworld.org/msa/ammin/article/105/4/447/583342, https://en.wikipedia.org/wiki/Malachite);
* ``onyx``: nearly parallel, gently undulating layers of varying thickness (https://en.wikipedia.org/wiki/Onyx);
* ``geode``: rings around a hollow, crystal-lined cavity; the cavity is one white hole whose wall
  carries a jagged fringe of black crystal teeth pointing inwards (https://en.wikipedia.org/wiki/Geode);
* ``jasper``: orbicular (ocean) jasper: scattered round orbs, each a white spot with a few ring
  bands, neighbouring orbs pressing against each other (https://www.mindat.org/min-27171.html,
  https://www.mindat.org/a/characterization_studies_of_ocean_jasper).

Why the contest rules hold (same construction as ``topographic``):

* spacing: ``L``, the largest slope of the bilinear interpolant of the field, is a Lipschitz
  constant, so levels ``interval = L * spacing`` apart are >= ``spacing`` apart and neighbouring
  bands leave >= spacing - band >= min_feature of black between them.  The white solids (geode
  cavity, jasper spots) lie in the zero sublevel set and the first band is one interval above it;
* gap width: every band and solid is clipped to the inner rectangle and opened with a disk of
  radius >= min_gap / 2; crystal teeth are themselves opened with a disk of radius
  >= min_feature / 2, so they are wide enough;
* feature width: band holes wrapping too-thin black are dropped (``notch_free``), and so are band holes
  that curl around black behind a neck thinner than min_feature (``_unwrapped``: on a tight loop the
  inner edges of a bridge are closer than ``bridge_mm``); of two holes closer than min_feature only the
  larger one is kept (``separated``);
* connectivity: holes are disjoint, simply connected and inside the inner rectangle; closed bands
  are broken into dashes by black bridges so no black is cut off.

Implemented from scratch for this project.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import shapely
from contourpy import LineType, contour_generator
from scipy import ndimage
from shapely import Point
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring, unary_union

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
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
from decor_plate.validate import COVERAGE_RANGE, PENINSULA_AREA_FLOOR_MM2

GRID_MM = 0.5
"""Field sampling step."""

DASH_MM = 30.0
"""Target length of each white dash along a band."""

NOISE_SIGMA_MM = 6.0
"""Feature size of the smooth noise that makes bands uneven."""

NOISE_RAMP_MM = 6.0
"""Noise fades in over this growth distance, so the zero level (nodule wall, cavity, spot) stays exact."""

BLOB_HARMONICS = (2, 3, 4, 5)
"""Angular harmonics of the nodule / cavity outlines."""

BLOB_WOBBLE = 0.09
"""Largest relative amplitude of each outline harmonic (their sum stays well below 1)."""

PLACE_TRIES = 400
"""Random positions tried per nodule, cavity or orb."""

AGATE_MAX_MM = 60.0
"""Largest agate nodule radius (and at most half the shorter inner side), so a full sheet holds several nodules."""

AGATE_SIZE = 0.3
"""Smallest agate nodule radius relative to the largest."""

AGATE_NOISE_MM = 0.6
"""Amplitude of the band-thickness noise inside agate nodules."""

NODULE_INSET = 0.5
"""Agate nodule and geode centres stay this fraction of their radius inside the inner rectangle."""

SMOOTH_MM = 1.0
"""Gaussian smoothing of every field: softens the creases where growth fronts meet, keeping bands dense."""

MALACHITE_FLAME = 0.35
"""Linear growth bias of malachite fronts (< 1): bands elongate into flames along the growth direction."""

MALACHITE_CLUSTER_MM = 55.0
"""Roughly one botryoidal cluster per square of this side."""

MALACHITE_CORES = (3, 7)
"""Bubbles per botryoidal cluster."""

MALACHITE_CORE_MM = (2.5, 7.0)
"""Bubble core radius range."""

ONYX_TILT_DEG = 12.0
"""Largest tilt of onyx layers from horizontal."""

ONYX_WAVE = (0.04, 0.35)
"""Onyx layer undulation: amplitude as a fraction of its wavelength, wavelength as a fraction of the inner width."""

ONYX_THICKNESS = 0.35
"""Relative variation of onyx layer spacing."""

GEODE_RINGS = 5
"""Bands around each geode cavity."""

GEODE_SIZE = (0.1, 0.22)
"""Geode cavity radius range as a fraction of the shorter inner side."""

GEODE_CRYSTAL_MM = (3.5, 7.0)
"""Width range of the crystal teeth along the cavity wall."""

GEODE_CRYSTAL_DEPTH = (0.1, 0.25)
"""Crystal tooth length range as a fraction of the cavity radius."""

JASPER_RINGS = 3
"""Bands around each jasper orb spot."""

JASPER_SPOT = (0.5, 1.4)
"""Jasper orb spot radius range in units of ``spacing_mm``."""

JASPER_PRESS = 0.8
"""Neighbouring orbs may overlap down to this fraction of their combined ring radii."""

Stone = Literal["agate", "malachite", "onyx", "geode", "jasper"]


@dataclass(frozen=True)
class AgateParams:
    stone: Stone = "agate"  # agate (nodules) | malachite (flames) | onyx (layers) | geode (crystals) | jasper (orbs)
    spacing_mm: float = 4.0  # minimum distance between neighbouring band centrelines
    band_mm: float = 1.8  # white band width
    bridge_mm: float = 2.0  # black bridge between dashes of a band
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


class Field(NamedTuple):
    z: np.ndarray  # (len(y), len(x)) growth field
    solids: list[BaseGeometry]  # white regions inside the zero sublevel set (cavities, spots)
    signed: bool  # bands at negative levels too
    rings: int | None  # number of bands above zero, or every level up to the field maximum
    count: int  # nodules, cores, layers, cavities or orbs


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise such as 1.8 + 1.5 = 3.3000000000000003."""
    return math.ceil(round(value * 10, 9)) / 10


def _validate(p: AgateParams) -> None:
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
        raise ValueError(
            f"bridge_mm {p.bridge_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use bridge_mm >= {p.min_feature_mm:g}"
        )


def _noise(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Smooth noise of feature size ``NOISE_SIGMA_MM`` with largest magnitude 1."""
    n = ndimage.gaussian_filter(rng.standard_normal(shape), NOISE_SIGMA_MM / GRID_MM)
    return n / np.abs(n).max()


def _ramped(base: np.ndarray, amplitude: float, rng: np.random.Generator) -> np.ndarray:
    """``base`` plus noise that is zero where ``base <= 0`` and fades in over ``NOISE_RAMP_MM``."""
    return base + amplitude * _noise(base.shape, rng) * np.clip(base / NOISE_RAMP_MM, 0.0, 1.0)


def _place(
    rng: np.random.Generator,
    bounds: tuple[float, float, float, float],
    radii: np.ndarray,
    reach: float,
    inset: float,
) -> list[tuple[float, float, float]]:
    """``(cx, cy, r)`` of non-overlapping disks, largest first, kept ``r_i + r_j + reach`` apart.

    Centres stay ``inset * r`` inside ``bounds`` (or at its middle if that is too tight). The first
    (largest) disk always fits; later ones are dropped after ``PLACE_TRIES`` misses.
    """
    x0, y0, x1, y1 = bounds
    placed: list[tuple[float, float, float]] = []
    for r in sorted(radii.tolist(), reverse=True):
        margin_x = min(inset * r, (x1 - x0) / 2)
        margin_y = min(inset * r, (y1 - y0) / 2)
        for _ in range(PLACE_TRIES):
            cx, cy = rng.uniform(x0 + margin_x, x1 - margin_x), rng.uniform(y0 + margin_y, y1 - margin_y)
            if all(math.hypot(cx - qx, cy - qy) >= r + qr + reach for qx, qy, qr in placed):
                placed.append((cx, cy, r))
                break
    return placed


def _blobs(
    spots: list[tuple[float, float, float]], shrink: float, rng: np.random.Generator
) -> list[tuple[float, float, float, tuple[np.ndarray, np.ndarray]]]:
    """Wobbly blobs ``(cx, cy, nominal radius, (amplitudes, phases))`` reaching <= ``r - shrink`` from each centre."""
    blobs = []
    for cx, cy, r in spots:
        amp = rng.uniform(0, BLOB_WOBBLE, len(BLOB_HARMONICS))
        blobs.append((cx, cy, (r - shrink) / (1 + amp.sum()), (amp, rng.uniform(0, 2 * math.pi, len(BLOB_HARMONICS)))))
    return blobs


def _outline(theta: np.ndarray, radius: float, wobble: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    amp, phase = wobble
    k = np.array(BLOB_HARMONICS)
    return radius * (1 + (amp * np.cos(np.multiply.outer(theta, k) + phase)).sum(axis=-1))


def _blob_mask(
    x: np.ndarray, y: np.ndarray, blobs: list[tuple[float, float, float, tuple[np.ndarray, np.ndarray]]]
) -> np.ndarray:
    """Grid points inside any of the wobbly blobs ``(cx, cy, r, wobble)``."""
    inside = np.zeros((len(y), len(x)), dtype=bool)
    for cx, cy, r, wobble in blobs:
        dx, dy = x[None, :] - cx, y[:, None] - cy
        inside |= np.hypot(dx, dy) < _outline(np.arctan2(dy, dx), r, wobble)
    return inside


def _blob_polygon(cx: float, cy: float, r: float, wobble: tuple[np.ndarray, np.ndarray]) -> ShapelyPolygon:
    theta = np.linspace(0, 2 * math.pi, 360, endpoint=False)
    rho = _outline(theta, r, wobble)
    return ShapelyPolygon(np.column_stack([cx + rho * np.cos(theta), cy + rho * np.sin(theta)]))


def _agate(p: AgateParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> Field:
    bounds = (x[0], y[0], x[-1], y[-1])
    hi = min(min(x[-1] - x[0], y[-1] - y[0]) / 2, AGATE_MAX_MM)
    area = (x[-1] - x[0]) * (y[-1] - y[0])
    radii = rng.uniform(AGATE_SIZE * hi, hi, max(1, round(4 * area / (math.pi * hi**2))))
    blobs = _blobs(_place(rng, bounds, radii, p.spacing_mm, NODULE_INSET), 0.0, rng)
    depth = ndimage.distance_transform_edt(_blob_mask(x, y, blobs)) * GRID_MM
    return Field(_ramped(depth, AGATE_NOISE_MM, rng), [], False, None, len(blobs))


def _malachite(p: AgateParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> Field:
    area = (x[-1] - x[0]) * (y[-1] - y[0])
    clusters = rng.uniform((x[0], y[0]), (x[-1], y[-1]), (max(2, round(area / MALACHITE_CLUSTER_MM**2)), 2))
    cores: list[tuple[float, float, float]] = []
    for cx, cy in clusters:
        for _ in range(rng.integers(*MALACHITE_CORES, endpoint=True)):
            r = rng.uniform(*MALACHITE_CORE_MM)
            angle, dist = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2.5 * MALACHITE_CORE_MM[1])
            cores.append((cx + dist * math.cos(angle), cy + dist * math.sin(angle), r))
    growth = rng.uniform(0, 2 * math.pi)
    ux, uy = math.cos(growth), math.sin(growth)
    z = np.full((len(y), len(x)), np.inf)
    for cx, cy, r in cores:
        dx, dy = x[None, :] - cx, y[:, None] - cy
        np.minimum(z, np.hypot(dx, dy) - r - MALACHITE_FLAME * (dx * ux + dy * uy), out=z)
    return Field(_ramped(z, 0.15 * p.spacing_mm, rng), [], True, None, len(cores))


def _onyx(p: AgateParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> Field:
    width = x[-1] - x[0]
    tilt = math.radians(rng.uniform(-ONYX_TILT_DEG, ONYX_TILT_DEG))
    xx, yy = np.meshgrid(x - x[0], y - y[0])
    across = yy * math.cos(tilt) - xx * math.sin(tilt)
    along = xx * math.cos(tilt) + yy * math.sin(tilt)
    wave = width * rng.uniform(ONYX_WAVE[1], 2 * ONYX_WAVE[1])
    beat = 6 * p.spacing_mm * rng.uniform(1.0, 2.0)
    z = (
        across
        + ONYX_WAVE[0] * wave * np.sin(2 * math.pi * along / wave + rng.uniform(0, 2 * math.pi))
        + ONYX_THICKNESS * beat / (2 * math.pi) * np.sin(2 * math.pi * across / beat + rng.uniform(0, 2 * math.pi))
        + 0.5 * p.spacing_mm * _noise(xx.shape, rng)
    )
    return Field(z, [], True, None, 1)


def _crystal_lining(
    cavity: ShapelyPolygon, cx: float, cy: float, r: float, p: AgateParams, rng: np.random.Generator
) -> BaseGeometry:
    """Black crystal teeth along the cavity wall pointing at its centre, each wide enough for min_feature."""
    wall = cavity.exterior
    teeth: list[ShapelyPolygon] = []
    pos = 0.0
    while pos < wall.length:
        step = rng.uniform(*GEODE_CRYSTAL_MM)
        a, b = wall.interpolate(pos), wall.interpolate(min(pos + step, wall.length))
        mx, my = (a.x + b.x) / 2, (a.y + b.y) / 2
        depth = rng.uniform(*GEODE_CRYSTAL_DEPTH) * r / math.hypot(cx - mx, cy - my)
        apex = (mx + depth * (cx - mx), my + depth * (cy - my))
        # Base corners pushed outwards a little so the tooth roots in the wall.
        root_a = (a.x + 0.1 * (a.x - cx), a.y + 0.1 * (a.y - cy))
        root_b = (b.x + 0.1 * (b.x - cx), b.y + 0.1 * (b.y - cy))
        teeth.append(ShapelyPolygon([root_a, apex, root_b]))
        pos += step
    radius = p.min_feature_mm / 2 + FILLET_MARGIN_MM
    return unary_union(teeth).buffer(-radius).buffer(radius)


def _geode(p: AgateParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> Field:
    bounds = (x[0], y[0], x[-1], y[-1])
    short = min(x[-1] - x[0], y[-1] - y[0])
    area = (x[-1] - x[0]) * (y[-1] - y[0])
    lo, hi = (f * short for f in GEODE_SIZE)
    rind = (GEODE_RINGS + 1.5) * p.spacing_mm
    radii = rng.uniform(lo, hi, max(1, round(3 * area / (math.pi * (hi + rind) ** 2)))) + rind
    blobs = _blobs(_place(rng, bounds, radii, p.spacing_mm, NODULE_INSET), rind, rng)
    distance = ndimage.distance_transform_edt(~_blob_mask(x, y, blobs)) * GRID_MM
    cavities = []
    for cx, cy, r, wobble in blobs:
        cavity = _blob_polygon(cx, cy, r, wobble)
        cavities.append(cavity.difference(_crystal_lining(cavity, cx, cy, r, p, rng)))
    return Field(_ramped(distance, 0.3 * p.spacing_mm, rng), cavities, False, GEODE_RINGS, len(blobs))


def _jasper(p: AgateParams, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> Field:
    bounds = (x[0], y[0], x[-1], y[-1])
    area = (x[-1] - x[0]) * (y[-1] - y[0])
    spot_lo, spot_hi = (f * p.spacing_mm for f in JASPER_SPOT)
    reach = (JASPER_RINGS + 0.5) * p.spacing_mm
    radii = rng.uniform(spot_lo, spot_hi, max(1, round(2 * area / (math.pi * (spot_hi + reach) ** 2))))
    orbs = _place(rng, bounds, radii, 2 * JASPER_PRESS * reach, 0.0)
    z = np.full((len(y), len(x)), np.inf)
    for cx, cy, r in orbs:
        np.minimum(z, np.hypot(x[None, :] - cx, y[:, None] - cy) - r, out=z)
    spots = [Point(cx, cy).buffer(r) for cx, cy, r in orbs]
    return Field(_ramped(z, 0.25 * p.spacing_mm, rng), spots, False, JASPER_RINGS, len(orbs))


STONES = {"agate": _agate, "malachite": _malachite, "onyx": _onyx, "geode": _geode, "jasper": _jasper}


def _field(p: AgateParams, x: np.ndarray, y: np.ndarray) -> Field:
    field = STONES[p.stone](p, x, y, np.random.default_rng(p.seed))
    return field._replace(z=ndimage.gaussian_filter(field.z, SMOOTH_MM / GRID_MM, mode="nearest"))


def _max_slope(z: np.ndarray, dx: float, dy: float) -> float:
    """Lipschitz constant of the bilinear interpolant of ``z`` (per mm)."""
    slope_x = np.abs(np.diff(z, axis=1)) / dx
    slope_y = np.abs(np.diff(z, axis=0)) / dy
    cell_x = np.maximum(slope_x[:-1], slope_x[1:])
    cell_y = np.maximum(slope_y[:, :-1], slope_y[:, 1:])
    return float(np.hypot(cell_x, cell_y).max())


def _levels(field: Field, interval: float) -> np.ndarray:
    first = math.floor(float(field.z.min()) / interval) + 1 if field.signed else 1
    last = field.rings if field.rings is not None else math.ceil(float(field.z.max()) / interval) - 1
    return interval * np.arange(first, last + 1)


def _contours(x: np.ndarray, y: np.ndarray, z: np.ndarray, levels: np.ndarray) -> list[tuple[LineString, bool]]:
    """Contour lines in mm with a flag telling whether each one is a closed loop."""
    generator = contour_generator(x, y, z, line_type=LineType.Separate)
    lines: list[tuple[LineString, bool]] = []
    for level in levels:
        for points in generator.lines(float(level)):
            if len(points) >= 2:
                lines.append((LineString(points), len(points) > 2 and bool(np.array_equal(points[0], points[-1]))))
    return lines


def _dashes(line: LineString, closed: bool, p: AgateParams) -> list[LineString]:
    """Split ``line`` into dashes close to ``DASH_MM`` separated by ``bridge_mm``, evenly over its length.

    A closed loop gets as many bridges as dashes; an open line starts and ends with a dash.
    """
    length = line.length
    period = DASH_MM + p.bridge_mm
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


def _unwrapped(holes: list[ShapelyPolygon], min_feature_mm: float) -> list[int]:
    """Indices of holes that do not enclose black behind a neck thinner than ``min_feature_mm``.

    Dilating such a hole by ``min_feature_mm / 2`` closes the neck and traps the black as an interior ring.
    """
    dilated = shapely.buffer(np.array(holes, dtype=object), min_feature_mm / 2, quad_segs=16)
    return [
        i
        for i, d in enumerate(dilated)
        if all(ShapelyPolygon(ring).area <= PENINSULA_AREA_FLOOR_MM2 for ring in d.interiors)
    ]


def generate(params: AgateParams) -> Pattern:
    """Build the banded-stone pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    x = np.linspace(x0, x1, max(2, round((x1 - x0) / GRID_MM) + 1))
    y = np.linspace(y0, y1, max(2, round((y1 - y0) / GRID_MM) + 1))
    field = _field(p, x, y)

    interval = _max_slope(field.z, x[1] - x[0], y[1] - y[0]) * p.spacing_mm
    levels = _levels(field, interval)
    dashes = [dash for line, closed in _contours(x, y, field.z, levels) for dash in _dashes(line, closed, p)]

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    radius = fillet_radius(0.0, p.min_gap_mm)
    bands = [dash.buffer(p.band_mm / 2, cap_style="flat").intersection(inner) for dash in dashes]
    cut = open_holes(bands, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    shapes = [ShapelyPolygon(c) for c in cut]
    keep = set(notch_free(shapes, p.min_feature_mm)) & set(_unwrapped(shapes, p.min_feature_mm))
    cut = [c for i, c in enumerate(cut) if i in keep]
    solids = [s.intersection(inner) for s in field.solids]
    cut += open_holes(solids, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    shapes = [ShapelyPolygon(c) for c in cut]
    kept = separated(shapes, p.min_feature_mm)
    holes: list[Polygon] = [cut[i] for i in kept]

    material = 1 - sum(shapes[i].area for i in kept) / inner.area
    if not COVERAGE_RANGE[0] <= material <= COVERAGE_RANGE[1]:
        raise ValueError(
            f"{p.stone} bands leave {material:.0%} material, outside {COVERAGE_RANGE}; use a larger sheet,"
            f" another seed or a smaller spacing_mm"
        )

    meta: dict[str, object] = {
        "stone": p.stone,
        "spacing_mm": round(p.spacing_mm, 4),
        "band_mm": round(p.band_mm, 4),
        "bridge_mm": round(p.bridge_mm, 4),
        "seed": p.seed,
        "interval": round(interval, 4),
        "levels": len(levels),
        "bodies": field.count,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "agate", meta)
