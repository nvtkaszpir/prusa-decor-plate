"""Quasicrystal interference: a sum of plane waves with n-fold symmetric wave vectors, cut into blobs or contours.

The field is ``f(x, y) = sum_k cos(2 pi / wavelength * (x cos t_k + y sin t_k))`` with the wave
directions ``t_k = 360 / n * k`` degrees, measured from the sheet centre.  Rotating by 360 / n
degrees permutes the waves, so the pattern has exact n-fold rotational symmetry about the centre,
yet for n = 5, 7, 8 and 12 the wave vectors are incommensurate and it never repeats: the
quasicrystal "sums of waves in the plane" of Keegan McAllister
(http://mainisusuallyafunction.blogspot.com/2011/10/quasicrystals-as-sums-of-waves-in-plane.html,
after John Baez and Greg Egan, https://math.ucr.edu/home/baez/twf_ascii/week271), and the
"Fourier-space" density waves crystallographers use to describe quasicrystals (Ron Lifshitz,
https://www.tau.ac.il/~ronlif/pubs/IntroFourierNotes-1995.pdf).  ``five`` is the decagonal
(Penrose-like) quasicrystal, ``eight`` the octagonal (Ammann-Beenker) one, ``twelve`` the
dodecagonal one and ``seven`` a heptagonal pattern no crystal or common tiling can show.  As a
cosine is even, the waves of opposite directions coincide: an even n needs only n / 2 waves and
an odd n is in fact 2n-fold symmetric.  The field is normalised to [-1, 1] (1 only at the centre).

``render`` chooses what is cut out:

* ``blobs``: the region where the field exceeds ``threshold``.  As in the reaction pattern it is
  sampled on a 0.1 mm raster and opened there: white with a disk of min_gap / 2, then black with a
  disk of min_feature / 2 (both plus a margin covering the contour smoothing).  Where the white
  percolates it encloses black islands; all black components are joined by the bridges of a
  minimum spanning tree, each across the narrowest white neck between two of them, and the white
  is opened once more to drop slivers beside the bridges.  The white regions are vectorised
  (exteriors only), clipped to the inner rectangle and opened with a disk of radius >= min_gap / 2.
  Holes closer than min_feature (across a black junction) are trimmed, larger first: a hole loses
  everything within min_feature of the larger ones kept and is opened again;
* ``contours``: the level line ``f = threshold`` (the blob outlines) as white bands broken into
  dashes by black bridges, like the topographic pattern.  Around each saddle of the field near the
  threshold two branches of the line come close; the shorter one gives way, so that all band
  centrelines stay a band plus min_feature apart.  The bands are clipped to the inner rectangle and
  opened with a disk of radius >= min_gap / 2, and a dash wrapping too-thin black (a hairpin) is dropped.

So the holes are disjoint, simply connected, at least min_gap wide, >= min_feature apart and inside
the inner rectangle, and the material is one region together with the frame.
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

from decor_plate.fieldholes import (
    RASTER_MM,
    SEPARATION_MARGIN_MM,
    join_black,
    opening,
    radius_px,
    regions,
    separate_holes,
)
from decor_plate.geometry import (
    CLOSING_QUAD_SEGS,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    notch_free,
    open_holes,
)
from decor_plate.geometry import coords as geometry_coords
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

Symmetry = Literal["five", "seven", "eight", "twelve"]
Render = Literal["blobs", "contours"]

FOLDS: dict[str, int] = {"five": 5, "seven": 7, "eight": 8, "twelve": 12}

MAX_THRESHOLD = 0.3
"""Largest ``|threshold|``: further out the level line shrinks to sparse loops around the extremes of the field."""

GRID_MM = 0.25
"""Field sampling step for the contour lines."""

BAND_MM = 1.8
"""White contour band width (widened to the min_gap fillet if that is wider)."""

DASH_WAVELENGTHS = 2.0
"""Contour dash length in wavelengths."""

SIMPLIFY_MM = 0.01
"""Contour line simplification: drops the near-duplicate points contourpy leaves beside grid nodes, whose
buffers have tiny spikes that self-intersect once the hole coordinates are rounded."""


@dataclass(frozen=True)
class QuasicrystalParams:
    symmetry: Symmetry = "seven"  # n-fold rotational symmetry: wave directions at multiples of 360 / n degrees
    wavelength_mm: float = 10.0  # wavelength of each plane wave
    threshold: float = 0.0  # level of the field (normalised to [-1, 1]) above which a blob is white
    render: Render = "blobs"  # blobs: cut out where field > threshold | contours: dashed bands along field = threshold
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise such as 1.8 + 1.5 = 3.3000000000000003."""
    return math.ceil(round(value * 10, 9)) / 10


def _band_mm(p: QuasicrystalParams) -> float:
    return max(BAND_MM, 2 * fillet_radius(0.0, p.min_gap_mm))


def _spacing_mm(p: QuasicrystalParams) -> float:
    """Least distance between contour centrelines (also the bridge between dashes): a band plus min_feature."""
    return _band_mm(p) + p.min_feature_mm


def _min_wavelength(p: QuasicrystalParams) -> float:
    """Shortest wavelength whose half period holds the white (blob or band) and the black beside it."""
    return 2 * (p.min_gap_mm + p.min_feature_mm) if p.render == "blobs" else 2 * _spacing_mm(p)


def _validate(p: QuasicrystalParams) -> None:
    min_wavelength = _min_wavelength(p)
    if p.wavelength_mm < min_wavelength:
        raise ValueError(
            f"wavelength_mm {p.wavelength_mm:g} is too short for {p.render} with min_feature {p.min_feature_mm:g} mm"
            f" and min_gap {p.min_gap_mm:g} mm; use wavelength_mm >= {_round_up(min_wavelength):g}"
        )
    if abs(p.threshold) > MAX_THRESHOLD:
        raise ValueError(f"threshold {p.threshold:g} is outside [-{MAX_THRESHOLD:g}, {MAX_THRESHOLD:g}]")


def directions(folds: int) -> np.ndarray:
    """Angles (radians) of the distinct waves of an n-fold star: opposite directions give the same cosine."""
    count = folds if folds % 2 else folds // 2
    return 2 * math.pi / folds * np.arange(count)


def field(folds: int, wavelength_mm: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(len(y), len(x)) normalised wave sum at offsets ``x``, ``y`` (mm) from the centre of symmetry.

    Each wave is separable: ``cos(a + b) = cos a cos b - sin a sin b`` turns it into two outer products.
    """
    k = 2 * math.pi / wavelength_mm
    angles = directions(folds)
    z = np.zeros((y.size, x.size))
    for angle in angles:
        ax, by = k * math.cos(angle) * x, k * math.sin(angle) * y
        z += np.outer(np.cos(by), np.cos(ax)) - np.outer(np.sin(by), np.sin(ax))
    return z / angles.size


def _white_mask(z: np.ndarray, pad_px: int, p: QuasicrystalParams) -> np.ndarray:
    """Cleaned mask of ``z > threshold`` surrounded by ``pad_px`` of black (the frame), its black in one piece."""
    white = np.pad(z > p.threshold, pad_px, constant_values=False)
    gap_px, feature_px = radius_px(p.min_gap_mm), radius_px(p.min_feature_mm)
    white = ~opening(~opening(white, gap_px), feature_px)
    join_black(white, feature_px)
    return opening(white, gap_px)  # only turns white into black, so the black stays in one piece


def _blobs(p: QuasicrystalParams, folds: int) -> list[ShapelyPolygon]:
    """White regions where the field exceeds the threshold, clipped to the inner rectangle."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    nx, ny = round((x1 - x0) / RASTER_MM), round((y1 - y0) / RASTER_MM)
    pad_px = math.ceil(radius_px(p.min_feature_mm)) + 2  # deep enough for the frame to survive the black opening
    x = x0 + (np.arange(nx + 2 * pad_px) - pad_px + 0.5) * RASTER_MM
    y = y0 + (np.arange(ny + 2 * pad_px) - pad_px + 0.5) * RASTER_MM
    inside = slice(pad_px, -pad_px)
    z = field(folds, p.wavelength_mm, x[inside] - p.width_mm / 2, y[inside] - p.height_mm / 2)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    return [region.intersection(inner) for region in regions(_white_mask(z, pad_px, p), x, y)]


def _level_lines(x: np.ndarray, y: np.ndarray, z: np.ndarray, level: float) -> list[LineString]:
    """Simplified level lines of ``z`` in mm (closed loops end where they start)."""
    lines = contour_generator(x, y, z, line_type=LineType.Separate).lines(level)
    return [LineString(points).simplify(SIMPLIFY_MM) for points in lines if len(points) >= 2]


def _dashes(line: LineString, dash_mm: float, bridge_mm: float, band_mm: float) -> list[LineString]:
    """Split ``line`` into dashes close to ``dash_mm`` separated by ``bridge_mm``, evenly over its length.

    A closed loop gets as many bridges as dashes; an open line starts and ends with a dash.
    """
    length = line.length
    period = dash_mm + bridge_mm
    if line.is_closed:
        n = max(1, round(length / period))
        dash = length / n - bridge_mm
    else:
        n = max(1, round((length + bridge_mm) / period))
        dash = (length - (n - 1) * bridge_mm) / n
    if dash < band_mm:
        return []
    step = dash + bridge_mm
    return [substring(line, i * step, i * step + dash) for i in range(n)]


def _cut_apart(lines: list[LineString], spacing_mm: float) -> list[LineString]:
    """Cut lines into pieces >= ``spacing_mm`` apart, keeping the longer piece where two come closer.

    Branches of a level line come close around each saddle of the field near the threshold; the
    shorter branch gives way, and the pieces it is cut into are kept apart from each other in turn.
    The parts of one piece near each other (a hairpin) are left alone.
    """
    tree = shapely.STRtree(lines)
    reach = spacing_mm + SEPARATION_MARGIN_MM
    kept: dict[int, list[LineString]] = {}
    for i in sorted(range(len(lines)), key=lambda i: (-lines[i].length, i)):
        candidates = tree.query(lines[i], predicate="dwithin", distance=spacing_mm).tolist()
        near = [piece for j in candidates if j in kept for piece in kept[j]]
        kept[i] = []
        pending = [lines[i]]
        while pending:
            pending.sort(key=lambda line: line.length)
            line = pending.pop()
            close = [piece for piece in (*near, *kept[i]) if piece.distance(line) < spacing_mm]
            if not close:
                kept[i].append(line)
                continue
            rest = line.difference(shapely.union_all(close).buffer(reach))
            pending.extend(part for part in shapely.get_parts(rest).tolist() if not part.is_empty)
    return [piece for i in sorted(kept) for piece in kept[i]]


def _contours(p: QuasicrystalParams, folds: int) -> list[ShapelyPolygon]:
    """Dashed bands along the level line ``field = threshold``, >= min_feature apart, clipped to the inner rectangle."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    x = np.linspace(x0, x1, max(2, round((x1 - x0) / GRID_MM) + 1))
    y = np.linspace(y0, y1, max(2, round((y1 - y0) / GRID_MM) + 1))
    z = field(folds, p.wavelength_mm, x - p.width_mm / 2, y - p.height_mm / 2)
    band, spacing, dash = _band_mm(p), _spacing_mm(p), DASH_WAVELENGTHS * p.wavelength_mm
    dashes = [d for line in _level_lines(x, y, z, p.threshold) for d in _dashes(line, dash, spacing, band)]
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    return [d.buffer(band / 2, cap_style="flat").intersection(inner) for d in _cut_apart(dashes, spacing)]


NECK_MARGIN_MM = 0.05
"""Extra width beyond min_feature given to a widened neck, clear of the exact check's tolerance."""


def _widen_necks(holes: list[ShapelyPolygon], *, radius_mm: float, min_feature_mm: float) -> list[ShapelyPolygon]:
    """Trim holes that wrap a material peninsula attached through a neck thinner than ``min_feature_mm``.

    Dilating such a hole by half the minimum closes the neck and leaves an interior ring around the
    peninsula. The neck is the material near both that ring and the material outside the dilation
    (the peninsula's rim is a whole hole width away from the outside); the hole loses everything within
    half the minimum (plus a margin) of the neck and is re-opened with ``radius_mm``, so the neck
    becomes a bar at least ``min_feature_mm`` wide and the peninsula and the hole keep their shape.
    """
    r = min_feature_mm / 2
    out: list[ShapelyPolygon] = []
    for hole in holes:
        grown = shapely.get_parts(hole.buffer(r, quad_segs=CLOSING_QUAD_SEGS)).tolist()
        rings = [ring for part in grown for ring in part.interiors]
        if not rings:
            out.append(hole)
            continue
        trapped = shapely.union_all([ShapelyPolygon(ring) for ring in rings])
        filled = shapely.union_all([ShapelyPolygon(part.exterior) for part in grown])
        outside = shapely.box(*filled.buffer(4 * r).bounds).difference(filled)
        neck = trapped.buffer(2 * r).intersection(outside.buffer(2 * r)).difference(hole)
        trimmed = hole.difference(neck.buffer(r + NECK_MARGIN_MM, quad_segs=CLOSING_QUAD_SEGS))
        cut = open_holes([trimmed], inset_mm=0.0, radius_mm=radius_mm, min_feature_mm=min_feature_mm)
        out.extend(ShapelyPolygon(c) for c in cut)
    return out


def generate(params: QuasicrystalParams) -> Pattern:
    """Build the quasicrystal pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    folds = FOLDS[p.symmetry]
    radius = fillet_radius(0.0, p.min_gap_mm)
    if p.render == "blobs":
        cut = open_holes(_blobs(p, folds), inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
        holes = separate_holes(cut, radius, p.min_feature_mm)
    else:
        cut = open_holes(_contours(p, folds), inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
        holes = [cut[i] for i in notch_free([ShapelyPolygon(c) for c in cut], p.min_feature_mm)]
    widened = _widen_necks([ShapelyPolygon(h) for h in holes], radius_mm=radius, min_feature_mm=p.min_feature_mm)
    holes = [geometry_coords(h) for h in widened]

    meta: dict[str, object] = {
        "symmetry": p.symmetry,
        "folds": folds,
        "waves": directions(folds).size,
        "wavelength_mm": p.wavelength_mm,
        "threshold": round(p.threshold, 4),
        "render": p.render,
        "holes": len(holes),
    }
    if p.render == "contours":
        meta |= {
            "band_mm": round(_band_mm(p), 4),
            "dash_mm": round(DASH_WAVELENGTHS * p.wavelength_mm, 4),
            "spacing_mm": round(_spacing_mm(p), 4),
        }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "quasicrystal", meta)
