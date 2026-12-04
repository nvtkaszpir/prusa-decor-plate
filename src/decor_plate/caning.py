"""Caning: chair-cane and rattan webbing weaves as white openings between black cane strands.

Every weave is a lattice of convex openings laid out so that neighbouring openings stay at least
``strand_mm`` apart; the black material left between them is the cane. The lattice is anchored
on the sheet centre and repeats over the whole inner area. ``weave`` picks the webbing:

* ``viennese``: traditional hand-woven seven-step cane (two vertical, two horizontal, two diagonal
  courses; Perry, *Seat Weaving*, https://www.gutenberg.org/files/53288/53288-h/53288-h.htm;
  http://faculty.mnsu.edu/waynesharp/chair-caning-instructions). The paired vertical and horizontal
  strands frame square cells whose corners the diagonal pairs cut off, so each cell opens as an
  octagon; where the pairs cross, the gap between the two strands of each pair leaves a small
  diamond eye ringed by cane (the 4.8.8 look of pre-woven Vienna/"French" cane webbing,
  https://www.honeywellrattan.com/cane-webbing);
* ``radio``: radio weave / hexagon webbing, three strand courses at 60 degrees (triaxial,
  kagome weave, https://en.wikipedia.org/wiki/Triaxial_weaving) whose crossings close into
  triangles of cane around hexagonal openings (https://baysidecane.com/raw-materials-and-import);
* ``square``: open square mesh with both diagonals through every crossing, each mesh cell
  opening as four triangles (square "Union" mesh of rattan webbing catalogues,
  https://leisuretouchrattan.com/different-types-of-cane-webbing-rolls);
* ``blind``: close-woven cane (https://hhperkins.com/products/close-wove,
  https://www.vandykes.com/close-weave-pre-woven-cane/p/205603): dense horizontal strands bound by
  staggered ties, leaving only short brick-laid slits;
* ``basket``: plain over/under basket wicker of wide flat strands (plain plaiting,
  https://museum.wa.gov.au/explore/intertwined/index.html). The strands are the white openings:
  at every crossing the "over" strand is cut out whole, while the "under" strand is interrupted by a
  black ``strand_mm`` bridge along each edge of the over strand, so the openings alternate between
  upright and lying rectangles; the black gaps between strands meet in small squares.

Why the contest rules hold:

* gaps: each opening is clipped to the inner rectangle and opened with a disk of radius >= min_gap
  / 2 (``geometry.open_holes``); convex openings never split, so every hole is simply connected and
  every white gap is wide enough;
* features and connectivity: openings are disjoint convex shapes at least ``strand_mm`` (>= min
  feature) apart, so the black between them is one connected web of strands >= the minimum feature,
  attached to the frame wherever it reaches it;
* if the opening would drop more than ``1 - MIN_KEPT_SHARE`` of the white area of one period, or
  the black share of a period falls outside the coverage range, the cell does not suit the strands
  and ``generate`` raises with a suggested ``cell_mm``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import fillet_radius, hole_pattern, inner_box, open_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

Weave = Literal["viennese", "radio", "square", "blind", "basket"]

SQRT2 = math.sqrt(2)
SQRT3 = math.sqrt(3)

MIN_KEPT_SHARE = 0.7
"""Least share of a period's ideal opening area that must survive the min-gap opening."""

COVERAGE_MARGIN = 0.02
"""Distance a period's black share must keep from the ends of ``COVERAGE_RANGE``."""

EYE_MARGIN_MM = 0.1
"""Extra inradius beyond the fillet radius a ``viennese`` crossing eye needs to be cut."""

MIN_REPEATS = 4
"""Least number of cells across the shorter inner side, so the weave repeats over the sheet."""

MAX_HOLES = 20000
"""Most holes a full pattern may have."""

CELL_SEARCH_STEP = 1.1
"""Growth factor when searching a feasible ``cell_mm`` to suggest."""

CELL_SEARCH_LIMIT = 60
"""Most search steps before giving up on suggesting a cell size."""


@dataclass(frozen=True)
class CaningParams:
    # webbing: viennese (seven-step octagons) | radio (hexagons) | square (mesh with diagonals) | blind (close weave slits) | basket (over/under wicker)
    weave: Weave = "viennese"
    # weave repeat: square cell (viennese, square, basket strand pitch), hexagon spacing (radio) or slit pitch (blind)
    cell_mm: float = 12.0
    # width of the black cane strands between openings
    strand_mm: float = 2.0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def period(weave: Weave, cell: float, strand: float, slit: float) -> tuple[float, float]:
    """Horizontal and vertical repeat of the weave in mm."""
    if weave == "radio":
        return cell, cell * SQRT3
    if weave == "blind":
        return cell, 2 * (strand + slit)
    if weave == "basket":
        return 2 * cell, 2 * cell
    return cell, cell


def slit_mm(p: CaningParams) -> float:
    """Height of the ``blind`` slits: the strand width, but always wide enough to survive the opening."""
    return max(p.strand_mm, 2 * fillet_radius(0.0, p.min_gap_mm) + EYE_MARGIN_MM)


def _grid(cx: float, cy: float, half_w: float, half_h: float, dx: float, dy: float, *, stagger: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lattice points ``(cx + (i + s_j) dx, cy + j dy)`` covering the box, with ``s_j = j/2 mod 1`` when staggered.

    Returns ``x, y, i, j`` flat arrays.
    """
    ni, nj = math.ceil(half_w / dx) + 2, math.ceil(half_h / dy) + 2
    i, j = np.meshgrid(np.arange(-ni, ni + 1), np.arange(-nj, nj + 1))
    i, j = i.ravel(), j.ravel()
    shift = (j % 2) / 2 if stagger else 0.0
    return cx + (i + shift) * dx, cy + j * dy, i, j


def _polygons(x: np.ndarray, y: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """Copies of the vertex list ``shape`` (K, 2) translated to every ``(x, y)``."""
    if len(x) == 0:
        return np.array([], dtype=object)
    pts = np.stack([x, y], axis=1)[:, None, :] + shape[None, :, :]
    return shapely.polygons(pts)


def _box(hx: float, hy: float) -> np.ndarray:
    return np.array([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)])


def openings(p: CaningParams, cx: float, cy: float, half_w: float, half_h: float, cell: float) -> np.ndarray:
    """Ideal (unopened) openings of the weave covering the box ``|x - cx| <= half_w, |y - cy| <= half_h``.

    An empty array means the strands leave no room for openings at this cell size.
    """
    s = p.strand_mm
    if p.weave == "viennese":
        q = (cell - s) / 2  # half side of the square framed by the vertical and horizontal pairs
        if q <= 0:
            return np.array([], dtype=object)
        leg = 2 * q / (2 + SQRT2)  # corner cut that makes the octagon regular
        octagon = np.array([(-q + leg, -q), (q - leg, -q), (q, -q + leg), (q, q - leg),
                            (q - leg, q), (-q + leg, q), (-q, q - leg), (-q, -q + leg)])
        x, y, _, _ = _grid(cx, cy, half_w, half_h, cell, cell)
        shapes = [_polygons(x, y, octagon)]
        eye = s + leg - s * SQRT2  # half diagonal of the crossing eye, ringed by s of cane
        if eye / SQRT2 >= fillet_radius(0.0, p.min_gap_mm) + EYE_MARGIN_MM:
            diamond = np.array([(eye, 0.0), (0.0, eye), (-eye, 0.0), (0.0, -eye)])
            shapes.append(_polygons(x + cell / 2, y + cell / 2, diamond))
        return np.concatenate(shapes)
    if p.weave == "radio":
        inradius = (cell * SQRT3 / 2 - s) / 2  # strand lines are cell * sqrt3 / 2 apart
        if inradius <= 0:
            return np.array([], dtype=object)
        r = 2 * inradius / SQRT3
        hexagon = np.array([(r, 0.0), (r / 2, inradius), (-r / 2, inradius), (-r, 0.0), (-r / 2, -inradius), (r / 2, -inradius)])
        x, y, _, _ = _grid(cx, cy, half_w, half_h, cell, cell * SQRT3 / 2, stagger=True)
        return _polygons(x, y, hexagon)
    if p.weave == "square":
        h = cell / 2
        x, y, _, _ = _grid(cx, cy, half_w, half_h, cell, cell)
        corners = [(-h, -h), (h, -h), (h, h), (-h, h)]
        tiles = np.concatenate([_polygons(x, y, np.array([(0.0, 0.0), corners[k], corners[(k + 1) % 4]])) for k in range(4)])
        inset = shapely.buffer(tiles, -s / 2, join_style="mitre")
        return inset[~shapely.is_empty(inset)]
    if p.weave == "blind":
        slit = slit_mm(p)
        if cell <= s:
            return np.array([], dtype=object)
        x, y, _, _ = _grid(cx, cy, half_w, half_h, cell, s + slit, stagger=True)
        return _polygons(x, y, _box((cell - s) / 2, slit / 2))
    # basket: strands of width cell - 2s with 2s gaps; the over strand at each crossing is cut out with
    # the gap stretches on both its ends up to the s-wide bridges of the neighbouring crossings.
    band = cell - 2 * s
    if band <= 0:
        return np.array([], dtype=object)
    x, y, i, j = _grid(cx, cy, half_w, half_h, cell, cell)
    upright = (i + j) % 2 == 0
    long_half = band / 2 + s
    return np.concatenate([
        _polygons(x[upright], y[upright], _box(band / 2, long_half)),
        _polygons(x[~upright], y[~upright], _box(long_half, band / 2)),
    ])


def _open(p: CaningParams, shapes: np.ndarray) -> list[ShapelyPolygon]:
    holes = open_holes(shapes, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    return [ShapelyPolygon(h) for h in holes]


def period_stats(p: CaningParams, cell: float) -> tuple[float, float, int]:
    """``(kept share, black share, holes)`` of one weave period of ``cell``.

    Measured on a patch of two periods each way; the patch is a whole number of periods, so its
    shares and per-period hole count do not depend on where the lattice sits in it.
    """
    px, py = period(p.weave, cell, p.strand_mm, slit_mm(p))
    patch = shapely.box(-px, -py, px, py)
    ideal = openings(p, 0.0, 0.0, px, py, cell)
    if len(ideal) == 0:
        return 0.0, 1.0, 0
    clipped = shapely.intersection(ideal, patch)
    clipped = clipped[~shapely.is_empty(clipped)]
    ideal_area = float(shapely.area(clipped).sum())
    opened = _open(p, ideal)
    white = float(sum(h.intersection(patch).area for h in opened))
    centres = shapely.centroid(np.array(opened, dtype=object))
    # Half-open window, nudged off the lattice, so openings centred on the patch edge count once.
    cx, cy = shapely.get_x(centres) - 1e-3 * px, shapely.get_y(centres) - 1e-3 * py
    count = int(((cx >= -px) & (cx < px) & (cy >= -py) & (cy < py)).sum())
    kept = white / ideal_area if ideal_area > 0 else 0.0
    return kept, 1.0 - white / patch.area, count // 4


def _feasible(p: CaningParams, cell: float) -> bool:
    kept, black, _ = period_stats(p, cell)
    low, high = COVERAGE_RANGE
    return kept >= MIN_KEPT_SHARE and low + COVERAGE_MARGIN <= black <= high - COVERAGE_MARGIN


def _validate(p: CaningParams) -> None:
    if p.strand_mm < p.min_feature_mm:
        raise ValueError(
            f"strand_mm {p.strand_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use strand_mm >= {p.min_feature_mm:g}"
        )
    if p.cell_mm <= 0:
        raise ValueError(f"cell_mm must be > 0, got {p.cell_mm:g}")
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    largest = min(x1 - x0, y1 - y0) / MIN_REPEATS
    if p.cell_mm > largest:
        raise ValueError(
            f"cell_mm {p.cell_mm:g} repeats fewer than {MIN_REPEATS} times across the {min(x1 - x0, y1 - y0):g} mm inner area;"
            f" use cell_mm <= {math.floor(largest * 10) / 10:g} so the weave covers the sheet"
        )
    kept, black, per_period = period_stats(p, p.cell_mm)
    low, high = COVERAGE_RANGE
    if kept < MIN_KEPT_SHARE or not low + COVERAGE_MARGIN <= black <= high - COVERAGE_MARGIN:
        problem = (
            f"cell_mm {p.cell_mm:g} does not suit {p.strand_mm:g} mm strands in the {p.weave} weave: openings"
            f" keep {kept:.0%} of their area (need {MIN_KEPT_SHARE:.0%}) and cane covers {black:.0%}"
            f" (need {low + COVERAGE_MARGIN:.0%}-{high - COVERAGE_MARGIN:.0%})"
        )
        too_open = kept >= MIN_KEPT_SHARE and black < low + COVERAGE_MARGIN
        cell = p.cell_mm
        for _ in range(CELL_SEARCH_LIMIT):
            cell = cell / CELL_SEARCH_STEP if too_open else cell * CELL_SEARCH_STEP
            if cell > largest:
                break
            if _feasible(p, cell):
                bound = f"<= {math.floor(cell * 2) / 2:g}" if too_open else f">= {math.ceil(cell * 2) / 2:g}"
                raise ValueError(f"{problem}; use cell_mm {bound}")
        advice = "a wider strand_mm" if too_open else f"a thinner strand_mm (>= {p.min_feature_mm:g})"
        raise ValueError(f"{problem}; use {advice}")
    px, py = period(p.weave, p.cell_mm, p.strand_mm, slit_mm(p))
    estimate = (x1 - x0) * (y1 - y0) / (px * py) * per_period
    if estimate > MAX_HOLES:
        raise ValueError(
            f"cell_mm {p.cell_mm:g} gives about {estimate:.0f} openings (at most {MAX_HOLES}); use a larger cell_mm"
        )


def generate(params: CaningParams) -> Pattern:
    """Build the cane webbing of ``params.weave``; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    ideal = openings(p, p.width_mm / 2, p.height_mm / 2, (x1 - x0) / 2, (y1 - y0) / 2, p.cell_mm)
    clipped = shapely.intersection(ideal, inner)
    clipped = clipped[~shapely.is_empty(clipped)]
    holes = open_holes(clipped, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "weave": p.weave,
        "cell_mm": round(p.cell_mm, 4),
        "strand_mm": round(p.strand_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "caning", meta)
