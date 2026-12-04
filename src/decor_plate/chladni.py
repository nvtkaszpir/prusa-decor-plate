"""Chladni figures: the nodal lines of a vibrating plate, where sprinkled sand gathers, as black strokes.

Ernst Chladni (1787) bowed sand-covered plates until the sand collected along the lines that stay
still (the nodal lines) of a standing wave. The plate shapes here follow the usual closed-form
approximations (https://paulbourke.net/geometry/chladni/index.html,
https://www.dynamicmath.xyz/chladni-patterns/, https://en.wikipedia.org/wiki/Ernst_Chladni):

* square plate of side ``L``, corner at the origin: the nodal set of
  ``cos(n pi x / L) cos(m pi y / L) - cos(m pi x / L) cos(n pi y / L)``, which always contains the
  diagonal ``x = y``; ``square_3_5``, ``square_4_7`` and ``square_2_9`` are the figures for those
  ``(n, m)``. Same-parity modes (3, 5) are symmetric under the whole symmetry group of the square;
  mixed-parity ones (4, 7), (2, 9) only under the two diagonal mirrors and the half turn;
* ``circular``: a circular plate of radius ``R`` in mode ``J_n(j_ns r / R) sin(n theta)``
  (``n = CIRCULAR_ORDER`` nodal diameters along the axes and diagonals, the ``s = CIRCULAR_ZERO``-th
  zero of ``J_n`` on the rim), whose nodal lines are the diameters and the circles at the zeros
  of the Bessel function ``J_n``;
* ``tiled``: the square ``TILED_MODE`` figure on small ``TILED_PLATE_MM`` plates.

``tile_mm`` is the plate size. 0 picks it automatically: ``AUTO_PLATES`` plates across the short
side of the inner area (an odd count, so the centred plates fit exactly; down to one when the
sheet is too small for the mode's line spacing), except for ``tiled``, which uses
``TILED_PLATE_MM``; a ``tile_mm`` at least the inner short side gives one centred plate. The
square field is even about every plate edge (``cos`` is
even), so outside the plate it continues as the plate's mirror images, and same-parity figures
repeat seamlessly with period ``L``. Circular plates smaller than the inner area sit in a square
grid of cells whose borders (the plate holders) are drawn as strokes too; a single plate's Bessel
field simply continues to the frame.

Why the contest rules hold:

* feature width: nodal lines are traced at the zero level with contourpy on a fine grid (offset
  from the grid so no node falls on the straight nodal lines), clipped to the inner area and
  buffered to ``band_mm`` >= min feature;
* connectivity: every connected group of strokes that does not reach the frame (closed nodal
  loops) is joined by a straight connector stroke of the same width, along a minimum spanning
  tree of the gaps between groups and the frame, so strokes and frame are one black region and
  every white region between them is simply connected;
* gap width: the white regions are opened with a disk of radius >= min_gap / 2 and split pieces
  separated (``geometry.strokes_to_holes``); narrow wedges where nodal lines cross stay black;
* the nodal lines of the mode are about ``plate / waves`` apart; if that is less than
  ``SPACING_FACTOR * (band_mm + min_gap)`` most white would be lost and ``generate`` raises
  with a larger plate size;
* coverage: if the material inside the frame is below ``MIN_MATERIAL`` (sparse lines on a
  large plate), ``generate`` raises with a wider ``band_mm`` or a smaller ``tile_mm`` rather
  than produce a sheet near the coverage limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from contourpy import LineType, contour_generator
from scipy import special
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern, Polygon

Mode = Literal["square_3_5", "square_4_7", "square_2_9", "circular", "tiled"]

TILED_MODE = (3, 7)
"""``(n, m)`` of the square figure on the ``tiled`` plates; same parity, so neighbouring plates join seamlessly."""

SQUARE_MODES: dict[str, tuple[int, int]] = {
    "square_3_5": (3, 5),
    "square_4_7": (4, 7),
    "square_2_9": (2, 9),
    "tiled": TILED_MODE,
}
"""``(n, m)`` of the square plate modes."""

CIRCULAR_ORDER = 4
"""Bessel order ``n`` of the circular mode: ``n`` nodal diameters."""

CIRCULAR_ZERO = 3
"""The rim of the circular plate lies on the ``s``-th zero of ``J_n``: ``s`` nodal circles within the plate."""

TILED_PLATE_MM = 61.0
"""Plate size of ``tiled`` while ``tile_mm`` is 0: four plates across the default sheet."""

AUTO_PLATES = 3
"""Plates across the inner short side while ``tile_mm`` is 0 (modes other than ``tiled``); odd, as plates are centred."""

MIN_MATERIAL = 0.08
"""Least material share of the inner area; sparser figures raise instead of nearing the coverage limit."""

MATERIAL_MARGIN = 1.05
"""Safety factor on the band width or plate size suggested for a too sparse figure."""

GRID_MM = 0.25
"""Largest field sampling step for tracing the nodal lines."""

GRID_OFFSET = (0.31, 0.73)
"""Grid nodes sit at these fractions of a step past the plate corner in x and y, so none lies on a straight
nodal line (axis, diagonal or antidiagonal of a plate), where the sign of the rounded field would be noise."""

SIMPLIFY_MM = 0.02
"""Tolerance for simplifying the traced nodal lines."""

SPACING_FACTOR = 1.4
"""Least nodal line spacing as a multiple of ``band_mm + min_gap``."""

STROKE_QUAD_SEGS = 8
"""Segments per quarter circle of the round stroke ends."""


@dataclass(frozen=True)
class ChladniParams:
    # plate mode: square_3_5 | square_4_7 | square_2_9 (square plate, n and m) | circular (Bessel mode) | tiled (small square plates)
    mode: Mode = "square_3_5"
    # width of the black nodal lines (the sand)
    band_mm: float = 2.0
    # plate size; 0 = auto (3 plates across the sheet, 61 mm plates for tiled), >= the inner short side = one plate
    tile_mm: float = 0.0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _spacing(p: ChladniParams) -> float:
    """Least distance between neighbouring nodal lines for ``band_mm`` strokes and ``min_gap`` openings."""
    return SPACING_FACTOR * (p.band_mm + p.min_gap_mm)


def _inner_side(p: ChladniParams) -> float:
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return min(x1 - x0, y1 - y0)


def plate_size(p: ChladniParams) -> float:
    """Side (square) or diameter (circular) of one plate in mm."""
    if p.tile_mm > 0:
        return p.tile_mm
    if p.mode == "tiled":
        return TILED_PLATE_MM
    side, waves = _inner_side(p), _waves(p.mode)
    # Odd counts only: one plate is centred on the sheet, so an odd count fills the short side exactly.
    return next((side / k for k in range(AUTO_PLATES, 1, -2) if side / k / waves >= _spacing(p)), side)


def _tiled_circles(p: ChladniParams) -> bool:
    return p.mode == "circular" and plate_size(p) < _inner_side(p)


def _bessel_zero(order: int, index: int) -> float:
    return float(special.jn_zeros(order, index)[-1])


def _waves(mode: Mode) -> float:
    """Nodal lines across one plate: its size divided by their typical spacing."""
    if mode == "circular":
        # Zeros of J_n are about pi apart, i.e. pi R / j_ns on a plate of radius R = size / 2.
        return 2 * _bessel_zero(CIRCULAR_ORDER, CIRCULAR_ZERO) / math.pi
    return float(max(SQUARE_MODES[mode]))


def field(p: ChladniParams, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Plate displacement at sheet points ``(x, y)`` in mm; the nodal lines are its zero set.

    The plate is centred on the sheet; tiled circular plates use the coordinates of their own cell.
    """
    size = plate_size(p)
    dx, dy = x - p.width_mm / 2, y - p.height_mm / 2
    if p.mode == "circular":
        if _tiled_circles(p):
            dx, dy = dx - size * np.round(dx / size), dy - size * np.round(dy / size)
        k = 2 * _bessel_zero(CIRCULAR_ORDER, CIRCULAR_ZERO) / size
        return special.jv(CIRCULAR_ORDER, k * np.hypot(dx, dy)) * np.sin(CIRCULAR_ORDER * np.arctan2(dy, dx))
    n, m = SQUARE_MODES[p.mode]
    u, v = math.pi * (dx / size + 0.5), math.pi * (dy / size + 0.5)
    return np.cos(n * u) * np.cos(m * v) - np.cos(m * u) * np.cos(n * v)


def _axis(lo: float, hi: float, corner: float, step: float, offset: float) -> np.ndarray:
    """Grid coordinates ``corner + (i + offset) step`` covering ``[lo, hi]`` with one step to spare."""
    first = math.floor((lo - corner) / step - offset) - 1
    last = math.ceil((hi - corner) / step - offset) + 1
    return corner + (np.arange(first, last + 1) + offset) * step


def _trace(p: ChladniParams, domain: ShapelyPolygon) -> list[BaseGeometry]:
    """Zero contours of the field over ``domain``, clipped to it."""
    size = plate_size(p)
    step = size / math.ceil(size / GRID_MM)
    x0, y0, x1, y1 = domain.bounds
    xs = _axis(x0, x1, p.width_mm / 2 - size / 2, step, GRID_OFFSET[0])
    ys = _axis(y0, y1, p.height_mm / 2 - size / 2, step, GRID_OFFSET[1])
    gx, gy = np.meshgrid(xs, ys)
    traced = contour_generator(xs, ys, field(p, gx, gy), line_type=LineType.Separate).lines(0.0)
    lines = shapely.simplify(np.array([LineString(xy) for xy in traced if len(xy) > 1], dtype=object), SIMPLIFY_MM)
    clipped = shapely.intersection(lines, domain)
    return [g for g in clipped if not g.is_empty and g.length > 0]


def _cell_grid(p: ChladniParams, inner: ShapelyPolygon) -> list[BaseGeometry]:
    """Nodal lines of the centre cell copied to every cell reaching into ``inner``, plus the cell borders."""
    size = plate_size(p)
    cx, cy = p.width_mm / 2, p.height_mm / 2
    cell = shapely.box(cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2)
    # ``inner`` is centred on the cell: along an axis where it is narrower than the cell no copy reaches it,
    # elsewhere it covers the whole cell, so the copies only ever show cell ∩ inner.
    pattern = np.array(_trace(p, cell.intersection(inner)), dtype=object)
    x0, y0, x1, y1 = inner.bounds
    ix = range(math.floor((x0 - cx) / size + 0.5), math.ceil((x1 - cx) / size - 0.5) + 1)
    iy = range(math.floor((y0 - cy) / size + 0.5), math.ceil((y1 - cy) / size - 0.5) + 1)
    lines = [g for i in ix for j in iy for g in shapely.transform(pattern, lambda c, i=i, j=j: c + (i * size, j * size))]
    lines += [LineString([(cx + (i + 0.5) * size, y0), (cx + (i + 0.5) * size, y1)]) for i in range(ix.start - 1, ix.stop)]
    lines += [LineString([(x0, cy + (j + 0.5) * size), (x1, cy + (j + 0.5) * size)]) for j in range(iy.start - 1, iy.stop)]
    return lines


def nodal_lines(p: ChladniParams) -> list[BaseGeometry]:
    """Centrelines of the sand inside the frame: the nodal lines (and, for tiled circular plates, the cell borders)."""
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    if not _tiled_circles(p):
        return _trace(p, inner)
    clipped = shapely.intersection(np.array(_cell_grid(p, inner), dtype=object), inner)
    return [g for g in clipped if not g.is_empty and g.length > 0]


def _find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _connectors(groups: list[ShapelyPolygon], frame: BaseGeometry, start_mm: float) -> list[LineString]:
    """Shortest segments joining every stroke group to the frame: a minimum spanning tree of their gaps.

    Candidate gaps come from a radius search that doubles from ``start_mm`` until the tree spans all groups.
    """
    nodes = np.array([*groups, frame], dtype=object)
    tree = shapely.STRtree(nodes)
    reach = start_mm
    while True:
        left, right = tree.query(nodes, predicate="dwithin", distance=reach)
        ahead = left < right
        left, right = left[ahead], right[ahead]
        gaps = shapely.distance(nodes[left], nodes[right])
        parent = list(range(len(nodes)))
        chosen: list[tuple[int, int, float]] = []
        for gap, a, b in sorted(zip(gaps.tolist(), left.tolist(), right.tolist(), strict=True)):
            ra, rb = _find(parent, a), _find(parent, b)
            if ra != rb:
                parent[ra] = rb
                chosen.append((a, b, gap))
        if len(chosen) == len(nodes) - 1:
            return [LineString(nearest_points(nodes[a], nodes[b])) for a, b, gap in chosen if gap > 0]
        reach *= 2


def sand(p: ChladniParams) -> tuple[BaseGeometry, int]:
    """The black strokes inside the frame (nodal lines plus connectors) and the number of connectors."""
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    lines = np.array(nodal_lines(p), dtype=object)
    strokes = shapely.union_all(shapely.buffer(lines, p.band_mm / 2, quad_segs=STROKE_QUAD_SEGS))
    groups = shapely.get_parts(strokes).tolist()
    links = _connectors(groups, inner.exterior, plate_size(p) / _waves(p.mode))
    bars = shapely.buffer(np.array(links, dtype=object), p.band_mm / 2, quad_segs=STROKE_QUAD_SEGS)
    return shapely.union_all([strokes, *bars]).intersection(inner), len(links)


def _validate(p: ChladniParams) -> None:
    if p.band_mm < p.min_feature_mm:
        raise ValueError(f"band_mm {p.band_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use band_mm >= {p.min_feature_mm:g}")
    if p.tile_mm < 0:
        raise ValueError(f"tile_mm must be >= 0 (0 = automatic plate size), got {p.tile_mm:g}")
    size, waves, need = plate_size(p), _waves(p.mode), _spacing(p)
    if size / waves < need:
        widest = size / (waves * SPACING_FACTOR) - p.min_gap_mm
        thinner = f" or band_mm <= {math.floor(widest * 10) / 10:g}" if widest >= p.min_feature_mm else ""
        raise ValueError(
            f"plate {size:g} mm is too small for {p.mode} with {p.band_mm:g} mm lines: its nodal lines are about"
            f" {size / waves:.1f} mm apart, need >= {need:.1f} mm; use tile_mm >= {math.ceil(waves * need)}{thinner}"
        )


def _check_material(p: ChladniParams, inner: ShapelyPolygon, holes: list[Polygon]) -> None:
    """Raise if the material share of the inner area is below ``MIN_MATERIAL``; holes are disjoint."""
    material = 1 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    if material >= MIN_MATERIAL:
        return
    # Material grows about linearly with the band width and inversely with the plate size.
    scale = MIN_MATERIAL / material * MATERIAL_MARGIN
    size = plate_size(p)
    band = math.ceil(p.band_mm * scale * 10) / 10
    widest = size / (_waves(p.mode) * SPACING_FACTOR) - p.min_gap_mm
    wider = f"band_mm >= {band:g} or " if band <= widest else ""
    raise ValueError(
        f"{p.mode} on {size:g} mm plates with {p.band_mm:g} mm lines leaves only {material:.1%} material inside"
        f" the frame (need >= {MIN_MATERIAL:.0%}); use {wider}tile_mm <= {math.floor(size / scale)}"
    )


def generate(params: ChladniParams) -> Pattern:
    """Build the Chladni figure of ``params.mode``; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    _validate(p)
    strokes, connectors = sand(p)
    holes = strokes_to_holes(strokes, inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    _check_material(p, inner, holes)
    meta: dict[str, object] = {
        "mode": p.mode,
        "band_mm": round(p.band_mm, 4),
        "tile_mm": round(p.tile_mm, 4),
        "plate_mm": round(plate_size(p), 4),
        "connectors": connectors,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "chladni", meta)
