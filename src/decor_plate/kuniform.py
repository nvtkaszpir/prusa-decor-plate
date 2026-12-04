"""2-uniform (demiregular) tilings: edge-to-edge tilings by regular polygons with two orbits of vertices.

Sources: Wikipedia, "Euclidean tilings by convex regular polygons", section "2-uniform tilings"
(https://en.wikipedia.org/wiki/Euclidean_tilings_by_convex_regular_polygons), which lists the 20
2-uniform tilings with their vertex types; The Poly Pages, "Tiling Patterns"
(http://www.recmath.com/PolyPages/PolyPages/Tiling.htm) and J. S. Myers' polyform tiling database
(https://www.polyomino.org.uk/mathematics/polyform-tiling) for the unit-cell view of periodic tilings.

Sixteen of the twenty tilings are built from the mathematics of how they relate to simpler tilings:

* Triangular lattice dissections: the unit triangular lattice with the six triangles around every
  point of a sublattice merged into a hexagon. ``[3^6; 3^4.6]_1`` merges around ``3 Z[w]``,
  ``[3^6; 3^4.6]_2`` around the chiral index-13 ideal ``(3 + w) Z[w]``, ``[3^6; 3^2.6^2]`` around the
  sites of a honeycomb graph of bond length sqrt(3), ``[3^4.6; 3^2.6^2]`` and ``[3.6.3.6; 3^2.6^2]``
  around rows of edge-sharing hexagons (index-5 and index-4 sublattices).
* Strip tilings: rows of unit squares (S) and of triangles (T) stacked periodically, every triangle row
  shifting the next row by half an edge: ``STT``/``STTT`` give ``[3^6; 3^3.4^2]_1/_2``, ``SST``/``SSST``
  give ``[4^4; 3^3.4^2]_1/_2``.
* Archimedean dissections: hexagons split into six triangles (``3.4.6.4 -> [3^6; 3^2.4.3.4]``,
  ``4.6.12 -> [3^6; 3^2.4.12]``) or dodecagons split into a hexagon ringed by six squares and six
  triangles, the squares facing one or the other set of alternate edges (``3.12.12 -> [3.4.6.4;
  3^2.4.3.4]`` and ``[3.4.6.4; 3^3.4^2]``, ``4.6.12 -> [3.4.6.4; 3.4^2.6]``).
* Archimedean merges: ``3.4.6.4`` with the hexagon-square-triangle rosette around every point of the
  index-4 sublattice of its hexagon lattice merged into a dodecagon gives ``[4.6.12; 3.4.6.4]``.
* ``[3.12.12; 3.4.3.12]``: edge-sharing dodecagons on a square lattice, each gap filled by a square
  with four triangles.

Each tiling is a periodic unit cell (two lattice vectors plus the unit-edge regular polygons belonging
to one lattice point), scaled to ``edge_mm`` and repeated with the lattice origin at the sheet centre.
Every polygon clipped to the inner rectangle becomes a hole via ``cells_to_holes``, so holes are
convex, at least ``min_gap`` wide and ``line_mm`` apart and the material stays one connected region.
The triangle, the smallest polygon in every one of these tilings, limits how small ``edge_mm`` may be.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np
import shapely

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_box
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

W = complex(0.5, math.sqrt(3) / 2)
"""Unit vector at 60 degrees: the second basis vector of the triangular lattice."""

ROW_HEIGHT = math.sqrt(3) / 2
"""Height of a row of unit triangles."""


@dataclass(frozen=True)
class KuniformParams:
    # 't36_t3346_1' [3^6; 3^4.6]_1, 't36_t3346_2' [3^6; 3^4.6]_2 (chiral), 't36_t3366' [3^6; 3^2.6^2], 't3346_t3366' [3^4.6; 3^2.6^2], 't3636_t3366' [3.6.3.6; 3^2.6^2], 't36_t33344_1' [3^6; 3^3.4^2]_1, 't36_t33344_2' [3^6; 3^3.4^2]_2, 't44_t33344_1' [4^4; 3^3.4^2]_1, 't44_t33344_2' [4^4; 3^3.4^2]_2, 't36_t33434' [3^6; 3^2.4.3.4], 't36_t33412' [3^6; 3^2.4.12], 't3464_t33434' [3.4.6.4; 3^2.4.3.4], 't3464_t33344' [3.4.6.4; 3^3.4^2], 't3464_t3446' [3.4.6.4; 3.4^2.6], 't4612_t3464' [4.6.12; 3.4.6.4], 't31212_t34312' [3.12.12; 3.4.3.12]
    tiling: Literal[
        "t36_t3346_1",
        "t36_t3346_2",
        "t36_t3366",
        "t3346_t3366",
        "t3636_t3366",
        "t36_t33344_1",
        "t36_t33344_2",
        "t44_t33344_1",
        "t44_t33344_2",
        "t36_t33434",
        "t36_t33412",
        "t3464_t33434",
        "t3464_t33344",
        "t3464_t3446",
        "t4612_t3464",
        "t31212_t34312",
    ] = "t3464_t3446"
    # edge length shared by every polygon of the tiling
    edge_mm: float = 9.0
    # width of the black border between neighbouring polygons
    line_mm: float = 1.8
    # fillet radius of the white polygon corners (raised to min_gap / 2 if smaller)
    corner_mm: float = 0.8
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Cell:
    """Lattice vectors and the unit-edge polygons (counter-clockwise complex vertex rings) of one lattice point."""

    a1: complex
    a2: complex
    polygons: tuple[np.ndarray, ...]


def _regular(centre: complex, n: int, phase_deg: float) -> np.ndarray:
    """Unit-edge regular ``n``-gon around ``centre`` with its first vertex in direction ``phase_deg``."""
    radius = 1 / (2 * math.sin(math.pi / n))
    return centre + radius * np.exp(1j * np.radians(phase_deg + 360 / n * np.arange(n)))


def _edges(polygon: np.ndarray) -> zip[tuple[complex, complex]]:
    return zip(polygon, np.roll(polygon, -1))


def _outer_triangles(polygon: np.ndarray) -> tuple[np.ndarray, ...]:
    """Equilateral triangles erected outwards on every edge of a counter-clockwise polygon."""
    turn = complex(0.5, -ROW_HEIGHT)  # rotation by -60 degrees
    return tuple(np.array([v, w, v + (w - v) * turn]) for v, w in _edges(polygon))


def _fan(hexagon: np.ndarray) -> tuple[np.ndarray, ...]:
    """The six equilateral triangles of a unit hexagon around its centre."""
    centre = hexagon.mean()
    return tuple(np.array([centre, v, w]) for v, w in _edges(hexagon))


def _rosette(dodecagon: np.ndarray, square_parity: int) -> tuple[np.ndarray, ...]:
    """A unit dodecagon split into a central hexagon, six squares and six triangles.

    Squares stand inwards on the edges ``k`` with ``k % 2 == square_parity`` (edge ``k`` joins vertices
    ``k`` and ``k + 1``), triangles on the others; the squares' inner edges bound the hexagon.
    """
    turn = complex(0.5, ROW_HEIGHT)  # rotation by +60 degrees, towards the inside of a CCW polygon
    pieces, hexagon = [], []
    for k, (v, w) in enumerate(_edges(dodecagon)):
        if k % 2 == square_parity:
            inward = (w - v) * 1j
            pieces.append(np.array([v, w, w + inward, v + inward]))
            hexagon.append(v + inward)
        else:
            pieces.append(np.array([v, w, v + (w - v) * turn]))
    return (np.array(hexagon), *pieces)


def _replace(cell: _Cell, sides: int, split: Callable[[np.ndarray], tuple[np.ndarray, ...]]) -> _Cell:
    """The cell with every ``sides``-gon replaced by the pieces ``split`` cuts it into."""
    polygons = tuple(piece for poly in cell.polygons for piece in (split(poly) if len(poly) == sides else (poly,)))
    return _Cell(cell.a1, cell.a2, polygons)


def _merge(cell: _Cell, m: int, n: int, centre: complex, sides: int, phase_deg: float) -> _Cell:
    """The ``m`` x ``n`` supercell with the polygons inside a new regular polygon merged into it."""
    a1, a2 = m * cell.a1, n * cell.a2
    copies = [poly + i * cell.a1 + j * cell.a2 for i in range(m) for j in range(n) for poly in cell.polygons]
    merged = _regular(centre, sides, phase_deg)
    region = shapely.Polygon(np.column_stack([merged.real, merged.imag]))
    shifts = np.array([i * a1 + j * a2 for i in (-1, 0, 1) for j in (-1, 0, 1)])
    kept = []
    for poly in copies:
        centroids = poly.mean() + shifts
        if not shapely.contains_xy(region, centroids.real, centroids.imag).any():
            kept.append(poly)
    return _Cell(a1, a2, (merged, *kept))


def _triangular(n: int, hexagon: Callable[[int, int], bool]) -> _Cell:
    """The ``n`` x ``n`` block of the unit triangular lattice, the six triangles around every point
    ``i + j w`` with ``hexagon(i, j)`` merged into a hexagon (``hexagon`` must have period ``n``)."""
    polygons: list[np.ndarray] = []
    for i in range(n):
        for j in range(n):
            if hexagon(i, j):
                polygons.append(_regular(i + j * W, 6, 0))
            for ring in (((i, j), (i + 1, j), (i, j + 1)), ((i + 1, j), (i + 1, j + 1), (i, j + 1))):
                if not any(hexagon(a % n, b % n) for a, b in ring):
                    polygons.append(np.array([a + b * W for a, b in ring]))
    return _Cell(n, n * W, tuple(polygons))


def _strips(rows: str) -> _Cell:
    """Rows of unit squares (``S``) and of triangles (``T``) stacked upwards; each triangle row shifts the
    rows above it by half an edge."""
    polygons: list[np.ndarray] = []
    base = 0j
    for row in rows:
        if row == "S":
            polygons.append(base + np.array([0, 1, 1 + 1j, 1j]))
            base += 1j
        else:
            top = base + complex(0.5, ROW_HEIGHT)
            polygons += [np.array([base, base + 1, top]), np.array([base + 1, top + 1, top])]
            base = top
    return _Cell(1, base, tuple(polygons))


def _rhombitrihexagonal() -> _Cell:
    """3.4.6.4: hexagon at the origin, squares on the half lattice vectors, triangles at the 3-fold points."""
    a1, a2 = 1 + math.sqrt(3), (1 + math.sqrt(3)) * W
    return _Cell(a1, a2, (
        _regular(0, 6, 30),
        _regular(a1 / 2, 4, 45),
        _regular(a2 / 2, 4, 105),
        _regular((a2 - a1) / 2, 4, 165),
        _regular((a1 + a2) / 3, 3, 90),
        _regular((2 * a2 - a1) / 3, 3, 30),
    ))


def _truncated_hexagonal() -> _Cell:
    """3.12.12: dodecagon at the origin; its odd edges face dodecagons, its even edges triangles."""
    a1, a2 = 2 + math.sqrt(3), (2 + math.sqrt(3)) * W
    return _Cell(a1, a2, (_regular(0, 12, 15), _regular((a1 + a2) / 3, 3, 30), _regular((2 * a2 - a1) / 3, 3, 90)))


def _truncated_trihexagonal() -> _Cell:
    """4.6.12: dodecagon at the origin; its odd edges face squares, its even edges hexagons."""
    a1, a2 = 3 + math.sqrt(3), (3 + math.sqrt(3)) * W
    return _Cell(a1, a2, (
        _regular(0, 12, 15),
        _regular(a1 / 2, 4, 45),
        _regular(a2 / 2, 4, 105),
        _regular((a2 - a1) / 2, 4, 165),
        _regular((a1 + a2) / 3, 6, 0),
        _regular((2 * a2 - a1) / 3, 6, 0),
    ))


@cache
def _unit_cell(tiling: str) -> _Cell:
    match tiling:
        case "t36_t3346_1":
            return _triangular(3, lambda i, j: i % 3 == 0 and j % 3 == 0)
        case "t36_t3346_2":
            # the ideal (3 + w) Z[w] = {i + j w : i = 3 j mod 13}, rotated against the lattice mirrors
            return _triangular(13, lambda i, j: (i - 3 * j) % 13 == 0)
        case "t36_t3366":
            # the sqrt(3) sublattice minus its own sqrt(3) sublattice: a honeycomb of hexagons around 3^6 holes
            return _triangular(3, lambda i, j: (i - j) % 3 == 0 and i % 3 != 0)
        case "t3346_t3366":
            # rows of hexagons along 1 + w, neighbouring rows offset by 3 w - 2
            return _triangular(5, lambda i, j: (i - j) % 5 == 0)
        case "t3636_t3366":
            # rows of hexagons along 1 + w, neighbouring rows offset by 2 w - 2 so that they touch at vertices
            return _triangular(4, lambda i, j: (i - j) % 4 == 0)
        case "t36_t33344_1":
            return _strips("STT")
        case "t36_t33344_2":
            return _strips("STTT")
        case "t44_t33344_1":
            return _strips("SST")
        case "t44_t33344_2":
            return _strips("SSST")
        case "t36_t33434":
            return _replace(_rhombitrihexagonal(), 6, _fan)
        case "t36_t33412":
            return _replace(_truncated_trihexagonal(), 6, _fan)
        case "t3464_t33434":
            return _replace(_truncated_hexagonal(), 12, lambda p: _rosette(p, 0))  # squares face the triangles
        case "t3464_t33344":
            return _replace(_truncated_hexagonal(), 12, lambda p: _rosette(p, 1))  # squares face the dodecagons
        case "t3464_t3446":
            return _replace(_truncated_trihexagonal(), 12, lambda p: _rosette(p, 1))  # squares face the squares
        case "t4612_t3464":
            return _merge(_rhombitrihexagonal(), 2, 2, 0, 12, 15)
        case "t31212_t34312":
            d = 2 + math.sqrt(3)
            square = _regular(d * complex(0.5, 0.5), 4, 45)
            return _Cell(d, d * 1j, (_regular(0, 12, 15), square, *_outer_triangles(square)))
    raise ValueError(f"unknown tiling {tiling!r}")


def _validate(p: KuniformParams) -> None:
    if p.edge_mm <= 0:
        raise ValueError(f"edge_mm must be > 0, got {p.edge_mm:g}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    sides = min(len(poly) for poly in _unit_cell(p.tiling).polygons)
    radius = fillet_radius(p.corner_mm, p.min_gap_mm)
    width = p.edge_mm / math.tan(math.pi / sides)  # twice the inradius of the smallest polygon
    if width - p.line_mm - 2 * radius <= 0:
        required = (p.line_mm + 2 * radius) * math.tan(math.pi / sides)
        raise ValueError(
            f"edge_mm {p.edge_mm:g} is too small for the {p.tiling} tiling: its smallest polygon ({sides} sides) is only"
            f" {width:.3g} mm across, less than the {p.line_mm:g} mm border plus two fillet radii of {radius:g} mm"
            f" needed for a min_gap-wide hole; use edge_mm >= {math.floor(required * 10 + 1) / 10:g}"
        )


def tile(params: KuniformParams) -> tuple[np.ndarray, np.ndarray]:
    """Unclipped polygons of the tiling overlapping the inner rectangle: ``(side counts, shapely polygons)``."""
    p = params
    cell = _unit_cell(p.tiling)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    centre = complex(p.width_mm / 2, p.height_mm / 2)
    # every inner point lies in a polygon of a lattice point within ``reach`` of the centre
    reach = math.hypot(p.width_mm - 2 * p.frame_mm, p.height_mm - 2 * p.frame_mm) / 2 + p.edge_mm * max(
        float(np.abs(poly).max()) for poly in cell.polygons
    )
    a1, a2 = cell.a1 * p.edge_mm, cell.a2 * p.edge_mm
    area = abs((a1.conjugate() * a2).imag)
    n1, n2 = math.ceil(reach * abs(a2) / area), math.ceil(reach * abs(a1) / area)
    i, j = np.meshgrid(np.arange(-n1, n1 + 1), np.arange(-n2, n2 + 1))
    offsets = centre + i.ravel() * a1 + j.ravel() * a2
    offsets = offsets[np.abs(offsets - centre) <= reach]
    sides, polygons = [], []
    for poly in cell.polygons:
        rings = offsets[:, None] + p.edge_mm * poly[None, :]
        sides.append(np.full(len(offsets), len(poly)))
        polygons.append(shapely.polygons(np.stack([rings.real, rings.imag], axis=-1)))
    sides_arr, polygons_arr = np.concatenate(sides), np.concatenate(polygons)
    near = shapely.intersects(polygons_arr, inner)
    return sides_arr[near], polygons_arr[near]


def generate(params: KuniformParams) -> Pattern:
    """Build the 2-uniform tiling pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    _, polygons = tile(p)
    cells = shapely.intersection(polygons, inner)
    cells = cells[shapely.area(cells) > 0]
    holes = cells_to_holes(cells, line_mm=p.line_mm, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "tiling": p.tiling,
        "edge_mm": round(p.edge_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "cells": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "kuniform", meta)
