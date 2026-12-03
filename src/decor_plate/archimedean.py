"""Archimedean tilings: the regular triangle and square tilings and eight semi-regular tilings of regular polygons.

Each tiling is a periodic unit cell (two lattice vectors plus the regular polygons, with unit
edges, belonging to one lattice point). The cell is scaled to ``edge_mm`` and repeated over every
lattice point within reach of the inner rectangle, with the lattice origin at the sheet centre.

Every polygon clipped to the inner rectangle becomes a hole via ``cells_to_holes``: it is inset by
``line_mm / 2`` and opened with the fillet radius, so holes are convex, at least ``min_gap`` wide
and ``line_mm`` apart, which keeps the material one connected region. The smallest polygon of the
tiling (the triangle, or the square of 4.4.4.4, 4.8.8 and 4.6.12) limits how small ``edge_mm`` may be.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_box
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

W = complex(0.5, math.sqrt(3) / 2)
"""Unit vector at 60 degrees: the second basis vector of the triangular lattice."""


@dataclass(frozen=True)
class ArchimedeanParams:
    # 'triangle' 3.3.3.3.3.3, 'square' 4.4.4.4, 'trihexagonal' 3.6.3.6, 'rhombitrihexagonal' 3.4.6.4, 'truncated_square' 4.8.8, 'snub_square' 3.3.4.3.4, 'snub_hexagonal' 3.3.3.3.6, 'truncated_hexagonal' 3.12.12, 'truncated_trihexagonal' 4.6.12, 'elongated_triangular' 3.3.3.4.4
    tiling: Literal[
        "triangle",
        "square",
        "trihexagonal",
        "rhombitrihexagonal",
        "truncated_square",
        "snub_square",
        "snub_hexagonal",
        "truncated_hexagonal",
        "truncated_trihexagonal",
        "elongated_triangular",
    ] = "rhombitrihexagonal"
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
    """Lattice vectors and the unit-edge polygons (complex vertex rings) attached to each lattice point."""

    a1: complex
    a2: complex
    polygons: tuple[np.ndarray, ...]


def _regular(centre: complex, n: int, phase_deg: float) -> np.ndarray:
    """Unit-edge regular ``n``-gon around ``centre`` with its first vertex in direction ``phase_deg``."""
    radius = 1 / (2 * math.sin(math.pi / n))
    return centre + radius * np.exp(1j * np.radians(phase_deg + 360 / n * np.arange(n)))


def _outer_triangles(polygon: np.ndarray) -> tuple[np.ndarray, ...]:
    """Equilateral triangles erected outwards on every edge of a counter-clockwise polygon."""
    turn = complex(0.5, -math.sqrt(3) / 2)  # rotation by -60 degrees
    return tuple(np.array([v, w, v + (w - v) * turn]) for v, w in zip(polygon, np.roll(polygon, -1)))


def _snub_hexagonal() -> _Cell:
    """Triangular lattice minus its index-7 sublattice ``(i + 5 j) % 7 == 0``: each removed point merges
    its six triangles into a hexagon; the eight other triangles of the seven-point strip stay."""
    triangles = tuple(
        np.array([i + j * W for i, j in ring])
        for k in range(7)
        for ring in (((k, 0), (k + 1, 0), (k, 1)), ((k + 1, 0), (k + 1, 1), (k, 1)))
        if all((i + 5 * j) % 7 for i, j in ring)
    )
    return _Cell(2 + W, -1 + 3 * W, (_regular(0, 6, 0), *triangles))


def _unit_cell(tiling: str) -> _Cell:
    match tiling:
        case "triangle":
            return _Cell(1, W, (np.array([0, 1, W]), np.array([1, 1 + W, W])))
        case "square":
            return _Cell(1, 1j, (_regular(complex(0.5, 0.5), 4, 45),))
        case "trihexagonal":
            return _Cell(2, 2 * W, (_regular(0, 6, 0), _regular(complex(1, 1 / math.sqrt(3)), 3, 270), _regular(complex(0, 2 / math.sqrt(3)), 3, 90)))
        case "rhombitrihexagonal":
            a1, a2 = 1 + math.sqrt(3), (1 + math.sqrt(3)) * W
            return _Cell(a1, a2, (
                _regular(0, 6, 30),
                _regular(a1 / 2, 4, 45),
                _regular(a2 / 2, 4, 105),
                _regular((a2 - a1) / 2, 4, 165),
                _regular((a1 + a2) / 3, 3, 90),
                _regular((2 * a2 - a1) / 3, 3, 30),
            ))
        case "truncated_square":
            s = 1 + math.sqrt(2)
            return _Cell(s, s * 1j, (_regular(0, 8, 22.5), _regular(s * (1 + 1j) / 2, 4, 0)))
        case "snub_square":
            a = math.sqrt(2 + math.sqrt(3))
            square = _regular(0, 4, 60)
            return _Cell(a, a * 1j, (square, _regular(a * (1 + 1j) / 2, 4, 30), *_outer_triangles(square)))
        case "snub_hexagonal":
            return _snub_hexagonal()
        case "truncated_hexagonal":
            a1, a2 = 2 + math.sqrt(3), (2 + math.sqrt(3)) * W
            return _Cell(a1, a2, (
                _regular(0, 12, 15),
                _regular((a1 + a2) / 3, 3, 30),
                _regular((2 * a2 - a1) / 3, 3, 90),
            ))
        case "truncated_trihexagonal":
            a1, a2 = 3 + math.sqrt(3), (3 + math.sqrt(3)) * W
            return _Cell(a1, a2, (
                _regular(0, 12, 15),
                _regular(a1 / 2, 4, 45),
                _regular(a2 / 2, 4, 105),
                _regular((a2 - a1) / 2, 4, 165),
                _regular((a1 + a2) / 3, 6, 0),
                _regular((2 * a2 - a1) / 3, 6, 0),
            ))
        case "elongated_triangular":
            # a row of unit squares on y in [0, 1], then a row of triangles up to the next square row
            top = complex(0.5, 1 + math.sqrt(3) / 2)
            return _Cell(1, top, (
                _regular(complex(0.5, 0.5), 4, 45),
                np.array([1j, 1 + 1j, top]),
                np.array([1 + 1j, 1 + top, top]),
            ))
    raise ValueError(f"unknown tiling {tiling!r}")


def _validate(p: ArchimedeanParams) -> None:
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


def tile(params: ArchimedeanParams) -> tuple[np.ndarray, np.ndarray]:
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


def generate(params: ArchimedeanParams) -> Pattern:
    """Build the Archimedean tiling pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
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
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "archimedean", meta)
