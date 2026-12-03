"""Monohedral convex pentagonal tilings (other than Cairo and floret): rounded pentagonal holes in black borders.

Every tiling is a periodic unit cell: congruent copies of one convex pentagon (rotated or mirrored)
plus two lattice translation vectors. Prototile vertices are labelled ``A..E`` counter-clockwise with
the side names of https://en.wikipedia.org/wiki/Pentagonal_tiling (``a = EA, b = AB, c = BC, d = CD,
e = DE``), and the cell is scaled so the pentagon's longest edge is ``size_mm``:

* ``prismatic``: the house-shaped pentagon of the prismatic pentagonal tiling (dual of the elongated
  triangular tiling 3.3.3.4.4, a special type 1 tile): rows of upright houses share their bases
  with rows of upside-down houses.
* ``type1`` (Reinhardt 1918, ``B + C = 180``): ``AB`` and ``CD`` are parallel, so the tile and its
  half-turn about the midpoint of ``BC`` form a centrally symmetric hexagon, which tiles the plane by
  translation (p2).
* ``type2`` (Reinhardt 1918, ``B + D = 180, c = e``): a glide reflection laying side ``DE`` of the
  next tile on side ``BC`` straightens ``B`` against ``D`` and builds a strip bounded by two zigzags;
  half-turns about zigzag segment midpoints stack the strips (pgg).
* ``type3`` (Reinhardt 1918, ``A = C = D = 120, a = b, d = c + e``): three tiles turning about their
  ``A`` corner dissect a regular hexagon, which tiles the plane by translation (p3).
* ``type15`` (Mann, McLoud-Mann, Von Derau 2015, ``A = 150, B = 60, C = 135, D = 105, E = 90``,
  ``a = c = e = 1, b = 2``): the twelve-tile primitive unit of its unique tiling (pgg).

The lattice is centred so a symmetry centre of the tiling sits on the sheet centre. Pentagons
clipped to the inner rectangle become holes via ``cells_to_holes`` (inset by half the border and
opened with the fillet radius), which makes the contest rules hold by construction; the
prototile's inradius limits how small ``size_mm`` may be.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np
import shapely

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_box
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

HOLE_MARGIN_MM = 0.1
"""Extra pentagon in-diameter beyond border and fillet so full cells keep a visible hole."""

SQRT3 = math.sqrt(3)


@dataclass(frozen=True)
class PentagonalParams:
    # prismatic: house-shaped pentagons in mirrored rows; type1/2/3: classic Reinhardt families with representative parameters; type15: Mann-McLoud-Von Derau 2015 tile
    kind: Literal["prismatic", "type1", "type2", "type3", "type15"] = "type15"
    size_mm: float = 14.0  # longest pentagon edge
    line_mm: float = 2.0  # width of the black border between neighbouring holes
    corner_mm: float = 1.0  # fillet radius of the hole corners (raised to min_gap / 2 if smaller)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Cell:
    """Lattice vectors and the pentagons (complex vertex rings ``A..E``) attached to each lattice point."""

    a1: complex
    a2: complex
    pentagons: tuple[np.ndarray, ...]


def _cross(u: complex, v: complex) -> float:
    return (u.conjugate() * v).imag


def _pentagon(angles_deg: tuple[float, float, float, float], bc: float, cd: float, de: float) -> np.ndarray:
    """Pentagon ``ABCDE`` with ``B`` at 0 and ``C`` on the positive x axis, from the interior angles at
    ``C, D, E, A`` (the angle at ``B`` follows from the 540 degree sum) and the sides ``BC, CD, DE``;
    the lengths of ``EA`` and ``AB`` are solved so the outline closes."""
    c, d, e, a = np.radians(angles_deg)
    # directions of BC, CD, DE, EA, AB: turn left by the exterior angle at each corner
    h = np.exp(1j * np.cumsum([0.0, math.pi - c, math.pi - d, math.pi - e, math.pi - a]))
    vc = bc
    vd = vc + cd * h[1]
    ve = vd + de * h[2]
    ea = _cross(-ve, h[4]) / _cross(h[3], h[4])  # ve + ea h3 + ab h4 = 0
    return np.array([ve + ea * h[3], 0, vc, vd, ve])


def _hexagon_pair(p: np.ndarray) -> _Cell:
    """Type 1 tile and its half-turn about the midpoint of ``BC``: since ``B + C = 180`` the pair is the
    centrally symmetric hexagon ``A, D', E', A', D, E`` (primes: turned copy; ``B`` and ``C`` lie on its
    sides), whose translates by ``A - D`` and ``B + C - D - E`` tile the plane."""
    a, b, c, d, e = p
    return _Cell(complex(a - d), complex(b + c - d - e), (p, b + c - p))


def _glide_strips(p: np.ndarray) -> _Cell:
    """Type 2 tiles: the glide reflection ``g`` with ``g(D) = B, g(E) = C`` (``c = e``) glues the next
    tile's ``DE`` to ``BC``; ``B + D = 180`` keeps ``AB`` straight into the next ``DC``, so the strip of
    ``g`` images is bounded by two zigzags (segments ``a`` and ``b + d``). A zigzag is centrally
    symmetric about every segment midpoint, so half-turns about the midpoints ``m1`` of ``EA`` and
    ``m2`` of ``g(E) g(A)`` stack the strips; ``g^2`` and ``2 (m1 - m2)`` are the lattice."""
    a, b, c, d, e = p
    rot = (b - c) / (np.conj(d) - np.conj(e))  # unit complex: g(z) = rot conj(z) + shift
    shift = b - rot * np.conj(d)
    q = rot * np.conj(p) + shift
    m1, m2 = (e + a) / 2, (q[4] + q[0]) / 2
    return _Cell(complex(rot * np.conj(shift) + shift), complex(2 * (m1 - m2)), (p, q, 2 * m1 - p, 2 * m1 - q))


def _pinwheel(u: float) -> _Cell:
    """Type 3 tiles: a regular unit hexagon ``H_k = exp(i 60 k)`` cut from its centre to the point at
    fraction ``u`` along ``H0 H1`` and its turns by 120 and 240 degrees; the tile is
    ``A = 0, B = cut point, C = H1, D = H2, E = turned cut point`` and hexagons repeat by ``H0 + H1``
    and ``H1 + H2``."""
    h = np.exp(1j * np.radians(60 * np.arange(3)))
    w = h[2]  # rotation by 120 degrees maps H0 H1 onto H2 H3
    cut = h[0] + u * (h[1] - h[0])
    p = np.array([0, cut, h[1], h[2], w * cut])
    return _Cell(complex(h[0] + h[1]), complex(h[1] + h[2]), (p, w * p, w * w * p))


def _type15() -> _Cell:
    """The 15th pentagon and its 12-tile primitive unit with the vertices, isometries and lattice
    vectors published by Mike Garrity, "Type 15 Convex Pentagon", MathWorks graphics blog, 2015-08-19
    (https://blogs.mathworks.com/graphics/2015/08/19/type-15-convex-pentagon/), after Mann,
    McLoud-Mann and Von Derau (arXiv:1510.01186); his vertices ``a..e`` are relabelled ``B..E, A``."""
    s = SQRT3
    p = np.array([-1, 0, complex(-1 / 4, s / 4), complex(-(3 + s) / 4, (1 + s) / 4), complex(-(4 + s) / 4, 1 / 4)])
    turn = complex(s / 2, -1 / 2)  # rotation by -30 degrees
    three = (p, turn * (p + 1), complex((s - 1) / 4, (1 + s) / 4) + turn * np.conj(p))
    # mirror x -> -x, turn by 60 degrees, shift: three more tiles
    six = three + tuple(complex(-(5 + s) / 4, (1 - s) / 4) - complex(1 / 2, s / 2) * np.conj(t) for t in three)
    twelve = six + tuple(complex(s, -1 / 2) - t for t in six)  # half-turn of the six
    return _Cell(complex(-(1 + s) / 4, (3 + s) / 4), complex((10 + 7 * s) / 4, (3 + 2 * s) / 4), twelve)


def _raw_cell(kind: str) -> _Cell:
    match kind:
        case "prismatic":
            # A = D = E = 120, B = C = 90: walls 1/2 + sqrt(3)/6 and roof 1/sqrt(3) per unit base
            return _hexagon_pair(_pentagon((90, 120, 120, 120), 1, 1 / 2 + SQRT3 / 6, 1 / SQRT3))
        case "type1":
            # A = 140, B = 80, C = 100, D = 100, E = 120
            return _hexagon_pair(_pentagon((100, 100, 120, 140), 1, 1, 0.6))
        case "type2":
            # A = 115, B = 100, C = 110, D = 80, E = 135, c = e = 1, d = 1.1
            return _glide_strips(_pentagon((110, 80, 135, 115), 1, 1.1, 1))
        case "type3":
            return _pinwheel(1 / 3)
        case "type15":
            return _type15()
    raise ValueError(f"unknown kind {kind!r}; use prismatic, type1, type2, type3 or type15")


@cache
def _unit_cell(kind: str) -> _Cell:
    """The cell scaled to a unit longest pentagon edge, centred on its vertex mean (a symmetry centre)."""
    cell = _raw_cell(kind)
    scale = 1 / float(np.abs(np.roll(cell.pentagons[0], -1) - cell.pentagons[0]).max())
    centre = np.concatenate(cell.pentagons).mean()
    return _Cell(cell.a1 * scale, cell.a2 * scale, tuple((p - centre) * scale for p in cell.pentagons))


def prototile(kind: str) -> np.ndarray:
    """Vertices ``A..E`` (complex, longest edge 1) of the untransformed pentagon of ``kind``."""
    return _unit_cell(kind).pentagons[0]


@cache
def inradius_ratio(kind: str) -> float:
    """Radius of the largest circle inside the prototile per unit ``size_mm``."""
    p = prototile(kind)
    return float(shapely.maximum_inscribed_circle(shapely.Polygon(np.c_[p.real, p.imag]), tolerance=1e-6).length)


def _validate(p: PentagonalParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    required = (p.line_mm + 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM) / (2 * inradius_ratio(p.kind))
    if p.size_mm < required:
        raise ValueError(
            f"size_mm {p.size_mm:g} is too small for the {p.kind} pentagon: the hole left inside its {p.line_mm:g} mm border"
            f" must be at least min_gap {p.min_gap_mm:g} mm and fit corner {p.corner_mm:g} mm;"
            f" use size_mm >= {math.ceil(required * 10) / 10:g}"
        )


def tile(params: PentagonalParams) -> np.ndarray:
    """Unclipped pentagons (shapely) of the tiling overlapping the inner rectangle, centred on the sheet."""
    p = params
    cell = _unit_cell(p.kind)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    centre = complex(p.width_mm / 2, p.height_mm / 2)
    # every inner point lies in a pentagon of a lattice point within ``reach`` of the centre
    reach = math.hypot(p.width_mm - 2 * p.frame_mm, p.height_mm - 2 * p.frame_mm) / 2 + p.size_mm * max(
        float(np.abs(poly).max()) for poly in cell.pentagons
    )
    a1, a2 = cell.a1 * p.size_mm, cell.a2 * p.size_mm
    area = abs(_cross(a1, a2))
    n1, n2 = math.ceil(reach * abs(a2) / area), math.ceil(reach * abs(a1) / area)
    i, j = np.meshgrid(np.arange(-n1, n1 + 1), np.arange(-n2, n2 + 1))
    offsets = centre + i.ravel() * a1 + j.ravel() * a2
    offsets = offsets[np.abs(offsets - centre) <= reach]
    rings = np.concatenate([offsets[:, None] + p.size_mm * poly[None, :] for poly in cell.pentagons])
    polygons = shapely.polygons(np.stack([rings.real, rings.imag], axis=-1))
    return polygons[shapely.intersects(polygons, inner)]


def generate(params: PentagonalParams) -> Pattern:
    """Build the pentagonal tiling pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    cells = shapely.intersection(tile(p), inner)
    cells = cells[shapely.area(cells) > 0]
    holes = cells_to_holes(
        cells, line_mm=p.line_mm, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    meta: dict[str, object] = {
        "kind": p.kind,
        "size_mm": round(p.size_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "cells": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "pentagonal", meta)
