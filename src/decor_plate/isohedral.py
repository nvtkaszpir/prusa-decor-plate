"""Isohedral tilings: congruent copies of one deformed polygon, joined by the edge rules of a Heesch type.

Grünbaum and Shephard (*Tilings and Patterns*, 1987, ch. 6) enumerate 93 isohedral tiling types IH1-IH93;
28 of them are Heesch's tilings by asymmetric tiles (Heesch & Kienzle, *Flächenschluss*, 1963), whose
edge codes say how each tile edge meets its neighbour (see the Tiled.art classification,
https://tiled.art/en/symmetryClassification and https://tiled.art/en/symmetrySummary, and C. S. Kaplan,
*Introductory Tiling Theory for Computer Graphics*, 2009, https://isohedral.ca/software/tactile/):

- ``T``: the edge is a translate of the opposite edge;
- ``C``: the edge is point-symmetric about its midpoint, the neighbour is the tile turned a half turn;
- ``C3``: two edges at a vertex are images of each other under a 120 degree turn about that vertex;
- ``G``: two edges are images of each other under a glide reflection, the neighbour is a mirrored tile.

This module implements six types, chosen to differ from :mod:`decor_plate.escher` (TTTT, TTTTTT, CCC, TGTG)
and from each other in base polygon or symmetry group:

==========================  ============  =====  ==============================================
``ih_type``                 Heesch        group  base polygon
==========================  ============  =====  ==============================================
``ih2_hex_flipped``         TG1G1TG2G2    pg     regular hexagon, columns of mirrored tiles
``ih4_hex_half_turn``       TCCTCC        p2     elongated hexagon, rows of half-turned tiles
``ih7_hex_three_fold``      C3C3C3C3C3C3  p3     regular hexagon, three orientations
``ih23_pent_half_turn``     TCTCC         p2     "house" pentagon on a parallelogram
``ih46_quad_half_turn``     CCCC          p2     irregular convex quadrilateral
``ih52_rect_two_flip``      G1G2G1G2      pgg    rectangle, four orientations (two mirrored)
==========================  ============  =====  ==============================================

Quarter-turn (C4) and sixfold (C6) types are left out on purpose: four or six identical curved arms
around a rotation centre read as a pinwheel or hooked cross.

Every edge rule is one isometry ``g`` mapping a derived edge ``j`` onto a free edge ``i``: a direct isometry
(translation, half turn, 120 degree turn) reverses the edge, an opposite one (glide reflection) keeps its
direction. ``g`` maps the tile onto its neighbour across edge ``i`` and ``g^-1`` onto the one across edge
``j``; the copies are found by walking these neighbour maps outwards from the prototile. Each free edge is
offset along its normal by a seeded curve ``sin(pi t) * sum c_k / k * sin(k pi t)`` (zero slope at both ends, so
tile corners keep their angles); a C edge uses even ``k`` only, which makes it point-symmetric about its
midpoint. If the deformed tile self-intersects, overlaps a neighbour, or its hole would split or leave a
sharp material tip, the amplitude is reduced step by step (the effective value is reported in ``meta``).
Cells are clipped to the inner area and turned into holes with :func:`decor_plate.geometry.cells_to_holes`,
so the contest rules hold by construction.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

IhType = Literal[
    "ih2_hex_flipped",
    "ih4_hex_half_turn",
    "ih7_hex_three_fold",
    "ih23_pent_half_turn",
    "ih46_quad_half_turn",
    "ih52_rect_two_flip",
]

SAMPLES = 24
"""Points per deformed edge, its start vertex included."""

TERMS = 3
"""Sine terms of an edge curve."""

MAX_AMPLITUDE = 0.4
"""Largest accepted ``amplitude``; beyond it almost every seed has to be shrunk anyway."""

SHRINK = 0.85
"""Factor the amplitude is multiplied by while the deformed tile is not usable."""

SHRINK_STEPS = 20
"""Reduced amplitudes tried before falling back to the undeformed base polygon."""

HOLE_MARGIN_MM = 0.1
"""Extra inradius beyond half the border and the fillet radius so every full tile keeps a visible hole."""

MIN_REPEATS = 2
"""Copies of the tile that must fit across the shorter inner side, so the pattern repeats (rule 4.4)."""

KEY_DECIMALS = 6
"""Rounding of isometry entries when deduplicating tile copies."""

SPIKE_MM = 0.1
"""Half the thickness of a material tip, filled by closing a hole, at which the deformed tile is rejected."""


@dataclass(frozen=True)
class Prototype:
    """A Heesch type on a concrete base polygon."""

    heesch: str
    group: str
    vertices: tuple[tuple[float, float], ...]
    """Counter-clockwise base polygon at any scale; edge ``k`` runs from vertex ``k`` to ``k + 1``."""
    pairs: tuple[tuple[int, int, bool], ...]
    """``(i, j, direct)``: free edge ``i``, derived edge ``j`` and whether the isometry between them is direct;
    ``i == j`` marks a C edge."""


def _hexagon(stretch: float = 1.0) -> tuple[tuple[float, float], ...]:
    """Flat-top hexagon, edge 0 at the bottom, widened by ``stretch``."""
    angles = np.radians(240 + 60 * np.arange(6))
    return tuple((stretch * math.cos(a), math.sin(a)) for a in angles)


TYPES: dict[str, Prototype] = {
    "ih2_hex_flipped": Prototype("TG1G1TG2G2", "pg", _hexagon(), ((0, 3, True), (1, 2, False), (4, 5, False))),
    "ih4_hex_half_turn": Prototype(
        "TCCTCC", "p2", _hexagon(1.3), ((0, 3, True), (1, 1, True), (2, 2, True), (4, 4, True), (5, 5, True))
    ),
    "ih7_hex_three_fold": Prototype("C3C3C3C3C3C3", "p3", _hexagon(), ((0, 1, True), (2, 3, True), (4, 5, True))),
    "ih23_pent_half_turn": Prototype(
        "TCTCC",
        "p2",
        ((0.0, 0.0), (1.0, 0.0), (1.25, 1.0), (0.25, 1.0), (-0.45, 0.62)),
        ((0, 2, True), (1, 1, True), (3, 3, True), (4, 4, True)),
    ),
    "ih46_quad_half_turn": Prototype(
        "CCCC",
        "p2",
        ((0.0, 0.0), (1.2, 0.15), (1.0, 1.0), (-0.1, 0.75)),
        ((0, 0, True), (1, 1, True), (2, 2, True), (3, 3, True)),
    ),
    "ih52_rect_two_flip": Prototype(
        "G1G2G1G2", "pgg", ((0.0, 0.0), (1.4, 0.0), (1.4, 1.0), (0.0, 1.0)), ((0, 2, False), (1, 3, False))
    ),
}


@dataclass(frozen=True)
class IsohedralParams:
    # isohedral type (Grünbaum-Shephard number, base polygon, symmetry): see the module docstring
    ih_type: IhType = "ih4_hex_half_turn"
    # square root of the tile area (lattice pitch)
    tile_mm: float = 22.0
    # edge bulge: largest edge offset as a fraction of the edge length
    amplitude: float = 0.22
    # width of the black border between neighbouring tiles
    line_mm: float = 1.8
    # random edge curves, the same for every tile
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _unit_vertices(ptype: Prototype) -> np.ndarray:
    """Base polygon of area 1 with its centroid at the origin."""
    poly = ShapelyPolygon(ptype.vertices)
    v = np.asarray(ptype.vertices, dtype=float) - np.asarray(poly.centroid.coords[0])
    return v / math.sqrt(poly.area)


def _unit_inradius(ptype: Prototype) -> float:
    """Largest inscribed circle radius of the area-1 base polygon."""
    return float(shapely.maximum_inscribed_circle(ShapelyPolygon(_unit_vertices(ptype)), 1e-6).length)


def _validate(p: IsohedralParams) -> None:
    if p.ih_type not in TYPES:
        raise ValueError(f"unknown ih_type {p.ih_type!r}; use one of {', '.join(TYPES)}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use line_mm >= {p.min_feature_mm:g}"
        )
    if not 0 <= p.amplitude <= MAX_AMPLITUDE:
        raise ValueError(
            f"amplitude {p.amplitude:g} must be between 0 and {MAX_AMPLITUDE:g} so the tile stays a simple polygon;"
            " use amplitude = 0.22"
        )
    required = p.line_mm / 2 + fillet_radius(0.0, p.min_gap_mm) + HOLE_MARGIN_MM
    smallest = required / _unit_inradius(TYPES[p.ih_type])
    if p.tile_mm < smallest:
        raise ValueError(
            f"tile_mm {p.tile_mm:g} is too small for {p.ih_type}: the hole inside the {p.line_mm:g} mm border must"
            f" stay at least min_gap {p.min_gap_mm:g} mm wide; use tile_mm >= {math.ceil(smallest * 10) / 10:g}"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    largest = min(x1 - x0, y1 - y0) / MIN_REPEATS
    if p.tile_mm > largest:
        raise ValueError(
            f"tile_mm {p.tile_mm:g} is too large to repeat across the {min(x1 - x0, y1 - y0):g} mm inner area;"
            f" use tile_mm <= {math.floor(largest * 10) / 10:g}"
        )


def _isometry(a: np.ndarray, b: np.ndarray, a2: np.ndarray, b2: np.ndarray, *, direct: bool) -> np.ndarray:
    """``(2, 3)`` isometry ``[M | t]`` mapping ``a -> a2`` and ``b -> b2`` (``|b - a| == |b2 - a2|``).

    Direct: the rotation by the angle between the segments; opposite: the reflection mapping one direction
    onto the other, which with the translation makes a glide reflection.
    """
    alpha = math.atan2(b[1] - a[1], b[0] - a[0])
    alpha2 = math.atan2(b2[1] - a2[1], b2[0] - a2[0])
    if direct:
        c, s = math.cos(alpha2 - alpha), math.sin(alpha2 - alpha)
        m = np.array([[c, -s], [s, c]])
    else:
        c, s = math.cos(alpha + alpha2), math.sin(alpha + alpha2)
        m = np.array([[c, s], [s, -c]])
    return np.column_stack([m, a2 - m @ a])


def apply(g: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Points mapped by the ``(2, 3)`` isometry ``g``."""
    return points @ g[:, :2].T + g[:, 2]


def _inverse(g: np.ndarray) -> np.ndarray:
    m = g[:, :2].T
    return np.column_stack([m, -m @ g[:, 2]])


def _compose(g: np.ndarray, h: np.ndarray) -> np.ndarray:
    """``g`` after ``h``."""
    return np.column_stack([g[:, :2] @ h[:, :2], g[:, :2] @ h[:, 2] + g[:, 2]])


def vertices(p: IsohedralParams) -> np.ndarray:
    """``(n, 2)`` vertices of the undeformed base polygon, area ``tile_mm**2``, centroid at the origin."""
    return p.tile_mm * _unit_vertices(TYPES[p.ih_type])


def edge_isometries(p: IsohedralParams) -> list[np.ndarray]:
    """For every edge ``k`` the isometry mapping the prototile onto its neighbour across edge ``k``."""
    v = vertices(p)
    n = len(v)
    maps: list[np.ndarray] = [np.empty((2, 3))] * n
    for i, j, direct in TYPES[p.ih_type].pairs:
        start, end = (v[(i + 1) % n], v[i]) if direct else (v[i], v[(i + 1) % n])
        g = _isometry(v[j], v[(j + 1) % n], start, end, direct=direct)
        maps[i], maps[j] = g, _inverse(g)
    return maps


def _profiles(p: IsohedralParams) -> np.ndarray:
    """``(free edges, SAMPLES + 1)`` seeded edge curves on ``t`` in ``[0, 1]``, zero at both ends, peak 1."""
    pairs = TYPES[p.ih_type].pairs
    rng = np.random.default_rng(p.seed)
    t = np.linspace(0.0, 1.0, SAMPLES + 1)
    curves = []
    for (i, j, _), coeffs in zip(pairs, rng.uniform(-1.0, 1.0, size=(len(pairs), TERMS)), strict=True):
        k = np.arange(1, TERMS + 1) * (2 if i == j else 1)  # even k: f(1 - t) = -f(t), a C-curve
        f = np.sin(np.pi * t) * ((coeffs / k) @ np.sin(np.pi * np.outer(k, t)))  # 1/k: smooth, few wiggles
        curves.append(f / np.abs(f).max())
    return np.array(curves)


def _ring(p: IsohedralParams, profiles: np.ndarray, maps: list[np.ndarray], amplitude: float) -> np.ndarray:
    """Prototile boundary: free edges bent by their profile, derived edges mapped from them."""
    v = vertices(p)
    n = len(v)
    t = np.linspace(0.0, 1.0, SAMPLES + 1)[:, None]
    edges: list[np.ndarray] = [np.empty((0, 2))] * n
    for (i, j, direct), profile in zip(TYPES[p.ih_type].pairs, profiles, strict=True):
        d = v[(i + 1) % n] - v[i]
        curve = v[i] + t * d + amplitude * profile[:, None] * np.array([-d[1], d[0]])
        edges[i] = curve
        if j != i:
            # maps[j] is g^-1: it takes edge i back onto edge j, reversed for a direct g
            edges[j] = apply(maps[j], curve[::-1] if direct else curve)
    return np.concatenate([e[:-1] for e in edges])


def _ball(maps: list[np.ndarray], steps: int) -> list[np.ndarray]:
    """Isometries reachable from the identity in at most ``steps`` neighbour moves."""
    found = {_key(np.eye(2, 3)): np.eye(2, 3)}
    frontier = [np.eye(2, 3)]
    for _ in range(steps):
        frontier = [nxt for h in frontier for g in maps if _key(nxt := _compose(h, g)) not in found]
        for h in frontier:
            found.setdefault(_key(h), h)
    return list(found.values())


def _key(g: np.ndarray) -> tuple[float, ...]:
    return tuple(np.round(g, KEY_DECIMALS).ravel().tolist())


def _usable(tile: ShapelyPolygon, ring: np.ndarray, patch: list[np.ndarray], p: IsohedralParams) -> bool:
    """Simple tile without overlap with the copies around it, whose hole is one piece free of material spikes.

    A finger of the tile too thin for the hole opening is filled with material, which can leave a sharp
    material tip at its root; closing the hole by half the minimum feature fills such tips, so a filled
    region thicker than ``2 * SPIKE_MM`` rejects the tile.
    """
    if not tile.is_valid:
        return False
    holes = cells_to_holes(
        [tile], line_mm=p.line_mm, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    if len(holes) != 1:
        return False
    hole = ShapelyPolygon(holes[0])
    half = p.min_feature_mm / 2
    if not hole.buffer(half).buffer(-half).difference(hole).buffer(-SPIKE_MM).is_empty:
        return False
    copies = shapely.polygons(np.stack([apply(g, ring) for g in patch]))
    return bool(shapely.area(copies).sum() - shapely.union_all(copies).area < 1e-9 * tile.area * len(patch))


def prototile(p: IsohedralParams) -> tuple[ShapelyPolygon, float]:
    """The deformed prototile centred on the origin and the effective amplitude it was built with.

    The amplitude is reduced until the tile is simple, does not overlap the copies within two neighbour
    steps and keeps a one-piece hole without material spikes; the undeformed base polygon always qualifies.
    """
    maps, profiles = edge_isometries(p), _profiles(p)
    patch = _ball(maps, 2)
    for amplitude in [p.amplitude * SHRINK**k for k in range(SHRINK_STEPS)]:
        ring = _ring(p, profiles, maps, amplitude)
        tile = ShapelyPolygon(ring)
        if _usable(tile, ring, patch, p):
            return tile, amplitude
    return ShapelyPolygon(vertices(p)), 0.0


def placements(p: IsohedralParams, tile: ShapelyPolygon, window: ShapelyPolygon) -> list[np.ndarray]:
    """Isometries of the prototile copies (prototile on the sheet centre) that may meet ``window``.

    Breadth-first walk across tile edges, expanding only copies near the window.
    """
    maps = edge_isometries(p)
    ring = np.asarray(tile.exterior.coords)
    tile_reach = float(np.linalg.norm(ring, axis=1).max())
    centre = np.array([p.width_mm / 2, p.height_mm / 2])
    corners = np.asarray(window.exterior.coords)
    reach = float(np.linalg.norm(corners - centre, axis=1).max()) + 2 * tile_reach
    start = np.column_stack([np.eye(2), centre])
    found = {_key(start): start}
    queue = deque([start])
    while queue:
        h = queue.popleft()
        for g in maps:
            nxt = _compose(h, g)
            key = _key(nxt)
            if key not in found and np.linalg.norm(nxt[:, 2] - centre) <= reach:
                found[key] = nxt
                queue.append(nxt)
    return list(found.values())


def tiles(p: IsohedralParams, tile: ShapelyPolygon, window: ShapelyPolygon) -> np.ndarray:
    """Copies of ``tile`` clipped to ``window``; empty clips dropped."""
    ring = np.asarray(tile.exterior.coords)
    placed = np.stack([apply(g, ring) for g in placements(p, tile, window)])
    cells = shapely.intersection(shapely.polygons(placed), window)
    return cells[shapely.area(cells) > 0]


def generate(params: IsohedralParams) -> Pattern:
    """Build the isohedral tiling pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    tile, amplitude = prototile(p)
    holes = cells_to_holes(
        tiles(p, tile, inner_box(p.width_mm, p.height_mm, p.frame_mm)),
        line_mm=p.line_mm,
        radius_mm=fillet_radius(0.0, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    ptype = TYPES[p.ih_type]
    meta: dict[str, object] = {
        "ih_type": p.ih_type,
        "heesch": ptype.heesch,
        "group": ptype.group,
        "tile_mm": round(p.tile_mm, 4),
        "amplitude": round(amplitude, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "cells": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "isohedral", meta)
