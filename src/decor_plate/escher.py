"""Escher-style interlocking tiles: congruent translates of one deformed square or hexagon.

The prototile is a regular square or pointy-top hexagon of flat-to-flat size ``tile_mm``. For each
pair of opposite edges one smooth seeded curve replaces the first edge and its translate, traversed
backwards, replaces the opposite edge (the Escher/Heesch construction for translation tilings), so
every tile is a translate of the same shape and the copies tile the plane exactly. Each curve is a
normal offset of its edge shaped by ``sin(pi t)^2`` times a short cosine series: zero at both ends with
a flat start, so tile corners keep their original angles. If the deformed tile self-intersects or
pinches so thin that its hole would split, the amplitude is reduced step by step (the effective value
is reported in ``meta``). Tiles are centred on the sheet centre, clipped to the inner area and turned
into holes with ``cells_to_holes``, which makes the contest rules hold by construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_box
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

LATTICES: dict[str, tuple[int, float]] = {"square": (4, 45.0), "hex": (6, 90.0)}
"""Prototile edge count and the angle (degrees) of its first vertex."""

SAMPLES = 24
"""Points per deformed edge, its start vertex included."""

TERMS = 3
"""Cosine terms of an edge curve: a bump, an S and a double wave."""

MAX_AMPLITUDE = 0.5
"""Largest accepted ``amplitude``; beyond it adjacent edges cross for almost every seed."""

SHRINK = 0.85
"""Factor the amplitude is multiplied by while the deformed tile is not usable."""

SHRINK_STEPS = 20
"""Reduced amplitudes tried before falling back to the undeformed prototile."""

HOLE_MARGIN_MM = 0.1
"""Extra undeformed tile size beyond border and fillets so every full tile keeps a visible hole."""


@dataclass(frozen=True)
class EscherParams:
    # prototile: 'square' (two deformed edge pairs) or pointy-top 'hex' (three deformed edge pairs)
    lattice: Literal["square", "hex"] = "hex"
    # flat-to-flat size of the undeformed prototile (lattice pitch)
    tile_mm: float = 20.0
    # edge bulge as a fraction of tile size: largest edge offset over the prototile edge length
    amplitude: float = 0.25
    # width of the black border between neighbouring tiles
    line_mm: float = 2.0
    # fillet radius of the white tile corners (raised to min_gap / 2 if smaller)
    corner_mm: float = 1.0
    # random edge shapes, same for every tile
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: EscherParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}; use corner_mm = 1")
    if not 0 <= p.amplitude <= MAX_AMPLITUDE:
        raise ValueError(
            f"amplitude {p.amplitude:g} must be between 0 and {MAX_AMPLITUDE:g} so the tile stays a simple polygon;"
            " use amplitude = 0.25"
        )
    required = p.line_mm + 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + HOLE_MARGIN_MM
    if p.tile_mm < required:
        raise ValueError(
            f"tile_mm {p.tile_mm:g} is too small: the hole left inside the {p.line_mm:g} mm border must be at least"
            f" min_gap {p.min_gap_mm:g} mm and fit corner {p.corner_mm:g} mm; use tile_mm >= {math.ceil(required * 10) / 10:g}"
        )


def _vertices(p: EscherParams) -> np.ndarray:
    """``(n, 2)`` vertices of the regular undeformed prototile centred on the origin."""
    n, start_deg = LATTICES[p.lattice]
    circumradius = p.tile_mm / 2 / math.cos(math.pi / n)
    angles = np.radians(start_deg + 360 / n * np.arange(n))
    return circumradius * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def _profiles(p: EscherParams) -> np.ndarray:
    """``(pairs, SAMPLES + 1)`` seeded edge curves on ``t`` in ``[0, 1]``: zero at both ends, peak magnitude 1."""
    pairs = LATTICES[p.lattice][0] // 2
    coeffs = np.random.default_rng(p.seed).uniform(-1.0, 1.0, size=(pairs, TERMS))
    t = np.linspace(0.0, 1.0, SAMPLES + 1)
    curves = np.sin(np.pi * t) ** 2 * (coeffs @ np.cos(np.pi * np.outer(np.arange(TERMS), t)))
    return curves / np.abs(curves).max(axis=1, keepdims=True)


def _boundary(vertices: np.ndarray, profiles: np.ndarray, amplitude: float) -> np.ndarray:
    """Prototile ring with edge ``k`` bent by ``profiles[k]`` and the opposite edge its reversed translate."""
    n = len(vertices)
    t = np.linspace(0.0, 1.0, SAMPLES + 1)[:, None]
    edges = []
    for k, profile in enumerate(profiles):
        start, end = vertices[k], vertices[k + 1]
        d = end - start
        normal = np.array([-d[1], d[0]])  # as long as the edge, so offsets scale with the edge length
        edges.append(start + t * d + amplitude * profile[:, None] * normal)
    opposite = [e[::-1] + (vertices[(k + n // 2) % n] - e[-1]) for k, e in enumerate(edges)]
    return np.concatenate([e[:-1] for e in edges + opposite])


def lattice_vectors(p: EscherParams) -> tuple[np.ndarray, np.ndarray]:
    """Two translations generating the tiling: each maps an edge onto its opposite edge."""
    v, n = _vertices(p), LATTICES[p.lattice][0]
    return v[n // 2] - v[1], v[(n // 2 + 1) % n] - v[2]


def prototile(p: EscherParams) -> tuple[ShapelyPolygon, float]:
    """The deformed prototile centred on the origin and the effective amplitude it was built with.

    The amplitude is reduced until the tile is a simple polygon whose hole (the tile inset by half the
    border and the fillet radius) stays one piece; the undeformed prototile always qualifies.
    """
    vertices, profiles = _vertices(p), _profiles(p)
    inset = p.line_mm / 2 + fillet_radius(p.corner_mm, p.min_gap_mm)
    for amplitude in [p.amplitude * SHRINK**k for k in range(SHRINK_STEPS)]:
        tile = ShapelyPolygon(_boundary(vertices, profiles, amplitude))
        if tile.is_valid:
            core = tile.buffer(-inset, join_style="mitre")
            if isinstance(core, ShapelyPolygon) and not core.is_empty:
                return tile, amplitude
    return ShapelyPolygon(vertices), 0.0


def tiles(p: EscherParams, tile: ShapelyPolygon, window: ShapelyPolygon) -> np.ndarray:
    """Lattice translates of ``tile`` centred on the sheet centre, clipped to ``window``; empty clips dropped."""
    a, b = lattice_vectors(p)
    ring = np.asarray(tile.exterior.coords)
    centre = np.array([p.width_mm / 2, p.height_mm / 2])
    corners = np.asarray(window.exterior.coords)
    reach = np.linalg.norm(corners - centre, axis=1).max() + np.linalg.norm(ring, axis=1).max()
    n = math.ceil(reach * max(np.linalg.norm(a), np.linalg.norm(b)) / abs(a[0] * b[1] - a[1] * b[0]))
    i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))
    offsets = centre + i.reshape(-1, 1) * a + j.reshape(-1, 1) * b
    cells = shapely.intersection(shapely.polygons(ring[None] + offsets[:, None]), window)
    return cells[shapely.area(cells) > 0]


def generate(params: EscherParams) -> Pattern:
    """Build the Escher tiling pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    tile, amplitude = prototile(p)
    holes = cells_to_holes(
        tiles(p, tile, inner),
        line_mm=p.line_mm,
        radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    meta: dict[str, object] = {
        "lattice": p.lattice,
        "tile_mm": round(p.tile_mm, 4),
        "amplitude": round(amplitude, 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "seed": p.seed,
        "cells": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "escher", meta)
