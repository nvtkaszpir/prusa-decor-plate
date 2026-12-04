"""Escher-style interlocking tiles: congruent copies of one deformed square, hexagon or triangle.

The prototile is a regular square or pointy-top hexagon of flat-to-flat size ``tile_mm`` (an
equilateral triangle of edge ``tile_mm``), whose edges are replaced by smooth seeded curves following
Heesch's tile types (Heesch & Kienzle, 1963; see http://www.eschertile.com/tile28.htm):

- ``square``/``hex`` (TTTT/TTTTTT): one curve replaces an edge and its translate, traversed backwards,
  the opposite edge, so every tile is a translate of the same shape;
- ``triangle`` (CCC): every edge is a curve point-symmetric about the edge midpoint, so the tile
  rotated a half turn about any edge midpoint fits against it; upright and turned tiles alternate;
- ``glide`` (TGTG): left and right edges are translates, the top edge is the bottom edge mirrored and
  shifted (a glide reflection), so rows of tiles alternate with rows of their mirror images.

Copies tile the plane exactly. Each curve is a normal offset of its edge shaped by ``sin(pi t)^2`` times a
short cosine series: zero at both ends with a flat start, so tile corners keep their original angles.
If the deformed tile self-intersects or pinches so thin that its hole would split, the amplitude is
reduced step by step (the effective value is reported in ``meta``). Tiles are centred on the sheet
centre, clipped to the inner area and turned into holes with ``cells_to_holes``, which makes the
contest rules hold by construction.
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

LATTICES: dict[str, tuple[int, float]] = {"square": (4, 45.0), "hex": (6, 90.0), "triangle": (3, 90.0), "glide": (4, 45.0)}
"""Prototile edge count and the angle (degrees) of its first vertex."""

SAMPLES = 24
"""Points per deformed edge, its start vertex included."""

TERMS = 3
"""Cosine terms of an edge curve: a bump, an S and a double wave (S, triple and quintuple wave for C-curves)."""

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
    # prototile: 'square' (two translated edge pairs), pointy-top 'hex' (three translated edge pairs),
    # 'triangle' (three half-turn symmetric edges) or 'glide' (square with glide-reflected top/bottom)
    lattice: Literal["square", "hex", "triangle", "glide"] = "hex"
    # flat-to-flat size of the undeformed prototile, edge length for 'triangle' (lattice pitch)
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
    span = _inscribed_mm(p)
    if span < required:
        needed = required * p.tile_mm / span
        raise ValueError(
            f"tile_mm {p.tile_mm:g} is too small: the hole left inside the {p.line_mm:g} mm border must be at least"
            f" min_gap {p.min_gap_mm:g} mm and fit corner {p.corner_mm:g} mm; use tile_mm >= {math.ceil(needed * 10) / 10:g}"
        )


def _inscribed_mm(p: EscherParams) -> float:
    """Incircle diameter of the undeformed prototile."""
    return p.tile_mm / math.sqrt(3) if p.lattice == "triangle" else p.tile_mm


def _vertices(p: EscherParams) -> np.ndarray:
    """``(n, 2)`` vertices of the regular undeformed prototile centred on the origin."""
    n, start_deg = LATTICES[p.lattice]
    circumradius = p.tile_mm / math.sqrt(3) if n == 3 else p.tile_mm / 2 / math.cos(math.pi / n)
    angles = np.radians(start_deg + 360 / n * np.arange(n))
    return circumradius * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def _profiles(p: EscherParams) -> np.ndarray:
    """``(edges, SAMPLES + 1)`` seeded edge curves on ``t`` in ``[0, 1]``: zero at both ends, peak magnitude 1.

    'triangle' gets one curve per edge built from odd cosine terms only, so ``f(1 - t) = -f(t)`` and the
    bent edge is point-symmetric about its midpoint (a C-curve); other lattices get one per edge pair.
    """
    n = LATTICES[p.lattice][0]
    triangle = p.lattice == "triangle"
    coeffs = np.random.default_rng(p.seed).uniform(-1.0, 1.0, size=(n if triangle else n // 2, TERMS))
    frequencies = 2 * np.arange(TERMS) + 1 if triangle else np.arange(TERMS)
    t = np.linspace(0.0, 1.0, SAMPLES + 1)
    curves = np.sin(np.pi * t) ** 2 * (coeffs @ np.cos(np.pi * np.outer(frequencies, t)))
    return curves / np.abs(curves).max(axis=1, keepdims=True)


def _bend(start: np.ndarray, end: np.ndarray, profile: np.ndarray, amplitude: float) -> np.ndarray:
    """``(SAMPLES + 1, 2)`` points of the edge ``start``-``end`` offset along its normal by ``profile``."""
    t = np.linspace(0.0, 1.0, SAMPLES + 1)[:, None]
    d = end - start
    normal = np.array([-d[1], d[0]])  # as long as the edge, so offsets scale with the edge length
    return start + t * d + amplitude * profile[:, None] * normal


def _glide(points: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Glide reflection of a square tile's points: mirror across the axis parallel to edge 1, then shift by edge 1.

    It maps edge 0 (``v0``-``v1``) onto edge 2 (``v2``-``v3``) and the tile onto its neighbour across edge 2.
    """
    shift = vertices[2] - vertices[1]
    axis = shift / np.linalg.norm(shift)
    return 2 * (points @ axis)[:, None] * axis - points + shift


def _boundary(lattice: str, vertices: np.ndarray, profiles: np.ndarray, amplitude: float) -> np.ndarray:
    """Prototile ring with edge ``k`` bent by ``profiles[k]`` and the remaining edges images of these.

    'square'/'hex': the opposite edge is the reversed translate; 'glide': the same for edge 1, while edge 2 is
    the glide reflection of edge 0; 'triangle': every edge is its own C-curve.
    """
    n = len(vertices)
    edges = [_bend(vertices[k], vertices[(k + 1) % n], profile, amplitude) for k, profile in enumerate(profiles)]
    if lattice == "triangle":
        return np.concatenate([e[:-1] for e in edges])
    opposite = [e[::-1] + (vertices[(k + n // 2) % n] - e[-1]) for k, e in enumerate(edges)]
    if lattice == "glide":
        opposite[0] = _glide(edges[0], vertices)
    return np.concatenate([e[:-1] for e in edges + opposite])


def lattice_vectors(p: EscherParams) -> tuple[np.ndarray, np.ndarray]:
    """Two translations generating the tiling, each moving a copy of the prototile onto another copy.

    'square'/'hex': each maps an edge onto its opposite edge; 'triangle': two prototile edges; 'glide': the
    left-to-right translation and the glide reflection applied twice (two rows down).
    """
    v, n = _vertices(p), LATTICES[p.lattice][0]
    if p.lattice == "triangle":
        return v[1] - v[0], v[2] - v[0]
    if p.lattice == "glide":
        return v[3] - v[2], 2 * (v[2] - v[1])
    return v[n // 2] - v[1], v[(n // 2 + 1) % n] - v[2]


def motif(p: EscherParams, tile: ShapelyPolygon) -> np.ndarray:
    """``(copies, points, 2)`` rings of the prototile copies repeated at every lattice translation.

    'triangle' adds the tile turned a half turn about the midpoint of edge 0, 'glide' its glide reflection.
    """
    ring = np.asarray(tile.exterior.coords)
    v = _vertices(p)
    if p.lattice == "triangle":
        return np.stack([ring, v[0] + v[1] - ring])
    if p.lattice == "glide":
        return np.stack([ring, _glide(ring, v)])
    return ring[None]


def prototile(p: EscherParams) -> tuple[ShapelyPolygon, float]:
    """The deformed prototile centred on the origin and the effective amplitude it was built with.

    The amplitude is reduced until the tile is a simple polygon whose hole (the tile inset by half the
    border and the fillet radius) stays one piece; the undeformed prototile always qualifies.
    """
    vertices, profiles = _vertices(p), _profiles(p)
    inset = p.line_mm / 2 + fillet_radius(p.corner_mm, p.min_gap_mm)
    for amplitude in [p.amplitude * SHRINK**k for k in range(SHRINK_STEPS)]:
        tile = ShapelyPolygon(_boundary(p.lattice, vertices, profiles, amplitude))
        if tile.is_valid:
            core = tile.buffer(-inset, join_style="mitre")
            if isinstance(core, ShapelyPolygon) and not core.is_empty:
                return tile, amplitude
    return ShapelyPolygon(vertices), 0.0


def tiles(p: EscherParams, tile: ShapelyPolygon, window: ShapelyPolygon) -> np.ndarray:
    """Lattice copies of the ``tile`` motif centred on the sheet centre, clipped to ``window``; empty clips dropped."""
    a, b = lattice_vectors(p)
    rings = motif(p, tile)
    centre = np.array([p.width_mm / 2, p.height_mm / 2])
    corners = np.asarray(window.exterior.coords)
    reach = np.linalg.norm(corners - centre, axis=1).max() + np.linalg.norm(rings, axis=2).max()
    n = math.ceil(reach * max(np.linalg.norm(a), np.linalg.norm(b)) / abs(a[0] * b[1] - a[1] * b[0]))
    i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))
    offsets = centre + i.reshape(-1, 1) * a + j.reshape(-1, 1) * b
    placed = rings[None] + offsets[:, None, None]
    cells = shapely.intersection(shapely.polygons(placed.reshape(-1, *rings.shape[1:])), window)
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
