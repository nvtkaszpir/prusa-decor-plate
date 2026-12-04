"""Kumiko: Japanese wooden lattice (tategu) patterns on the triangular grid (mitsukude jigumi).

A kumiko panel is a grid of laths (jigumi) whose cells are filled with short pattern pieces
(tsukeko). Here the jigumi is a grid of equilateral triangles of edge ``cell_mm`` with
horizontal rows, one grid joint on the sheet centre; every lath is a black stroke of width
``line_mm`` and the white openings between laths are the holes. The ``motif`` picks the pieces
set into every triangle with corners ``v0 v1 v2`` and centre ``g``:

* ``asanoha`` (hemp leaf): three pieces from the corners to the centre; six triangles around
  every joint make a star of diamond leaves
  (https://rbt.tools/en/blogs/kumiko/kumiko-patterns-the-different-designs-of-the-japanese-wood-latticework,
  https://github.com/evoluteur/kumiko-maker);
* ``kikko`` (tortoise shell, tsumiishi kikko): three pieces from the centre to the middle of the
  sides, closing a hexagon around every joint (kumiko-maker;
  https://github.com/froqstar/kumikoPatterns);
* ``goma`` (sesame, goma-gara): three pieces running alongside the sides, ``GOMA_SHARE`` of the
  height inside, lapped where they cross, so seed-shaped openings flank every grid lath
  (kumiko-maker, kumikoPatterns, rbt.tools);
* ``sakura`` (cherry blossom): three pieces across the corners, ``SAKURA_SHARE`` up the sides,
  ringing every joint with a small hexagon, and three pieces from the centre to their middles,
  opening five-sided petals (kumiko-maker, rbt.tools);
* ``yae_asanoha`` (layered hemp leaf): asanoha with every leaf triangle split once more into
  asanoha pieces, a second layer of leaves
  (https://yoshiharawoodworks.com/en/gallery/design/yaeasanoha, https://make-kumiko.com/);
  its leaves are half the size, so while ``cell_mm`` keeps its default the grid doubles to
  ``MOTIF_CELL_MM``.

Why the contest rules hold:

* feature width: laths are segments buffered by ``line_mm / 2`` (>= min feature) and every
  piece ends on another lath, so the network has no loose ends and, clipped to the inner
  rectangle, is attached to the frame along every lath it cuts;
* gap width and connectivity: holes are the convex white openings between laths opened with a
  disk of radius >= min_gap / 2 (``geometry.strokes_to_holes``), disjoint and simply connected
  inside the solid inner rectangle; openings too thin to keep (the thin inner leaves next to
  the grid laths of ``yae_asanoha`` at small cells) stay black, which only widens laths;
* if the opening would drop more than ``1 - MIN_KEPT_SHARE`` of the white area around one
  joint, the cell is too small for the laths and the minimum gap, and ``generate`` raises
  with a larger ``cell_mm``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Motif = Literal["asanoha", "kikko", "goma", "sakura", "yae_asanoha"]

GOMA_SHARE = 0.22
"""Distance of each goma piece from its side, as a share of the triangle height (kumiko-maker's proportion)."""

SAKURA_SHARE = 0.3
"""Length of the triangle side each sakura corner piece cuts off, as a share of the side."""

DEFAULT_CELL_MM = 24.0
"""Default of ``cell_mm``; it stands for the per-motif size in ``MOTIF_CELL_MM``, else itself."""

MOTIF_CELL_MM: dict[str, float] = {"yae_asanoha": 48.0}
"""Grid size of motifs whose doubly split leaves need a larger grid than ``DEFAULT_CELL_MM``, used while ``cell_mm`` keeps its default."""

MIN_KEPT_SHARE = 0.7
"""Least share of the white area around a joint that must survive the min-gap opening for a cell size to be accepted."""

CELL_SEARCH_STEP = 1.1
"""Growth factor when searching a feasible ``cell_mm`` to suggest."""

LATH_QUAD_SEGS = 4
"""Segments per quarter circle of the round lath ends; ends sit inside other laths, so coarse arcs suffice."""

SQRT3 = math.sqrt(3)


@dataclass(frozen=True)
class KumikoParams:
    # pieces set into each grid triangle: asanoha (hemp leaf) | kikko (tortoise shell) | goma (sesame) | sakura (cherry blossom) | yae_asanoha (layered hemp leaf)
    motif: Motif = "asanoha"
    # edge of the grid triangles (the jigumi cell size); the default means 48 mm for yae_asanoha
    cell_mm: float = DEFAULT_CELL_MM
    # width of the black wooden laths
    line_mm: float = 1.8
    # fillet radius of the opening corners (at least half the minimum gap is used)
    corner_mm: float = 0.6
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _triangles(cx: float, cy: float, cell: float, half_w: float, half_h: float) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3, 2) upward and (M, 3, 2) downward grid triangles reaching into ``|x - cx| <= half_w, |y - cy| <= half_h``.

    Lattice points are ``(cx, cy) + i (cell, 0) + j (cell / 2, cell sqrt 3 / 2)``; upward triangles have
    their horizontal side on the lower row index.
    """
    height = cell * SQRT3 / 2
    nj = math.ceil(half_h / height) + 1
    ni = math.ceil(half_w / cell + nj / 2) + 1
    i, j = np.meshgrid(np.arange(-ni, ni + 1, dtype=float), np.arange(-nj, nj + 1, dtype=float))
    i, j = i.ravel(), j.ravel()

    def point(di: float, dj: float) -> np.ndarray:
        return np.column_stack([cx + (i + di + (j + dj) / 2) * cell, cy + (j + dj) * height])

    def reaching(tris: np.ndarray) -> np.ndarray:
        lo, hi = tris.min(axis=1), tris.max(axis=1)
        keep = (hi[:, 0] >= cx - half_w) & (lo[:, 0] <= cx + half_w) & (hi[:, 1] >= cy - half_h) & (lo[:, 1] <= cy + half_h)
        return tris[keep]

    up = np.stack([point(0, 0), point(1, 0), point(0, 1)], axis=1)
    down = np.stack([point(1, 0), point(1, 1), point(0, 1)], axis=1)
    return reaching(up), reaching(down)


def _lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a + (b - a) * t


def _asanoha(tris: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Corner-to-centre pieces of every triangle."""
    centre = tris.mean(axis=1)
    return [(tris[:, k], centre) for k in range(3)]


def _pieces(tris: np.ndarray, motif: Motif) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pattern pieces (start, end), each (N, 2), set into the triangles ``tris`` (N, 3, 2)."""
    v = [tris[:, k] for k in range(3)]
    centre = tris.mean(axis=1)
    sides = [(v[k], v[(k + 1) % 3], v[(k + 2) % 3]) for k in range(3)]
    if motif == "asanoha":
        return _asanoha(tris)
    if motif == "kikko":
        return [(centre, (p + q) / 2) for p, q, _ in sides]
    if motif == "goma":
        return [(_lerp(r, p, 1 - GOMA_SHARE), _lerp(r, q, 1 - GOMA_SHARE)) for p, q, r in sides]
    if motif == "sakura":
        cuts = [(_lerp(c, p, SAKURA_SHARE), _lerp(c, q, SAKURA_SHARE)) for p, q, c in sides]
        return cuts + [(centre, (a + b) / 2) for a, b in cuts]
    # yae_asanoha: asanoha again inside each of the three leaf triangles (two corners and the centre).
    leaves = np.concatenate([np.stack([p, q, centre], axis=1) for p, q, _ in sides])
    return _asanoha(tris) + _asanoha(leaves)


def cell_size(p: KumikoParams) -> float:
    """The grid triangle edge in mm: the motif's classic size while ``cell_mm`` keeps its default."""
    if p.cell_mm == DEFAULT_CELL_MM:
        return MOTIF_CELL_MM.get(p.motif, DEFAULT_CELL_MM)
    return p.cell_mm


def _network(cx: float, cy: float, half_w: float, half_h: float, motif: Motif, cell: float, line_mm: float) -> BaseGeometry:
    """Buffered grid laths and pattern pieces of every triangle reaching into the given box around ``(cx, cy)``."""
    up, down = _triangles(cx, cy, cell, half_w, half_h)
    # Every grid edge is a side of exactly one upward triangle (and one downward one).
    edges = [(up[:, k], up[:, (k + 1) % 3]) for k in range(3)]
    segments = np.concatenate([np.stack([a, b], axis=1) for a, b in edges + _pieces(np.concatenate([up, down]), motif)])
    lines = shapely.multilinestrings(shapely.linestrings(segments))
    return lines.buffer(line_mm / 2, quad_segs=LATH_QUAD_SEGS)


def laths(p: KumikoParams) -> BaseGeometry:
    """The black lath network clipped to the area inside the frame, a grid joint on the sheet centre."""
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    network = _network(p.width_mm / 2, p.height_mm / 2, (x1 - x0) / 2, (y1 - y0) / 2, p.motif, cell_size(p), p.line_mm)
    return network.intersection(inner)


def _kept_share(p: KumikoParams, cell: float) -> float:
    """Share of the white area in the six triangles around a joint that survives the min-gap opening.

    The opening is local, so white regions are opened on a patch one cell wider on every side.
    """
    network = _network(0.0, 0.0, 2 * cell, 2 * cell, p.motif, cell, p.line_mm)
    hexagon = ShapelyPolygon([(cell * math.cos(t), cell * math.sin(t)) for t in np.arange(6) * math.pi / 3])
    white = hexagon.difference(network).area
    if white == 0:
        return 0.0
    patch = shapely.box(-2 * cell, -2 * cell, 2 * cell, 2 * cell)
    holes = strokes_to_holes(network, patch, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    kept = shapely.union_all([ShapelyPolygon(h) for h in holes]).intersection(hexagon).area
    return kept / white


def _validate(p: KumikoParams) -> None:
    if p.cell_mm <= 0:
        raise ValueError(f"cell_mm must be > 0, got {p.cell_mm}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm")
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm}")
    cell = cell_size(p)
    kept = _kept_share(p, cell)
    if kept < MIN_KEPT_SHARE:
        larger = cell * CELL_SEARCH_STEP
        while _kept_share(p, larger) < MIN_KEPT_SHARE:
            larger *= CELL_SEARCH_STEP
        raise ValueError(
            f"cell_mm {cell:g} is too small for {p.line_mm:g} mm laths in {p.motif}: openings narrower than"
            f" min_gap {p.min_gap_mm:g} mm would drop {1 - kept:.0%} of the white area (at most"
            f" {1 - MIN_KEPT_SHARE:.0%}); use cell_mm >= {math.ceil(larger * 2) / 2:g}"
        )


def generate(params: KumikoParams) -> Pattern:
    """Build the kumiko lattice of ``params.motif``; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(laths(p), inner, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "motif": p.motif,
        "cell_mm": round(cell_size(p), 4),
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "kumiko", meta)
