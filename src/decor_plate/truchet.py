"""Truchet tilings made stencil-safe: white tile motifs on black, bridged at every tile edge.

Variants (Truchet 1704, Smith 1987, Carlson's multi-scale Truchet patterns, Bridges 2018,
https://archive.bridgesmathart.org/2018/bridges2018-39.pdf, and the hexagonal generalisations
of https://archive.bridgesmathart.org/2020/bridges2020-191.pdf):

* ``smith``: the inner area is split into an exact-fit grid of ``nx x ny`` tiles of ``W x H``
  (close to ``tile_mm``). Each tile carries two quarter arcs joining adjacent edge midpoints,
  centred on two opposite tile corners; a seeded coin flip picks which diagonal pair. Arcs are
  quarter ellipses with semi-axes ``W/2`` and ``H/2`` (circles when the tile is square), so they
  always meet the edges at the midpoints and perpendicularly, and the arcs of neighbouring tiles
  line up into Truchet curves.
* ``diagonal``: Truchet's original tile, a square split along a diagonal into a white and a black
  half-square triangle, in one of four seeded orientations. The white triangles are the cells,
  inset by ``bridge/2`` so a black line of ``bridge_mm`` separates neighbouring triangles.
* ``hex``: flat-topped hexagons of side ``tile_mm``, centred on the inner area. Each
  hexagon carries three 120 degree arcs of radius ``side/2`` around alternate vertices, each joining
  the midpoints of the two edges at that vertex; a seeded coin flip picks the even or odd vertices.
* ``multiscale``: an exact-fit grid of double tiles (close to ``2 * tile_mm``); a seeded coin flip
  splits a double tile into four ``smith`` tiles, otherwise it is one ``smith`` tile with every
  length, the band included, doubled.

Plain Truchet curves close into loops, which would cut out material islands. Here each band
(the arc centreline buffered by ``band/2``) is clipped to its tile shrunk by ``bridge/2`` on every
side, so a black bridge of at least ``bridge_mm`` interrupts it wherever it crosses a tile edge.
Clipping to the shrunk tile (instead of trimming the arc by a length) keeps the bridge full width
along the whole cut, including the band's inner side. Every hole is then one arc-band sector,
opened with the fillet radius.

Why the contest rules hold:

* gap width: holes are openings with radius >= min_gap/2 of bands (triangles) at least that wide;
* feature width: holes of different tiles are >= ``bridge_mm`` apart (each stays ``bridge/2``
  inside its tile); the holes of one tile are separated by the checked black width between its
  arcs; black around a square tile corner is a disk of radius ``min(W, H)/2 - band/2``;
* connectivity: holes are disjoint, simply connected and strictly inside the inner rectangle,
  so the material stays one region together with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import LineString

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

ARC_SEGMENTS = 64
"""Polyline segments per arc centreline."""

ARC_OVERSHOOT_RAD = 0.5
"""Parametric extension of each arc past both tile edges, so clipping (not the buffer cap) shapes its ends."""

SQRT3 = math.sqrt(3)

HEX_ARC_RAD = 2 * math.pi / 3
"""Angle of a hexagon arc: the interior angle at the vertex it turns around."""


Built = tuple[list[Polygon], dict[str, object]]
"""A variant's holes and its own meta entries."""


@dataclass(frozen=True)
class TruchetParams:
    variant: Literal["smith", "diagonal", "hex", "multiscale"] = "smith"  # quarter arcs / half-square triangles / hexagon arcs / mixed tile sizes
    # target tile size (hex: the side; multiscale: the small tile); square grids are fitted exactly to the inner area
    tile_mm: float = 12.0
    # width of the white arc band (multiscale: of the small tiles)
    band_mm: float = 3.0
    # width of the black bridge interrupting each band where it crosses a tile edge
    bridge_mm: float = 1.6
    # fillet radius of the hole corners (at most band_mm / 2)
    corner_mm: float = 0.8
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _grid(p: TruchetParams, tile_mm: float) -> tuple[int, int, float, float]:
    """``(nx, ny, W, H)``: tile counts and fitted tile size (close to ``tile_mm``) covering the inner area exactly."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    nx, ny = max(1, round((x1 - x0) / tile_mm)), max(1, round((y1 - y0) / tile_mm))
    return nx, ny, (x1 - x0) / nx, (y1 - y0) / ny


def _centreline(cx: float, cy: float, sx: int, sy: int, a: float, b: float, overshoot: float) -> LineString:
    """Quarter ellipse with semi-axes ``a``, ``b`` around corner ``(cx, cy)``, opening towards ``(sx, sy)``."""
    t = np.linspace(-overshoot, math.pi / 2 + overshoot, ARC_SEGMENTS + 1)
    return LineString(np.column_stack([cx + sx * a * np.cos(t), cy + sy * b * np.sin(t)]))


def _hex_centreline(vx: float, vy: float, radius: float, start: float) -> LineString:
    """Hexagon arc of ``radius`` around vertex ``(vx, vy)``, from angle ``start`` through the hexagon's interior."""
    t = np.linspace(start - ARC_OVERSHOOT_RAD, start + HEX_ARC_RAD + ARC_OVERSHOOT_RAD, ARC_SEGMENTS + 1)
    return LineString(np.column_stack([vx + radius * np.cos(t), vy + radius * np.sin(t)]))


def _diagonal_black_mm(w: float, h: float, band_mm: float) -> float:
    """Black width between the two bands of one tile, measured between their opposite-corner arcs."""
    near = _centreline(0.0, 0.0, 1, 1, w / 2, h / 2, 0.0)
    far = _centreline(w, h, -1, -1, w / 2, h / 2, 0.0)
    return near.distance(far) - band_mm


def hex_black_mm(side_mm: float, band_mm: float) -> float:
    """Black width between two arcs of one hexagon: their vertices are ``side * sqrt(3)`` apart, their radii ``side/2``."""
    return (SQRT3 - 1) * side_mm - band_mm


def _validate_common(p: TruchetParams) -> None:
    if p.tile_mm <= 0:
        raise ValueError(f"tile_mm must be > 0, got {p.tile_mm:g}")
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    if p.bridge_mm < p.min_feature_mm:
        raise ValueError(
            f"bridge_mm {p.bridge_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use bridge_mm >= {p.min_feature_mm:g}"
        )


def _validate_band(p: TruchetParams) -> None:
    band_min = 2 * fillet_radius(p.corner_mm, p.min_gap_mm)
    if p.band_mm < band_min:
        raise ValueError(
            f"band_mm {p.band_mm:g} is too narrow: the white band must be at least min_gap {p.min_gap_mm:g} mm"
            f" and fit corner {p.corner_mm:g} mm on both sides; use band_mm >= {math.ceil(band_min * 100) / 100:g}"
            f" (or a smaller corner_mm)"
        )


def _validate_square(p: TruchetParams, w: float, h: float) -> None:
    """Rules for a ``w x h`` tile with two quarter-arc bands of ``band_mm``."""
    _validate_band(p)
    corner_black = min(w, h) - p.band_mm
    if corner_black < p.min_feature_mm:
        raise ValueError(
            f"tile {w:.4g} x {h:.4g} mm leaves a black corner disk of {corner_black:.4g} mm, below min_feature"
            f" {p.min_feature_mm:g} mm; use tile_mm >= {math.ceil((p.band_mm + p.min_feature_mm) * 10) / 10:g}"
        )
    diagonal_black = _diagonal_black_mm(w, h, p.band_mm)
    if diagonal_black < p.min_feature_mm:
        suggested = (p.band_mm + p.min_feature_mm) / (math.sqrt(2) - 1)
        raise ValueError(
            f"tile {w:.4g} x {h:.4g} mm leaves {diagonal_black:.4g} mm of black between its two arcs, below"
            f" min_feature {p.min_feature_mm:g} mm; use tile_mm >= {math.ceil(suggested * 10) / 10:g} or a narrower band_mm"
        )


def _validate_hex(p: TruchetParams, side: float) -> None:
    """Rules for a hexagon of ``side`` with three arc bands (the vertex disk is wider than the gap between arcs)."""
    _validate_band(p)
    black = hex_black_mm(side, p.band_mm)
    if black < p.min_feature_mm:
        suggested = (p.band_mm + p.min_feature_mm) / (SQRT3 - 1)
        raise ValueError(
            f"hexagon of side {side:.4g} mm leaves {black:.4g} mm of black between its arcs, below min_feature"
            f" {p.min_feature_mm:g} mm; use tile_mm >= {math.ceil(suggested * 10) / 10:g} or a narrower band_mm"
        )


def _validate_triangle(p: TruchetParams, w: float, h: float, radius: float) -> None:
    """The half-square triangle must survive the ``bridge/2`` inset and the opening."""
    inradius = (w + h - math.hypot(w, h)) / 2
    if inradius <= p.bridge_mm / 2 + radius:
        suggested = 2 * (p.bridge_mm / 2 + radius) / (2 - math.sqrt(2))
        raise ValueError(
            f"tile {w:.4g} x {h:.4g} mm is too small for a half-square triangle bridged by {p.bridge_mm:g} mm"
            f" with corner {radius:.4g} mm; use tile_mm > {math.ceil(suggested * 10) / 10:g}"
        )


def _tile_bands(tx: float, ty: float, w: float, h: float, flip: int, band_mm: float, inset: float) -> list[shapely.Polygon]:
    """The two bands of one tile, each clipped to the tile shrunk by ``inset``."""
    clip = shapely.box(tx + inset, ty + inset, tx + w - inset, ty + h - inset)
    # flip 0: arcs around the top-left and bottom-right corners; flip 1: top-right and bottom-left.
    corners = (((0, 0), (1, 1)), ((1, 0), (0, 1)))[flip]
    bands: list[shapely.Polygon] = []
    for ci, cj in corners:
        sx, sy = 1 - 2 * ci, 1 - 2 * cj
        arc = _centreline(tx + ci * w, ty + cj * h, sx, sy, w / 2, h / 2, ARC_OVERSHOOT_RAD)
        bands.append(arc.buffer(band_mm / 2, cap_style="flat").intersection(clip))
    return bands


def _smith(p: TruchetParams, radius: float) -> Built:
    nx, ny, w, h = _grid(p, p.tile_mm)
    _validate_square(p, w, h)
    flips = np.random.default_rng(p.seed).integers(0, 2, size=(ny, nx))
    bands = [
        band
        for j in range(ny)
        for i in range(nx)
        for band in _tile_bands(p.frame_mm + i * w, p.frame_mm + j * h, w, h, flips[j, i], p.band_mm, p.bridge_mm / 2)
    ]
    holes = open_holes(bands, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    return holes, {"tile_w_mm": round(w, 4), "tile_h_mm": round(h, 4), "nx": nx, "ny": ny}


def _multiscale(p: TruchetParams, radius: float) -> Built:
    nx, ny, w, h = _grid(p, 2 * p.tile_mm)
    _validate_square(p, w / 2, h / 2)  # the doubled tile scales every checked width by 2
    rng = np.random.default_rng(p.seed)
    split = rng.integers(0, 2, size=(ny, nx)).astype(bool)
    flips = rng.integers(0, 2, size=(2 * ny, 2 * nx))
    inset = p.bridge_mm / 2
    bands: list[shapely.Polygon] = []
    for j in range(ny):
        for i in range(nx):
            tx, ty = p.frame_mm + i * w, p.frame_mm + j * h
            if not split[j, i]:
                bands += _tile_bands(tx, ty, w, h, flips[2 * j, 2 * i], 2 * p.band_mm, inset)
                continue
            for dj in range(2):
                for di in range(2):
                    sub_x, sub_y, flip = tx + di * w / 2, ty + dj * h / 2, flips[2 * j + dj, 2 * i + di]
                    bands += _tile_bands(sub_x, sub_y, w / 2, h / 2, flip, p.band_mm, inset)
    holes = open_holes(bands, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "tile_w_mm": round(w, 4),
        "tile_h_mm": round(h, 4),
        "nx": nx,
        "ny": ny,
        "subdivided": int(split.sum()),
    }
    return holes, meta


def _diagonal(p: TruchetParams, radius: float) -> Built:
    nx, ny, w, h = _grid(p, p.tile_mm)
    _validate_triangle(p, w, h, radius)
    # orientation k: the white triangle has its right angle at tile corner k (top-left, top-right, bottom-right, bottom-left).
    orient = np.random.default_rng(p.seed).integers(0, 4, size=(ny, nx))
    cells: list[shapely.Polygon] = []
    for j in range(ny):
        for i in range(nx):
            tx, ty = p.frame_mm + i * w, p.frame_mm + j * h
            c = ((tx, ty), (tx + w, ty), (tx + w, ty + h), (tx, ty + h))
            k = orient[j, i]
            cells.append(shapely.Polygon([c[k], c[(k + 1) % 4], c[(k + 3) % 4]]))
    holes = cells_to_holes(cells, line_mm=p.bridge_mm, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    return holes, {"tile_w_mm": round(w, 4), "tile_h_mm": round(h, 4), "nx": nx, "ny": ny}


def hex_centres(p: TruchetParams) -> list[tuple[float, float]]:
    """Centres of the flat-topped hexagons (side ``tile_mm``) covering the inner area, centred on it."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    flats = SQRT3 * p.tile_mm
    m = math.ceil((x1 - x0) / 2 / (1.5 * p.tile_mm)) + 1
    n = math.ceil((y1 - y0) / 2 / flats) + 1
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return [
        (cx + 1.5 * p.tile_mm * i, cy + flats * (j + (i % 2) / 2))
        for i in range(-m, m + 1)
        for j in range(-n, n + 1)
    ]


def hexagon(centre: tuple[float, float], side: float) -> shapely.Polygon:
    """Flat-topped hexagon; vertex ``k`` sits at angle ``k * 60`` degrees."""
    a = np.arange(6) * math.pi / 3
    return shapely.Polygon(np.column_stack([centre[0] + side * np.cos(a), centre[1] + side * np.sin(a)]))


def _hex(p: TruchetParams, radius: float) -> Built:
    side = p.tile_mm
    _validate_hex(p, side)
    inset = p.bridge_mm / 2
    area = inner_box(p.width_mm, p.height_mm, p.frame_mm).buffer(-inset, join_style="mitre")
    centres = hex_centres(p)
    parities = np.random.default_rng(p.seed).integers(0, 2, size=len(centres))
    bands: list[shapely.Polygon] = []
    for (hx, hy), parity in zip(centres, parities, strict=True):
        clip = hexagon((hx, hy), side).buffer(-inset, join_style="mitre").intersection(area)
        for k in range(parity, 6, 2):
            angle = k * math.pi / 3
            # the arc around vertex k starts along edge k -> k+1 (direction angle + 120 degrees) and ends along edge k -> k-1.
            arc = _hex_centreline(hx + side * math.cos(angle), hy + side * math.sin(angle), side / 2, angle + HEX_ARC_RAD)
            bands.append(arc.buffer(p.band_mm / 2, cap_style="flat").intersection(clip))
    holes = open_holes(bands, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    return holes, {"hex_side_mm": round(side, 4), "hexagons": len(centres)}


_BUILDERS = {"smith": _smith, "diagonal": _diagonal, "hex": _hex, "multiscale": _multiscale}


def generate(params: TruchetParams) -> Pattern:
    """Build the bridged Truchet pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate_common(p)
    radius = fillet_radius(p.corner_mm, p.min_gap_mm)
    holes, variant_meta = _BUILDERS[p.variant](p, radius)
    meta: dict[str, object] = {
        "variant": p.variant,
        **variant_meta,
        "band_mm": round(p.band_mm, 4),
        "bridge_mm": round(p.bridge_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "truchet", meta)
