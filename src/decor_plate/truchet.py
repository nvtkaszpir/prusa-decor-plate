"""Smith Truchet pattern made stencil-safe: white quarter-arc bands on black, bridged at every tile edge.

The inner area is split into an exact-fit grid of ``nx x ny`` tiles of ``W x H`` (close to
``tile_mm``). Each tile carries two quarter arcs joining adjacent edge midpoints, centred on two
opposite tile corners; a seeded coin flip picks which diagonal pair. Arcs are quarter ellipses with
semi-axes ``W/2`` and ``H/2`` (circles when the tile is square), so they always meet the edges at
the midpoints and perpendicularly, and the arcs of neighbouring tiles line up into Truchet curves.

Plain Truchet curves close into loops, which would cut out material islands. Here each band
(the arc centreline buffered by ``band/2``) is clipped to its tile shrunk by ``bridge/2`` on every
side, so a black bridge of at least ``bridge_mm`` interrupts it wherever it crosses a tile edge.
Clipping to the shrunk tile (instead of trimming the arc by a length) keeps the bridge full width
along the whole cut, including the band's inner side. Every hole is then one quarter-annulus
sector, opened with the fillet radius.

Why the contest rules hold:

* gap width: holes are openings with radius >= min_gap/2 of bands at least that wide;
* feature width: holes of different tiles are >= ``bridge_mm`` apart (each stays ``bridge/2``
  inside its tile); the two holes of one tile are separated along the diagonal by the checked
  diagonal black width; black around a tile corner is a disk of radius ``min(W, H)/2 - band/2``;
* connectivity: holes are disjoint, simply connected and strictly inside the inner rectangle,
  so the material stays one region together with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

ARC_SEGMENTS = 64
"""Polyline segments per quarter arc centreline."""

ARC_OVERSHOOT_RAD = 0.5
"""Parametric extension of each arc past both tile edges, so clipping (not the buffer cap) shapes its ends."""


@dataclass(frozen=True)
class TruchetParams:
    # target tile size; the grid is fitted exactly to the inner area
    tile_mm: float = 12.0
    # width of the white arc band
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


def _grid(p: TruchetParams) -> tuple[int, int, float, float]:
    """``(nx, ny, W, H)``: tile counts and fitted tile size covering the inner area exactly."""
    if p.tile_mm <= 0:
        raise ValueError(f"tile_mm must be > 0, got {p.tile_mm:g}")
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    nx, ny = max(1, round((x1 - x0) / p.tile_mm)), max(1, round((y1 - y0) / p.tile_mm))
    return nx, ny, (x1 - x0) / nx, (y1 - y0) / ny


def _centreline(cx: float, cy: float, sx: int, sy: int, a: float, b: float, overshoot: float) -> LineString:
    """Quarter ellipse with semi-axes ``a``, ``b`` around corner ``(cx, cy)``, opening towards ``(sx, sy)``."""
    t = np.linspace(-overshoot, math.pi / 2 + overshoot, ARC_SEGMENTS + 1)
    return LineString(np.column_stack([cx + sx * a * np.cos(t), cy + sy * b * np.sin(t)]))


def _diagonal_black_mm(w: float, h: float, band_mm: float) -> float:
    """Black width between the two bands of one tile, measured between their opposite-corner arcs."""
    near = _centreline(0.0, 0.0, 1, 1, w / 2, h / 2, 0.0)
    far = _centreline(w, h, -1, -1, w / 2, h / 2, 0.0)
    return near.distance(far) - band_mm


def _validate(p: TruchetParams, w: float, h: float) -> None:
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    if p.bridge_mm < p.min_feature_mm:
        raise ValueError(
            f"bridge_mm {p.bridge_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use bridge_mm >= {p.min_feature_mm:g}"
        )
    band_min = 2 * fillet_radius(p.corner_mm, p.min_gap_mm)
    if p.band_mm < band_min:
        raise ValueError(
            f"band_mm {p.band_mm:g} is too narrow: the white band must be at least min_gap {p.min_gap_mm:g} mm"
            f" and fit corner {p.corner_mm:g} mm on both sides; use band_mm >= {math.ceil(band_min * 100) / 100:g}"
            f" (or a smaller corner_mm)"
        )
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


def _bands(p: TruchetParams, nx: int, ny: int, w: float, h: float, flips: np.ndarray) -> list[shapely.Polygon]:
    """Two bands per tile, each clipped to its tile shrunk by ``bridge/2``."""
    x0, y0 = p.frame_mm, p.frame_mm
    inset = p.bridge_mm / 2
    bands: list[shapely.Polygon] = []
    for j in range(ny):
        for i in range(nx):
            tx, ty = x0 + i * w, y0 + j * h
            clip = shapely.box(tx + inset, ty + inset, tx + w - inset, ty + h - inset)
            # flip 0: arcs around the top-left and bottom-right corners; flip 1: top-right and bottom-left.
            corners = (((0, 0), (1, 1)), ((1, 0), (0, 1)))[flips[j, i]]
            for ci, cj in corners:
                sx, sy = 1 - 2 * ci, 1 - 2 * cj
                arc = _centreline(tx + ci * w, ty + cj * h, sx, sy, w / 2, h / 2, ARC_OVERSHOOT_RAD)
                bands.append(arc.buffer(p.band_mm / 2, cap_style="flat").intersection(clip))
    return bands


def generate(params: TruchetParams) -> Pattern:
    """Build the bridged Truchet pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    nx, ny, w, h = _grid(p)
    _validate(p, w, h)
    flips = np.random.default_rng(p.seed).integers(0, 2, size=(ny, nx))
    holes = open_holes(_bands(p, nx, ny, w, h, flips), inset_mm=0.0, radius_mm=fillet_radius(p.corner_mm, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "tile_w_mm": round(w, 4),
        "tile_h_mm": round(h, 4),
        "band_mm": round(p.band_mm, 4),
        "bridge_mm": round(p.bridge_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "nx": nx,
        "ny": ny,
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "truchet", meta)
