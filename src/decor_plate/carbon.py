"""Carbon-fiber weave pattern: a checker of tiles filled with parallel bars (fiber tows).

Every tile is split into ``stripes`` bars separated by gaps, with the outermost
bars lying on the tile edges.  Horizontal-bar tiles therefore have material
along their top and bottom edges and vertical-bar tiles along their left and
right edges, so all tile corners are solid, every bar touches a perpendicular
edge bar of a neighbour (or the frame) along its whole end, and same-oriented
neighbours share the exact bar layout (bars merge, gaps merge).  The result is
a single connected material region with the frame; only gaps may be enclosed.

Weaves only choose each tile's orientation, so this holds for any layout: long
runs of horizontal tiles (satin floats) merge end to end until a vertical tile
or the frame, and where two vertical tiles meet only diagonally the edge bars
of the two horizontal tiles beside them fill the shared corner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from decor_plate.geometry import frame_rects, inner_bounds, rect
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

BAR_RATIO = 0.55
"""Preferred share of the bar in one bar+gap pitch (bars slightly wider than gaps)."""


@dataclass(frozen=True)
class CarbonParams:
    weave: Literal["plain", "twill", "satin", "herringbone", "basket"] = "plain"  # tile orientation layout
    tile_mm: float = 16.0
    stripes: int = 4
    seam_mm: float = 0.0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


WEAVES = ("plain", "twill", "satin", "herringbone", "basket")


def _zigzag(i: int) -> int:
    """Twill phase of column ``i``: rises 0..3 over four columns, then falls back (triangle wave of period 8)."""
    t = i % 8
    return t if t < 4 else 6 - t


def is_horizontal(weave: str, i: int, j: int) -> bool:
    """Whether tile in column ``i``, row ``j`` carries horizontal bars."""
    if weave == "plain":
        return (i + j) % 2 == 0
    if weave == "satin":
        return (i - 2 * j) % 5 != 0
    if weave == "herringbone":
        return (_zigzag(i) + j) % 4 < 2
    if weave == "basket":
        return (i // 2 + j // 2) % 2 == 0
    return (i + j) % 4 < 2


def _required_mm(p: CarbonParams) -> float:
    """Smallest tile size that fits ``stripes`` bars and gaps at their minimums, plus the seam."""
    return p.stripes * p.min_feature_mm + (p.stripes - 1) * p.min_gap_mm + p.seam_mm


def _infeasible(p: CarbonParams, tile: float, inner_w: float, inner_h: float) -> ValueError:
    required = _required_mm(p)
    content = tile - p.seam_mm
    msg = (
        f"tile {tile:.3f} mm (tile_mm={p.tile_mm} fitted to the {inner_w:g} x {inner_h:g} mm inner area)"
        f" minus seam {p.seam_mm:g} mm leaves {content:.3f} mm for {p.stripes} bars, but bars"
        f" >= min_feature {p.min_feature_mm:g} mm and gaps >= min_gap {p.min_gap_mm:g} mm"
        f" need {required - p.seam_mm:.3f} mm"
    )
    max_x, max_y = math.floor(inner_w / required), math.floor(inner_h / required)
    if max_x and max_y:
        suggested = math.ceil(max(inner_w / max_x, inner_h / max_y) * 10) / 10
        msg += f"; use tile_mm >= {suggested:g}"
    max_stripes = math.floor((content + p.min_gap_mm) / (p.min_feature_mm + p.min_gap_mm))
    if max_stripes >= 1:
        msg += f" or stripes <= {max_stripes}"
    return ValueError(msg)


def _split(content: float, n: int, min_bar: float, min_gap: float) -> tuple[float, float]:
    """Bar and gap widths with ``n * bar + (n - 1) * gap == content``, both at or above their minimums.

    The caller guarantees ``content >= n * min_bar + (n - 1) * min_gap``.
    """
    if n == 1:
        return content, 0.0
    pitch = content / (n * BAR_RATIO + (n - 1) * (1 - BAR_RATIO))
    bar, gap = BAR_RATIO * pitch, (1 - BAR_RATIO) * pitch
    if bar < min_bar:
        bar = min_bar
        gap = (content - n * bar) / (n - 1)
    elif gap < min_gap:
        gap = min_gap
        bar = (content - (n - 1) * gap) / n
    return bar, gap


def _bar_spans(start: float, end: float, n: int, bar: float, gap: float) -> list[tuple[float, float]]:
    """``n`` bars across [start, end]; the first starts at ``start`` and the last ends exactly at ``end``."""
    spans = [(start + k * (bar + gap), start + k * (bar + gap) + bar) for k in range(n)]
    spans[-1] = (end - bar, end)
    return spans


def _validate(p: CarbonParams) -> None:
    if p.weave not in WEAVES:
        raise ValueError(f"weave must be one of {', '.join(WEAVES)}, got {p.weave!r}")
    if p.stripes < 1:
        raise ValueError(f"stripes must be >= 1, got {p.stripes}")
    if p.tile_mm <= 0:
        raise ValueError(f"tile_mm must be > 0, got {p.tile_mm}")
    if p.seam_mm < 0:
        raise ValueError(f"seam_mm must be >= 0, got {p.seam_mm}")
    if 0 < p.seam_mm < p.min_feature_mm:
        raise ValueError(
            f"seam_mm {p.seam_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use 0 or >= {p.min_feature_mm:g}"
        )
    inner_bounds(p.width_mm, p.height_mm, p.frame_mm)


def generate(params: CarbonParams) -> Pattern:
    """Build the carbon weave pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    w, h, f, seam, n = p.width_mm, p.height_mm, p.frame_mm, p.seam_mm, p.stripes
    inner_w, inner_h = w - 2 * f, h - 2 * f
    nx, ny = max(1, round(inner_w / p.tile_mm)), max(1, round(inner_h / p.tile_mm))
    tile_w, tile_h = inner_w / nx, inner_h / ny
    required = _required_mm(p)
    for tile in (tile_w, tile_h):
        if tile < required:
            raise _infeasible(p, tile, inner_w, inner_h)

    # Horizontal bars stack along the tile height, vertical bars along its width.
    h_bar, h_gap = _split(tile_h - seam, n, p.min_feature_mm, p.min_gap_mm)
    v_bar, v_gap = _split(tile_w - seam, n, p.min_feature_mm, p.min_gap_mm)

    polygons: list[Polygon] = frame_rects(w, h, f)
    xs = [f + i * tile_w for i in range(nx)] + [w - f]
    ys = [f + j * tile_h for j in range(ny)] + [h - f]
    half = seam / 2
    if seam:
        # Every tile keeps a seam/2 solid margin: full-width lines between tiles, half lines along the frame.
        for x in xs:
            polygons.append(rect(max(f, x - half), f, min(w - f, x + half), h - f))
        for y in ys:
            polygons.append(rect(f, max(f, y - half), w - f, min(h - f, y + half)))

    for j in range(ny):
        y0, y1 = ys[j] + half, ys[j + 1] - half
        for i in range(nx):
            x0, x1 = xs[i] + half, xs[i + 1] - half
            if is_horizontal(p.weave, i, j):
                polygons.extend(rect(x0, a, x1, b) for a, b in _bar_spans(y0, y1, n, h_bar, h_gap))
            else:
                polygons.extend(rect(a, y0, b, y1) for a, b in _bar_spans(x0, x1, n, v_bar, v_gap))

    meta: dict[str, object] = {
        "weave": p.weave,
        "nx": nx,
        "ny": ny,
        "tile_w_mm": round(tile_w, 4),
        "tile_h_mm": round(tile_h, 4),
        "bar_mm": round(min(h_bar, v_bar), 4),
        "gap_mm": round(min(h_gap, v_gap), 4),
        "stripes": n,
        "seam_mm": seam,
    }
    return Pattern(width_mm=w, height_mm=h, polygons=tuple(polygons), name=f"carbon-{p.weave}", meta=meta)
