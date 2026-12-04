"""Bargello: Florentine flame-stitch needlework as white stepped zig-zag bands on black.

Bargello (Florentine work, flame stitch) is canvas embroidery made of straight vertical stitches of
equal length; each stitch column is offset up or down from its neighbour, so a row of stitches forms
a stepped zig-zag line, and rows of contrasting colours stacked on top of each other repeat the same
zig-zag across the whole canvas. Classic designs are the pointed "flame", the curved "pomegranate"
(rows mirrored against each other into onion-shaped medallions), lozenge (diamond) meshes, soft
waves, and the "four-way" bargello whose rows are mitred along the diagonals of a square and
rotated around its centre. References: https://en.wikipedia.org/wiki/Bargello_(needlework) ,
https://en.wikipedia.org/wiki/Blackwork and https://cunnan.lochac.sca.org/index.php/Blackwork
(counted-thread geometry on an even-weave grid, as bargello stitches are counted).
The profiles below are generic stitch counts, not copies of a specific chart.

Every row is a polyline of stitch columns ``step_mm`` wide (a stair: flat tread per column, vertical
riser between columns) buffered to ``band_mm`` with square caps. Motifs (``motif``):

* ``flame`` - tall pointed flames of rising/falling steps with a smaller tongue between them; the
  seed picks the tongue;
* ``pomegranate`` - arched rows, every other row mirrored, so black medallions open between them;
* ``diamond`` - triangle-wave rows mirrored so they meet into a lozenge mesh; every crossing is
  cut by a vertical black bridge, so each white piece is a simply connected chevron;
* ``wave_steps`` - soft sine waves of single-unit steps;
* ``four_way`` - square tiles whose rows run round the tile centre, mitred along the diagonals by
  black seams (the four-way bargello layout), tiled over the sheet.

Stacked rows are spaced by the smallest pitch that keeps every two neighbouring rows at least
``max(band_mm, min_feature)`` apart (measured on the buffered polylines). White rows stay a
``min_feature`` margin inside the frame, so black is the frame, that margin and the strips between
rows, all one region; the seed shifts the phase of the repeat.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely import affinity, box
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import FILLET_MARGIN_MM, fillet_radius, hole_pattern, inner_bounds, open_holes, separated
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

Motif = Literal["flame", "pomegranate", "diamond", "wave_steps", "four_way"]

MARGIN_MM = 0.05
"""Extra clearance on top of the minimum feature for the frame margin and stitch treads."""

PITCH_STEP_MM = 0.05
"""Resolution of the row pitch search."""

FLAME_PEAK = (0, 1, 2, 3, 4, 6, 8, 10, 8, 6, 4, 3, 2, 1)
"""Stitch offsets (units of half a column) of the tall flame."""

FLAME_TONGUES = ((0, 1, 2, 4, 2, 1), (0, 2, 4, 2), (0, 1, 3, 5, 3, 1))
"""Smaller flames between the tall ones; seed 0 uses the first, other seeds pick one."""

POMEGRANATE_COLUMNS = 12
POMEGRANATE_HEIGHT = 2.0
"""Arch height as a multiple of ``step_mm``."""

WAVE_COLUMNS = 16
WAVE_UNITS = 4
"""Wave amplitude in quarter-column units."""

DIAMOND_LEVELS = 4
"""Steps from the bottom to the top of a lozenge."""

FOUR_WAY_UNITS = (0, 1, 2, 1)
FOUR_WAY_RINGS = 3
"""Rows around each four-way tile centre."""


@dataclass(frozen=True)
class BargelloParams:
    motif: Motif = "flame"  # flame | pomegranate | diamond | wave_steps | four_way
    step_mm: float = 4.0  # stitch column width
    band_mm: float = 2.4  # white row (stitch band) width; black between rows is at least this wide too
    seed: int = 0  # 0 = centred repeat; other seeds shift the phase (and pick the flame tongue)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _black(p: BargelloParams) -> float:
    return max(p.band_mm, p.min_feature_mm + MARGIN_MM)


def _validate(p: BargelloParams) -> None:
    band_min = p.min_gap_mm + 2 * FILLET_MARGIN_MM + MARGIN_MM
    if p.band_mm < band_min:
        raise ValueError(f"band_mm {p.band_mm:g} is narrower than the minimum gap {p.min_gap_mm:g} mm; use band_mm >= {band_min:g}")
    step_min = p.band_mm + p.min_feature_mm + MARGIN_MM
    if p.step_mm < step_min:
        raise ValueError(
            f"step_mm {p.step_mm:g} leaves black under a stitch peak thinner than {p.min_feature_mm:g} mm"
            f" with band_mm {p.band_mm:g}; use step_mm >= {step_min:g}"
        )


def _profile(p: BargelloParams, rng: np.random.Generator) -> np.ndarray:
    """Row heights per stitch column over one repeat (mm), centred on 0."""
    s = p.step_mm
    if p.motif == "flame":
        tongue = FLAME_TONGUES[int(rng.integers(len(FLAME_TONGUES))) if p.seed else 0]
        units = np.array(FLAME_PEAK + tongue, dtype=float) * 0.5 * s
    elif p.motif == "pomegranate":
        t = np.arange(POMEGRANATE_COLUMNS) / POMEGRANATE_COLUMNS
        u = 0.25 * s
        units = np.round(POMEGRANATE_HEIGHT * s * np.sqrt(1 - (1 - 2 * t) ** 2) / u) * u
    elif p.motif == "wave_steps":
        units = np.round(WAVE_UNITS * np.sin(2 * math.pi * np.arange(WAVE_COLUMNS) / WAVE_COLUMNS)) * 0.25 * s
    elif p.motif == "diamond":
        rise = np.concatenate([np.arange(DIAMOND_LEVELS + 1), np.arange(DIAMOND_LEVELS - 1, 0, -1)])
        units = rise * (p.band_mm + _black(p)) / 2
    else:
        units = np.array(FOUR_WAY_UNITS, dtype=float) * 0.5 * s
    # Sheet y grows downwards, so flames and arches point to smaller y.
    return (units.max() + units.min()) / 2 - units


def _stair(x0: float, step: float, heights: np.ndarray) -> LineString:
    """Polyline of flat stitch-column treads joined by vertical risers."""
    pts: list[tuple[float, float]] = []
    for i, h in enumerate(heights.tolist()):
        a, b = x0 + i * step, x0 + (i + 1) * step
        if pts and pts[-1][1] == h:
            pts[-1] = (b, h)
        else:
            pts += [(a, h), (b, h)]
    return LineString(pts)


def _band(line: LineString, band_mm: float) -> BaseGeometry:
    return line.buffer(band_mm / 2, cap_style="square", join_style="mitre")


def _pitch(heights: np.ndarray, p: BargelloParams, mirrored: bool) -> float:
    """Smallest row pitch keeping neighbouring rows ``_black`` apart (one repeat checked, periodic)."""
    s, n, black = p.step_mm, len(heights), _black(p)
    mid = box(n * s - s, -1e4, 2 * n * s + s, 1e4)
    base = _band(_stair(0.0, s, np.tile(heights, 3)), p.band_mm).intersection(mid)
    other = _band(_stair(0.0, s, np.tile(-heights if mirrored else heights, 3)), p.band_mm).intersection(mid)
    d = p.band_mm + black
    while base.distance(affinity.translate(other, 0.0, d)) < black:
        d += PITCH_STEP_MM
    return round(d, 4)


def _stacked(p: BargelloParams, heights: np.ndarray, clip: ShapelyPolygon, rng: np.random.Generator) -> tuple[list[BaseGeometry], float]:
    """Rows stacked over the sheet; returns candidate white shapes and the row pitch."""
    s, n = p.step_mm, len(heights)
    mirrored = p.motif in ("pomegranate", "diamond")
    span = float(heights.max() - heights.min())
    d = span if p.motif == "diamond" else _pitch(heights, p, mirrored)
    cx, cy = p.width_mm / 2, p.height_mm / 2
    phase_x, phase_y = (rng.random() * n * s, rng.random() * 2 * d) if p.seed else (0.0, 0.0)
    ox = cx - (int(np.argmin(heights)) + 0.5) * s + phase_x
    oy = cy + phase_y
    x0, y0, x1, y1 = clip.bounds
    i0 = math.floor((x0 - ox) / s) - 2
    i1 = math.ceil((x1 - ox) / s) + 2
    cols = np.arange(i0, i1)
    col_heights = heights[cols % n]
    k0 = math.floor((y0 - oy - span) / d) - 2
    k1 = math.ceil((y1 - oy + span) / d) + 2
    rows = []
    for k in range(k0, k1 + 1):
        sign = -1.0 if mirrored and k % 2 else 1.0
        rows.append((k, _band(_stair(ox + i0 * s, s, oy + k * d + sign * col_heights), p.band_mm)))
    if p.motif != "diamond":
        shapes = [row.intersection(clip) for _, row in rows]
        return [g for g in shapes if not g.is_empty], d
    # Rows meet where the triangle waves touch: even rows at peaks, odd rows at troughs.
    rise = float(np.max(np.abs(np.diff(heights))))
    peak, trough = float(heights.max()), float(heights.min())
    bars = []
    for k, _ in rows:
        level = peak if k % 2 == 0 else trough
        for i in cols[col_heights == level].tolist():
            bx, by = ox + (i + 0.5) * s, oy + k * d + d / 2
            half_h = rise + p.band_mm / 2
            bars.append(box(bx - _black(p) / 2, by - half_h, bx + _black(p) / 2, by + half_h))
    mesh = shapely.union_all([row for _, row in rows]).difference(shapely.union_all(bars))
    return [g for g in shapely.get_parts(mesh.intersection(clip)) if not g.is_empty], d


def _four_way(p: BargelloParams, heights: np.ndarray, clip: ShapelyPolygon, rng: np.random.Generator) -> tuple[list[BaseGeometry], float]:
    """Tiles of four-way bargello: rows round the tile centre, mitred on the diagonals by black seams."""
    s, n, black = p.step_mm, len(heights), _black(p)
    d = _pitch(heights, p, mirrored=False)
    span = float(heights.max() - heights.min())
    tile = 2 * (FOUR_WAY_RINGS * d + span / 2 + p.band_mm / 2) + black
    half = tile / 2
    seams = shapely.union_all([LineString([(-half, -half), (half, half)]), LineString([(-half, half), (half, -half)])])
    wedge = ShapelyPolygon([(0, 0), (half, -half), (-half, -half)]).difference(seams.buffer(black / 2, cap_style="flat"))
    i0 = -math.ceil(half / s) - 1
    cols = np.arange(i0, -i0 + 1)
    col_heights = heights[cols % n]
    rows = [_band(_stair((i0 - 0.5) * s, s, -k * d - col_heights), p.band_mm) for k in range(1, FOUR_WAY_RINGS + 1)]
    side = [g for g in shapely.get_parts(shapely.union_all(rows).intersection(wedge)) if not g.is_empty]
    pieces = [affinity.rotate(g, 90 * q, origin=(0, 0)) for q in range(4) for g in side]
    cx, cy = p.width_mm / 2, p.height_mm / 2
    if p.seed:
        cx, cy = cx + rng.random() * tile, cy + rng.random() * tile
    x0, y0, x1, y1 = clip.bounds
    shapes = []
    for a in range(math.floor((x0 - cx) / tile) - 1, math.ceil((x1 - cx) / tile) + 2):
        for b in range(math.floor((y0 - cy) / tile) - 1, math.ceil((y1 - cy) / tile) + 2):
            tx, ty = cx + a * tile, cy + b * tile
            if not box(tx - half, ty - half, tx + half, ty + half).intersects(clip):
                continue
            for g in pieces:
                cut = affinity.translate(g, tx, ty).intersection(clip)
                if not cut.is_empty:
                    shapes.append(cut)
    return shapes, tile


def _holes(p: BargelloParams) -> tuple[list[ShapelyPolygon], float]:
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    m = p.min_feature_mm + MARGIN_MM
    if x1 - x0 <= 2 * m or y1 - y0 <= 2 * m:
        raise ValueError(f"the inner area is too small for a {m:g} mm margin; use a larger sheet or a smaller frame_mm")
    clip = box(x0 + m, y0 + m, x1 - m, y1 - m)
    rng = np.random.default_rng(p.seed)
    heights = _profile(p, rng)
    build = _four_way if p.motif == "four_way" else _stacked
    shapes, repeat = build(p, heights, clip, rng)
    radius = fillet_radius(p.min_gap_mm / 2, p.min_gap_mm)
    holes = [ShapelyPolygon(h) for h in open_holes(shapes, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)]
    return [holes[i] for i in separated(holes, p.min_feature_mm)], repeat


def generate(params: BargelloParams) -> Pattern:
    """Build the bargello rows of ``params.motif``; raises ``ValueError`` if the rules cannot be met."""
    p = params
    _validate(p)
    holes, repeat = _holes(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    material = 1 - sum(h.area for h in holes) / ((x1 - x0) * (y1 - y0))
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"motif {p.motif!r} with step_mm {p.step_mm:g} and band_mm {p.band_mm:g} leaves {material:.0%} material"
            f" (allowed {low:.0%}-{high:.0%}); use a smaller step_mm or a larger sheet"
        )
    meta: dict[str, object] = {
        "motif": p.motif,
        "step_mm": round(p.step_mm, 4),
        "band_mm": round(p.band_mm, 4),
        "seed": p.seed,
        "repeat_mm": round(repeat, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, [tuple(h.exterior.coords)[:-1] for h in holes], "bargello", meta)
