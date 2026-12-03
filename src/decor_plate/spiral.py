"""Spirals and bridged concentric rings, centred on the sheet and clipped to the inner area.

Styles:

* ``round``: one Archimedean black spiral (radius grows by ``pitch_mm`` per turn);
* ``square``: one square black spiral (parallel arms ``pitch_mm`` apart);
* ``rings``: a white centre disk plus concentric white circular bands;
* ``squares``: a white centre square plus concentric white square bands.

Why the contest rules hold:

* spirals: the black stroke is one path of width ``line_mm`` from the centre outward until its
  last turn lies wholly outside the inner rectangle, so every clipped piece of it reaches the
  frame. The white is the complement opened with a disk of radius >= min_gap / 2
  (``geometry.strokes_to_holes``); white regions are separated by the stroke;
* rings: bands are ``pitch_mm - line_mm`` wide with ``line_mm`` of black between them, and each
  band is cut by ``bridges`` radial black strips of width ``line_mm`` (staggered by half a step on
  every other band), so no band piece encloses black — even where the inner rectangle clips it —
  and pieces stay ``line_mm`` apart. Pieces are opened with ``geometry.open_holes``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, get_args

import shapely
from shapely import LineString, Point, box
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, open_holes, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern, Polygon

Style = Literal["round", "square", "rings", "squares"]

CHORD_MM = 1.0
"""Longest chord of the polygonal approximation of round spirals and circles."""

MAX_STEP_RAD = 0.1
"""Largest angular step along the round spiral (near its centre, where chords would be coarse)."""


@dataclass(frozen=True)
class SpiralParams:
    # round: Archimedean black spiral; square: square spiral; rings: concentric white circular bands
    # with black bridges; squares: concentric white square bands with bridges
    style: Style = "round"
    pitch_mm: float = 4.0  # distance between turns/rings
    line_mm: float = 2.0  # black width
    bridges: int = 4  # bridges per ring (rings/squares)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _validate(p: SpiralParams) -> None:
    if p.style not in get_args(Style):
        raise ValueError(f"style {p.style!r} is unknown; use one of {', '.join(get_args(Style))}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is below min feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    min_band = 2 * fillet_radius(0.0, p.min_gap_mm)
    if p.pitch_mm - p.line_mm < min_band:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves a white gap below min gap {p.min_gap_mm:g} mm (plus arc margin)"
            f" next to {p.line_mm:g} mm lines; use pitch_mm >= {_round_up(p.line_mm + min_band):g}"
        )
    if p.style in ("rings", "squares") and p.bridges < 1:
        raise ValueError(
            f"bridges {p.bridges} leaves closed bands that would cut out black islands; use bridges >= 1"
        )


def _archimedean(cx: float, cy: float, pitch: float, r_max: float) -> LineString:
    """Spiral ``r = pitch * theta / 2pi`` from the centre out to ``r_max``, with chords <= ``CHORD_MM``."""
    b = pitch / (2 * math.pi)
    points: list[tuple[float, float]] = []
    t = 0.0
    while b * t <= r_max:
        r = b * t
        points.append((cx + r * math.cos(t), cy + r * math.sin(t)))
        t += min(MAX_STEP_RAD, CHORD_MM / r) if r else MAX_STEP_RAD
    return LineString(points)


def _square_spiral(cx: float, cy: float, pitch: float, half_max: float) -> LineString:
    """Square spiral with arms ``pitch`` apart: segment ``n`` (from 1) is ``ceil(n / 2) * pitch`` long.

    It turns right, down, left, up, ...; its loops are centred half a pitch from the start, so the
    start is shifted to centre them on ``(cx, cy)``. Each loop of four arms reaches one pitch farther;
    loops are added until one encloses ``half_max``.
    """
    loops = math.ceil(half_max / pitch) + 1
    x, y = cx - pitch / 2, cy - pitch / 2
    points = [(x, y)]
    directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
    for n in range(1, 4 * loops + 1):
        dx, dy = directions[(n - 1) % 4]
        length = math.ceil(n / 2) * pitch
        x, y = x + dx * length, y + dy * length
        points.append((x, y))
    return LineString(points)


def _spiral_holes(p: SpiralParams, inner: ShapelyPolygon, cx: float, cy: float, half_w: float, half_h: float) -> list[Polygon]:
    # Past this reach the last turn lies wholly outside the inner rectangle (with its stroke).
    margin = p.pitch_mm + p.line_mm
    window = inner.buffer(p.line_mm, join_style="mitre")
    if p.style == "round":
        path = _archimedean(cx, cy, p.pitch_mm, math.hypot(half_w, half_h) + margin)
        stroke = path.intersection(window).buffer(p.line_mm / 2)
    else:
        path = _square_spiral(cx, cy, p.pitch_mm, max(half_w, half_h) + margin)
        stroke = path.intersection(window).buffer(p.line_mm / 2, cap_style="square", join_style="mitre")
    return strokes_to_holes(
        stroke.intersection(inner), inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )


def _circle(cx: float, cy: float, r: float, *, outside: bool) -> ShapelyPolygon:
    """Polygonal circle with chords <= ``CHORD_MM``, inscribed in the true circle or (``outside``) around it."""
    quad = max(4, math.ceil(math.pi / 2 * r / CHORD_MM))
    if outside:
        r /= math.cos(math.pi / (4 * quad))
    return Point(cx, cy).buffer(r, quad_segs=quad)


def _band(p: SpiralParams, cx: float, cy: float, r_in: float, r_out: float) -> BaseGeometry:
    """White band between "radii" ``r_in`` and ``r_out`` (Chebyshev for squares); ``r_in = 0`` is a disk."""
    if p.style == "squares":
        outer = box(cx - r_out, cy - r_out, cx + r_out, cy + r_out)
        return outer.difference(box(cx - r_in, cy - r_in, cx + r_in, cy + r_in)) if r_in else outer
    outer = _circle(cx, cy, r_out, outside=False)
    return outer.difference(_circle(cx, cy, r_in, outside=True)) if r_in else outer


def _bridges(p: SpiralParams, cx: float, cy: float, reach: float, phase: float) -> BaseGeometry:
    """``bridges`` radial strips of width ``line_mm``, starting at angle ``phase`` steps."""
    step = 2 * math.pi / p.bridges
    rays = [
        LineString([(cx, cy), (cx + reach * math.cos(a), cy + reach * math.sin(a))])
        for a in ((j + phase) * step for j in range(p.bridges))
    ]
    return shapely.union_all([ray.buffer(p.line_mm / 2, cap_style="flat") for ray in rays])


def _ring_holes(p: SpiralParams, inner: ShapelyPolygon, cx: float, cy: float, half_w: float, half_h: float) -> list[Polygon]:
    half_band = (p.pitch_mm - p.line_mm) / 2
    # Bands reach the farthest inner corner (Chebyshev distance for squares).
    reach = max(half_w, half_h) if p.style == "squares" else math.hypot(half_w, half_h)
    count = math.ceil((reach + half_band) / p.pitch_mm)
    strips = [_bridges(p, cx, cy, 2 * reach + p.pitch_mm, phase) for phase in (0.0, 0.5)]
    pieces: list[BaseGeometry] = [_band(p, cx, cy, 0.0, half_band).intersection(inner)]
    for k in range(1, count + 1):
        band = _band(p, cx, cy, k * p.pitch_mm - half_band, k * p.pitch_mm + half_band)
        pieces.extend(shapely.get_parts(band.difference(strips[k % 2]).intersection(inner)))
    return open_holes(
        (g for g in pieces if not g.is_empty),
        inset_mm=0.0,
        radius_mm=fillet_radius(0.0, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )


def generate(params: SpiralParams) -> Pattern:
    """Build the spiral/rings pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    cx, cy, half_w, half_h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    if p.style in ("round", "square"):
        holes = _spiral_holes(p, inner, cx, cy, half_w, half_h)
    else:
        holes = _ring_holes(p, inner, cx, cy, half_w, half_h)
    meta: dict[str, object] = {
        "style": p.style,
        "pitch_mm": round(p.pitch_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "bridges": p.bridges,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "spiral", meta)
