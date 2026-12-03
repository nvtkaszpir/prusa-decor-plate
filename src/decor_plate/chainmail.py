"""Chainmail (European 4-in-1 look): interlinked white ring bands on black.

Ring centres sit on a square lattice turned by 45 degrees, centred on the sheet: rings of one row
are ``pitch`` apart, rows are offset by half a pitch and half a pitch apart. Every ring links its
four diagonal neighbours (``pitch / sqrt 2`` away): their bands pass through each other's hole and
cross twice. At every crossing one ring passes over and the other under: a ring is under at the
crossing to the right of the line towards its partner (normal ``(uy, -ux)`` of the direction
``u``), so each linked pair has one over and one under crossing and the crossings alternate along
every ring. The under ring is cut there by the over ring's band buffered by ``bridge``, so each
ring falls apart into four arcs and no white loop is left.

Why the contest rules hold:

* gap width: every arc is opened with a disk of radius >= min_gap / 2 (``band`` is at least that
  disk's diameter plus the polygon arc margin), which also rounds the cut ends;
* feature width: an under arc keeps ``bridge`` >= min_feature from the band that passes over it;
  bands of linked rings pass ``ring - 2 * band - pitch / sqrt 2`` >= ``bridge`` apart on the line
  between their centres, and rings of one row or column stay ``pitch - ring`` >= min_feature
  apart; any remaining pair of arcs closer than min_feature (clipped near the frame) is pruned,
  keeping the larger one;
* connectivity: the arcs are disjoint, simply connected and inside the inner rectangle, so the
  material is one region together with the frame; the cuts attach the black inside each ring.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    open_holes,
    separated,
)
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

RING_QUAD_SEGS = 32
"""Segments per quarter circle of the ring polygons."""

SQRT2 = math.sqrt(2)

Point = tuple[float, float]


@dataclass(frozen=True)
class ChainmailParams:
    ring_mm: float = 28.0  # ring outer diameter
    band_mm: float = 2.0  # white ring band width
    pitch_mm: float = 30.0  # distance between rings of a row; offset rows half a pitch apart link diagonally
    bridge_mm: float = 1.6  # black bridge cutting a ring where it passes under a neighbour
    corner_mm: float = 0.6  # fillet radius of the arc ends (at least half the minimum gap is used)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _round_down(value: float) -> float:
    """``value`` rounded down to 0.01 mm, ignoring float noise."""
    return math.floor(round(value * 100, 9)) / 100


def _arc_margin(radius_mm: float) -> float:
    """How far the ring's outer polygon edges sit inside the true circle of ``radius_mm``."""
    return radius_mm * (1 - math.cos(math.pi / (4 * RING_QUAD_SEGS)))


def _validate(p: ChainmailParams) -> None:
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    if p.bridge_mm < p.min_feature_mm:
        raise ValueError(
            f"bridge_mm {p.bridge_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use bridge_mm >= {p.min_feature_mm:g}"
        )
    min_band = 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + _arc_margin(p.ring_mm / 2)
    if p.band_mm < min_band:
        raise ValueError(
            f"band_mm {p.band_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm (or twice corner_mm"
            f" {p.corner_mm:g}) plus arc margin; use band_mm >= {_round_up(min_band):g}"
        )
    min_ring = (p.min_feature_mm + SQRT2 * (2 * p.band_mm + p.bridge_mm)) / (SQRT2 - 1)
    if p.ring_mm < min_ring:
        raise ValueError(
            f"ring_mm {p.ring_mm:g} is too small for linked rings with {p.band_mm:g} mm bands, {p.bridge_mm:g} mm"
            f" bridges and min_feature {p.min_feature_mm:g} mm between rings of a row; use ring_mm >= {_round_up(min_ring):g}"
        )
    min_pitch = p.ring_mm + p.min_feature_mm
    if p.pitch_mm < min_pitch:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves less than min_feature {p.min_feature_mm:g} mm between neighbouring"
            f" {p.ring_mm:g} mm rings of a row; use pitch_mm >= {min_pitch:g}"
        )
    max_pitch = SQRT2 * (p.ring_mm - 2 * p.band_mm - p.bridge_mm)
    if p.pitch_mm > max_pitch:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} is too wide for diagonal neighbours to link with bridge_mm {p.bridge_mm:g}"
            f" clearance inside each ring; use pitch_mm <= {_round_down(max_pitch):g}"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if min(x1 - x0, y1 - y0) < p.ring_mm:
        raise ValueError(
            f"the {x1 - x0:g} x {y1 - y0:g} mm area inside the frame cannot hold one {p.ring_mm:g} mm ring;"
            f" use width_mm and height_mm >= {p.ring_mm + 2 * p.frame_mm:g}"
        )


def _centres(bounds: tuple[float, float, float, float], pitch: float, reach: float) -> dict[tuple[int, int], Point]:
    """Ring centres keyed by lattice coordinates ``(a, b)`` with ``a + b`` even, one ring on the rectangle centre.

    The centre of ``(a, b)`` is ``a`` and ``b`` half pitches from the rectangle centre; centres are kept
    within ``reach`` of the rectangle.
    """
    x0, y0, x1, y1 = bounds
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, pitch / 2
    na = math.ceil(((x1 - x0) / 2 + reach) / half)
    nb = math.ceil(((y1 - y0) / 2 + reach) / half)
    return {
        (a, b): (cx + a * half, cy + b * half)
        for b in range(-nb, nb + 1)
        for a in range(-na, na + 1)
        if (a + b) % 2 == 0
    }


def _right_of(start: Point, end: Point, reach: float) -> ShapelyPolygon:
    """Rectangle on the side of line ``start -> end`` its normal ``(uy, -ux)`` points to, reaching ``reach`` beyond both ends."""
    (sx, sy), (ex, ey) = start, end
    d = math.hypot(ex - sx, ey - sy)
    ux, uy = (ex - sx) / d, (ey - sy) / d
    nx, ny = uy * (d + reach), -ux * (d + reach)
    s = (sx - reach * ux, sy - reach * uy)
    e = (ex + reach * ux, ey + reach * uy)
    return ShapelyPolygon([s, e, (e[0] + nx, e[1] + ny), (s[0] + nx, s[1] + ny)])


def _arcs(p: ChainmailParams) -> list[ShapelyPolygon]:
    """Every ring band minus its under-crossing cuts, clipped to the inner rectangle (frame side cut off)."""
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    outer, inner_radius = p.ring_mm / 2, p.ring_mm / 2 - p.band_mm
    centres = _centres(bounds, p.pitch_mm, outer + p.bridge_mm)
    points = shapely.points(list(centres.values()))
    bands = dict(
        zip(
            centres,
            shapely.difference(
                shapely.buffer(points, outer, quad_segs=RING_QUAD_SEGS),
                shapely.buffer(points, inner_radius, quad_segs=RING_QUAD_SEGS),
            ),
            strict=True,
        )
    )
    cuts: dict[tuple[int, int], list[ShapelyPolygon]] = {key: [] for key in centres}
    for a, b in centres:
        for db in (-1, 1):
            partner = (a + 1, b + db)
            if partner not in centres:
                continue
            for under, over in (((a, b), partner), (partner, (a, b))):
                side = _right_of(centres[under], centres[over], outer)
                cuts[under].append(bands[over].intersection(side).buffer(p.bridge_mm + FILLET_MARGIN_MM))
    box = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    arcs = [bands[key].difference(shapely.union_all(cuts[key])).intersection(box) for key in centres]
    return [arc for arc in arcs if not arc.is_empty]


def generate(params: ChainmailParams) -> Pattern:
    """Build the chainmail pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    radius = fillet_radius(p.corner_mm, p.min_gap_mm)
    pieces = open_holes(_arcs(p), inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    holes = [pieces[i] for i in separated([ShapelyPolygon(h) for h in pieces], p.min_feature_mm)]
    meta: dict[str, object] = {
        "ring_mm": round(p.ring_mm, 4),
        "band_mm": round(p.band_mm, 4),
        "pitch_mm": round(p.pitch_mm, 4),
        "bridge_mm": round(p.bridge_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "arcs": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "chainmail", meta)
