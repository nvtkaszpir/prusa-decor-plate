"""Tyre tracks: parallel bands of tyre-tread imprints repeating across the sheet.

A tyre leaves a print of its raised rubber (the tread blocks) while its grooves and sipes leave
no mark (see https://en.wikipedia.org/wiki/Tread and https://en.wikipedia.org/wiki/Tire_sipe).
Here the print is white (cut) and the grooves, sipes and the ground between tracks are black, so
every tread block becomes one simply connected hole and the black ground stays one region.

Each track is built in local coordinates ``u`` (along the track, period ``pitch_mm``) and ``v``
(across, ``|v| <= track_mm / 2``), as the track band minus black groove strokes (or, for
``tractor``, as the union of separate lugs).  Tracks repeat side by side with a black band
between them, every other track shifted by half a pitch, and the whole field is rotated by
``angle_deg`` about the sheet centre.  The treads are generic textbook layouts:

- ``summer``: longitudinal rib grooves with shallow angled lateral grooves in the shoulders;
- ``winter``: directional V grooves with zig-zag sipes in every block;
- ``all_season``: asymmetric: summer ribs on one half, winter V arms with sipes on the other;
- ``offroad``: big staggered chunky blocks with wide voids;
- ``tractor``: deep lugs from alternating shoulders, staggered so the two sides never meet in a point;
- ``motorcycle``: narrow curved grooves alternating from the centre to each shoulder.

Holes are made with ``open_holes`` (opening by half the minimum gap), so the rules hold by construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, open_holes, separated
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

Tread = Literal["summer", "winter", "all_season", "offroad", "tractor", "motorcycle"]

GAP_RATIO = 0.2
"""Black band between tracks as a fraction of the track width (at least the minimum feature)."""


@dataclass(frozen=True)
class TiretreadParams:
    tread: Tread = "winter"  # summer | winter | all_season | offroad | tractor | motorcycle
    track_mm: float = 60.0  # width of one tyre track band
    pitch_mm: float = 18.0  # tread repeat along the track
    angle_deg: float = 0.0  # direction of the tracks (0 = along x)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: TiretreadParams) -> None:
    inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    need_pitch = 4 * (p.min_feature_mm + p.min_gap_mm)
    if p.pitch_mm < need_pitch:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} is too short for tread blocks with {p.min_feature_mm:g} mm grooves and"
            f" {p.min_gap_mm:g} mm gaps; use pitch_mm >= {need_pitch:g}"
        )
    need_track = max(8 * (p.min_feature_mm + p.min_gap_mm), 0.8 * p.pitch_mm)
    if p.track_mm < need_track:
        raise ValueError(f"track_mm {p.track_mm:g} is too narrow for pitch {p.pitch_mm:g}; use track_mm >= {need_track:g}")


def _seg(points: list[tuple[float, float]], width: float) -> BaseGeometry:
    return LineString(points).buffer(width / 2, cap_style="flat", join_style="mitre", mitre_limit=3.0)


def _zigzag(a: tuple[float, float], b: tuple[float, float], amp: float, teeth: int) -> list[tuple[float, float]]:
    """Zig-zag polyline from ``a`` to ``b`` with ``teeth`` excursions of ``amp`` perpendicular to it."""
    (ax, ay), (bx, by) = a, b
    length = math.hypot(bx - ax, by - ay)
    nx, ny = -(by - ay) / length, (bx - ax) / length
    pts = [a]
    for i in range(1, 2 * teeth):
        t = i / (2 * teeth)
        s = amp if i % 2 else -amp
        pts.append((ax + t * (bx - ax) + s * nx, ay + t * (by - ay) + s * ny))
    pts.append(b)
    return pts


def _summer(u: float, h: float, p: float, g: float, side: tuple[float, float] = (-1.0, 1.0)) -> list[BaseGeometry]:
    """Strokes of one pitch starting at ``u`` for the summer tread (restricted to ``side`` sign range of ``v``)."""
    lo, hi = side
    strokes = []
    rib = 0.45 * h
    for s in (-1.0, 1.0):
        if lo <= s <= hi:
            # shallow lateral groove from the shoulder edge to the rib groove
            strokes.append(_seg([(u, s * (h + g)), (u + 0.35 * p, s * rib)], g))
            # short notch into the centre rib, ending well before the centre line
            strokes.append(_seg([(u + 0.5 * p, s * rib), (u + 0.7 * p, s * 0.2 * h)], g))
    return strokes


def _summer_ribs(u0: float, u1: float, h: float, g: float, side: tuple[float, float] = (-1.0, 1.0)) -> list[BaseGeometry]:
    return [_seg([(u0, s * 0.45 * h), (u1, s * 0.45 * h)], 1.4 * g) for s in (-1.0, 1.0) if side[0] <= s <= side[1]]


def _winter(u: float, h: float, p: float, g: float, sipe: float, side: tuple[float, float] = (-1.0, 1.0)) -> list[BaseGeometry]:
    """One pitch of directional V grooves (apex on the centre line) with zig-zag sipes between them."""
    lo, hi = side
    strokes = []
    run = 0.9 * p  # how far along the track a V arm travels from centre to shoulder
    for s in (-1.0, 1.0):
        if not lo <= s <= hi:
            continue
        strokes.append(_seg([(u, 0.0), (u + run, s * (h + g))], g))
        # sipes parallel to the arm, open at the shoulder so they never leave a black island in a block
        for f in (1 / 3, 2 / 3):
            du = f * p
            a = (u + du + 0.3 * run, s * 0.3 * (h + g))
            b = (u + du + run, s * (h + g))
            strokes.append(_seg(_zigzag(a, b, amp=0.04 * p, teeth=3), sipe))
    return strokes


def _offroad(u: float, h: float, p: float, g: float) -> list[BaseGeometry]:
    """One pitch of wide voids: three columns of lateral voids, the middle one staggered by half a pitch."""
    void = 0.38 * p
    strokes = [_seg([(u - p, -h / 3), (u + p, -h / 3)], g), _seg([(u - p, h / 3), (u + p, h / 3)], g)]
    for lo, hi, du in ((-h - g, -h / 3, 0.0), (-h / 3, h / 3, 0.5 * p), (h / 3, h + g, 0.0)):
        strokes.append(_seg([(u + du, lo), (u + du, hi)], void))
    return strokes


def _tractor(u: float, h: float, p: float, lug: float) -> list[BaseGeometry]:
    """One pitch of white lugs: each shoulder sends a slanted bar almost to the centre line, sides staggered by half a pitch.

    The two sides never touch, so no closed chevron / arrow head forms.
    """
    run = 0.9 * h
    reach = -0.08 * h
    return [
        _seg([(u, -h - lug), (u + run, reach)], lug),
        _seg([(u + 0.5 * p, h + lug), (u + 0.5 * p + run, -reach)], lug),
    ]


def _motorcycle(u: float, h: float, p: float, g: float) -> list[BaseGeometry]:
    """One pitch of narrow curved grooves alternating from near the centre to each shoulder."""
    strokes = []
    for s, du in ((1.0, 0.0), (-1.0, 0.5 * p)):
        pts = []
        for t in np.linspace(0.0, 1.0, 13):
            v = 0.1 * h + t * (0.9 * h + g)
            pts.append((u + du + 0.7 * p * math.sin(0.5 * math.pi * t), s * v))
        strokes.append(_seg(pts, g))
    return strokes


def _track(p: TiretreadParams, u0: float, u1: float) -> BaseGeometry:
    """White imprint of one track centred on ``v = 0`` covering ``u0 <= u <= u1`` (local coordinates)."""
    h, pitch, mf = p.track_mm / 2, p.pitch_mm, p.min_feature_mm
    g = max(mf, 0.1 * pitch)  # groove width
    band = shapely.box(u0, -h, u1, h)
    starts = np.arange(math.floor(u0 / pitch) - 2, math.ceil(u1 / pitch) + 2) * pitch
    if p.tread == "tractor":
        lug = max(mf + p.min_gap_mm, 0.4 * pitch)
        lugs = shapely.union_all([s for u in starts for s in _tractor(float(u), h, pitch, lug)])
        return lugs.intersection(band)
    strokes: list[BaseGeometry]
    if p.tread == "summer":
        strokes = _summer_ribs(u0, u1, h, g) + [s for u in starts for s in _summer(float(u), h, pitch, g)]
    elif p.tread == "winter":
        sipe = max(mf, p.min_gap_mm)
        strokes = [s for u in starts for s in _winter(float(u), h, pitch, g, sipe)]
    elif p.tread == "all_season":
        sipe = max(mf, p.min_gap_mm)
        strokes = _summer_ribs(u0, u1, h, g, side=(1.0, 1.0)) + [
            s for u in starts for s in (*_summer(float(u), h, pitch, g, (1.0, 1.0)), *_winter(float(u), h, pitch, g, sipe, (-1.0, -1.0)))
        ]
        strokes.append(_seg([(u0, 0.0), (u1, 0.0)], g))  # centre groove splits the two halves
    elif p.tread == "offroad":
        strokes = [s for u in starts for s in _offroad(float(u), h, pitch, max(mf, 0.2 * pitch))]
    elif p.tread == "motorcycle":
        strokes = [s for u in starts for s in _motorcycle(float(u), h, pitch, g)]
    else:
        raise ValueError(f"unknown tread {p.tread!r}; use one of summer, winter, all_season, offroad, tractor, motorcycle")
    return band.difference(shapely.union_all(strokes))


def generate(params: TiretreadParams) -> Pattern:
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    cx, cy = p.width_mm / 2, p.height_mm / 2
    radius = math.hypot(p.width_mm, p.height_mm) / 2 + p.pitch_mm
    gap = max(p.min_feature_mm, GAP_RATIO * p.track_mm)
    step = p.track_mm + gap
    base = _track(p, -radius - p.pitch_mm, radius + p.pitch_mm)
    shapes: list[BaseGeometry] = []
    for k in range(-math.ceil(radius / step) - 1, math.ceil(radius / step) + 2):
        track = affinity.translate(base, xoff=(k % 2) * p.pitch_mm / 2, yoff=k * step)
        track = affinity.rotate(track, p.angle_deg, origin=(0.0, 0.0))
        track = affinity.translate(track, xoff=cx, yoff=cy).intersection(inner)
        shapes.extend(g for g in getattr(track, "geoms", [track]) if isinstance(g, ShapelyPolygon) and not g.is_empty)
    r = fillet_radius(0.0, p.min_gap_mm)
    holes = open_holes(shapes, inset_mm=0.0, radius_mm=r, min_feature_mm=p.min_feature_mm)
    geoms = [ShapelyPolygon(h) for h in holes]
    holes = [holes[i] for i in separated(geoms, p.min_feature_mm)]
    if not holes:
        raise ValueError(f"no tread blocks fit on a {p.width_mm:g} x {p.height_mm:g} mm sheet; use a larger sheet or smaller pitch_mm")
    meta = {"tread": p.tread, "track_mm": p.track_mm, "pitch_mm": p.pitch_mm, "angle_deg": p.angle_deg}
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "tiretread", meta)
