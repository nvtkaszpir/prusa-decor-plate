"""Sunburst: white wedge rays fanning out from a solid black hub, separated by black spokes.

A burst has ``rays`` spokes evenly spaced around its origin (angular pitch ``2 pi / rays``);
each spoke is a ray from the origin buffered to a parallel-sided strip of ``spoke_mm``. The
white rays are the sectors between neighbouring spokes outside the hub disk, optionally cut
by concentric black rings every ``rings`` mm, all clipped to the inner rectangle.

Origins:

* ``center``: one burst from the centre of the inner rectangle;
* ``offset``: one burst from a point off-centre (``OFFSET`` of the inner rectangle);
* ``corners``: the diagonals split the inner rectangle into four triangles, each filled by the
  burst from the corner where it starts (clockwise, a pinwheel); a black spoke runs along
  each diagonal, so neighbouring bursts never touch.

Why the contest rules hold:

* feature width: every white region is a piece of its triangle (or the inner rectangle) outside
  the stroke network (hub, spokes, rings, diagonals), all at least ``spoke_mm`` wide, so white
  regions of the same burst and of neighbouring bursts are >= ``spoke_mm`` apart;
* gap width: regions are opened with a disk of radius >= ``min_gap / 2``; near the hub the
  wedges get narrower than ``min_gap`` and the opening drops their tips (the hub looks larger);
* connectivity: holes are disjoint, simply connected and inside the inner rectangle, so the
  material is one region together with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import QUAD_SEGS, fillet_radius, hole_pattern, inner_bounds, strokes_to_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Point = tuple[float, float]

OFFSET = (0.3, 0.35)
"""Burst origin of ``offset`` as fractions of the inner rectangle's width and height."""

MAX_SOLID_MM = 30.0
"""Rays must open (reach ``min_gap`` width) within this distance beyond the hub."""

RING_QUAD_SEGS = 4 * QUAD_SEGS
"""Segments per quarter circle of the ring centrelines (large radii need fine arcs)."""


@dataclass(frozen=True)
class SunburstParams:
    origin: Literal["center", "corners", "offset"] = "center"  # burst from the centre, all four corners (split along the diagonals) or off-centre
    rays: int = 72  # white rays per full turn of each burst
    spoke_mm: float = 2.0  # black spoke width (constant, parallel-sided); also the ring and diagonal width
    hub_mm: float = 12.0  # solid black hub radius around each origin
    rings: int = 0  # concentric black rings crossing the rays every N mm (0 = none)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class Burst:
    region: ShapelyPolygon  # area this burst fills
    origin: Point
    base: float  # angle of the first spoke, radians (y down)


def open_radius(rays: int, spoke_mm: float, min_gap_mm: float) -> float:
    """Distance from the origin where a wedge between two spokes first fits a ``min_gap`` disk."""
    return (min_gap_mm + spoke_mm) / (2 * math.sin(math.pi / rays))


def _validate(p: SunburstParams) -> None:
    if p.origin not in ("center", "corners", "offset"):
        raise ValueError(f"unknown origin {p.origin!r}; use center, corners or offset")
    if p.spoke_mm < p.min_feature_mm:
        raise ValueError(
            f"spoke_mm {p.spoke_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use spoke_mm >= {p.min_feature_mm:g}"
        )
    if p.rays < 2:
        raise ValueError(f"rays {p.rays} cannot split a burst into wedges; use rays >= 2")
    if p.hub_mm < 0:
        raise ValueError(f"hub_mm {p.hub_mm:g} is negative; use hub_mm >= 0")
    if p.rings < 0 or 0 < p.rings < p.spoke_mm + p.min_gap_mm:
        raise ValueError(
            f"rings {p.rings} mm leaves white bands below min_gap {p.min_gap_mm:g} mm between {p.spoke_mm:g} mm rings;"
            f" use rings = 0 or rings >= {math.ceil(p.spoke_mm + p.min_gap_mm)}"
        )
    reach = p.hub_mm + MAX_SOLID_MM
    opens = open_radius(p.rays, p.spoke_mm, p.min_gap_mm)
    if opens > reach:
        ratio = min(1.0, (p.min_gap_mm + p.spoke_mm) / (2 * reach))
        max_rays = math.floor(math.pi / math.asin(ratio))
        raise ValueError(
            f"{p.rays} rays with {p.spoke_mm:g} mm spokes reach the min_gap {p.min_gap_mm:g} mm width only {opens:.1f} mm"
            f" from the origin, more than {MAX_SOLID_MM:g} mm beyond the hub; use hub_mm >= {math.ceil((opens - MAX_SOLID_MM) * 10) / 10:g}"
            f" or rays <= {max_rays}"
        )


def _bursts(origin: str, bounds: tuple[float, float, float, float]) -> list[Burst]:
    x0, y0, x1, y1 = bounds
    if origin == "corners":
        centre = ((x0 + x1) / 2, (y0 + y1) / 2)
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        return [
            Burst(ShapelyPolygon([a, b, centre]), a, math.atan2(b[1] - a[1], b[0] - a[0]))
            for a, b in zip(corners, corners[1:] + corners[:1], strict=True)
        ]
    fx, fy = (0.5, 0.5) if origin == "center" else OFFSET
    return [Burst(shapely.box(*bounds), (x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)), 0.0)]


def _strokes(burst: Burst, p: SunburstParams, length: float) -> BaseGeometry:
    """Hub disk, spokes and rings of one burst (unclipped)."""
    ox, oy = burst.origin
    angles = burst.base + 2 * math.pi * np.arange(p.rays) / p.rays
    ends = np.column_stack([ox + length * np.cos(angles), oy + length * np.sin(angles)])
    segments = np.stack([np.broadcast_to((ox, oy), ends.shape), ends], axis=1)
    parts = [shapely.Point(ox, oy).buffer(max(p.hub_mm, p.spoke_mm / 2), quad_segs=RING_QUAD_SEGS)]
    parts.extend(shapely.buffer(shapely.linestrings(segments), p.spoke_mm / 2, quad_segs=QUAD_SEGS))
    if p.rings:
        radii = np.arange(p.hub_mm + p.rings, length + p.spoke_mm, p.rings)
        circles = shapely.buffer(shapely.points(np.broadcast_to((ox, oy), (len(radii), 2))), radii, quad_segs=RING_QUAD_SEGS)
        parts.extend(shapely.buffer(shapely.get_exterior_ring(circles), p.spoke_mm / 2, quad_segs=QUAD_SEGS))
    return shapely.union_all(parts)


def _diagonals(bounds: tuple[float, float, float, float], spoke_mm: float) -> BaseGeometry:
    x0, y0, x1, y1 = bounds
    lines = shapely.multilinestrings([[(x0, y0), (x1, y1)], [(x1, y0), (x0, y1)]])
    return lines.buffer(spoke_mm / 2, cap_style="flat", quad_segs=QUAD_SEGS)


def generate(params: SunburstParams) -> Pattern:
    """Build the sunburst pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = bounds
    radius = fillet_radius(0.0, p.min_gap_mm)
    diagonals = _diagonals(bounds, p.spoke_mm) if p.origin == "corners" else None

    holes: list[Polygon] = []
    for burst in _bursts(p.origin, bounds):
        ox, oy = burst.origin
        length = max(math.hypot(x - ox, y - oy) for x in (x0, x1) for y in (y0, y1)) + p.spoke_mm
        strokes = _strokes(burst, p, length)
        if diagonals is not None:
            strokes = strokes.union(diagonals)
        holes.extend(strokes_to_holes(strokes, burst.region, radius_mm=radius, min_feature_mm=p.min_feature_mm))
    if not holes:
        raise ValueError(
            f"hub_mm {p.hub_mm:g} with {p.rays} rays (open {open_radius(p.rays, p.spoke_mm, p.min_gap_mm):.1f} mm from"
            f" the origin) leaves no white ray in the {x1 - x0:g} x {y1 - y0:g} mm inner area; use a smaller hub_mm or fewer rays"
        )

    meta: dict[str, object] = {
        "origin": p.origin,
        "rays": p.rays,
        "spoke_mm": round(p.spoke_mm, 4),
        "hub_mm": round(p.hub_mm, 4),
        "rings": p.rings,
        "open_radius_mm": round(open_radius(p.rays, p.spoke_mm, p.min_gap_mm), 4),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "sunburst", meta)
