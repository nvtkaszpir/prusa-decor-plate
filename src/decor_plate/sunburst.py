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

Styles (after the classic sunburst motif, https://njmonthly.com/articles/design-nj/the-sunburst-design-motif-is-no-flash-in-the-pan,
and the logarithmic spiral, https://en.wikipedia.org/wiki/Logarithmic_spiral):

* ``straight``: every spoke runs straight from the origin;
* ``starburst``: spokes fork outwards in tiers (``tiers``: the ray count halves towards the origin
  until its wedges open at the hub, so the hub stays small; each finer tier's spokes start at
  ``fork_radius``, where the white forks around them without pinching) and the outer rays
  alternate long and short: every other finest wedge turns black ``STAR_SHORT`` of the way
  from where it forks to the far corner;
* ``pinwheel``: tiered like ``starburst`` but every spoke is a logarithmic spiral crossing the
  radius at ``PINWHEEL_PITCH``, so the rays swirl clockwise; the wedges between neighbouring
  spirals are ``cos(PINWHEEL_PITCH)`` as wide as straight ones, so they open further out.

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
from dataclasses import dataclass, replace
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

PINWHEEL_PITCH = math.radians(40.0)
"""Angle between a ``pinwheel`` spoke and the radius it crosses."""

SPIRAL_STEP = 0.01
"""Angle swept between consecutive vertices of a spiral spoke, radians."""

STAR_SHORT = 0.35
"""Short ``starburst`` rays end this fraction of the way from where the finest wedges open to the far corner."""


@dataclass(frozen=True)
class SunburstParams:
    origin: Literal["center", "corners", "offset"] = "center"  # burst from the centre, all four corners (split along the diagonals) or off-centre
    style: Literal["straight", "starburst", "pinwheel"] = "straight"  # straight spokes; forking spokes with alternating long/short rays; forking logarithmic-spiral spokes
    rays: int = 72  # white rays per full turn of each burst (starburst/pinwheel: outermost tier; they halve towards the hub until it opens)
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


def _pitch(style: str) -> float:
    return PINWHEEL_PITCH if style == "pinwheel" else 0.0


def wedge_open(rays: int, p: SunburstParams) -> float:
    """``open_radius`` of ``rays`` spokes of ``p``'s style (spiral wedges are narrower by ``cos`` of the pitch)."""
    return open_radius(rays, p.spoke_mm, p.min_gap_mm) / math.cos(_pitch(p.style))


def fork_radius(rays: int, p: SunburstParams) -> float:
    """Where a finer tier of ``rays`` spokes starts: each half wedge fits ``min_gap`` plus a spoke, so the white forks around the new spoke's cap without pinching off."""
    return wedge_open(rays, replace(p, min_gap_mm=p.min_gap_mm + p.spoke_mm))


def tiers(p: SunburstParams) -> list[int]:
    """Ray counts from the hub outwards: ``rays`` alone for ``straight``, else halved until the hub opens."""
    counts = [p.rays]
    if p.style != "straight":
        while counts[0] % 2 == 0 and counts[0] >= 4 and wedge_open(counts[0], p) > p.hub_mm:
            counts.insert(0, counts[0] // 2)
    return counts


def _hub_disk(p: SunburstParams) -> float:
    return max(p.hub_mm, p.spoke_mm / 2)


def _validate(p: SunburstParams) -> None:
    if p.origin not in ("center", "corners", "offset"):
        raise ValueError(f"unknown origin {p.origin!r}; use center, corners or offset")
    if p.style not in ("straight", "starburst", "pinwheel"):
        raise ValueError(f"unknown style {p.style!r}; use straight, starburst or pinwheel")
    if p.spoke_mm < p.min_feature_mm:
        raise ValueError(
            f"spoke_mm {p.spoke_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use spoke_mm >= {p.min_feature_mm:g}"
        )
    if p.rays < 2:
        raise ValueError(f"rays {p.rays} cannot split a burst into wedges; use rays >= 2")
    if p.style == "starburst" and (p.rays % 2 or p.rays < 4):
        raise ValueError(f"rays {p.rays} cannot alternate long and short starburst rays; use an even rays >= 4")
    if p.hub_mm < 0:
        raise ValueError(f"hub_mm {p.hub_mm:g} is negative; use hub_mm >= 0")
    if p.rings < 0 or 0 < p.rings < p.spoke_mm + p.min_gap_mm:
        raise ValueError(
            f"rings {p.rings} mm leaves white bands below min_gap {p.min_gap_mm:g} mm between {p.spoke_mm:g} mm rings;"
            f" use rings = 0 or rings >= {math.ceil(p.spoke_mm + p.min_gap_mm)}"
        )
    reach = p.hub_mm + MAX_SOLID_MM
    base = tiers(p)[0]
    opens = wedge_open(base, p)
    if opens > reach:
        if p.style == "straight":
            ratio = min(1.0, (p.min_gap_mm + p.spoke_mm) / (2 * reach))
            fewer = f"rays <= {math.floor(math.pi / math.asin(ratio))}"
        else:
            fewer = "rays with more factors of 2"
        raise ValueError(
            f"{base} rays with {p.spoke_mm:g} mm spokes reach the min_gap {p.min_gap_mm:g} mm width only {opens:.1f} mm"
            f" from the origin, more than {MAX_SOLID_MM:g} mm beyond the hub; use hub_mm >= {math.ceil((opens - MAX_SOLID_MM) * 10) / 10:g}"
            f" or {fewer}"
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


def _spoke_lines(origin: Point, angles: np.ndarray, start: float, length: float, pitch: float, ref: float) -> np.ndarray:
    """Spoke centrelines from radius ``start`` to ``length``: straight, or log spirals ``theta = a + tan(pitch) ln(r / ref)``."""
    if pitch:
        count = math.ceil(math.tan(pitch) * math.log(length / start) / SPIRAL_STEP) + 1
        radii = start * (length / start) ** np.linspace(0.0, 1.0, count)
        theta = angles[:, None] + math.tan(pitch) * np.log(radii / ref)
    else:
        radii = np.array([start, length])
        theta = np.broadcast_to(angles[:, None], (len(angles), 2))
    ox, oy = origin
    return shapely.linestrings(np.stack([ox + radii * np.cos(theta), oy + radii * np.sin(theta)], axis=-1))


def _spokes(burst: Burst, p: SunburstParams, length: float) -> np.ndarray:
    """Buffered spokes of every tier: the innermost start at the origin, each finer tier's new ones at its ``fork_radius``."""
    pitch = _pitch(p.style)
    hub = _hub_disk(p)
    lines = []
    for level, n in enumerate(tiers(p)):
        start = (hub / 2 if pitch else 0.0) if level == 0 else fork_radius(n, p)
        if start < length:
            index = np.arange(n) if level == 0 else np.arange(1, n, 2)
            lines.append(_spoke_lines(burst.origin, burst.base + 2 * math.pi * index / n, start, length, pitch, hub))
    return shapely.buffer(np.concatenate(lines), p.spoke_mm / 2, quad_segs=QUAD_SEGS)


def _short_rays(burst: Burst, p: SunburstParams, length: float) -> BaseGeometry:
    """Black ends of every other outermost ``starburst`` wedge, ``STAR_SHORT`` of the way from where they open."""
    ox, oy = burst.origin
    opens = fork_radius(p.rays, p) if len(tiers(p)) > 1 else max(p.hub_mm, wedge_open(p.rays, p))
    short = opens + STAR_SHORT * (length - opens)
    angles = burst.base + 2 * math.pi * np.arange(p.rays + 1) / p.rays
    far = np.column_stack([ox + 2 * length * np.cos(angles), oy + 2 * length * np.sin(angles)])
    wedges = shapely.polygons([[(ox, oy), far[i], far[i + 1]] for i in range(1, p.rays, 2)])
    return shapely.union_all(wedges).difference(shapely.Point(ox, oy).buffer(short, quad_segs=RING_QUAD_SEGS))


def _strokes(burst: Burst, p: SunburstParams, length: float) -> BaseGeometry:
    """Hub disk, spokes, rings and (``starburst``) short-ray ends of one burst (unclipped)."""
    ox, oy = burst.origin
    parts = [shapely.Point(ox, oy).buffer(_hub_disk(p), quad_segs=RING_QUAD_SEGS)]
    parts.extend(_spokes(burst, p, length))
    if p.rings:
        radii = np.arange(p.hub_mm + p.rings, length + p.spoke_mm, p.rings)
        circles = shapely.buffer(shapely.points(np.broadcast_to((ox, oy), (len(radii), 2))), radii, quad_segs=RING_QUAD_SEGS)
        parts.extend(shapely.buffer(shapely.get_exterior_ring(circles), p.spoke_mm / 2, quad_segs=QUAD_SEGS))
    if p.style == "starburst":
        parts.append(_short_rays(burst, p, length))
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
    opens = wedge_open(tiers(p)[0], p)
    if not holes:
        raise ValueError(
            f"hub_mm {p.hub_mm:g} with {p.rays} rays (open {opens:.1f} mm from"
            f" the origin) leaves no white ray in the {x1 - x0:g} x {y1 - y0:g} mm inner area; use a smaller hub_mm or fewer rays"
        )

    meta: dict[str, object] = {
        "origin": p.origin,
        "style": p.style,
        "rays": p.rays,
        "spoke_mm": round(p.spoke_mm, 4),
        "hub_mm": round(p.hub_mm, 4),
        "rings": p.rings,
        "open_radius_mm": round(opens, 4),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "sunburst", meta)
