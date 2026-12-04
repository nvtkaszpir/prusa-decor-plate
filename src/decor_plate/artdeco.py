"""Art Deco ornaments: fans, sunrises, ziggurats, chevrons and arch windows as a black line network.

Every motif is a network of black lines ``line_mm`` wide drawn on a lattice of tiles ``unit_mm`` wide,
symmetric about the sheet centre; the white regions between the lines become the holes
(``geometry.strokes_to_holes``). The motifs follow the core Art Deco vocabulary, "sunbursts, fans,
chevrons and zigzags, stepped ziggurat profiles" (https://flarestudio.uk/blogs/journal/art-deco-motifs-glossary;
Bombay Deco's stepped profiles, sunburst rays and chevrons,
https://www.artdecomumbai.com/research/deco-dekho-bombay-deco-and-its-element):

* ``fans``: the folding fan / geometric shell, "a fan of straight ribs with a scalloped edge". Circles of
  radius ``unit / 2`` overlap in offset rows like scales (rows ``unit / 2`` apart, each row in front of
  the one above); every visible scallop holds ``FAN_RIBS`` ribs radiating from its bottom cusp (the fan's
  pivot) and one concentric arc that sets off a scalloped border band;
* ``sunrise``: the half sun "rising off a base line". Tiles ``unit`` x ``SUN_HEIGHT * unit`` in brick rows,
  each with a white half-disk sun on the middle of its base, a corona ring split by ``SUN_RAYS`` rays
  every 30 degrees and twice as many rays fanning out from the corona to the tile edges;
* ``stepped``: ziggurats, "an outline that steps in, layer by layer, to a flat top". Rows ``unit`` high
  of alternately upright and inverted stepped pyramids ``unit`` apart (``STEPS`` levels, risers as high
  as the treads are wide) tile each row, the rows shifted by ``unit`` so every upright pyramid stands on
  an inverted one (a stepped diamond). Every pyramid holds its outline offset inwards by
  ``STEP_PITCH * unit`` as long as the white core inside can still hold the minimum gap; a black bridge
  on its axis, from the base to the innermost outline, cuts the closed white stepped bands open;
* ``chevrons``: columns ``unit`` wide of stacked, nested V chevrons (the "Zigzag Moderne" frieze), the
  columns separated by black lines and shifted by half a chevron pitch against their neighbours; every
  ``CHEVRON_GROUP``-th band is black, grouping the chevrons in nests;
* ``arches``: equilateral pointed (gothic) arch windows ``unit`` wide in a grid: an outer arch band, an
  inner window split by two mullions and a transom at the springing line, and a sunray fanlight
  (half-disk hub and rays) in the arch head; the spandrels between the heads are holes too.

Why the contest rules hold: every white region lies between black lines ``line_mm`` (>= min feature)
wide, buffered with round joins so sharp line corners leave no thin black spikes, and
``strokes_to_holes`` opens each region with a disk of radius >= ``min_gap / 2`` (dropping slivers such
as the rib tips near a fan's pivot) and keeps the pieces one region splits into
``min_feature`` apart. The holes are disjoint and simply connected inside the solid inner rectangle,
so the material is one region with the frame. ``generate`` raises if the narrowest designed white band
of the motif cannot hold the minimum gap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import (
    QUAD_SEGS,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    strokes_to_holes,
)
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

Motif = Literal["fans", "sunrise", "stepped", "chevrons", "arches"]

ARC_QUAD_SEGS = 32
"""Segments per quarter circle for circles and arcs."""

BAND_MARGIN_MM = 0.1
"""Extra white width the narrowest designed band needs beyond the minimum gap."""

FAN_RIBS = 7
"""Ribs radiating from each fan's pivot."""

FAN_SPREAD_DEG = 64.0
"""Angle of the outermost ribs from the fan's vertical axis."""

FAN_BAND = 0.3
"""Width of a fan's scalloped border band, as a fraction of the fan radius."""

SUN_HEIGHT = 0.6
"""Tile height of ``sunrise`` as a fraction of its width."""

SUN_RADIUS = 0.25
"""Radius of the white half sun as a fraction of the tile width."""

SUN_CORONA = 0.16
"""Width of the corona ring around the sun as a fraction of the tile width."""

SUN_RAYS = 6
"""Sectors of the corona ring; twice as many fan out from the corona to the tile edges."""

STEPS = 4
"""Treads on each side of a ziggurat; the risers are as high as the treads are wide."""

STEP_PITCH = 1 / 6
"""Spacing of the nested ziggurat outlines as a fraction of the unit."""

CHEVRON_PITCH = 1 / 6
"""Vertical pitch of the chevron lines as a fraction of the column width."""

CHEVRON_SLOPE = 0.7
"""Rise of a chevron arm per unit run."""

CHEVRON_GROUP = 4
"""Every this-many-th chevron band is black."""

ARCH_BODY = 0.8
"""Height of an arch window's straight jambs as a fraction of its width."""

ARCH_BAND = 0.15
"""Width of the outer arch band as a fraction of the window width."""

ARCH_HUB = 0.25
"""Radius of the fanlight hub as a fraction of the inner window width."""

ARCH_RAYS = 6
"""Sectors of the fanlight in the arch head."""


@dataclass(frozen=True)
class ArtdecoParams:
    motif: Motif = "fans"  # fans | sunrise | stepped | chevrons | arches
    unit_mm: float = 30.0  # motif size: fan diameter, sunrise tile / chevron column / arch window width, ziggurat height
    line_mm: float = 1.8  # width of the black lines
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _bands(motif: Motif) -> tuple[tuple[float, float], ...]:
    """Narrow designed white bands as ``(unit fraction, line count)``: the band is ``fraction * unit - count * line``."""
    match motif:
        case "fans":
            return ((FAN_BAND / 2, 1.0),)
        case "sunrise":
            return ((SUN_CORONA, 1.0),)
        case "stepped":
            return ((STEP_PITCH, 1.0),)
        case "chevrons":
            return ((CHEVRON_PITCH / math.hypot(1.0, CHEVRON_SLOPE), 1.0),)
        case "arches":
            return ((ARCH_BAND, 1.0), ((1 - 2 * ARCH_BAND) / 3, 1.0))


def _validate(p: ArtdecoParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    need = 2 * fillet_radius(0.0, p.min_gap_mm) + BAND_MARGIN_MM
    required = max((need + count * p.line_mm) / fraction for fraction, count in _bands(p.motif))
    if p.unit_mm < required:
        raise ValueError(
            f"unit_mm {p.unit_mm:g} is too small for motif {p.motif!r} with {p.line_mm:g} mm lines: its narrowest"
            f" white band would be under min_gap {p.min_gap_mm:g} mm; use unit_mm >= {math.ceil(required * 10) / 10:g}"
        )


def _steps(centre: float, pitch: float, lo: float, hi: float) -> range:
    """Lattice indices ``k`` whose positions ``centre + k * pitch`` cover ``[lo, hi]`` with one spare on each side."""
    return range(math.floor((lo - centre) / pitch) - 1, math.ceil((hi - centre) / pitch) + 2)


def _arc(cx: float, cy: float, r: float, start: float, stop: float) -> np.ndarray:
    """Points on the circle around ``(cx, cy)`` from angle ``start`` to ``stop`` (radians, y down)."""
    n = max(2, math.ceil(abs(stop - start) / (math.pi / 2) * ARC_QUAD_SEGS) + 1)
    a = np.linspace(start, stop, n)
    return np.column_stack((cx + r * np.cos(a), cy + r * np.sin(a)))


def _ray(x: float, y: float, angle: float, r0: float, r1: float) -> LineString:
    c, s = math.cos(angle), math.sin(angle)
    return LineString([(x + r0 * c, y + r0 * s), (x + r1 * c, y + r1 * s)])


def _fans(p: ArtdecoParams, x0: float, y0: float, x1: float, y1: float) -> list[BaseGeometry]:
    r = p.unit_mm / 2
    cx, cy = p.width_mm / 2, p.height_mm / 2
    lines: list[BaseGeometry] = []
    spread = math.radians(FAN_SPREAD_DEG)
    for j in _steps(cy, r, y0, y1):
        shift = r if j % 2 else 0.0
        for i in _steps(cx + shift, 2 * r, x0, x1):
            x, y = cx + shift + 2 * r * i, cy + r * j
            disk = Point(x, y).buffer(r, quad_segs=ARC_QUAD_SEGS)
            front = [Point(x + dx, y + dy).buffer(r, quad_segs=ARC_QUAD_SEGS) for dx, dy in ((-r, r), (r, r), (0, 2 * r))]
            cell = disk.difference(shapely.union_all(front))
            lines.append(cell.boundary)
            border = Point(x, y).buffer(r * (1 - FAN_BAND), quad_segs=ARC_QUAD_SEGS).exterior
            lines.append(border.intersection(cell))
            for phi in np.linspace(-spread, spread, FAN_RIBS):
                lines.append(_ray(x, y + r, -math.pi / 2 + phi, 0.0, 2 * r).intersection(cell))
    return lines


def _sunrise(p: ArtdecoParams, x0: float, y0: float, x1: float, y1: float) -> list[BaseGeometry]:
    u, h = p.unit_mm, SUN_HEIGHT * p.unit_mm
    cx, cy = p.width_mm / 2, p.height_mm / 2
    rs, rc = SUN_RADIUS * u, (SUN_RADIUS + SUN_CORONA) * u
    reach = math.hypot(u / 2, h)
    lines: list[BaseGeometry] = []
    for j in _steps(cy, h, y0, y1):
        base = cy + h * j
        lines.append(LineString([(x0, base), (x1, base)]))
        shift = u / 2 if j % 2 else 0.0
        for i in _steps(cx + shift, u, x0, x1):
            x = cx + shift + u * i
            tile = shapely.box(x - u / 2, base - h, x + u / 2, base)
            lines.append(LineString([(x - u / 2, base - h), (x - u / 2, base)]))
            lines.append(LineString(_arc(x, base, rs, math.pi, 2 * math.pi)))
            lines.append(LineString(_arc(x, base, rc, math.pi, 2 * math.pi)))
            for k in range(1, 2 * SUN_RAYS):
                start = rs if k % 2 == 0 else rc
                lines.append(_ray(x, base, math.pi + k * math.pi / (2 * SUN_RAYS), start, reach).intersection(tile))
    return lines


def _ziggurat(x: float, base: float, u: float, up: bool) -> ShapelyPolygon:
    """Stepped pyramid ``u`` high on ``base`` at ``x``, apex towards smaller y if ``up``.

    Level ``i`` is ``2 * u * (STEPS - i - 0.5) / STEPS`` wide, so upright and inverted pyramids ``u``
    apart tile a row ``u`` high.
    """
    rise = (-u if up else u) / STEPS
    left = []
    for i in range(STEPS):
        half = u * (STEPS - i - 0.5) / STEPS
        left += [(x - half, base + i * rise), (x - half, base + (i + 1) * rise)]
    right = [(2 * x - px, py) for px, py in reversed(left)]
    return ShapelyPolygon(left + right)


def _stepped(p: ArtdecoParams, x0: float, y0: float, x1: float, y1: float) -> list[BaseGeometry]:
    u, pitch = p.unit_mm, STEP_PITCH * p.unit_mm
    core = (p.line_mm + p.min_gap_mm) / 2
    cx, cy = p.width_mm / 2, p.height_mm / 2
    lines: list[BaseGeometry] = []
    for j in _steps(cy + u / 2, u, y0, y1):
        bottom = cy + u / 2 + u * j
        shift = u if j % 2 else 0.0
        for i in _steps(cx + shift, u, x0, x1):
            x, up = cx + shift + u * i, i % 2 == 0
            base = bottom if up else bottom - u
            rings = [_ziggurat(x, base, u, up)]
            # Keep nesting while the white core inside the newest outline can still hold the minimum gap.
            while not (ring := rings[-1].buffer(-pitch, join_style="mitre")).buffer(-core).is_empty:
                rings.append(ring)
            lines.extend(ring.exterior for ring in rings)
            inner = rings[-1].bounds
            lines.append(LineString([(x, base), (x, inner[3] if up else inner[1])]))
    return lines


def _chevrons(p: ArtdecoParams, x0: float, y0: float, x1: float, y1: float) -> list[BaseGeometry]:
    u = p.unit_mm
    pitch, depth = CHEVRON_PITCH * u, CHEVRON_SLOPE * u / 2
    cx, cy = p.width_mm / 2, p.height_mm / 2
    lines: list[BaseGeometry] = []
    for i in _steps(cx, u, x0, x1):
        x = cx + u * i
        lines.append(LineString([(x - u / 2, y0), (x - u / 2, y1)]))
        offset = pitch / 2 if i % 2 else 0.0
        for k in _steps(cy + offset, pitch, y0, y1 + depth):
            y = cy + offset + pitch * k
            vee = LineString([(x - u / 2, y - depth), (x, y), (x + u / 2, y - depth)])
            if k % CHEVRON_GROUP == 0:
                lines.append(ShapelyPolygon([*vee.coords, (x + u / 2, y - depth + pitch), (x, y + pitch), (x - u / 2, y - depth + pitch)]))
            else:
                lines.append(vee)
    return lines


def _pointed_arch(x: float, sill: float, spring: float, half: float, inset: float) -> ShapelyPolygon:
    """Equilateral pointed arch window ``2 * half`` wide, inset by ``inset`` everywhere but the sill."""
    r = 2 * half - inset
    apex = math.asin(half / r)
    # Left arc is centred on the right springing point, right arc on the left one; they meet at x.
    left = _arc(x + half, spring, r, math.pi, 1.5 * math.pi - apex)
    right = _arc(x - half, spring, r, 1.5 * math.pi + apex, 2 * math.pi)
    return ShapelyPolygon([(x - half + inset, sill), *left, *right, (x + half - inset, sill)])


def _arches(p: ArtdecoParams, x0: float, y0: float, x1: float, y1: float) -> list[BaseGeometry]:
    u, half = p.unit_mm, p.unit_mm / 2
    band = ARCH_BAND * u
    body = ARCH_BODY * u
    h = body + math.sqrt(3) * half
    cx, cy = p.width_mm / 2, p.height_mm / 2
    lines: list[BaseGeometry] = []
    for j in _steps(cy, h, y0, y1):
        sill = cy + h * j
        spring = sill - body
        lines.append(LineString([(x0, sill), (x1, sill)]))
        for i in _steps(cx, u, x0, x1):
            x = cx + u * i
            window = _pointed_arch(x, sill, spring, half, band)
            lines.append(_pointed_arch(x, sill, spring, half, 0.0).boundary)
            lines.append(window.boundary)
            inner = half - band
            lines.append(LineString([(x - inner, spring), (x + inner, spring)]))
            for m in (-1, 1):
                lines.append(LineString([(x + m * inner / 3, spring), (x + m * inner / 3, sill)]))
            hub = ARCH_HUB * 2 * inner
            lines.append(LineString(_arc(x, spring, hub, math.pi, 2 * math.pi)))
            for k in range(1, ARCH_RAYS):
                lines.append(_ray(x, spring, math.pi + k * math.pi / ARCH_RAYS, hub, h).intersection(window))
    return lines


_MOTIFS = {"fans": _fans, "sunrise": _sunrise, "stepped": _stepped, "chevrons": _chevrons, "arches": _arches}


def generate(params: ArtdecoParams) -> Pattern:
    """Build the Art Deco pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    lines = _MOTIFS[p.motif](p, *inner_bounds(p.width_mm, p.height_mm, p.frame_mm))
    strokes = shapely.union_all(shapely.buffer(np.array(lines, dtype=object), p.line_mm / 2, quad_segs=QUAD_SEGS))
    holes = strokes_to_holes(strokes, inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "motif": p.motif,
        "unit_mm": round(p.unit_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "artdeco", meta)
