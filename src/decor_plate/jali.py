"""Jali: pierced stone screens of Mughal and Rajasthani architecture, as geometric lattices.

A jali is a stone slab carved through into a lattice of thin webs around openings. Typical
geometric screens (e.g. the side windows of the Sidi Saiyyed mosque, Ahmedabad, and the screens of
Fatehpur Sikri) repeat simple polygonal meshes, star-and-octagon grids, interlaced bands and stylised
flower openings; see https://en.wikipedia.org/wiki/Jali ,
https://en.wikipedia.org/wiki/Sidi_Saiyyed_Mosque and
https://www.metmuseum.org/art/collection/search/453262 (Mughal jali panels). Only generic geometric
lattices are drawn here, no copy of a specific screen.

Designs (all on a lattice of pitch ``cell_mm`` centred on the sheet):

* ``star_octagon`` - square grid with diagonals, each cell holding an eight-point star around an octagon;
* ``hexagonal`` - trihexagonal (kagome) mesh: hexagons ringed by triangles, the classic hexagonal star jali;
* ``lozenge`` - diamond mesh of two oblique line families with generously rounded openings;
* ``interlace`` - two diagonal families of double-railed bands woven over/under: at each crossing
  the band underneath keeps a stone bridge across its channel;
* ``mughal_flower`` - eight-petal flower openings on a square grid with four-point stars between them.

The webs (or, for flowers, the openings) are built directly; ``strokes_to_holes``/``open_holes``
then enforce the minimum gap and feature size. Webs form one connected network touching the frame,
so the black stays one region.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import shapely
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_box, open_holes, separated, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

Design = Literal["star_octagon", "hexagonal", "lozenge", "interlace", "mughal_flower"]

MIN_CELL_WEBS = 8.0
"""Smallest ``cell_mm`` as a multiple of ``web_mm`` (smaller cells leave no room for openings)."""

LOZENGE_ANGLE_DEG = 60.0
"""Angle of the lozenge line families from horizontal (tall diamonds)."""

LOZENGE_ROUNDING = 0.12
"""Opening corner radius of ``lozenge`` as a fraction of ``cell_mm``."""

BAND_FRACTION = 0.42
"""Interlace band width as a fraction of the band spacing."""


@dataclass(frozen=True)
class JaliParams:
    design: Design = "star_octagon"  # star_octagon | hexagonal | lozenge | interlace | mughal_flower
    cell_mm: float = 28.0  # lattice pitch of the screen
    web_mm: float = 2.2  # stone web width
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: JaliParams) -> None:
    if p.web_mm < p.min_feature_mm:
        raise ValueError(f"web_mm {p.web_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use web_mm >= {p.min_feature_mm:g}")
    if p.cell_mm < MIN_CELL_WEBS * p.web_mm:
        raise ValueError(f"cell_mm {p.cell_mm:g} leaves no room for openings between {p.web_mm:g} mm webs; use cell_mm >= {MIN_CELL_WEBS * p.web_mm:g}")


def _family(cx: float, cy: float, normal_deg: float, spacing: float, offset: float, reach: float) -> list[tuple[int, LineString]]:
    """Parallel lines ``n.(x - c) = (k + offset) * spacing`` covering a disc of radius ``reach`` around ``c``."""
    nx, ny = math.cos(math.radians(normal_deg)), math.sin(math.radians(normal_deg))
    n = math.ceil(reach / spacing) + 1
    lines = []
    for k in range(-n, n + 1):
        d = (k + offset) * spacing
        px, py = cx + nx * d, cy + ny * d
        lines.append((k, LineString([(px - ny * reach, py + nx * reach), (px + ny * reach, py - nx * reach)])))
    return lines


def _lattice(cx: float, cy: float, pitch: float, reach: float) -> list[tuple[float, float]]:
    n = math.ceil(reach / pitch) + 1
    return [(cx + i * pitch, cy + j * pitch) for i in range(-n, n + 1) for j in range(-n, n + 1)]


def _ring(cx: float, cy: float, radii: tuple[float, ...], count: int, start_deg: float) -> ShapelyPolygon:
    """Polygon with ``count`` vertices cycling through ``radii`` around ``(cx, cy)``."""
    pts = []
    for k in range(count):
        a = math.radians(start_deg) + 2 * math.pi * k / count
        r = radii[k % len(radii)]
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return ShapelyPolygon(pts)


def _star_octagon(p: JaliParams, cx: float, cy: float, reach: float) -> list[BaseGeometry]:
    c = p.cell_mm
    lines = [line for deg in (0, 90) for _, line in _family(cx, cy, deg, c, 0.5, reach)]
    # Diagonals through the cell edge midpoints tie each star to the grid.
    lines += [line for deg in (45, 135) for _, line in _family(cx, cy, deg, c / math.sqrt(2), 0.5, reach)]
    outer = 0.42 * c
    inner = outer * math.cos(math.pi / 4) / math.cos(math.pi / 8)
    octagon = 0.4 * outer
    for x, y in _lattice(cx, cy, c, reach):
        lines.append(_ring(x, y, (outer, inner), 16, 0.0).exterior)
        lines.append(_ring(x, y, (octagon,), 8, 22.5).exterior)
        # Spokes from the octagon corners to the star's inner corners hold the octagon ring.
        for k in range(8):
            a = math.radians(22.5 + 45 * k)
            lines.append(LineString([(x + octagon * math.cos(a), y + octagon * math.sin(a)), (x + inner * math.cos(a), y + inner * math.sin(a))]))
    return lines


def _hexagonal(p: JaliParams, cx: float, cy: float, reach: float) -> list[BaseGeometry]:
    # Offsets summing to 1/2 of the spacing keep the three families from meeting in one point: kagome.
    spacing = p.cell_mm * math.sqrt(3) / 2
    return [line for deg in (90, 210, 330) for _, line in _family(cx, cy, deg, spacing, 1 / 6, reach)]


def _lozenge(p: JaliParams, cx: float, cy: float, reach: float) -> list[BaseGeometry]:
    spacing = p.cell_mm * math.sin(math.radians(LOZENGE_ANGLE_DEG)) / 2
    normals = (90 + LOZENGE_ANGLE_DEG, 90 - LOZENGE_ANGLE_DEG)
    return [line for deg in normals for _, line in _family(cx, cy, deg, spacing, 0.0, reach)]


def _interlace(p: JaliParams, cx: float, cy: float, reach: float) -> BaseGeometry:
    spacing = p.cell_mm / math.sqrt(2)
    band = BAND_FRACTION * spacing
    channel = band - 2 * p.web_mm
    a_lines = _family(cx, cy, 45, spacing, 0.5, reach)
    b_lines = _family(cx, cy, 135, spacing, 0.5, reach)
    bands = shapely.union_all([line.buffer(band / 2, cap_style="flat") for _, line in a_lines + b_lines])
    # Where a band passes under, its channel stops one web short of the over band's edge.
    stop = band / 2 + p.web_mm
    channels = []
    for i, a in a_lines:
        under = [b.buffer(stop, cap_style="flat") for j, b in b_lines if (i + j) % 2]
        channels.append(a.buffer(channel / 2, cap_style="flat").difference(shapely.union_all(under)))
    for j, b in b_lines:
        under = [a.buffer(stop, cap_style="flat") for i, a in a_lines if (i + j) % 2 == 0]
        channels.append(b.buffer(channel / 2, cap_style="flat").difference(shapely.union_all(under)))
    return bands.difference(shapely.union_all(channels))


def _flower_holes(p: JaliParams, cx: float, cy: float, reach: float, radius: float) -> list[ShapelyPolygon]:
    c = p.cell_mm
    half = c / 2 - p.web_mm / 2
    petal_at = 0.3 * c
    petal_r = half - petal_at
    shapes: list[BaseGeometry] = []
    for x, y in _lattice(cx, cy, c, reach):
        petals = [Point(x + petal_at * math.cos(k * math.pi / 4), y + petal_at * math.sin(k * math.pi / 4)).buffer(petal_r) for k in range(8)]
        shapes.append(shapely.union_all([*petals, Point(x, y).buffer(petal_at)]))
        star_reach = c / 2 * math.sqrt(2) - petal_at - petal_r - p.web_mm
        shapes.append(_ring(x + c / 2, y + c / 2, (c / 2 - p.web_mm * 1.5, 0.35 * star_reach), 8, 0.0))
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = [s.intersection(inner) for s in shapes]
    holes = [ShapelyPolygon(h) for h in open_holes(clipped, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)]
    return [holes[i] for i in separated(holes, max(p.min_feature_mm, p.web_mm))]


def _holes(p: JaliParams) -> list[ShapelyPolygon]:
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    cx, cy = p.width_mm / 2, p.height_mm / 2
    reach = math.hypot(x1 - x0, y1 - y0) / 2 + p.cell_mm
    radius = fillet_radius(p.min_gap_mm / 2, p.min_gap_mm)
    if p.design == "mughal_flower":
        return _flower_holes(p, cx, cy, reach, radius)
    if p.design == "interlace":
        webs = _interlace(p, cx, cy, reach)
    else:
        build = {"star_octagon": _star_octagon, "hexagonal": _hexagonal, "lozenge": _lozenge}[p.design]
        webs = shapely.union_all([g.buffer(p.web_mm / 2, cap_style="flat", join_style="mitre") for g in build(p, cx, cy, reach)])
        if p.design == "lozenge":
            radius = max(radius, LOZENGE_ROUNDING * p.cell_mm)
    holes = strokes_to_holes(webs.intersection(inner), inner, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    return [ShapelyPolygon(h) for h in holes]


def generate(params: JaliParams) -> Pattern:
    """Build the jali screen of ``params.design``; raises ``ValueError`` if the rules cannot be met."""
    p = params
    _validate(p)
    holes = _holes(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    material = 1 - sum(h.area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"design {p.design!r} with cell_mm {p.cell_mm:g} and web_mm {p.web_mm:g} leaves {material:.0%} material"
            f" (allowed {low:.0%}-{high:.0%}); use a larger cell_mm or a different web_mm"
        )
    meta: dict[str, object] = {
        "design": p.design,
        "cell_mm": round(p.cell_mm, 4),
        "web_mm": round(p.web_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, [tuple(h.exterior.coords)[:-1] for h in holes], "jali", meta)
