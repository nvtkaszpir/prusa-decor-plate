"""Cosmatesque pavements: medieval Roman opus sectile panels cut as white pieces in black lead lines.

The Cosmati workshops (12th-13th century Rome) paved churches with geometric panels of cut marble,
porphyry and serpentine: roundels joined by guilloche bands, quincunxes, Sierpinski-like triangle
fields and hexagon/star fields. Sources: https://en.wikipedia.org/wiki/Cosmatesque; the Wikimedia
Commons category https://commons.wikimedia.org/wiki/Category:Geometrical_mosaics and its relatives
https://commons.wikimedia.org/wiki/Category:Opus_sectile, e.g. the Sierpinski triangles of Santa
Maria in Trastevere (https://commons.wikimedia.org/wiki/File:Triangolo_Cosma-sierpinskiano.jpg),
Santa Prassede (https://commons.wikimedia.org/wiki/File:Mosaico_Cosmatesco.jpg) and Monreale
(https://commons.wikimedia.org/wiki/File:Cosmatesque_floor,_Louis_chapel_-_Cathedral_of_Monreale_-_Italy_2015.JPG);
the Bridges Archive (https://archive.bridgesmathart.org/) papers by T. de Piro, "Cosmati Pavements:
The Art of Geometry", Bridges 2008 (https://archive.bridgesmathart.org/2008/bridges2008-369.pdf) and
S. Pomerantz, "Cosmatesque Mosaic and Conformal Mapping", Bridges 2023
(https://archive.bridgesmathart.org/2023/bridges2023-529.pdf). Everything here is constructed from
these geometric descriptions.

Each ``panel`` is built as an exact partition of the plane into stone pieces; every piece is either
*cut* (a white hole) or *solid* (porphyry, left black). Cut pieces are inset by half of ``line_mm``
(``geometry.cells_to_holes``), so neighbouring stones are always separated by a black joint:

* ``sierpinski_bands``: horizontal bands of alternating up/down triangles, each a Sierpinski
  triangle of depth 3 or 2 (depths swap from band to band; depth 2 only when the smallest depth-3
  triangles would not leave a ``min_gap`` hole). Removed middle triangles stay black. The bands are
  separated by black strips carrying a row of white lozenges;
* ``quincunx_grid``: square tiles framed by white border bands; in each tile a large roundel and
  four smaller ones on its diagonals are linked: each small band loops through the large roundel,
  passing *under* its band, so the small band is interrupted by black joints on both sides of the
  large one, which is split into four arcs by joints on the axes. The large roundel holds a rosette
  of sectors around a white disc, the small ones a porphyry disc, the spandrels a checkerboard of
  lozenges. The joints across the bands keep every porphyry disc attached (no black islands);
* ``hexagon_star``: the opus sectile tiling of six-pointed stars and hexagons (all edges equal):
  each star is a black hexagon around a white one turned by 30 degrees, with six white point
  triangles; each hexagon between the stars is a white wheel (a small hexagon and six trapezoids);
* ``triangle_field``: rows of equilateral triangles with row-alternating subdivisions: midpoint
  triangles with a black centre and centroid fans in one row, nested triangles with trapezoid rings
  and ninefold grids (black opposite triangles) in the next;
* ``guilloche_roundels``: horizontal chains of interlaced roundels; each ring passes over its right
  neighbour at the top crossing and under it at the bottom one, its white band is cut there by black
  joints. The eye inside each ring is black around a white disc, the lens where two rings overlap is
  white, the spandrels are black and the chains are separated by sawtooth strips.

The lattice is anchored so that the sheet centre lies between motifs, never on one; the motif pitch
must repeat across the shorter inner side (rule 4.4: a covering pattern, no single centred
illustration). Cut pieces that wrap a black piece (an annulus) are split by a straight black joint
through the enclosed piece, so every hole is simply connected and the material stays one region.

Why the contest rules hold: holes are disjoint, simply connected, at least ``line_mm`` >= min feature
apart and opened with a disk of radius >= min_gap / 2 (``geometry.open_holes``); the designed white
widths are checked against ``unit_mm`` before building, and ``generate`` raises ``ValueError`` with a
suggestion otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import shapely
from shapely import box
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import split

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

Panel = Literal["sierpinski_bands", "quincunx_grid", "hexagon_star", "triangle_field", "guilloche_roundels"]
Bounds = tuple[float, float, float, float]
Piece = tuple[BaseGeometry, bool]
"""A stone and whether it is cut (white); solid stones stay black."""

SQRT3 = math.sqrt(3)
CIRCLE_QUAD_SEGS = 32
"""Segments per quarter circle of the roundels."""

HOLE_MARGIN_MM = 0.1
"""Extra designed white width beyond joint and opening so the critical pieces keep a visible hole."""

MIN_AREA_MM2 = 1e-6
"""Partition slivers below this area (floating-point noise) are dropped."""

PRECISION_MM = 1e-6
"""Pieces are snapped to this grid: overlays leave zero-width spikes that break the mitred inset buffer."""

# Sierpinski bands, per unit: triangle side, lozenge strip height.
SIERPINSKI_SIDE = 1.5
STRIP = 0.25
# Quincunx, per tile side P = 2 unit: border band, roundel band, large and small outer radii,
# overlap of linked roundels in band widths, central disc radius, lozenge diagonal.
QUINCUNX_TILE = 2.0
QUINCUNX_BORDER = 0.08
QUINCUNX_BAND = 0.075
QUINCUNX_BIG = 0.27
QUINCUNX_SMALL = 0.15
QUINCUNX_OVERLAP = 2.3
QUINCUNX_DISC = 0.07
QUINCUNX_LOZENGE = 0.125
# Hexagon/star: triangle edge per unit, inner hexagon side per edge.
HEX_EDGE = 1 / 3
HEX_INNER = 0.5
# Triangle field: nested triangle scale.
NESTED = 0.45
# Guilloche roundels, per unit: outer radius, band width, overlap in band widths, eye disc radius,
# sawtooth strip height.
RING_RADIUS = 0.55
RING_BAND = 0.15
RING_OVERLAP = 3.0
EYE_DISC = 0.08
SAWTOOTH = 0.2

CRITICAL: dict[str, float] = {
    "sierpinski_bands": STRIP / math.sqrt(2),  # lozenge in-diameter (depth-2 triangles are wider)
    "quincunx_grid": QUINCUNX_TILE * QUINCUNX_BAND,
    "hexagon_star": HEX_EDGE * (1 - HEX_INNER) * SQRT3 / 2,  # width of the wheel trapezoids
    "triangle_field": (1 - NESTED) / (2 * SQRT3),  # trapezoid ring width
    "guilloche_roundels": RING_BAND,
}
"""Narrowest designed white width per unit (before the joint inset): sets the smallest ``unit_mm``."""

PITCH: dict[str, float] = {
    "sierpinski_bands": max(SIERPINSKI_SIDE, SIERPINSKI_SIDE * SQRT3 / 2 + STRIP),
    "quincunx_grid": QUINCUNX_TILE,
    "hexagon_star": 2 * SQRT3 * HEX_EDGE,
    "triangle_field": 1.0,
    "guilloche_roundels": 2 * RING_RADIUS + SAWTOOTH,
}
"""Largest distance between neighbouring motif copies per unit: must fit the shorter inner side."""


@dataclass(frozen=True)
class CosmatiParams:
    unit_mm: float = 40.0  # motif scale: Sierpinski triangle side / 1.5, quincunx tile / 2, triangle side
    line_mm: float = 1.8  # width of the black joints between neighbouring stones
    panel: Panel = "quincunx_grid"  # sierpinski_bands | quincunx_grid | hexagon_star | triangle_field | guilloche_roundels
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _span(lo: float, hi: float, origin: float, pitch: float) -> range:
    """Indices ``k`` whose copies at ``origin + k * pitch`` may reach ``[lo, hi]`` (one spare each side)."""
    return range(math.floor((lo - origin) / pitch) - 1, math.ceil((hi - origin) / pitch) + 2)


def _disc(x: float, y: float, r: float) -> BaseGeometry:
    return Point(x, y).buffer(r, quad_segs=CIRCLE_QUAD_SEGS)


def _regular(x: float, y: float, r: float, n: int, phase_deg: float) -> ShapelyPolygon:
    """Regular ``n``-gon of circumradius ``r`` with a vertex at ``phase_deg``."""
    return ShapelyPolygon(
        [(x + r * math.cos(math.radians(phase_deg + 360 * k / n)), y + r * math.sin(math.radians(phase_deg + 360 * k / n)))
         for k in range(n)]
    )


def _wedge(x: float, y: float, r: float, a0_deg: float, a1_deg: float) -> ShapelyPolygon:
    """Polygonal sector reaching beyond radius ``r`` (to be clipped by a disc) between two angles."""
    reach = r / math.cos(math.radians((a1_deg - a0_deg) / 4)) + 1e-9
    angles = [a0_deg + (a1_deg - a0_deg) * k / 2 for k in range(3)]
    return ShapelyPolygon([(x, y), *((x + reach * math.cos(math.radians(a)), y + reach * math.sin(math.radians(a))) for a in angles)])


def _sierpinski(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], depth: int) -> list[Piece]:
    """Sierpinski triangle ``abc`` of ``depth``: the kept corner triangles are cut, removed middles solid."""
    if depth == 0:
        return [(ShapelyPolygon([a, b, c]), True)]
    ab, bc, ca = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), ((b[0] + c[0]) / 2, (b[1] + c[1]) / 2), ((c[0] + a[0]) / 2, (c[1] + a[1]) / 2)
    return [
        (ShapelyPolygon([ab, bc, ca]), False),
        *_sierpinski(a, ab, ca, depth - 1),
        *_sierpinski(ab, b, bc, depth - 1),
        *_sierpinski(ca, bc, c, depth - 1),
    ]


def _sierpinski_bands(u: float, centre: tuple[float, float], bounds: Bounds, deep: bool) -> list[Piece]:
    """Triangle bands with a lozenge strip centred on the sheet centre between them."""
    cx, cy = centre
    x0, y0, x1, y1 = bounds
    s, b = SIERPINSKI_SIDE * u, STRIP * u
    h = s * SQRT3 / 2
    pitch = h + b
    lozenges: list[Piece] = []
    strips: list[Piece] = []
    triangles: list[Piece] = []
    for j in _span(y0, y1, cy, pitch):
        sy = cy + j * pitch  # strip centre line
        for k in _span(x0, x1, cx, b):
            mx = cx + (k + 0.5) * b
            lozenges.append((ShapelyPolygon([(mx - b / 2, sy), (mx, sy - b / 2), (mx + b / 2, sy), (mx, sy + b / 2)]), True))
        strips.append((box(x0 - s, sy - b / 2, x1 + s, sy + b / 2), False))
        top, bottom = sy + b / 2, sy + b / 2 + h
        offset = (j % 2) * s / 2
        up_depth, down_depth = (3, 2) if j % 2 == 0 else (2, 3)
        if not deep:
            up_depth = down_depth = 2
        for k in _span(x0, x1, cx + offset, s):
            left = cx + offset + k * s
            triangles += _sierpinski((left, bottom), (left + s, bottom), (left + s / 2, top), up_depth)
            triangles += _sierpinski((left + s / 2, top), (left + 1.5 * s, top), (left + s, bottom), down_depth)
    return lozenges + strips + triangles


def _crossings(a: BaseGeometry, b: BaseGeometry) -> list[ShapelyPolygon]:
    inter = a.intersection(b)
    return [g for g in getattr(inter, "geoms", [inter]) if isinstance(g, ShapelyPolygon) and g.area > MIN_AREA_MM2]


def _quincunx(u: float, centre: tuple[float, float], bounds: Bounds) -> list[Piece]:
    """Bordered square tiles (a tile corner on the sheet centre) each holding one linked quincunx."""
    cx, cy = centre
    x0, y0, x1, y1 = bounds
    p = QUINCUNX_TILE * u
    wb, w = QUINCUNX_BORDER * p, QUINCUNX_BAND * p
    rb, rs = QUINCUNX_BIG * p, QUINCUNX_SMALL * p
    reach = (rb + rs - QUINCUNX_OVERLAP * w) / math.sqrt(2)  # small roundel offset along each axis
    borders: list[Piece] = []
    bands: list[Piece] = []
    insides: list[Piece] = []
    rows, cols = _span(y0, y1, cy, p), _span(x0, x1, cx, p)
    for j in rows:
        for i in cols:
            gx, gy = cx + i * p, cy + j * p
            borders.append((box(gx - wb / 2, gy - wb / 2, gx + wb / 2, gy + wb / 2), True))
            borders.append((box(gx + wb / 2, gy - wb / 2, gx + p - wb / 2, gy + wb / 2), True))
            borders.append((box(gx - wb / 2, gy + wb / 2, gx + wb / 2, gy + p - wb / 2), True))
            mx, my = gx + p / 2, gy + p / 2
            big = _disc(mx, my, rb).difference(_disc(mx, my, rb - w))
            # The large band passes over every small one; joints on the axes split it into four arcs.
            bands += [(big.intersection(_wedge(mx, my, rb, 90 * k, 90 * (k + 1))), True) for k in range(4)]
            for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
                qx, qy = mx + sx * reach, my + sy * reach
                bands.append((_disc(qx, qy, rs).difference(_disc(qx, qy, rs - w)), True))
                insides.append((_disc(qx, qy, rs - w), False))
            core = _disc(mx, my, rb - w)
            insides.append((_disc(mx, my, QUINCUNX_DISC * p), True))
            for k in range(8):
                sector = _wedge(mx, my, rb, -22.5 + 45 * k, 22.5 + 45 * k).intersection(core)
                insides.append((sector, k % 2 == 0))
    half = QUINCUNX_LOZENGE * p / 2
    lozenges: list[Piece] = []
    for row in _span(y0, y1, cy, half):
        for col in _span(x0, x1, cx, half):
            if (col - row) % 2:
                continue  # lozenge centres: both indices even or both odd
            lx, ly = cx + col * half, cy + row * half
            lozenge = ShapelyPolygon([(lx - half, ly), (lx, ly - half), (lx + half, ly), (lx, ly + half)])
            lozenges.append((lozenge, col % 2 == 0))
    return borders + bands + insides + lozenges


def _hexagon_star(u: float, centre: tuple[float, float], bounds: Bounds) -> list[Piece]:
    """Six-pointed stars on a triangular lattice with hexagons between them; a hexagon on the sheet centre."""
    cx, cy = centre
    x0, y0, x1, y1 = bounds
    t = HEX_EDGE * u
    ax, ay = 2 * SQRT3 * t, 3 * t  # lattice: (ax, 0) and (ax / 2, ay)
    ox, oy = cx - SQRT3 * t, cy - t  # a star centre; the gap hexagon above-right of it sits on the centre
    pieces: list[Piece] = []
    for j in _span(y0, y1, oy, ay):
        rx = ox + j * ax / 2
        for i in _span(x0, x1, rx, ax):
            sx, sy = rx + i * ax, oy + j * ay
            pieces.append((_regular(sx, sy, HEX_INNER * t, 6, 0), True))
            pieces.append((_regular(sx, sy, t, 6, 30), False))
            for k in range(6):
                a = math.radians(60 * k)
                tip = (sx + SQRT3 * t * math.cos(a), sy + SQRT3 * t * math.sin(a))
                left = (sx + t * math.cos(a - math.pi / 6), sy + t * math.sin(a - math.pi / 6))
                right = (sx + t * math.cos(a + math.pi / 6), sy + t * math.sin(a + math.pi / 6))
                pieces.append((ShapelyPolygon([left, tip, right]), True))
            for gx, gy in ((sx + SQRT3 * t, sy + t), (sx, sy + 2 * t)):
                outer = _regular(gx, gy, t, 6, 30).exterior.coords[:6]
                inner = _regular(gx, gy, HEX_INNER * t, 6, 30).exterior.coords[:6]
                pieces.append((ShapelyPolygon(inner), True))
                pieces += [(ShapelyPolygon([outer[k - 1], outer[k], inner[k], inner[k - 1]]), True) for k in range(6)]
    return pieces


def _fan(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> list[Piece]:
    g = ((a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3)
    return [(ShapelyPolygon([a, b, g]), True), (ShapelyPolygon([b, c, g]), True), (ShapelyPolygon([c, a, g]), True)]


def _midpoints(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> list[Piece]:
    return _sierpinski(a, b, c, 1)


def _nested(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> list[Piece]:
    g = ((a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3)
    ia, ib, ic = ((g[0] + NESTED * (v[0] - g[0]), g[1] + NESTED * (v[1] - g[1])) for v in (a, b, c))
    return [
        (ShapelyPolygon([ia, ib, ic]), True),
        (ShapelyPolygon([a, b, ib, ia]), True),
        (ShapelyPolygon([b, c, ic, ib]), True),
        (ShapelyPolygon([c, a, ia, ic]), True),
    ]


def _ninefold(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> list[Piece]:
    """Triangle ``abc`` in a 3 x 3 grid: the six triangles oriented like ``abc`` cut, the three opposite solid."""

    def at(i: int, j: int) -> tuple[float, float]:  # a + i/3 (b - a) + j/3 (c - a)
        return (a[0] + (i * (b[0] - a[0]) + j * (c[0] - a[0])) / 3, a[1] + (i * (b[1] - a[1]) + j * (c[1] - a[1])) / 3)

    pieces: list[Piece] = []
    for i in range(3):
        for j in range(3 - i):
            pieces.append((ShapelyPolygon([at(i, j), at(i + 1, j), at(i, j + 1)]), True))
            if i + j < 2:
                pieces.append((ShapelyPolygon([at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]), False))
    return pieces


ROW_STYLES: tuple[tuple[Callable[..., list[Piece]], Callable[..., list[Piece]]], ...] = (
    (_midpoints, _fan),
    (_nested, _ninefold),
)
"""(up, down) subdivisions of even and odd triangle rows."""


def _triangle_field(u: float, centre: tuple[float, float], bounds: Bounds) -> list[Piece]:
    """Rows of up/down triangles of side ``u``; a vertex on the sheet centre."""
    cx, cy = centre
    x0, y0, x1, y1 = bounds
    s, h = u, u * SQRT3 / 2
    pieces: list[Piece] = []
    for j in _span(y0, y1, cy, h):
        top, bottom = cy + j * h, cy + (j + 1) * h
        offset = (j % 2) * s / 2
        up, down = ROW_STYLES[j % 2]
        for k in _span(x0, x1, cx + offset, s):
            left = cx + offset + k * s
            pieces += up((left, bottom), (left + s, bottom), (left + s / 2, top))
            pieces += down((left + s / 2, top), (left + 1.5 * s, top), (left + s, bottom))
    return pieces


def _guilloche(u: float, centre: tuple[float, float], bounds: Bounds) -> list[Piece]:
    """Chains of interlaced rings in rows, a sawtooth strip centred on the sheet centre between rows."""
    cx, cy = centre
    x0, y0, x1, y1 = bounds
    r, w, b = RING_RADIUS * u, RING_BAND * u, SAWTOOTH * u
    d = 2 * r - RING_OVERLAP * w
    pitch = 2 * r + b
    bands: list[Piece] = []
    lenses: list[Piece] = []
    eyes: list[Piece] = []
    strips: list[Piece] = []
    rows: list[Piece] = []
    for j in _span(y0, y1, cy, pitch):
        sy = cy + j * pitch
        ry = sy + b / 2 + r  # chain centre line
        offset = cx + (j % 2) * d / 2
        ks = _span(x0, x1, offset, d)
        rings = {k: _disc(offset + k * d, ry, r).difference(_disc(offset + k * d, ry, r - w)) for k in range(ks.start - 1, ks.stop + 1)}
        under: dict[int, list[BaseGeometry]] = {k: [] for k in rings}
        for k in range(ks.start - 1, ks.stop):
            for crossing in _crossings(rings[k], rings[k + 1]):
                # Ring k passes over ring k+1 at the top crossing (smaller y) and under it at the bottom one.
                under[k + 1 if crossing.centroid.y < ry else k].append(crossing)
        for k in ks:
            kx = offset + k * d
            bands.append((rings[k].difference(shapely.union_all(under[k])), True))
            lenses.append((_disc(kx, ry, r - w).intersection(_disc(kx + d, ry, r - w)), True))
            eyes.append((_disc(kx, ry, EYE_DISC * u), True))
            eyes.append((_disc(kx, ry, r - w), False))
        for k in _span(x0, x1, cx, 2 * b):
            tx = cx + k * 2 * b
            strips.append((ShapelyPolygon([(tx, sy + b / 2), (tx + 2 * b, sy + b / 2), (tx + b, sy - b / 2)]), True))
            strips.append((ShapelyPolygon([(tx + b, sy - b / 2), (tx + 3 * b, sy - b / 2), (tx + 2 * b, sy + b / 2)]), False))
        # Spandrels stay black: the rings touch the strips, and cut spandrels would end in tangent cusps.
        rows.append((box(x0 - pitch, sy + b / 2, x1 + pitch, sy + b / 2 + 2 * r), False))
    return bands + lenses + eyes + strips + rows


def _simply_connected(poly: ShapelyPolygon) -> list[ShapelyPolygon]:
    """Split a piece wrapping other pieces by vertical cuts through each enclosed region."""
    if not poly.interiors:
        return [poly]
    x = ShapelyPolygon(poly.interiors[0]).representative_point().x
    _, y0, _, y1 = poly.bounds
    halves = split(poly, LineString([(x, y0 - 1), (x, y1 + 1)])).geoms
    return [part for half in halves if isinstance(half, ShapelyPolygon) for part in _simply_connected(half)]


def pieces(panel: Panel, unit_mm: float, centre: tuple[float, float], bounds: Bounds, *, deep: bool = True) -> list[tuple[ShapelyPolygon, bool]]:
    """The stones of ``panel`` clipped to ``bounds``: an exact partition, each flagged cut (white) or solid.

    Motif shapes are laid in priority order and each loses what earlier shapes cover, so overlapping
    roundel bands, discs and background resolve into disjoint pieces; the last layer covers everything.
    ``deep`` allows depth-3 Sierpinski triangles.
    """
    if panel == "sierpinski_bands":
        shapes = _sierpinski_bands(unit_mm, centre, bounds, deep)
    elif panel == "quincunx_grid":
        shapes = _quincunx(unit_mm, centre, bounds)
    elif panel == "hexagon_star":
        shapes = _hexagon_star(unit_mm, centre, bounds)
    elif panel == "triangle_field":
        shapes = _triangle_field(unit_mm, centre, bounds)
    else:
        shapes = _guilloche(unit_mm, centre, bounds)
    window = box(*bounds)
    geoms = [geom for geom, _ in shapes]
    tree = shapely.STRtree(geoms)
    result: list[tuple[ShapelyPolygon, bool]] = []
    for k, (geom, cut) in enumerate(shapes):
        if not geom.intersects(window):
            continue
        piece = geom.intersection(window)
        earlier = [geoms[i] for i in tree.query(geom, predicate="intersects").tolist() if i < k]
        if earlier:
            piece = piece.difference(shapely.union_all(earlier))
        piece = shapely.set_precision(piece, PRECISION_MM)
        for part in getattr(piece, "geoms", [piece]):
            if isinstance(part, ShapelyPolygon) and part.area > MIN_AREA_MM2:
                result += [(q, cut) for q in (_simply_connected(part) if cut else [part])]
    return result


def _deep(p: CosmatiParams, radius_mm: float) -> bool:
    """Whether depth-3 Sierpinski triangles (side 1/8 of the big one) still leave a wide enough hole."""
    in_diameter = SIERPINSKI_SIDE * p.unit_mm / 8 / SQRT3
    return in_diameter - p.line_mm >= 2 * radius_mm + HOLE_MARGIN_MM


def _validate(p: CosmatiParams, radius_mm: float) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    smallest = (p.line_mm + 2 * radius_mm + HOLE_MARGIN_MM) / CRITICAL[p.panel]
    if p.unit_mm < smallest:
        raise ValueError(
            f"unit_mm {p.unit_mm:g} is too small for the {p.panel} panel: its narrowest stones would leave no"
            f" min_gap {p.min_gap_mm:g} mm hole inside the {p.line_mm:g} mm joints; use unit_mm >= {math.ceil(smallest * 10) / 10:g}"
            f" or a thinner line_mm"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    largest = min(x1 - x0, y1 - y0) / PITCH[p.panel]
    if p.unit_mm > largest:
        raise ValueError(
            f"unit_mm {p.unit_mm:g} is too large for the {p.panel} panel to repeat across the"
            f" {min(x1 - x0, y1 - y0):g} mm inner area (rule 4.4); use unit_mm <= {math.floor(largest * 10) / 10:g}"
        )


def generate(params: CosmatiParams) -> Pattern:
    """Build the Cosmatesque panel; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    radius = fillet_radius(0.0, p.min_gap_mm)
    _validate(p, radius)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    deep = _deep(p, radius)
    stones = pieces(p.panel, p.unit_mm, (p.width_mm / 2, p.height_mm / 2), inner.bounds, deep=deep)
    holes = cells_to_holes(
        [stone for stone, cut in stones if cut], line_mm=p.line_mm, radius_mm=radius, min_feature_mm=p.min_feature_mm
    )
    meta: dict[str, object] = {
        "panel": p.panel,
        "unit_mm": round(p.unit_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "holes": len(holes),
    }
    if p.panel == "sierpinski_bands":
        meta["depths"] = "3/2" if deep else "2/2"
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "cosmati", meta)
