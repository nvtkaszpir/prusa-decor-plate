"""Roman geometric floor mosaics: all-over compositions of the classic pavement repertoire as white shapes.

Sources: the catalogue of Roman geometric mosaic compositions, C. Balmelle et al., *Le décor géométrique
de la mosaïque romaine* (Paris 1985/2002); Wikipedia "Roman mosaic"
(https://en.wikipedia.org/wiki/Roman_mosaic), "Opus reticulatum"
(https://en.wikipedia.org/wiki/Opus_reticulatum) and "Pelta" (https://en.wikipedia.org/wiki/Pelta);
photographs in Wikimedia Commons Category:Geometrical mosaics
(https://commons.wikimedia.org/wiki/Category:Geometrical_mosaics), e.g. stars of eight lozenges with
squares in https://commons.wikimedia.org/wiki/File:Grado_St.Eufemia_-_Geometrisches_Mosaik_1.jpg, and
https://commons.wikimedia.org/wiki/File:Opus_Reticulatum_Pompeii.jpg for the stone net.
Everything is constructed here from the geometric descriptions. ``unit_mm`` is the module ``u`` of each
composition and ``line_mm`` the black line between neighbouring white shapes. Every composition is
centred on the sheet centre:

* ``peltae``: the square lattice of period ``u`` with one pelta (the crescent shield of the Amazons: a
  half disk of radius ``PELTA_RADIUS * u`` whose straight side is bitten by two circular scoops, leaving
  two horns and a central spike) per lattice cell, its axis on the cell diagonal and its spike pointing to
  the cell corner whose lattice indices are both even. Peltae thus turn in groups of four around
  every lattice point with indices of equal parity: spikes inwards around a large white disk at the
  even-even points, convex backs inwards around a small disk at the odd-odd points. Each group is
  mirror symmetric (the pelta axes are radial), so the composition has no hooked, swastika-like
  rotation; it is symmetric under the dihedral group of the square.
* ``intersecting_circles``: circles of diameter ``u`` on the centred square lattice (centres
  ``u / 2`` apart along the diagonals). Neighbouring circles overlap in lenses that meet in fours,
  forming four-petal rosettes; the circle outlines are the black network, its cells the lenses and the
  concave squares left in every circle.
* ``reticulatum``: opus reticulatum - square stones set on point, diagonal ``u / 2``, in panels of six
  half rows (the stones cut in half on the panel edges become triangles) - between two courses of
  bricks ``u`` long and ``u / 5`` high, laid in running bond (opus mixtum).
* ``guilloche_mat``: a grid of two-strand guilloches (braids) along the lines of the square lattice of
  period ``L = GUILLOCHE_PERIOD * u``. The strands of one braid follow ``y = ±A cos(2 pi x / L)`` about
  the lattice line, so they cross twice per period, at ``L / 4`` and ``3 L / 4`` past a lattice point,
  and enclose an eye between lattice points. Every strand passes over and under alternately, the two
  strands of a braid in opposite phase. Strands are white bands ``STRAND_RATIO * L`` wide; an
  under-strand stops ``line_mm`` short of the over-strand (a black bridge). Where braids meet, a solid
  black square of half side ``JUNCTION_RATIO * L`` covers the lattice point and holds a round white
  boss, so every junction is mirror symmetric. A white disk fills every compartment between the braids
  (and a dot every eye, where one fits).
* ``scales_of_squares``: scales (squamae) - rows of circles of diameter ``u``, ``u / 2`` apart, every
  other row shifted by ``u / 2``, lower rows in front, so the visible scales tile the plane - each
  scale holding a square on point (a lozenge) outlined in black; below the lozenge's lower corner the
  scale's tail stays black, leaving a white horseshoe around the lozenge.
* ``stars_and_lozenges``: stars of eight lozenges (45 degree rhombi of side ``s``) on the square lattice
  of period ``STAR_LATTICE * u = (4 cos 22.5 + 2 sin 22.5) s``, a square in every notch of a star, a
  lozenge between the facing points of neighbouring stars and a regular octagon in the middle of four
  stars; all tiles have side ``s``.

Swastika-meanders, common in Roman floors, are deliberately not part of the repertoire.

Why the contest rules hold:

* tilings (``intersecting_circles``, ``reticulatum``, ``stars_and_lozenges``, ``scales_of_squares``):
  every tile is clipped to the inner area and inset by ``line_mm / 2`` (``cells_to_holes``), so holes
  of neighbouring tiles are >= ``line_mm`` apart; a scale's lozenge outline is ``line_mm`` wide;
* ``peltae``: pelta and disk sizes keep every pair >= 0 apart before ``open_holes`` insets each shape
  by ``line_mm / 2``;
* ``guilloche_mat``: the two strands of a braid meet only at crossings, where the under-strand loses
  everything within ``STRAND_RATIO * L / 2 + line_mm`` of the over-strand's centre line; strands of
  crossing braids end at the junction square, whose half side exceeds ``A + STRAND_RATIO * L / 2`` by
  ``line_mm / sqrt 2``, so their ends are >= ``line_mm`` apart; the boss, eye and compartment disks
  keep ``line_mm`` from every band;
* every hole is opened with the fillet radius (>= min gap / 2) and simply connected, so the material is
  one region with the frame; ``_validate`` rejects modules too small for the shapes to stay open.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from typing import Literal

import shapely
import shapely.affinity
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import (
    cells_to_holes,
    fillet_radius,
    hole_pattern,
    inner_box,
    open_holes,
)
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Motif = Literal[
    "peltae", "intersecting_circles", "reticulatum", "guilloche_mat", "scales_of_squares", "stars_and_lozenges"
]
Bounds = tuple[float, float, float, float]

QUAD_SEGS = 32
"""Segments per quarter circle of every circle; a multiple of 2 keeps the tangency points as vertices."""

HOLE_MARGIN_MM = 0.1
"""Extra width beyond the fillet diameter that the narrowest white shape must keep."""

PELTA_RADIUS = 0.47
"""Pelta radius per unit."""
PELTA_SHIFT = 0.03
"""Shift of a pelta's centre from its cell centre towards the spike, per unit."""
PELTA_SPIKE = 0.6
"""Height of the central spike above the pelta's diameter, per pelta radius."""

GUILLOCHE_PERIOD = 1.25
"""Lattice period of the guilloche grid per unit."""
STRAND_RATIO = 0.09
"""Width of a guilloche strand per lattice period."""
AMPLITUDE_RATIO = 0.1
"""Amplitude ``A`` of the guilloche strands per lattice period."""
STRAND_STEP_RATIO = 0.01
"""Sampling step of a strand centre line per lattice period."""
JUNCTION_RATIO = 0.2
"""Half side of the black junction square per lattice period."""

BRICK_RATIO = 0.2
"""Brick course height of ``reticulatum`` per unit."""
PANEL_HALF_ROWS = 6
"""Half rows of stones in a ``reticulatum`` panel."""

LOZENGE_RATIO = 0.205
"""Half diagonal of the lozenge in a scale, per unit."""
LOZENGE_LIFT = 0.075
"""Lift of the lozenge centre above the scale's circle centre, per unit."""

COS = math.cos(math.pi / 8)
SIN = math.sin(math.pi / 8)
STAR_PERIOD = 4 * COS + 2 * SIN
"""Star lattice period per lozenge side."""
STAR_LATTICE = 1.5
"""Star lattice period per unit."""


@dataclass(frozen=True)
class RomanParams:
    pattern: Motif = "peltae"  # peltae | intersecting_circles | reticulatum | guilloche_mat | scales_of_squares | stars_and_lozenges
    unit_mm: float = 28.0  # module u: lattice period (circle / scale diameter, twice the stone diagonal)
    line_mm: float = 1.8  # black line between neighbouring white shapes
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _span(lo: float, hi: float, origin: float, step: float, pad: int = 1) -> range:
    """Lattice indices ``k`` with ``origin + k * step`` covering ``[lo, hi]`` plus ``pad`` steps each side."""
    return range(math.floor((lo - origin) / step) - pad, math.ceil((hi - origin) / step) + pad + 1)


def _meets(geom: BaseGeometry, bounds: Bounds) -> bool:
    x0, y0, x1, y1 = geom.bounds
    return x0 < bounds[2] and x1 > bounds[0] and y0 < bounds[3] and y1 > bounds[1]


def _disk(x: float, y: float, r: float) -> ShapelyPolygon:
    return Point(x, y).buffer(r, quad_segs=QUAD_SEGS)


def _square_on_point(x: float, y: float, h: float) -> ShapelyPolygon:
    return ShapelyPolygon([(x, y - h), (x + h, y), (x, y + h), (x - h, y)])


# --- tilings -------------------------------------------------------------------------------------------


def circle_cells(unit: float, centre: tuple[float, float], bounds: Bounds) -> Iterator[ShapelyPolygon]:
    """Lenses and concave squares of circles of diameter ``unit`` centred at ``centre + (a, b) unit / 2``, ``a + b`` even."""
    r = unit / 2
    cx, cy = centre
    x0, y0, x1, y1 = bounds
    for b in _span(y0, y1, cy, r, 2):
        for a in _span(x0, x1, cx, r, 2):
            if (a + b) % 2:
                continue
            x, y = cx + a * r, cy + b * r
            disk = _disk(x, y, r)
            neighbours = [_disk(x + dx * r, y + dy * r, r) for dx in (-1, 1) for dy in (-1, 1)]
            square = disk.difference(shapely.union_all(neighbours))
            for cell in (square, disk.intersection(neighbours[1]), disk.intersection(neighbours[3])):
                if _meets(cell, bounds):
                    yield cell


def reticulatum_cells(unit: float, centre: tuple[float, float], bounds: Bounds) -> Iterator[ShapelyPolygon]:
    """Stones (squares on point, diagonal ``unit / 2``) in panels of half rows, alternating with two brick courses."""
    h = unit / 4  # half diagonal of a stone = half-row pitch
    brick_h, brick_l = BRICK_RATIO * unit, unit
    panel = PANEL_HALF_ROWS * h
    period = panel + 2 * brick_h
    cx, cy = centre
    x0, y0, x1, y1 = bounds
    for k in _span(y0, y1, cy - panel / 2, period, 1):
        top = cy - panel / 2 + k * period
        strip = shapely.box(x0 - unit, top, x1 + unit, top + panel)
        for row in range(PANEL_HALF_ROWS + 1):
            y = top + row * h
            shift = (row - PANEL_HALF_ROWS // 2) % 2 * h
            for i in _span(x0, x1, cx + shift, 2 * h):
                stone = _square_on_point(cx + shift + i * 2 * h, y, h).intersection(strip)
                if not stone.is_empty and _meets(stone, bounds):
                    yield stone
        for course in range(2):
            ty = top + panel + course * brick_h
            shift = course * brick_l / 2
            for i in _span(x0, x1, cx + shift, brick_l):
                brick = shapely.box(cx + shift + i * brick_l, ty, cx + shift + (i + 1) * brick_l, ty + brick_h)
                if _meets(brick, bounds):
                    yield brick


def scale_cells(unit: float, centre: tuple[float, float], bounds: Bounds) -> Iterator[tuple[float, float, ShapelyPolygon]]:
    """Visible scales ``(x, y, scale)``: circles of diameter ``unit`` at ``(x, y)``, rows ``unit / 2`` apart, lower rows in front."""
    r = unit / 2
    cx, cy = centre
    x0, y0, x1, y1 = bounds
    for j in _span(y0, y1, cy, r, 2):
        shift = j % 2 * r
        for i in _span(x0, x1, cx + shift, unit, 1):
            x, y = cx + shift + i * unit, cy + j * r
            front = shapely.union_all([_disk(x - r, y + r, r), _disk(x + r, y + r, r), _disk(x, y + 2 * r, r)])
            scale = _disk(x, y, r).difference(front)
            if _meets(scale, bounds):
                yield x, y, scale


def star_cells(period: float, centre: tuple[float, float], bounds: Bounds) -> Iterator[ShapelyPolygon]:
    """Stars of eight lozenges with squares, linking lozenges and octagons on the square lattice of ``period``."""
    s = period / STAR_PERIOD
    tip, corner, octagon_r = 2 * s * COS, (1 + math.sqrt(2)) * s, s / (2 * SIN)

    def polar(x: float, y: float, r: float, deg: float) -> tuple[float, float]:
        return x + r * math.cos(math.radians(deg)), y + r * math.sin(math.radians(deg))

    cx, cy = centre
    x0, y0, x1, y1 = bounds
    for j in _span(y0, y1, cy, period):
        for i in _span(x0, x1, cx, period):
            x, y = cx + i * period, cy + j * period
            tiles = []
            for k in range(8):
                a = 45 * k
                tiles.append(ShapelyPolygon([(x, y), polar(x, y, s, a - 22.5), polar(x, y, tip, a), polar(x, y, s, a + 22.5)]))
                tiles.append(
                    ShapelyPolygon(
                        [polar(x, y, s, a + 22.5), polar(x, y, tip, a), polar(x, y, corner, a + 22.5), polar(x, y, tip, a + 45)]
                    )
                )
            half, side = period / 2, s * COS
            tiles.append(ShapelyPolygon([(x + tip, y), (x + half, y - side), (x + period - tip, y), (x + half, y + side)]))
            tiles.append(ShapelyPolygon([(x, y + tip), (x + side, y + half), (x, y + period - tip), (x - side, y + half)]))
            tiles.append(ShapelyPolygon([polar(x + half, y + half, octagon_r, 45 * k) for k in range(8)]))
            yield from (tile for tile in tiles if _meets(tile, bounds))


# --- peltae ----------------------------------------------------------------------------------------------


@cache
def pelta(radius: float) -> ShapelyPolygon:
    """A pelta of ``radius`` with its diameter on the x axis, back towards +y and spike towards -y.

    The half disk below the diameter, raised by the spike height, loses two scoops: circles through a
    horn tip ``(±radius, 0)`` and the spike tip ``(0, -spike)``, centred above the half diameters.
    """
    t = PELTA_SPIKE * radius
    body = _disk(0.0, 0.0, radius).intersection(shapely.box(-radius, -t, radius, radius))
    scoop = math.hypot(radius / 2, t / 2)
    return body.difference(shapely.union_all([_disk(sx * radius / 2, -t / 2, scoop) for sx in (-1, 1)]))


def _pelta_at(unit: float, origin: tuple[float, float], i: int, j: int) -> ShapelyPolygon:
    """The pelta of lattice cell ``(i, j)``, its spike pointing to the cell corner with both indices even."""
    dx = -1 if i % 2 == 0 else 1
    dy = -1 if j % 2 == 0 else 1
    reach = PELTA_SHIFT * unit / math.sqrt(2)
    x = origin[0] + (i + 0.5) * unit + reach * dx
    y = origin[1] + (j + 0.5) * unit + reach * dy
    angle = math.degrees(math.atan2(dy, dx)) + 90  # maps the local -y axis onto (dx, dy)
    return shapely.affinity.translate(shapely.affinity.rotate(pelta(PELTA_RADIUS * unit), angle, origin=(0, 0)), x, y)


@cache
def pelta_clearances() -> tuple[float, float, float]:
    """Per unit: the smallest distance between two peltae, and from an even-even and an odd-odd lattice point to them."""
    cells = [_pelta_at(1.0, (0.0, 0.0), i, j) for i in range(-2, 2) for j in range(-2, 2)]
    tree = shapely.STRtree(cells)
    left, right = tree.query(cells, predicate="dwithin", distance=1.0)
    gap = min(cells[a].distance(cells[b]) for a, b in zip(left.tolist(), right.tolist(), strict=True) if a < b)
    return gap, min(Point(0.0, 0.0).distance(c) for c in cells), min(Point(1.0, 1.0).distance(c) for c in cells)


def peltae_shapes(unit: float, centre: tuple[float, float], bounds: Bounds) -> Iterator[ShapelyPolygon]:
    """One pelta per lattice cell (a cell corner on ``centre``) and a disk on every even-even and odd-odd lattice point.

    Each disk touches the four peltae around it, which point their spikes at an even-even disk and
    their backs at an odd-odd one.
    """
    _, even_r, odd_r = pelta_clearances()
    x0, y0, x1, y1 = bounds
    for j in _span(y0, y1, centre[1], unit):
        for i in _span(x0, x1, centre[0], unit):
            shape = _pelta_at(unit, centre, i, j)
            if _meets(shape, bounds):
                yield shape
            if i % 2 == j % 2:
                disk = _disk(centre[0] + i * unit, centre[1] + j * unit, (odd_r if i % 2 else even_r) * unit)
                if _meets(disk, bounds):
                    yield disk


# --- guilloche mat ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Crossing:
    point: tuple[float, float]
    over: bool  # whether this strand passes over
    other: tuple[str, int, int]  # the crossing strand


@dataclass(frozen=True)
class Strand:
    key: tuple[str, int, int]  # ("h" | "v", row or column index, side +1 | -1)
    line: LineString
    crossings: tuple[Crossing, ...]  # in order along the strand


def _phase(axis: str, side: int) -> bool:
    """Whether a strand passes over at the first crossing after a lattice point."""
    return side > 0 if axis == "h" else side < 0


def guilloche_strands(unit: float, centre: tuple[float, float], bounds: Bounds) -> list[Strand]:
    """Strands of the braids on every lattice line (a lattice point on ``centre``) that crosses ``bounds``.

    Per period after lattice coordinate ``c`` a strand crosses its partner at ``c + u / 4`` and
    ``c + 3 u / 4``; its over state alternates from ``_phase`` at the first of them. Strands of
    perpendicular braids are not listed as crossing: they meet only under the junction squares.
    """
    amp = AMPLITUDE_RATIO * unit
    x0, y0, x1, y1 = bounds
    rows, cols = _span(y0, y1, centre[1], unit), _span(x0, x1, centre[0], unit)
    spans = {"h": (cols, centre[0], rows, centre[1]), "v": (rows, centre[1], cols, centre[0])}
    step = STRAND_STEP_RATIO * unit
    strands = []
    for axis, (along, start, across, offset) in spans.items():
        lo, hi = start + along[0] * unit, start + along[-1] * unit
        ts = [lo + k * step for k in range(round((hi - lo) / step) + 1)]
        for index in across:
            base = offset + index * unit
            for side in (1, -1):
                pts = [(t, base + side * amp * math.cos(2 * math.pi * (t - start) / unit)) for t in ts]
                crossings = []
                for k in along:
                    c = start + k * unit
                    for n, f in enumerate((0.25, 0.75)):
                        t = c + f * unit
                        over = _phase(axis, side) != (n == 1)
                        crossings.append(Crossing((t, base) if axis == "h" else (base, t), over, (axis, index, -side)))
                line = LineString(pts if axis == "h" else [(w, t) for t, w in pts])
                strands.append(Strand((axis, index, side), line, tuple(crossings)))
    return strands


@cache
def _guilloche_clearances() -> tuple[float, float]:
    """Per unit: distance from an eye centre and from a lattice cell centre to the nearest strand centre line."""
    strands = guilloche_strands(1.0, (0.0, 0.0), (-1.0, -1.0, 2.0, 2.0))
    lines = shapely.union_all([s.line for s in strands])
    return Point(0.5, 0.0).distance(lines), Point(0.5, 0.5).distance(lines)


def guilloche_shapes(
    unit: float, line: float, radius: float, centre: tuple[float, float], bounds: Bounds
) -> Iterator[BaseGeometry]:
    """White strand pieces (cut ``line`` short of every over-strand and at the junctions), bosses, eye dots and cell disks.

    Bosses, dots and disks are left out where they could not stay open with the fillet ``radius``.
    """
    half = STRAND_RATIO * unit / 2
    strands = guilloche_strands(unit, centre, bounds)
    by_key = {s.key: s for s in strands}
    reach = 2 * (half + line)
    x0, y0, x1, y1 = bounds
    nodes = [
        (centre[0] + i * unit, centre[1] + j * unit)
        for j in _span(y0, y1, centre[1], unit)
        for i in _span(x0, x1, centre[0], unit)
    ]
    junction = JUNCTION_RATIO * unit
    junctions = shapely.union_all([shapely.box(x - junction, y - junction, x + junction, y + junction) for x, y in nodes])
    for strand in strands:
        cuts = [
            by_key[c.other].line.intersection(_disk(*c.point, reach)).buffer(half + line)
            for c in strand.crossings
            if not c.over
        ]
        yield strand.line.buffer(half, cap_style="flat").difference(shapely.union_all([junctions, *cuts]))
    boss = junction - line
    if boss >= radius + HOLE_MARGIN_MM / 2:
        yield from (disk for disk in (_disk(x, y, boss) for x, y in nodes) if _meets(disk, bounds))
    eye, cell = _guilloche_clearances()
    for clearance, offsets in ((eye, ((0.5, 0.0), (0.0, 0.5))), (cell, ((0.5, 0.5),))):
        r = clearance * unit - half - line
        if r < radius + HOLE_MARGIN_MM / 2:
            continue
        for j in _span(y0, y1, centre[1], unit):
            for i in _span(x0, x1, centre[0], unit):
                for fx, fy in offsets:
                    disk = _disk(centre[0] + (i + fx) * unit, centre[1] + (j + fy) * unit, r)
                    if _meets(disk, bounds):
                        yield disk


# --- scales of squares -----------------------------------------------------------------------------------


def scale_shapes(unit: float, line: float, centre: tuple[float, float], inner: ShapelyPolygon) -> Iterator[BaseGeometry]:
    """Per scale: the scale inset by ``line / 2`` minus its outlined lozenge and its tail, and the lozenge's interior.

    The tail - everything below the lozenge's lower corner - stays black, so the white of the scale is a
    horseshoe around the lozenge and the lozenge's outline joins the black between the scales.
    """
    hl, lift, r = LOZENGE_RATIO * unit, LOZENGE_LIFT * unit, unit / 2
    for x, y, scale in scale_cells(unit, centre, inner.bounds):
        lozenge = _square_on_point(x, y - lift, hl)
        tail = shapely.box(x - r, y - lift + hl, x + r, y + r)
        black = shapely.union_all([lozenge.buffer(line / 2, join_style="mitre"), tail])
        yield scale.intersection(inner).buffer(-line / 2, join_style="mitre").difference(black)
        yield lozenge.buffer(-line / 2, join_style="mitre").intersection(inner)


# --- validation and assembly -----------------------------------------------------------------------------


@cache
def _pelta_width() -> float:
    """Diameter of the largest disk inside a pelta, per unit."""
    return 2 * shapely.maximum_inscribed_circle(pelta(PELTA_RADIUS), tolerance=1e-5).length


def _requirements(pattern: Motif) -> list[tuple[float, float, bool, str]]:
    """``(a, b, white, what)``: ``a * unit - b * line`` is the width of ``what``.

    A white shape must stay open with the fillet, a black one must be >= 0 (``b = 1``: at least one line).
    """
    if pattern == "peltae":
        return [(_pelta_width(), 1.0, True, "pelta body")]
    if pattern == "intersecting_circles":
        return [(1 - 1 / math.sqrt(2), 1.0, True, "lens")]
    if pattern == "reticulatum":
        return [(BRICK_RATIO, 1.0, True, "brick"), ((math.sqrt(2) - 1) / 2, 1.0, True, "half stone")]
    if pattern == "guilloche_mat":
        return [
            (GUILLOCHE_PERIOD * STRAND_RATIO, 0.0, True, "strand"),
            (GUILLOCHE_PERIOD * (2 * AMPLITUDE_RATIO - STRAND_RATIO), 1.0, False, "black inside an eye"),
            (
                GUILLOCHE_PERIOD * (JUNCTION_RATIO - AMPLITUDE_RATIO - STRAND_RATIO / 2),
                math.sqrt(0.5),
                False,
                "black between strand ends at a junction",
            ),
        ]
    if pattern == "scales_of_squares":
        top = 0.5 - LOZENGE_LIFT - LOZENGE_RATIO
        return [
            (math.sqrt(2) * LOZENGE_RATIO, 1.0, True, "lozenge"),
            (top, 0.5 + math.sqrt(0.5), True, "band above the lozenge"),
        ]
    return [(STAR_LATTICE * math.sqrt(0.5) / STAR_PERIOD, 1.0, True, "lozenge")]


def _validate(p: RomanParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    opening = 2 * fillet_radius(0.0, p.min_gap_mm) + HOLE_MARGIN_MM
    required, white, what = max(
        (((opening if white else 0.0) + b * p.line_mm) / a, white, what)
        for a, b, white, what in _requirements(p.pattern)
    )
    if p.unit_mm < required:
        raise ValueError(
            f"unit_mm {p.unit_mm:g} is too small for {p.pattern} with {p.line_mm:g} mm lines: the {what}"
            f" would be narrower than {'min_gap ' + format(p.min_gap_mm, 'g') if white else 'line_mm'};"
            f" use unit_mm >= {math.ceil(required * 10) / 10:g} or a thinner line_mm"
        )


def _holes(p: RomanParams, inner: ShapelyPolygon, radius: float) -> list[Polygon]:
    centre = (p.width_mm / 2, p.height_mm / 2)
    bounds = inner.bounds
    u, line = p.unit_mm, p.line_mm
    cell_sources: dict[str, tuple[Callable[[float, tuple[float, float], Bounds], Iterator[ShapelyPolygon]], float]] = {
        "intersecting_circles": (circle_cells, u),
        "reticulatum": (reticulatum_cells, u),
        "stars_and_lozenges": (star_cells, STAR_LATTICE * u),
    }
    if p.pattern in cell_sources:
        source, size = cell_sources[p.pattern]
        cells = (cell.intersection(inner) for cell in source(size, centre, bounds))
        return cells_to_holes(
            [c for c in cells if not c.is_empty], line_mm=line, radius_mm=radius, min_feature_mm=p.min_feature_mm
        )
    if p.pattern == "peltae":
        shapes = [s.intersection(inner) for s in peltae_shapes(u, centre, bounds)]
        inset = line / 2
    elif p.pattern == "guilloche_mat":
        period = GUILLOCHE_PERIOD * u
        shapes = [s.intersection(inner) for s in guilloche_shapes(period, line, radius, centre, bounds)]
        inset = 0.0
    else:
        shapes = list(scale_shapes(u, line, centre, inner))
        inset = 0.0
    return open_holes(
        [s for s in shapes if not s.is_empty], inset_mm=inset, radius_mm=radius, min_feature_mm=p.min_feature_mm
    )


def generate(params: RomanParams) -> Pattern:
    """Build the Roman mosaic pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = _holes(p, inner, fillet_radius(0.0, p.min_gap_mm))
    meta: dict[str, object] = {
        "pattern": p.pattern,
        "unit_mm": round(p.unit_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "roman", meta)
