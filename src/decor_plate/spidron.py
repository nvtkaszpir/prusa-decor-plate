"""Spidron tessellations: nests of equilateral and 30-30-120 triangles spiralling into the cell centres.

Dániel Erdély's semispidron (Bridges 2005, "Some Surprising New Properties of the Spidrons",
http://archive.bridgesmathart.org/2005/bridges2005-179.html, from the Bridges Archive
https://archive.bridgesmathart.org/; https://en.wikipedia.org/wiki/Spidron) is an alternating sequence
of equilateral and isosceles (30, 30, 120 degree) triangles: an equilateral triangle stands on a leg of
an isosceles one, a smaller isosceles triangle on another side of the equilateral one, and so on,
shrinking by ``1 / sqrt(3)`` and turning by 30 degrees per pair. Six semispidrons fill a regular
hexagon, the *spidron nest*: on every edge of the hexagon an isosceles triangle points inwards, their
apexes span a hexagon ``1 / sqrt(3)`` the size turned by 30 degrees, and the six gaps at the corners are
equilateral triangles. This *belt* of six isosceles and six equilateral triangles repeats inside the
smaller hexagon ad infinitum (the paper's "nested regular hexagons and six-pointed stars").

The triangle decomposition itself is mirror symmetric; the spin lives in how the triangles chain into
arms. Each isosceles triangle shares one leg with the next equilateral triangle of its own arm and the
other leg with a neighbouring arm, so the stencil draws the borders between arms bold and the borders
inside an arm (and across a hexagon edge, where two semispidrons of neighbouring nests join into a
spidron) ``line_mm`` wide. The bold borders are polylines from every hexagon corner turning 30 degrees
per belt towards the centre; they are ``arm_mm`` wide in the outer belt and taper with the triangles
(their extra width over ``line_mm`` shrinks by ``1 / sqrt(3)`` per belt). Clockwise and
counter-clockwise nests are mirror images.

``depth`` counts belts; ``0`` draws every belt whose triangles still hold a ``min_gap`` hole inside
their borders. The hexagon left in the middle stays solid black, joined to the borders.

Tilings (``cell_mm`` is the side of the outer nest hexagon, i.e. the base of the largest isosceles
triangle):

* ``hexagonal``: clockwise nests on the hexagonal lattice; across every hexagon edge two
  semispidrons form a spidron (an S of two arms related by a half turn);
* ``spidron_nest``: rows of nests alternate between clockwise and counter-clockwise spin, so the
  arms meeting across the edges between rows form mirror-symmetric "hornflakes" instead;
* ``triangular_spidron``: equilateral triangles of side ``2 * cell_mm`` on the triangular lattice,
  each cut into three corner equilateral triangles and a nest spanned by the trisection points of its
  sides: three of the six arms run on into a corner, giving three long arms per triangle, and the
  corner triangles of six neighbours gather into a rosette around every lattice vertex;
* ``swirl_offset``: the projection of a deformed spidron relief (the paper's section 1.7, where the
  nest belts turn around their centres): each nest's belts turn by ``30 + twist`` degrees, the twist
  growing linearly from ``-20`` to ``+20`` degrees across the sheet, so the arms wind ever tighter
  from left to right while the outer hexagons still tile the plane.

Holes: each triangle is a cell; bold edges are first pulled in by half their extra width, then the
cells are clipped to the inner area and handed to ``cells_to_holes``, so every black border has its
exact width and the contest rules hold by construction. Spidron is a registered trademark of Dániel
Erdély; the pattern only uses the published geometric construction.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Literal, NamedTuple

from shapely import box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

Tiling = Literal["hexagonal", "spidron_nest", "triangular_spidron", "swirl_offset"]

SHRINK = 1 / math.sqrt(3)
"""Size ratio between consecutive belts of a nest."""

TURN_DEG = 30.0
"""Turn between consecutive belts of a flat (undeformed) nest."""

SWIRL_MAX_DEG = 20.0
"""Extra belt turn of the ``swirl_offset`` nests at the left/right edge of the inner area."""

TRIANGLE_SIDES = 2.0
"""Side of a ``triangular_spidron`` lattice triangle in units of ``cell_mm``."""

CLOCKWISE, COUNTERCLOCKWISE = 1, -1
"""Spin of a nest's arms, followed inwards, as seen on the sheet (y down)."""

HOLE_MARGIN_MM = 0.1
"""Extra in-diameter beyond the fillet so a drawn triangle keeps a visible hole."""

MAX_BELTS = 32
"""Safety bound on belts; triangles shrink geometrically, so printability ends long before."""


class Triangle(NamedTuple):
    """One triangle of a spidron; ``bold[k]`` marks edge ``corners[k] -> corners[k + 1]`` as an arm border."""

    corners: tuple[complex, complex, complex]
    belt: int  # 0 = outer belt of a nest (and the corner triangles of a spidron triangle)
    bold: tuple[bool, bool, bool]


@dataclass(frozen=True)
class SpidronParams:
    tiling: Tiling = "hexagonal"  # hexagonal | spidron_nest (alternating spin rows) | triangular_spidron (3 long arms) | swirl_offset (twist grows across the sheet)
    cell_mm: float = 40.0  # side of the outer nest hexagon (base of the largest isosceles triangle)
    line_mm: float = 1.6  # black border between triangles of one arm (and across nest edges)
    arm_mm: float = 3.5  # black border between neighbouring arms in the outer belt, tapering inwards; >= line_mm
    depth: int = 0  # belts (isosceles + equilateral rings) per nest; 0 = deepest printable
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def hexagon(centre: complex, side_mm: float, phase_deg: float = 30.0) -> list[complex]:
    """Corners of the regular hexagon with side ``side_mm``, positively ordered from ``phase_deg``."""
    return [centre + cmath.rect(side_mm, math.radians(phase_deg + 60 * j)) for j in range(6)]


def belts(
    centre: complex, corners: Sequence[complex], *, chirality: int = CLOCKWISE, twist_deg: float = 0.0
) -> Iterator[list[Triangle]]:
    """The twelve triangles of each belt of the nest in the positively ordered hexagon ``corners``, outside in.

    Belt ``L`` between hexagons ``V`` and ``W = centre + (V - centre) * turn`` holds the isosceles
    ``(V_j, V_j+1, W_j)`` and then the equilateral ``(V_j, W_j, W_j-1)`` triangles. A clockwise arm
    runs isosceles ``j`` -> equilateral ``j + 1`` -> next belt's isosceles ``j``, so its borders to
    the neighbouring arms are the legs ``V_j W_j``; a counter-clockwise arm uses ``V_j+1 W_j``.
    """
    turn = cmath.rect(SHRINK, math.radians(TURN_DEG + twist_deg))
    cw, ccw = chirality == CLOCKWISE, chirality == COUNTERCLOCKWISE
    outer = list(corners)
    for belt in range(MAX_BELTS):
        inner = [centre + (v - centre) * turn for v in outer]
        isosceles = [Triangle((outer[j], outer[(j + 1) % 6], inner[j]), belt, (False, ccw, cw)) for j in range(6)]
        equilateral = [Triangle((outer[j], inner[j], inner[j - 1]), belt, (cw, False, ccw)) for j in range(6)]
        yield isosceles + equilateral
        outer = inner


def nest(
    centre: complex, corners: Sequence[complex], depth: int, *, chirality: int = CLOCKWISE, twist_deg: float = 0.0
) -> list[Triangle]:
    """The triangles of the outer ``depth`` belts of a nest (see ``belts``)."""
    rings = belts(centre, corners, chirality=chirality, twist_deg=twist_deg)
    return [t for ring in islice(rings, depth) for t in ring]


def spidron_triangle(
    a: tuple[complex, complex, complex], depth: int, *, chirality: int = CLOCKWISE
) -> list[Triangle]:
    """A spidron triangle: corner equilateral triangles at the vertices of ``a`` and a nest in the middle.

    The trisection points of the sides span the nest's hexagon; the corner triangles are bold along
    the sides of ``a``, where they meet the corners of the neighbouring lattice triangles.
    """
    a0, a1, a2 = a
    if _signed_area(a) < 0:
        a1, a2 = a2, a1
    ring = (a0, a1, a2)
    q = [ring[k // 2] + (ring[(k // 2 + 1) % 3] - ring[k // 2]) * (1 + k % 2) / 3 for k in range(6)]
    corner = [Triangle((ring[m], q[2 * m], q[2 * m - 1]), 0, (True, False, True)) for m in range(3)]
    return corner + nest((a0 + a1 + a2) / 3, q, depth, chirality=chirality)


def _signed_area(corners: Sequence[complex]) -> float:
    a, b, c = corners
    return ((b - a).conjugate() * (c - a)).imag / 2


def inset(corners: Sequence[complex], offsets: Sequence[float]) -> list[complex] | None:
    """The triangle bounded by the edges of ``corners`` moved inwards by ``offsets``; ``None`` if nothing is left."""
    sign = 1.0 if _signed_area(corners) > 0 else -1.0
    normals, levels = [], []
    for k in range(3):
        a, b = corners[k], corners[(k + 1) % 3]
        n = sign * 1j * (b - a) / abs(b - a)  # inward unit normal
        normals.append(n)
        levels.append((n.conjugate() * a).real + offsets[k])
    out = []
    for k in range(3):
        n1, n2, c1, c2 = normals[k - 1], normals[k], levels[k - 1], levels[k]
        det = n1.real * n2.imag - n1.imag * n2.real
        out.append(complex((c1 * n2.imag - c2 * n1.imag) / det, (n1.real * c2 - n2.real * c1) / det))
    # past the inradius the edge lines cross over into a point-reflected copy
    if ((corners[1] - corners[0]).conjugate() * (out[1] - out[0])).real <= 0:
        return None
    return out


def inradius(corners: Sequence[complex]) -> float:
    perimeter = sum(abs(corners[k] - corners[k - 1]) for k in range(3))
    return 2 * abs(_signed_area(corners)) / perimeter


def widths(tri: Triangle, p: SpidronParams) -> list[float]:
    """Black border width along each edge of ``tri``: ``line_mm``, or the tapered arm border."""
    arm = p.line_mm + (p.arm_mm - p.line_mm) * SHRINK**tri.belt
    return [arm if bold else p.line_mm for bold in tri.bold]


def printable(tri: Triangle, p: SpidronParams) -> bool:
    """Whether ``tri`` holds a hole of at least ``min_gap`` inside its black borders."""
    inner = inset(tri.corners, [w / 2 for w in widths(tri, p)])
    need = fillet_radius(0.0, p.min_gap_mm) + HOLE_MARGIN_MM / 2
    return inner is not None and inradius(inner) >= need


def nest_side_mm(p: SpidronParams, cell_mm: float | None = None) -> float:
    """Side of the outer hexagon of a nest: ``cell_mm``, or a third of a spidron triangle's side."""
    cell = p.cell_mm if cell_mm is None else cell_mm
    return cell * TRIANGLE_SIDES / 3 if p.tiling == "triangular_spidron" else cell


def depth_limit(p: SpidronParams, *, chirality: int = CLOCKWISE, twist_deg: float = 0.0, cell_mm: float | None = None) -> int:
    """Number of outer belts of a nest whose triangles all hold a hole (each belt has two congruence classes).

    A spidron triangle whose corner triangles hold no hole gets 0.
    """
    side = nest_side_mm(p, cell_mm)
    corners = hexagon(0j, side)
    if p.tiling == "triangular_spidron":
        corner = Triangle((0j, complex(side, 0), cmath.rect(side, math.pi / 3)), 0, (True, False, True))
        if not printable(corner, p):
            return 0
    for depth, ring in enumerate(belts(0j, corners, chirality=chirality, twist_deg=twist_deg)):
        if not (printable(ring[0], p) and printable(ring[6], p)):
            return depth
    return MAX_BELTS


def _min_cell(p: SpidronParams, depth: int, kinds: Sequence[tuple[int, float]]) -> float:
    """Smallest ``cell_mm`` (0.1 mm steps) at which every nest kind ``(chirality, twist)`` reaches ``depth`` belts."""

    def ok(cell: float) -> bool:
        return all(depth_limit(p, chirality=c, twist_deg=t, cell_mm=cell) >= depth for c, t in kinds)

    lo, hi = 0.0, max(p.cell_mm, 1.0)
    while not ok(hi):
        lo, hi = hi, hi * 2
    while hi - lo > 0.05:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return math.ceil(hi * 10) / 10


def period_mm(p: SpidronParams) -> float:
    """Lattice period: the nest width across flats, or the side of a spidron triangle."""
    return p.cell_mm * (TRIANGLE_SIDES if p.tiling == "triangular_spidron" else math.sqrt(3))


def _validate(p: SpidronParams) -> tuple[float, float, float, float]:
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.arm_mm < p.line_mm:
        raise ValueError(f"arm_mm {p.arm_mm:g} is thinner than line_mm {p.line_mm:g}; use arm_mm >= {p.line_mm:g}")
    if p.depth < 0:
        raise ValueError(f"depth must be >= 0 (0 = deepest printable), got {p.depth}")
    if p.cell_mm <= 0:
        raise ValueError(f"cell_mm must be > 0, got {p.cell_mm:g}")
    short = min(bounds[2] - bounds[0], bounds[3] - bounds[1])
    if period_mm(p) > short:
        largest = math.floor(short / period_mm(p) * p.cell_mm * 10) / 10
        raise ValueError(
            f"cell_mm {p.cell_mm:g} gives a {period_mm(p):.1f} mm {p.tiling} period, wider than the {short:g} mm"
            f" inner side, so the pattern would not repeat across the sheet (rule 4.4); use cell_mm <= {largest:g}"
        )
    return bounds


def _hex_nests(p: SpidronParams, bounds: tuple[float, float, float, float]) -> list[tuple[complex, int, float]]:
    """``(centre, chirality, twist)`` of every nest meeting the inner area; one nest sits on the sheet centre."""
    x0, y0, x1, y1 = bounds
    cx, cy = p.width_mm / 2, p.height_mm / 2
    pitch, radius = p.cell_mm * math.sqrt(3), p.cell_mm
    row = 1.5 * p.cell_mm
    half_w = (x1 - x0) / 2
    nests = []
    for r in range(math.floor((y0 - radius - cy) / row), math.ceil((y1 + radius - cy) / row) + 1):
        y = cy + r * row
        shift = pitch / 2 if r % 2 else 0.0
        for i in range(math.floor((x0 - radius - cx - shift) / pitch), math.ceil((x1 + radius - cx - shift) / pitch) + 1):
            x = cx + shift + i * pitch
            if x + radius <= x0 or x - radius >= x1 or y + radius <= y0 or y - radius >= y1:
                continue
            chirality = COUNTERCLOCKWISE if p.tiling == "spidron_nest" and r % 2 else CLOCKWISE
            twist = SWIRL_MAX_DEG * max(-1.0, min(1.0, (x - cx) / half_w)) if p.tiling == "swirl_offset" else 0.0
            nests.append((complex(x, y), chirality, twist))
    return nests


def _lattice_triangles(p: SpidronParams, bounds: tuple[float, float, float, float]) -> list[tuple[complex, complex, complex]]:
    """Lattice triangles of side ``TRIANGLE_SIDES * cell_mm`` meeting the inner area; a vertex sits on the sheet centre."""
    x0, y0, x1, y1 = bounds
    cx, cy = p.width_mm / 2, p.height_mm / 2
    side = p.cell_mm * TRIANGLE_SIDES
    row = side * math.sqrt(3) / 2

    def v(i: int, r: int) -> complex:
        return complex(cx + (i + r / 2) * side, cy + r * row)

    out = []
    for r in range(math.floor((y0 - cy) / row) - 1, math.ceil((y1 - cy) / row) + 1):
        for i in range(math.floor((x0 - cx) / side - r / 2) - 2, math.ceil((x1 - cx) / side - r / 2) + 3):
            for tri in ((v(i, r), v(i - 1, r + 1), v(i, r + 1)), (v(i, r), v(i, r + 1), v(i + 1, r))):
                xs, ys = [z.real for z in tri], [z.imag for z in tri]
                if min(xs) < x1 and max(xs) > x0 and min(ys) < y1 and max(ys) > y0:
                    out.append(tri)
    return out


def triangles(p: SpidronParams) -> tuple[list[Triangle], int]:
    """All drawn triangles of the sheet and the deepest belt count used; raises ``ValueError`` if too shallow."""
    bounds = _validate(p)
    if p.tiling == "triangular_spidron":
        nests: list[tuple[complex, int, float]] = []
        kinds = [(CLOCKWISE, 0.0)]
    else:
        nests = _hex_nests(p, bounds)
        kinds = sorted({(c, t) for _, c, t in nests})
    limits = {kind: depth_limit(p, chirality=kind[0], twist_deg=kind[1]) for kind in kinds}
    shallowest = min(limits.values())
    needed = max(p.depth, 1)
    if shallowest < needed:
        what = f"depth {p.depth}" if p.depth else "even the outer belt"
        hint = f"use depth <= {shallowest} or " if p.depth and shallowest >= 1 else "use "
        raise ValueError(
            f"cell_mm {p.cell_mm:g} is too small for {what} of the {p.tiling} nests: their triangles leave no"
            f" min_gap {p.min_gap_mm:g} mm hole inside {p.line_mm:g}/{p.arm_mm:g} mm borders;"
            f" {hint}cell_mm >= {_min_cell(p, needed, kinds):g}"
        )
    out: list[Triangle] = []
    if p.tiling == "triangular_spidron":
        depth = p.depth or shallowest
        for tri in _lattice_triangles(p, bounds):
            out.extend(spidron_triangle(tri, depth))
        return out, depth
    deepest = 0
    for centre, chirality, twist in nests:
        depth = p.depth or limits[(chirality, twist)]
        deepest = max(deepest, depth)
        out.extend(nest(centre, hexagon(centre, p.cell_mm), depth, chirality=chirality, twist_deg=twist))
    return out, deepest


def _cells(tris: Sequence[Triangle], p: SpidronParams, inner: ShapelyPolygon) -> list[ShapelyPolygon]:
    """Triangles with each edge pulled in by half its border's width beyond ``line_mm``, clipped to ``inner``."""
    cells = []
    for tri in tris:
        corners = inset(tri.corners, [(w - p.line_mm) / 2 for w in widths(tri, p)])
        if corners is None:
            continue
        cell = ShapelyPolygon([(z.real, z.imag) for z in corners]).intersection(inner)
        if not cell.is_empty:
            cells.append(cell)
    return cells


def generate(params: SpidronParams) -> Pattern:
    """Build the spidron pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    tris, depth = triangles(p)
    inner = box(*inner_bounds(p.width_mm, p.height_mm, p.frame_mm))
    holes = cells_to_holes(
        _cells(tris, p, inner),
        line_mm=p.line_mm,
        radius_mm=fillet_radius(0.0, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    material = 1 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    lo, hi = COVERAGE_RANGE
    if not lo <= material <= hi:
        raise ValueError(
            f"material covers {material:.1%} of the inner area, outside {lo:.0%}..{hi:.0%};"
            f" use a larger cell_mm or thinner line_mm / arm_mm"
        )
    meta: dict[str, object] = {
        "tiling": p.tiling,
        "cell_mm": round(p.cell_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "arm_mm": round(p.arm_mm, 4),
        "depth": depth,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "spidron", meta)
