"""Depth-limited fractals cut as white holes: Sierpinski carpet, triangle and pentagon, Vicsek cross,
Cantor dust, T-square, hexaflake, pentaflake, Koch snowflake tiling, Koch snowflake lattice and H-tree.

Variants after https://en.wikipedia.org/wiki/List_of_fractals_by_Hausdorff_dimension.

The infinite fractals shrink below the printable minimum, so each is cut off at a finite ``depth``.
Motifs are laid out over the inner area with ``repeat`` motifs per row (``0`` = auto: the kind's
``AUTO_REPEAT`` count, lowered until the motifs still hold ``AUTO_MIN_DEPTH`` levels, so the sheet
shows a repeating pattern rather than one centred motif):

* square motifs (carpet, Vicsek, Cantor dust, T-square, H-tree) on a grid, stretched to the rect
  per axis;
* triangle rows (up/down triangles alternating, each row the mirror of the one above, i.e. a
  triangular lattice) stretched to fit the height; the triangles at the row ends are clipped in half;
* flat-topped hexagons tiling the plane, ``repeat`` whole columns across the width;
* pentagons in strips of up and down pentagons sharing edges, ``repeat`` up/down pairs across the
  width; the strips stack edge to edge and the gaps between the pentagons are removed cells too;
* Koch snowflakes on a triangular lattice touching tip to tip, ``repeat`` per row; the gaps between
  them (smaller snowflakes in the limit, the two-size Koch tiling) stay black.

Every level removes cells from the cells kept by the previous one:

* carpet: the centre ninth of every kept square;
* Vicsek: the four corner ninths of every kept square (the kept cross recurses);
* Cantor dust: the five cross ninths of every kept square (the corner ninths recurse);
* triangle: the middle triangle (joining the edge midpoints) of every kept triangle;
* T-square: a half-size square centred on every free corner of the last squares (the first one
  centred in the motif); each new square minus its parent is an L-shaped cell;
* hexaflake: the 12 triangles between the 7 third-size hexagons (centre and corners) kept;
* pentaflake: the 5 edge notches between the 6 kept pentagons (corners and inverted centre), scaled
  by ``1 / (1 + phi)``; the Sierpinski pentagon also removes the inverted centre pentagon.

Removed cells become holes with ``cells_to_holes``: each is inset by half ``line_mm`` and opened
with the fillet radius. Removed cells touching at single points (Sierpinski vertices, hexaflake and
pentagon contacts, snowflake tips) thus keep a full ``line_mm`` bridge, and the black stays one
region because the holes are disjoint and away from the frame.

The H-tree is a black stroke network instead: an H whose four tips are the centres of the H's of
the motif quadrants, every stroke ``line_mm`` wide. The corner leaves extend their bars sideways
to the motif edge, chaining every row of trees to the frame; the white complement is opened.

The Koch snowflake lattice (``koch_lattice``) is a stroke network too: the outlines of the same
tip-to-tip snowflakes, ``line_mm`` wide with round joins, so the snowflakes and the gaps between them
(the small snowflakes of the two-size Koch tiling) are both cut out. Insetting the gaps as cells
instead would mitre the 60 degree snowflake tips into spikes thinner than the minimum feature.

``depth = 0`` picks the deepest level whose smallest removed cell (for the H-tree: the gap between
the closest parallel strokes) still holds a hole after the inset and opening. The last Koch lattice
bumps open into their snowflake, so only their 60 degree tip is rounded by the opening: a bump of
inradius ``r`` keeps a hole reaching ``3 (r - line_mm / 2) - radius`` into it, which allows smaller,
denser snowflakes than a closed cell would.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import shapely
from shapely.geometry import MultiLineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import (
    QUAD_SEGS,
    cells_to_holes,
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
from decor_plate.validate import COVERAGE_RANGE

Kind = Literal[
    "carpet",
    "triangle",
    "vicsek",
    "cantor",
    "tsquare",
    "hexaflake",
    "pentaflake",
    "sierpinski_pentagon",
    "koch",
    "koch_lattice",
    "htree",
]
Point = tuple[float, float]
Square = tuple[float, float, float, float]
"""``(x, y, width, height)`` of a (stretched) square cell."""
Triangle = tuple[Point, Point, Point]
Poly = tuple[Point, ...]
"""Vertices of a convex polygon in cyclic order."""
Segment = tuple[Point, Point]
Split = Callable[[Poly], tuple[list[Poly], list[Poly]]]
"""One level of a polygon fractal: ``(kept children, removed cells)`` of a kept polygon."""

HOLE_MARGIN_MM = 0.1
"""Extra cell in-diameter beyond border and fillet so the smallest removed cells keep a visible hole."""

REMOVED_NINTHS: dict[str, frozenset[tuple[int, int]]] = {
    "carpet": frozenset({(1, 1)}),
    "vicsek": frozenset({(0, 0), (0, 2), (2, 0), (2, 2)}),
    "cantor": frozenset({(1, 0), (0, 1), (1, 1), (2, 1), (1, 2)}),
}
"""``(column, row)`` of the ninths each level removes from a kept square."""

SQUARE_KINDS = frozenset({*REMOVED_NINTHS, "tsquare", "htree"})
"""Kinds laid out on the stretched square motif grid."""

PENTAGON_KINDS = frozenset({"pentaflake", "sierpinski_pentagon"})
KOCH_KINDS = frozenset({"koch", "koch_lattice"})
"""Kinds built from the tip-to-tip Koch snowflakes on a triangular lattice."""

SQRT3 = math.sqrt(3)
PENTAGON_RATIO = (3 - math.sqrt(5)) / 2
"""``1 / (1 + phi)``: corner pentagons of this scale touch their neighbours and the inverted centre one."""
COS36, SIN36 = math.cos(math.radians(36)), math.sin(math.radians(36))
COS54, SIN54 = SIN36, COS36

AUTO_REPEAT: dict[str, int] = {
    "carpet": 3,
    "triangle": 3,
    "vicsek": 3,
    "cantor": 3,
    "tsquare": 3,
    "hexaflake": 2,
    "pentaflake": 2,
    "sierpinski_pentagon": 2,
    "koch": 3,
    "koch_lattice": 5,
    "htree": 2,
}
"""Motifs per row picked by ``repeat = 0`` when they are big enough."""
AUTO_MIN_DEPTH = 2
"""Levels the auto-repeat motifs must still hold (or the requested ``depth``, if deeper)."""


@dataclass(frozen=True)
class FractalParams:
    kind: Kind = "carpet"  # carpet, triangle (alternating up/down rows), vicsek cross, cantor dust, tsquare, hexaflake, pentaflake, sierpinski_pentagon, koch snowflake tiling, koch_lattice snowflake outlines, htree strokes
    depth: int = 0  # recursion levels; 0 = deepest level whose smallest hole and smallest bar both stay printable
    repeat: int = 0  # motifs per row; 0 = auto (3 for squares/triangles/koch, 5 for koch_lattice, 2 for flakes/htree, fewer if too small)
    line_mm: float = 1.8  # black border kept around every removed cell (H-tree: stroke width)
    corner_mm: float = 0.6  # fillet radius of the hole corners
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _inner_width(p: FractalParams) -> float:
    x0, _, x1, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return x1 - x0


def _motif_size(p: FractalParams) -> tuple[float, float, int]:
    """``(motif width, motif/row height, rows)`` of the square/triangle motif grid fitted to the inner area."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    w, h = x1 - x0, y1 - y0
    motif_w = w / p.repeat
    natural_h = motif_w * SQRT3 / 2 if p.kind == "triangle" else motif_w
    rows = max(1, round(h / natural_h))
    return motif_w, h / rows, rows


def _hex_radius(p: FractalParams) -> float:
    """Circumradius of the flat-topped hexagons: ``repeat`` whole columns span the inner width."""
    return _inner_width(p) / (2 + 1.5 * (p.repeat - 1))


def _pentagon_apothem(p: FractalParams) -> float:
    """Apothem ``a`` of the pentagons: ``repeat`` up/down pairs (``4 a cos 54`` wide each) span the inner width."""
    return _inner_width(p) / (4 * COS54 * p.repeat)


def _koch_pitch(p: FractalParams) -> float:
    """Distance between neighbouring snowflake centres (= tip-to-tip diameter): ``repeat`` per row."""
    return _inner_width(p) / p.repeat


def _smallest_inradius(p: FractalParams, depth: int) -> float:
    """Inradius of the smallest cell removed at ``depth`` (for a stretched square: half its short side)."""
    if p.kind == "hexaflake":  # triangles of a third of the kept hexagon's side
        return _hex_radius(p) / 3**depth / (2 * SQRT3)
    if p.kind in PENTAGON_KINDS:  # golden notch with legs r * side of its pentagon: inradius side * r^2 * sin 36
        side = 2 * _pentagon_apothem(p) * SIN36 / COS36
        return side * PENTAGON_RATIO ** (depth + 1) * SIN36
    if p.kind in KOCH_KINDS:  # the last bumps: equilateral triangles of side L / 3^depth, L = pitch * sqrt(3) / 2
        return _koch_pitch(p) / 4 / 3**depth
    motif_w, motif_h, _ = _motif_size(p)
    if p.kind == "triangle":
        base, height = motif_w / 2**depth, motif_h / 2**depth
        return base * height / (base + 2 * math.hypot(height, base / 2))
    if p.kind in ("tsquare", "htree"):
        # T-square: the first square is half the motif, later L cells have arms half their square's side;
        # H-tree: half the gap between the closest parallel strokes, a quarter of the leaf H's cell
        if p.kind == "tsquare" and depth == 1:
            return min(motif_w, motif_h) / 4
        return min(motif_w, motif_h) / 2 ** (depth + 2)
    return min(motif_w, motif_h) / 3**depth / 2


def _max_depth(p: FractalParams) -> int:
    """Deepest level whose smallest removed cell survives the ``line_mm / 2`` inset and the opening.

    Koch lattice bumps are open to their snowflake: the opening only rounds their tip, so a third of it is enough.
    """
    radius = fillet_radius(p.corner_mm, p.min_gap_mm)
    opening = radius / 3 if p.kind == "koch_lattice" else radius
    required = p.line_mm / 2 + opening + HOLE_MARGIN_MM / 2
    depth = 0
    while _smallest_inradius(p, depth + 1) >= required:
        depth += 1
    return depth


def _auto_repeat(p: FractalParams) -> int:
    """The largest repeat up to the kind's ``AUTO_REPEAT`` whose motifs hold ``AUTO_MIN_DEPTH`` (or ``depth``) levels."""
    needed = max(p.depth, AUTO_MIN_DEPTH)
    for repeat in range(AUTO_REPEAT[p.kind], 1, -1):
        if _max_depth(replace(p, repeat=repeat)) >= needed:
            return repeat
    return 1


def _validate(params: FractalParams) -> tuple[FractalParams, int]:
    """Check the params and return them with the effective repeat, plus the effective depth."""
    if params.line_mm < params.min_feature_mm:
        raise ValueError(
            f"line_mm {params.line_mm:g} is thinner than min_feature {params.min_feature_mm:g} mm;"
            f" use line_mm >= {params.min_feature_mm:g}"
        )
    if params.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {params.corner_mm:g}")
    if params.repeat < 0:
        raise ValueError(f"repeat must be >= 0 (0 = auto), got {params.repeat}")
    if params.depth < 0:
        raise ValueError(f"depth must be >= 0 (0 = deepest printable), got {params.depth}")
    p = params if params.repeat else replace(params, repeat=_auto_repeat(params))
    max_depth = _max_depth(p)
    if max_depth == 0:
        raise ValueError(
            f"repeat {p.repeat} makes the {p.kind} motifs too small for one level with line {p.line_mm:g} mm,"
            f" corner {p.corner_mm:g} mm and min_gap {p.min_gap_mm:g} mm; use a smaller repeat"
        )
    if p.depth > max_depth:
        raise ValueError(
            f"depth {p.depth} is too deep: the smallest {p.kind} holes would close up below min_gap"
            f" {p.min_gap_mm:g} mm; use depth <= {max_depth}"
        )
    return p, p.depth or max_depth


def _square_cells(motif: Square, removed: frozenset[tuple[int, int]], depth: int) -> list[ShapelyPolygon]:
    """Cells removed from one square motif over ``depth`` levels, shallowest first."""
    cells: list[ShapelyPolygon] = []
    kept = [motif]
    for _ in range(depth):
        next_kept: list[Square] = []
        for x, y, w, h in kept:
            w, h = w / 3, h / 3
            for i in range(3):
                for j in range(3):
                    sub = (x + i * w, y + j * h, w, h)
                    if (i, j) in removed:
                        cells.append(box(sub[0], sub[1], sub[0] + w, sub[1] + h))
                    else:
                        next_kept.append(sub)
        kept = next_kept
    return cells


def _square_box(square: Square) -> ShapelyPolygon:
    x, y, w, h = square
    return box(x, y, x + w, y + h)


def _tsquare_cells(motif: Square, depth: int) -> list[ShapelyPolygon]:
    """T-square cells of one motif: the centred half-size square, then L-shaped new-square-minus-parent cells.

    Each level centres a half-size square on every corner of the last squares except the corner
    pointing back into its parent.
    """
    x, y, w, h = motif
    first = (x + w / 4, y + h / 4, w / 2, h / 2)
    cells = [_square_box(first)]
    kept: list[tuple[Square, tuple[int, int] | None]] = [(first, None)]  # square, corner of its parent
    for _ in range(depth - 1):
        next_kept: list[tuple[Square, tuple[int, int] | None]] = []
        for square, grown_at in kept:
            sx, sy, sw, sh = square
            parent = _square_box(square)
            for i in (0, 1):
                for j in (0, 1):
                    if grown_at == (1 - i, 1 - j):
                        continue
                    child = (sx + i * sw - sw / 4, sy + j * sh - sh / 4, sw / 2, sh / 2)
                    cells.append(_square_box(child).difference(parent))
                    next_kept.append((child, (i, j)))
        kept = next_kept
    return cells


def _midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _scaled(poly: Poly, origin: Point, factor: float) -> Poly:
    """``poly`` scaled by ``factor`` about ``origin`` (a negative factor also turns it half round)."""
    ox, oy = origin
    return tuple((ox + factor * (x - ox), oy + factor * (y - oy)) for x, y in poly)


def _centroid(poly: Poly) -> Point:
    return (sum(x for x, _ in poly) / len(poly), sum(y for _, y in poly) / len(poly))


def _sierpinski_split(tri: Poly) -> tuple[list[Poly], list[Poly]]:
    """The three corner half-size triangles are kept, the middle one (joining the edge midpoints) removed."""
    a, b, c = tri
    ab, bc, ca = _midpoint(a, b), _midpoint(b, c), _midpoint(c, a)
    return [(a, ab, ca), (ab, b, bc), (ca, bc, c)], [(ab, bc, ca)]


def _hexaflake_split(hexagon: Poly) -> tuple[list[Poly], list[Poly]]:
    """Seven third-size hexagons (centre and corners) are kept; they touch at points around 12 removed triangles.

    Around contact ``k`` of the corner hexagons ``k`` and ``k + 1`` lie an inner triangle (towards the
    centre hexagon) and an outer one (on the parent's edge).
    """
    c = _centroid(hexagon)
    centre = _scaled(hexagon, c, 1 / 3)
    corners = [_scaled(hexagon, v, 1 / 3) for v in hexagon]
    removed: list[Poly] = []
    for k, v in enumerate(hexagon):
        n = (k + 1) % 6
        w = hexagon[n]
        contact = ((v[0] + w[0] + c[0]) / 3, (v[1] + w[1] + c[1]) / 3)
        removed.append((centre[k], contact, centre[n]))
        removed.append((corners[k][n], contact, corners[n][k]))
    return [centre, *corners], removed


def _pentagon_parts(pentagon: Poly) -> tuple[list[Poly], Poly, list[Poly]]:
    """``(corner pentagons, inverted centre pentagon, edge notches)`` of one regular pentagon.

    The corner pentagons, scaled by ``1 / (1 + phi)`` about each vertex, touch each other at the
    vertices of the inverted centre pentagon of the same size; notch ``k`` is the golden triangle
    between corner pentagons ``k``, ``k + 1`` and the parent's edge.
    """
    r = PENTAGON_RATIO
    corners = [_scaled(pentagon, v, r) for v in pentagon]
    centre = _scaled(pentagon, _centroid(pentagon), -r)
    notches: list[Poly] = [(corners[k][(k + 1) % 5], centre[(k + 3) % 5], corners[(k + 1) % 5][k]) for k in range(5)]
    return corners, centre, notches


def _pentaflake_split(pentagon: Poly) -> tuple[list[Poly], list[Poly]]:
    corners, centre, notches = _pentagon_parts(pentagon)
    return [*corners, centre], notches


def _sierpinski_pentagon_split(pentagon: Poly) -> tuple[list[Poly], list[Poly]]:
    corners, centre, notches = _pentagon_parts(pentagon)
    return corners, [*notches, centre]


def _flake_cells(motif: Poly, depth: int, split: Split) -> list[Poly]:
    """Cells removed from one polygon motif over ``depth`` levels, shallowest first."""
    cells: list[Poly] = []
    kept = [motif]
    for _ in range(depth):
        next_kept: list[Poly] = []
        for poly in kept:
            children, removed = split(poly)
            next_kept.extend(children)
            cells.extend(removed)
        kept = next_kept
    return cells


def _square_motifs(p: FractalParams, motif_w: float, motif_h: float, rows: int) -> list[Square]:
    x0, y0, _, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return [(x0 + i * motif_w, y0 + j * motif_h, motif_w, motif_h) for j in range(rows) for i in range(p.repeat)]


def _triangle_motifs(p: FractalParams, motif_w: float, row_h: float, rows: int) -> list[Triangle]:
    """Triangular lattice rows: ``2 * repeat - 1`` whole triangles plus a half-outside one at each end."""
    x0, y0, _, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    half = motif_w / 2
    motifs: list[Triangle] = []
    for r in range(rows):
        top, bottom = y0 + r * row_h, y0 + (r + 1) * row_h
        for j in range(-1, 2 * p.repeat):
            left = x0 + j * half
            if (j + r) % 2:  # pointing down: base on top
                motifs.append(((left, top), (left + motif_w, top), (left + half, bottom)))
            else:
                motifs.append(((left + half, top), (left + motif_w, bottom), (left, bottom)))
    return motifs


def _lattice(p: FractalParams, origin: Point, step: float, offset: Point, reach: float) -> list[Point]:
    """Points ``origin + i * (step, 0) + j * offset`` within ``reach`` of the inner area."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    ox, oy = origin
    dx, dy = offset
    j_range = sorted(((y0 - reach - oy) / dy, (y1 + reach - oy) / dy))
    points: list[Point] = []
    for j in range(math.floor(j_range[0]), math.ceil(j_range[1]) + 1):
        rx, ry = ox + j * dx, oy + j * dy
        if not y0 - reach <= ry <= y1 + reach:
            continue
        for i in range(math.floor((x0 - reach - rx) / step), math.ceil((x1 + reach - rx) / step) + 1):
            points.append((rx + i * step, ry))
    return points


def _regular(centre: Point, radius: float, sides: int, start_deg: float) -> Poly:
    cx, cy = centre
    angles = (math.radians(start_deg + 360 * k / sides) for k in range(sides))
    return tuple((cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles)


def _hexagons(p: FractalParams) -> list[Poly]:
    """Flat-topped hexagon tiling: one column touches the left inner edge, its centre row is vertically centred."""
    x0, y0, _, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    s = _hex_radius(p)
    centres = _lattice(p, (x0 + s, (y0 + y1) / 2), 3 * s, (1.5 * s, SQRT3 * s / 2), s)
    return [_regular(c, s, 6, 0) for c in centres]


def _pentagons(p: FractalParams) -> list[Poly]:
    """Strips of up/down pentagons sharing edges, stacked so each down pentagon's top edge carries an up one.

    The middle up pentagon's bounding box is centred on the inner area.
    """
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    a = _pentagon_apothem(p)
    radius = a / COS36
    down = (2 * a * COS54, -2 * a * SIN54)  # across the up pentagon's upper right edge
    origin = ((x0 + x1) / 2, (y0 + y1) / 2 + (radius - a) / 2)
    ups = _lattice(p, origin, 4 * a * COS54, (down[0], down[1] - 2 * a), 2 * radius)
    return [
        pentagon
        for x, y in ups
        for pentagon in (_regular((x, y), radius, 5, -90), _regular((x + down[0], y + down[1]), radius, 5, 90))
    ]


def _koch_snowflake(centre: Point, side: float, depth: int) -> Poly:
    """Koch snowflake grown ``depth`` times from the triangle of ``side`` with a vertex pointing right."""
    points = list(_regular(centre, side / SQRT3, 3, 0))
    cos60, sin60 = 0.5, -SQRT3 / 2  # turn by -60 degrees: the bump points out of the triangle
    for _ in range(depth):
        grown: list[Point] = []
        for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1], strict=True):
            dx, dy = (bx - ax) / 3, (by - ay) / 3
            first = (ax + dx, ay + dy)
            peak = (first[0] + dx * cos60 - dy * sin60, first[1] + dx * sin60 + dy * cos60)
            grown.extend(((ax, ay), first, peak, (ax + 2 * dx, ay + 2 * dy)))
        points = grown
    return tuple(points)


def _koch_snowflakes(p: FractalParams, depth: int) -> list[Poly]:
    """Snowflakes on a triangular lattice of pitch ``D`` (side ``D * sqrt(3) / 2``), one centred on the inner area."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    pitch = _koch_pitch(p)
    centres = _lattice(p, ((x0 + x1) / 2, (y0 + y1) / 2), pitch, (pitch / 2, pitch * SQRT3 / 2), pitch / 2)
    return [_koch_snowflake(c, pitch * SQRT3 / 2, depth) for c in centres]


def _koch_lattice_strokes(p: FractalParams, depth: int) -> BaseGeometry:
    """Outlines of the tip-to-tip snowflakes as one stroke network, ``line_mm`` wide with round joins.

    Round joins keep the 60 degree snowflake tips poking into the gaps a full ``line_mm`` wide.
    """
    rings = shapely.get_exterior_ring([ShapelyPolygon(flake) for flake in _koch_snowflakes(p, depth)])
    return shapely.union_all(shapely.buffer(rings, p.line_mm / 2, quad_segs=QUAD_SEGS, join_style="round"))


def _clipped(cells: list[Poly], inner: ShapelyPolygon) -> list[BaseGeometry]:
    clipped = shapely.intersection([ShapelyPolygon(cell) for cell in cells], inner)
    return [cell for cell in clipped if not cell.is_empty]


def _cells(p: FractalParams, depth: int) -> list[BaseGeometry]:
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    if p.kind == "hexaflake":
        return _clipped([c for h in _hexagons(p) for c in _flake_cells(h, depth, _hexaflake_split)], inner)
    if p.kind in PENTAGON_KINDS:
        pentagons = _pentagons(p)
        split = _pentaflake_split if p.kind == "pentaflake" else _sierpinski_pentagon_split
        gaps = shapely.get_parts(inner.difference(shapely.union_all([ShapelyPolygon(q) for q in pentagons]))).tolist()
        return gaps + _clipped([c for pentagon in pentagons for c in _flake_cells(pentagon, depth, split)], inner)
    if p.kind == "koch":
        return _clipped(_koch_snowflakes(p, depth), inner)
    motif_w, motif_h, rows = _motif_size(p)
    if p.kind == "triangle":
        motifs = _triangle_motifs(p, motif_w, motif_h, rows)
        return _clipped([c for motif in motifs for c in _flake_cells(motif, depth, _sierpinski_split)], inner)
    squares = _square_motifs(p, motif_w, motif_h, rows)
    if p.kind == "tsquare":
        return [cell for motif in squares for cell in _tsquare_cells(motif, depth)]
    removed = REMOVED_NINTHS[p.kind]
    return [cell for motif in squares for cell in _square_cells(motif, removed, depth)]


def _htree_segments(motif: Square, depth: int) -> list[Segment]:
    """The H of the motif (bar half the width, legs half the height) and, recursively, of its quadrants.

    The quadrant H's are centred on the four tips of the H's legs.
    """
    x, y, w, h = motif
    cx, cy = x + w / 2, y + h / 2
    left, right, top, bottom = cx - w / 4, cx + w / 4, cy - h / 4, cy + h / 4
    segments: list[Segment] = [
        ((left, cy), (right, cy)),
        ((left, top), (left, bottom)),
        ((right, top), (right, bottom)),
    ]
    if depth > 1:
        for qx in (x, cx):
            for qy in (y, cy):
                segments.extend(_htree_segments((qx, qy, w / 2, h / 2), depth - 1))
    return segments


def _htree_anchors(motif: Square, depth: int, overlap: float) -> list[Segment]:
    """Bars of the four corner leaf H's extended sideways past the motif edge (into the neighbour or frame)."""
    x, y, w, h = motif
    leaf_w, leaf_h = w / 2 ** (depth - 1), h / 2 ** (depth - 1)
    left, right = x + leaf_w / 4, x + w - leaf_w / 4
    rows = (y + leaf_h / 2, y + h - leaf_h / 2)
    return [((left, r), (x - overlap, r)) for r in rows] + [((right, r), (x + w + overlap, r)) for r in rows]


def _htree_strokes(p: FractalParams, depth: int) -> BaseGeometry:
    motif_w, motif_h, rows = _motif_size(p)
    segments = [
        segment
        for motif in _square_motifs(p, motif_w, motif_h, rows)
        for segment in (*_htree_segments(motif, depth), *_htree_anchors(motif, depth, p.line_mm / 2))
    ]
    return MultiLineString(segments).buffer(p.line_mm / 2, cap_style="flat", join_style="mitre")


STROKES: dict[str, Callable[[FractalParams, int], BaseGeometry]] = {
    "htree": _htree_strokes,
    "koch_lattice": _koch_lattice_strokes,
}
"""Kinds drawn as a black stroke network; the white between the strokes is opened into holes."""


def generate(params: FractalParams) -> Pattern:
    """Build the fractal pattern; raises ``ValueError`` if the minimum feature/gap or coverage rules cannot be met."""
    p, depth = _validate(params)
    radius = fillet_radius(p.corner_mm, p.min_gap_mm)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    if p.kind in STROKES:
        holes = strokes_to_holes(STROKES[p.kind](p, depth), inner, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    else:
        holes = cells_to_holes(_cells(p, depth), line_mm=p.line_mm, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    cut = shapely.area([ShapelyPolygon(h) for h in holes]).sum() / inner.area
    min_cut = 1 - COVERAGE_RANGE[1]
    if cut < min_cut:
        raise ValueError(
            f"the {p.kind} holes cut only {cut:.1%} of the inner area (at least {min_cut:.0%} needed);"
            f" use a smaller repeat or a thinner line"
        )
    max_cut = 1 - COVERAGE_RANGE[0]
    if cut > max_cut:
        raise ValueError(
            f"the {p.kind} holes cut {cut:.1%} of the inner area (at most {max_cut:.0%} allowed);"
            f" use a larger repeat or a thicker line"
        )
    meta: dict[str, object] = {
        "kind": p.kind,
        "depth": depth,
        "repeat": p.repeat,
        "line_mm": round(p.line_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "fractal", meta)
