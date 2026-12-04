"""Polyform tilings: periodic tilings of the plane by copies of one polyomino, polyiamond or polyhex.

A polyform is a union of edge-joined cells of a regular grid: unit squares (polyominoes), equilateral
triangles (polyiamonds) or regular hexagons (polyhexes). The tilings follow the catalogue of
single-polyform tilings in The Poly Pages, 'Tiling Patterns'
(http://www.recmath.com/PolyPages/PolyPages/Tiling.htm), and J. S. Myers' polyform tiling database
(https://www.polyomino.org.uk/mathematics/polyform-tiling); the three grids are the regular tilings
of 'Euclidean tilings by convex regular polygons'
(https://en.wikipedia.org/wiki/Euclidean_tilings_by_convex_regular_polygons).

Each tiling is a translation unit: a few pieces (cell lists) and a lattice of grid translations in
Hermite normal form, ``(a, 0)`` and ``(b, c)`` in cell index space. The pieces partition the unit
exactly when their cells hit every residue class of the lattice once (``unit_partitions``), so the
translated copies tile the plane without gaps or overlaps. Pieces are related only by translations,
half turns, mirrors and glides (the herringbone's upright and lying dominoes are mirror images too),
so no tiling has a centre of fourfold rotation: none holds the pinwheel of four hooked arms that
reads as a hooked cross:

* ``pentomino_p``: the P pentomino by translation alone, lattice ``(5, 0), (3, 1)``.
* ``pentomino_y``: the Y pentomino by translation alone, lattice ``(5, 0), (2, 1)``.
* ``tetromino_t_brick``: T tetrominoes paired with inverted ones into bands of height two, every band
  shifted half a period like a brick bond.
* ``hexomino_mix``: a chiral hexomino (a bar of four with one cell above an end and one below the
  next cell) and its mirror image interlocked in a 6 x 2 rectangle; the rectangles repeat in rows and
  columns, so left- and right-handed pieces mix into a maze-like weave.
* ``sphinx_free``: the sphinx hexiamond; a sphinx and its half turn fill a 3 x 2 parallelogram, the
  parallelograms fill a band, and alternate bands use the mirrored sphinx (both chiralities, so the
  free polyiamond), so the bands alternate in slant.
* ``polyiamond_v``: the V (chevron) hexiamond by translation, nested chevrons in zigzag columns.
* ``polyhex_bee``: the bee tetrahex (four hexagons in a rhombus) by translation.
* ``domino_herring``: the domino herringbone, upright and lying dominoes in diagonal steps.

Grid cells, in unit coordinates: square ``(i, j)`` is ``[i, i + 1] x [j, j + 1]``; triangle row ``j``
lies between ``y = j h`` and ``(j + 1) h`` (``h = sqrt(3) / 2``), with up triangle ``(i, j, 0)`` on base
``[i + j / 2, i + j / 2 + 1]`` and down triangle ``(i, j, 1)`` to its right; hexagon ``(q, r)`` (axial)
is centred on ``(q + r / 2, r h)`` with width 1 across flats. ``unit_mm`` scales the unit: square side,
triangle side or hexagon width across flats.

``seed`` picks one symmetry of the grid (a rotation by a multiple of 90 or 60 degrees, optionally
mirrored, so grid lines stay parallel to the sheet edges) and the lattice phase about the sheet
centre. Each piece clipped to the inner rectangle becomes one hole via ``cells_to_holes``, which
makes the contest rules hold by construction; the narrowest piece part, one cell, limits how small
``unit_mm`` may be.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import cells_to_holes, fillet_radius, hole_pattern, inner_bounds, inner_box
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

Tiling = Literal[
    "pentomino_p",
    "pentomino_y",
    "tetromino_t_brick",
    "hexomino_mix",
    "sphinx_free",
    "polyiamond_v",
    "polyhex_bee",
    "domino_herring",
]
Grid = Literal["square", "triangle", "hex"]
Cell = tuple[int, int, int]
"""``(i, j, k)``: grid indices and the sub-cell (0, or 1 for a down triangle)."""

H = math.sqrt(3) / 2
"""Row height of the triangle grid and row spacing of the hexagon grid, per unit."""

CORNER_MM = 0.8
"""Fillet radius of the white hole corners (raised to ``min_gap / 2`` if smaller)."""

HOLE_MARGIN_MM = 0.1
"""Extra cell in-diameter beyond border and fillet so every cell of a piece keeps its hole."""

MIN_REPEATS = 1.5
"""The largest piece must fit this many times across the smaller inner side, so the pattern visibly repeats."""

CELL_INRADIUS: dict[str, float] = {"square": 0.5, "triangle": 1 / (2 * math.sqrt(3)), "hex": 0.5}
"""In-radius of one grid cell per unit."""

SUB_CELLS: dict[str, int] = {"square": 1, "triangle": 2, "hex": 1}
"""Cells per grid index ``(i, j)``."""


@dataclass(frozen=True)
class Unit:
    """A translation unit: pieces of one polyform and the lattice ``(a, 0), (b, c)`` that repeats them."""

    grid: Grid
    polyform: str
    pieces: tuple[tuple[Cell, ...], ...]
    lattice: tuple[int, int, int]


def _cells(*cells: tuple[int, int]) -> tuple[Cell, ...]:
    return tuple((i, j, 0) for i, j in cells)


UNITS: dict[str, Unit] = {
    "pentomino_p": Unit(
        "square", "P pentomino", (_cells((0, 1), (0, 2), (1, 0), (1, 1), (1, 2)),), (5, 3, 1)
    ),
    "pentomino_y": Unit(
        "square", "Y pentomino", (_cells((0, 1), (1, 1), (2, 0), (2, 1), (3, 1)),), (5, 2, 1)
    ),
    "tetromino_t_brick": Unit(
        "square",
        "T tetromino",
        (_cells((0, 0), (1, 0), (2, 0), (1, 1)), _cells((3, 0), (2, 1), (3, 1), (4, 1))),
        (4, 2, 2),
    ),
    "hexomino_mix": Unit(
        "square",
        "hexomino",
        (
            _cells((0, 1), (1, 1), (2, 1), (2, 2), (3, 0), (3, 1)),
            _cells((4, 1), (4, 2), (5, 2), (5, 3), (6, 2), (7, 2)),
        ),
        (6, 0, 2),
    ),
    "sphinx_free": Unit(
        "triangle",
        "sphinx hexiamond",
        (
            ((0, 0, 1), (-2, 1, 1), (-1, 1, 0), (-1, 1, 1), (0, 1, 0), (0, 1, 1)),
            ((1, 0, 0), (1, 0, 1), (2, 0, 0), (2, 0, 1), (3, 0, 0), (1, 1, 0)),
            ((0, 3, 1), (0, 3, 0), (-1, 3, 1), (-1, 2, 1), (-1, 3, 0), (-2, 3, 1)),
            ((-1, 2, 0), (-2, 2, 1), (-2, 3, 0), (-2, 2, 0), (-3, 2, 1), (-3, 2, 0)),
        ),
        (3, 0, 4),
    ),
    "polyiamond_v": Unit(
        "triangle",
        "V hexiamond",
        (((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, -1, 1), (1, -1, 0), (1, -2, 1)),),
        (1, 0, 3),
    ),
    "polyhex_bee": Unit("hex", "bee tetrahex", (_cells((0, 1), (1, 1), (1, 0), (0, 2)),), (2, 0, 2)),
    "domino_herring": Unit("square", "domino", (_cells((0, 0), (0, 1)), _cells((1, 0), (2, 0))), (4, 1, 1)),
}


@dataclass(frozen=True)
class PolyformParams:
    tiling: Tiling = "pentomino_y"  # pentomino_p | pentomino_y | tetromino_t_brick | hexomino_mix | sphinx_free | polyiamond_v | polyhex_bee | domino_herring
    unit_mm: float = 7.0  # unit cell size: square side, triangle side or hexagon width across flats
    line_mm: float = 1.8  # width of the black border between neighbouring pieces
    seed: int = 0  # picks the grid symmetry (rotation/mirror) and the lattice phase about the sheet centre
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def residue(cell: Cell, lattice: tuple[int, int, int]) -> Cell:
    """Canonical representative of ``cell`` modulo the lattice ``(a, 0), (b, c)``."""
    i, j, k = cell
    a, b, c = lattice
    n = j // c
    return ((i - n * b) % a, j - n * c, k)


def unit_partitions(unit: Unit) -> bool:
    """True if the pieces cover every residue class of the lattice exactly once, i.e. tile the plane."""
    a, _, c = unit.lattice
    seen = [residue(cell, unit.lattice) for piece in unit.pieces for cell in piece]
    return len(seen) == len(set(seen)) == a * c * SUB_CELLS[unit.grid]


def to_xy(grid: Grid, i: float, j: float) -> tuple[float, float]:
    """Unit coordinates of grid index ``(i, j)``: square grids are Cartesian, the others skewed by 60 degrees."""
    return (i, j) if grid == "square" else (i + j / 2, j * H)


def cell_polygon(grid: Grid, cell: Cell) -> list[tuple[float, float]]:
    """Vertices of one grid cell in unit coordinates."""
    i, j, k = cell
    if grid == "square":
        return [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
    if grid == "triangle":
        x, y = to_xy(grid, i, j)
        if k == 0:
            return [(x, y), (x + 1, y), (x + 0.5, y + H)]
        return [(x + 1, y), (x + 1.5, y + H), (x + 0.5, y + H)]
    cx, cy = to_xy(grid, i, j)
    radius = 1 / math.sqrt(3)
    return [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in np.radians(30 + 60 * np.arange(6))]


def piece_polygon(grid: Grid, cells: tuple[Cell, ...]) -> ShapelyPolygon:
    """Outline of a piece in unit coordinates, without collinear vertices."""
    union = shapely.union_all([ShapelyPolygon(cell_polygon(grid, c)) for c in cells], grid_size=1e-9)
    return shapely.simplify(union, 1e-9)


@cache
def _templates(tiling: Tiling) -> tuple[np.ndarray, ...]:
    """Exterior rings (without the closing point) of the unit's pieces, in unit coordinates."""
    unit = UNITS[tiling]
    return tuple(np.asarray(piece_polygon(unit.grid, cells).exterior.coords[:-1]) for cells in unit.pieces)


def symmetries(grid: Grid) -> list[np.ndarray]:
    """Orthogonal 2x2 matrices of the grid's point group: rotations, then the mirrored rotations."""
    order = 4 if grid == "square" else 6
    out = []
    for mirror in (1.0, -1.0):
        for r in range(order):
            t = 2 * math.pi * r / order
            rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
            out.append(rot @ np.diag([mirror, 1.0]))
    return out


def tiles(
    tiling: Tiling,
    unit_mm: float,
    bounds: tuple[float, float, float, float],
    *,
    origin: tuple[float, float] = (0.0, 0.0),
    matrix: np.ndarray | None = None,
) -> Iterator[ShapelyPolygon]:
    """Unclipped pieces covering ``bounds`` ``(x0, y0, x1, y1)``.

    A unit point ``p`` lands on ``origin + unit_mm * matrix @ p``; ``matrix`` is an orthogonal grid
    symmetry (identity by default). Only pieces whose bounding box meets ``bounds`` are yielded.
    """
    unit = UNITS[tiling]
    m = np.eye(2) if matrix is None else matrix
    a, b, c = unit.lattice
    e2x, e2y = to_xy(unit.grid, b, c)
    templates = _templates(tiling)
    reach = max(float(np.hypot(*t.T).max()) for t in templates)
    x0, y0, x1, y1 = bounds
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) - origin
    local = corners @ m / unit_mm  # rows are m.T @ (corner - origin), m orthogonal
    (ux0, uy0), (ux1, uy1) = local.min(axis=0) - reach, local.max(axis=0) + reach
    for n in range(math.floor(uy0 / e2y), math.ceil(uy1 / e2y) + 1):
        shift = n * e2x
        for k in range(math.floor((ux0 - shift) / a), math.ceil((ux1 - shift) / a) + 1):
            offset = np.array([k * a + shift, n * e2y])
            for template in templates:
                pts = origin + unit_mm * (template + offset) @ m.T
                lo, hi = pts.min(axis=0), pts.max(axis=0)
                if lo[0] < x1 and hi[0] > x0 and lo[1] < y1 and hi[1] > y0:
                    yield ShapelyPolygon(pts)


def placement(tiling: Tiling, seed: int) -> tuple[np.ndarray, tuple[float, float]]:
    """The grid symmetry and the lattice phase (unit coordinates) that ``seed`` selects."""
    unit = UNITS[tiling]
    rng = random.Random(seed)
    matrix = rng.choice(symmetries(unit.grid))
    a, b, c = unit.lattice
    s, t = rng.random(), rng.random()
    e2x, e2y = to_xy(unit.grid, b, c)
    return matrix, (s * a + t * e2x, t * e2y)


def min_unit_mm(p: PolyformParams) -> float:
    """Smallest ``unit_mm`` whose cells keep a hole inside the border with filleted corners."""
    hole = p.line_mm + 2 * fillet_radius(CORNER_MM, p.min_gap_mm) + HOLE_MARGIN_MM
    return hole / (2 * CELL_INRADIUS[UNITS[p.tiling].grid])


def max_unit_mm(p: PolyformParams) -> float:
    """Largest ``unit_mm`` that repeats the largest piece ``MIN_REPEATS`` times across the inner area."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    extent = max(float((t.max(axis=0) - t.min(axis=0)).max()) for t in _templates(p.tiling))
    return min(x1 - x0, y1 - y0) / (MIN_REPEATS * extent)


def _validate(p: PolyformParams) -> None:
    if p.tiling not in UNITS:
        raise ValueError(f"unknown tiling {p.tiling!r}; use one of {', '.join(UNITS)}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    low, high = min_unit_mm(p), max_unit_mm(p)
    if p.unit_mm < low:
        raise ValueError(
            f"unit_mm {p.unit_mm:g} is too small for the {p.tiling} cells: the hole left inside the {p.line_mm:g} mm"
            f" border must be at least min_gap {p.min_gap_mm:g} mm wide; use unit_mm >= {math.ceil(low * 10) / 10:g}"
        )
    if p.unit_mm > high:
        raise ValueError(
            f"unit_mm {p.unit_mm:g} is too large: the {p.tiling} pieces would not repeat {MIN_REPEATS} times across"
            f" the inner area; use unit_mm <= {math.floor(high * 10) / 10:g}"
        )


def generate(params: PolyformParams) -> Pattern:
    """Build the polyform pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    matrix, phase = placement(p.tiling, p.seed)
    origin = (p.width_mm / 2 + p.unit_mm * (matrix @ phase)[0], p.height_mm / 2 + p.unit_mm * (matrix @ phase)[1])
    pieces = tiles(p.tiling, p.unit_mm, inner.bounds, origin=origin, matrix=matrix)
    cells = [clipped for clipped in (piece.intersection(inner) for piece in pieces) if not clipped.is_empty]
    holes = cells_to_holes(
        cells,
        line_mm=p.line_mm,
        radius_mm=fillet_radius(CORNER_MM, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    material = 1 - sum(ShapelyPolygon(hole).area for hole in holes) / inner.area
    lo, hi = COVERAGE_RANGE
    if not lo <= material <= hi:
        raise ValueError(
            f"material fraction {material:.2f} is outside {lo:g}..{hi:g}; adjust line_mm {p.line_mm:g}"
            f" or unit_mm {p.unit_mm:g} (a thinner line or larger unit lowers it)"
        )
    meta: dict[str, object] = {
        "tiling": p.tiling,
        "polyform": UNITS[p.tiling].polyform,
        "unit_mm": round(p.unit_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "polyform", meta)
