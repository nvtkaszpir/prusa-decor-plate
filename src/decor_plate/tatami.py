"""Tatami tilings: auspicious floors of 2:1 mats and 1:1 half mats where no four mats meet at a point.

A tatami tiling covers a rectangle of unit squares with dimers (2:1 mats) and monomers (1:1 half
mats) so that no four tile corners meet, every junction is a T; Japanese rooms laid this way are
'auspicious' (shugijiki), while the grid layout with + junctions is the inauspicious one (fushugijiki).
Sources:

* A. Erickson, F. Ruskey, J. Woodcock, M. Schurch, 'Monomer-dimer tatami tilings of rectangular
  regions', Electronic Journal of Combinatorics 18(1) (2011) #P109
  (https://www.combinatorics.org/ojs/index.php/eljc/article/view/v18i1p109): every tatami tiling of
  a rectangle is a T-diagram, regions of horizontal or vertical running bond separated by rays
  (skinny herringbone staircases running diagonally to the border) that start at sources: a
  bidimer (two mats sharing a long side) or a vortex (four mats wheeling around a half mat) inside,
  a loner or vee (half mats) on the border. Interior half mats occur only at vortex centres.
* F. Ruskey, J. Woodcock, 'Counting fixed-height tatami tilings', Electronic Journal of Combinatorics
  16 (2009) #R126 (https://webhome.cs.uvic.ca/~ruskey/Publications/Tatami/Tatami.html): tilings of
  strips with a fixed number of rows and their transfer-matrix (generating function) enumeration.
* D. E. Knuth, The Art of Computer Programming 4, fascicle 1B (2009), which names them tatami
  tilings; 'Tatami' (https://en.wikipedia.org/wiki/Tatami) for the auspicious room layouts.

The inner area is fitted with ``nx x ny`` half mats, the nearest whole numbers to ``mat_mm`` (mats are
``2 x 1`` of these units, so very slightly anisotropic). Tiles live on a grid of half units, so a mat
is 4 x 2 cells and a half mat 2 x 2; each tile clipped to the inner area becomes one hole through
``cells_to_holes`` with the seam as border line, so the contest rules hold by construction. Layouts:

* ``running_bond``: horizontal running bond (Erickson et al. figure 1b); rows alternate by half a mat,
  so their ends alternate between a whole mat and a half mat (jagged borders).
* ``herringbone_tatami``: the herringbone (figure 1c), i.e. rays packed side by side: diagonal bands
  two units wide alternate between horizontal and vertical mats.
* ``auspicious_random``: a seeded T-diagram, either one bidimer source at a random spot whose four
  rays split the floor into horizontal running bond north and south and vertical running bond east
  and west, or parallel rays: diagonal bands of random width alternating horizontal and vertical bond.
  Both follow from the plane models below, clipped to the border (clipping keeps the tatami
  condition and turns cut mats into the border half mats of loner and vee sources).
* ``vertical_strips``: strips of horizontal running bond side by side with strips of vertical running
  bond. A straight vertical border between the two bonds would make four corners meet, so the
  vertical strips are shifted a quarter mat: their seams fall on odd half units and never meet the
  rows of the horizontal strips, whose ends then need half mats.
* ``mixed_halfmats``: courses two or three units high, each a random tatami tiling of its own strip
  (half mats only on the course's top and bottom rows) sampled by a weighted transfer matrix over
  column states; alternate courses are shifted a quarter mat so seams never meet across courses and
  the half mats can sit all over the sheet.

Along the frame the two shifted layouts cut some pieces down to half a unit across, which is why they
need ``mat_mm`` twice as large as the unit-grid layouts.

Plane models (``(x, y)`` cell indices, ``s = x + y``, ``d = x - y``): the running bond starts a mat
wherever ``s`` is even. In the band model diagonal ``s`` lies in band ``s // 2`` and a band of either
orientation starts its mats (left or top cell) where ``s`` is even, so any sequence of horizontal and
vertical bands is tatami (each band border is a ray). The bidimer model centred on a grid point
takes north ``s <= -1, d >= 0`` and south ``s >= -1, d <= 0`` as horizontal bond starting at even and
odd ``s``, east ``s >= 0, d >= 1`` and west ``s <= -2, d <= -1`` as vertical bond starting at even and
odd ``s``; the two mats at the centre form the bidimer. A seeded symmetry of the square (rotation or
mirror) and offset place a model on the grid.

Vortices are excluded on purpose: four mats wheeling around a half mat are rotation-only four-arm
figures, and although the mats stay separate plain rectangles (the classic 4.5-mat room), the
pinwheel of seams around the half mat is avoided to stay clear of anything resembling a hooked
cross. The plane models contain no vortex, and the course sampler allows half mats only on the
course's top and bottom rows, where no vortex can be centred.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from typing import Literal, get_args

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

Layout = Literal["running_bond", "auspicious_random", "vertical_strips", "herringbone_tatami", "mixed_halfmats"]
Tile = tuple[int, int, int, int]
"""``(x0, y0, x1, y1)`` on the half-unit grid: a mat is 4 x 2 or 2 x 4 cells, a half mat 2 x 2."""
Cell = tuple[int, int]
Partner = Callable[[int, int], Cell]
"""Plane model: the other cell of the mat covering a cell."""
Matrix = tuple[int, int, int, int]
"""``(a, b, c, d)`` of the orthogonal matrix ``[[a, b], [c, d]]``."""
Fill = tuple[tuple[str, ...], int, int, int]
"""One way to cover a course column: per-row tile kinds, mats sticking right, vertical joins, half mats."""

LAYOUTS: tuple[str, ...] = get_args(Layout)
FINE_LAYOUTS = ("vertical_strips", "mixed_halfmats")
"""Layouts with quarter-mat shifts, whose border pieces may be half a unit thin."""

CORNER_MM = 0.6
"""Fillet radius of the white mat corners (raised to ``min_gap / 2`` if smaller)."""

HOLE_MARGIN_MM = 0.1
"""Extra piece width beyond seam and fillets so every piece keeps its hole."""

MIN_UNITS = 4
"""Half mats the fitted grid must have across each inner side, so the layout visibly repeats."""

D4: tuple[Matrix, ...] = (
    (1, 0, 0, 1),
    (0, -1, 1, 0),
    (-1, 0, 0, -1),
    (0, 1, -1, 0),
    (-1, 0, 0, 1),
    (1, 0, 0, -1),
    (0, 1, 1, 0),
    (0, -1, -1, 0),
)
"""Symmetries of the square grid: rotations, then mirrors."""

BAND_RUNS = (1, 2, 3, 4)
"""Bands (two diagonals each) per run of one orientation in the random band layout."""

H_STRIP_UNITS = (3, 4, 5)
V_STRIP_UNITS = (2, 3)
"""Widths in units of the horizontal-bond and vertical-bond strips of ``vertical_strips``."""

COURSE_ROWS = (2, 3)
"""Heights in units of the ``mixed_halfmats`` courses."""

HALF_MAT_WEIGHT = 0.6
"""Weight per half mat when sampling course tilings; below 1 thins out the half mats."""


@dataclass(frozen=True)
class TatamiParams:
    layout: Layout = "auspicious_random"  # running_bond (horizontal bond, half mats at alternate row ends) | auspicious_random (seeded T-diagram: one bidimer and its four rays, or diagonal bands of horizontal and vertical bond) | vertical_strips (strips of horizontal and vertical bond, the vertical ones shifted a quarter mat) | herringbone_tatami (rays packed into a herringbone) | mixed_halfmats (courses of random tatami tilings with half mats, alternate courses shifted a quarter mat)
    mat_mm: float = 14.0  # short side of a mat, i.e. a half mat's side (fitted so whole half mats span the inner area)
    seam_mm: float = 1.8  # black seam between neighbouring mats
    seed: int = 0  # picks the layout's choices: offsets and symmetry, bidimer or bands, strip widths, course tilings
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def fit(p: TatamiParams) -> tuple[int, int]:
    """Half mats ``(nx, ny)`` across the inner width and height: the nearest whole numbers to ``mat_mm``."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return max(1, math.floor((x1 - x0) / p.mat_mm + 0.5)), max(1, math.floor((y1 - y0) / p.mat_mm + 0.5))


# Plane models -------------------------------------------------------------------------------------


def _across(x: int, y: int, first: bool) -> Cell:
    """The other cell of a horizontal mat whose left cell is ``(x, y)`` iff ``first``."""
    return (x + 1, y) if first else (x - 1, y)


def _down(x: int, y: int, first: bool) -> Cell:
    """The other cell of a vertical mat whose top cell is ``(x, y)`` iff ``first``."""
    return (x, y + 1) if first else (x, y - 1)


def bond_partner(x: int, y: int) -> Cell:
    """Horizontal running bond: a mat starts wherever ``x + y`` is even."""
    return _across(x, y, (x + y) % 2 == 0)


def band_partner(horizontal: Callable[[int], bool]) -> Partner:
    """Diagonal bands ``(x + y) // 2`` of horizontal or vertical bond; mats start where ``x + y`` is even."""

    def partner(x: int, y: int) -> Cell:
        s = x + y
        return (_across if horizontal(s // 2) else _down)(x, y, s % 2 == 0)

    return partner


def bidimer_partner(x: int, y: int) -> Cell:
    """One bidimer centred on the grid point ``(0, 0)`` with its four rays running to infinity."""
    s, d = x + y, x - y
    even = s % 2 == 0
    if s <= -1 and d >= 0:  # north: horizontal bond
        return _across(x, y, even)
    if s >= 0 and d >= 1:  # east: vertical bond
        return _down(x, y, even)
    if s >= -1 and d <= 0:  # south: horizontal bond, other phase
        return _across(x, y, not even)
    return _down(x, y, not even)  # west: vertical bond, other phase


def _apply(matrix: Matrix, x: int, y: int) -> Cell:
    a, b, c, d = matrix
    return a * x + b * y, c * x + d * y


def model_tiles(nx: int, ny: int, partner: Partner, matrix: Matrix, origin: Cell) -> list[Tile]:
    """Tiles of a plane model placed on the ``nx x ny`` unit grid and clipped to it.

    Grid cell centres relative to the grid point ``origin`` map by ``matrix`` onto model cell centres.
    A mat whose other cell falls outside the grid is cut down to a half mat.
    """
    a, b, c, d = matrix
    inverse = (a, c, b, d)
    ox, oy = origin
    covered: set[Cell] = set()
    tiles: list[Tile] = []
    for gy in range(ny):
        for gx in range(nx):
            if (gx, gy) in covered:
                continue
            mx, my = _apply(matrix, 2 * (gx - ox) + 1, 2 * (gy - oy) + 1)
            cell = ((mx - 1) // 2, (my - 1) // 2)
            mate = partner(*cell)
            if partner(*mate) != cell:
                raise AssertionError(f"plane model is not a tiling at {cell}")
            hx, hy = _apply(inverse, 2 * mate[0] + 1, 2 * mate[1] + 1)
            hx, hy = (hx - 1) // 2 + ox, (hy - 1) // 2 + oy
            if 0 <= hx < nx and 0 <= hy < ny:
                covered.add((hx, hy))
            else:
                hx, hy = gx, gy
            tiles.append((2 * min(gx, hx), 2 * min(gy, hy), 2 * max(gx, hx) + 2, 2 * max(gy, hy) + 2))
    return tiles


def _running_bond(nx: int, ny: int, rng: random.Random) -> tuple[list[Tile], str]:
    return model_tiles(nx, ny, bond_partner, D4[0], (rng.randrange(2), 0)), "horizontal bond"


def _herringbone(nx: int, ny: int, rng: random.Random) -> tuple[list[Tile], str]:
    flip = rng.randrange(2)
    partner = band_partner(lambda k: (k + flip) % 2 == 0)
    origin = (rng.randrange(4), rng.randrange(4))
    return model_tiles(nx, ny, partner, rng.choice(D4), origin), "herringbone"


def _band_labels(count: int, rng: random.Random) -> list[bool]:
    """``count`` band orientations (True = horizontal) in runs of ``BAND_RUNS`` bands, alternating."""
    labels: list[bool] = []
    horizontal = rng.randrange(2) == 0
    while len(labels) < count:
        labels += [horizontal] * rng.choice(BAND_RUNS)
        horizontal = not horizontal
    return labels[:count]


def _auspicious(nx: int, ny: int, rng: random.Random) -> tuple[list[Tile], str]:
    matrix = rng.choice(D4)
    if rng.randrange(2) == 0:
        origin = (rng.randint(nx // 3, nx - nx // 3), rng.randint(ny // 3, ny - ny // 3))
        return model_tiles(nx, ny, bidimer_partner, matrix, origin), "bidimer"
    reach = nx + ny + 2  # model cells stay within this many units of the origin
    labels = _band_labels(2 * reach + 1, rng)
    partner = band_partner(lambda k: labels[k + reach])
    return model_tiles(nx, ny, partner, matrix, (rng.randrange(nx), rng.randrange(ny))), "bands"


# Quarter-shifted layouts --------------------------------------------------------------------------


def _strip_widths(nx: int, horizontal: bool, rng: random.Random) -> list[int]:
    """Strip widths in units, alternating orientation, at least two strips, each >= 2 units, summing to ``nx``."""
    widths: list[int] = []
    left = nx
    while left:
        w = rng.choice(H_STRIP_UNITS if horizontal else V_STRIP_UNITS)
        widths.append(min(w, left - 2) if left >= 4 else left)
        left -= widths[-1]
        horizontal = not horizontal
    return widths


def _bond_strip(x0: int, x1: int, ny: int, phase: int) -> Iterator[Tile]:
    """Horizontal running bond between half-unit columns ``x0`` and ``x1``; alternate rows open with a half mat."""
    for r in range(ny):
        y = 2 * r
        x = x0 + 2 * ((r + phase) % 2)
        if x > x0:
            yield (x0, y, x, y + 2)
        while x < x1:
            yield (x, y, min(x + 4, x1), y + 2)
            x += 4


def _column_strip(x0: int, x1: int, ny: int, phase: int) -> Iterator[Tile]:
    """Vertical running bond between ``x0`` and ``x1`` with seams on odd half units, clipped top and bottom."""
    for c in range((x1 - x0) // 2):
        x, y = x0 + 2 * c, 0
        seam = 1 + 2 * ((c + phase) % 2)
        while y < 2 * ny:
            end = min(seam, 2 * ny)
            yield (x, y, x + 2, end)
            y, seam = end, seam + 4


def _vertical_strips(nx: int, ny: int, rng: random.Random) -> tuple[list[Tile], str]:
    horizontal = rng.randrange(2) == 0
    widths = _strip_widths(nx, horizontal, rng)
    tiles: list[Tile] = []
    x = 0
    for w in widths:
        strip = _bond_strip if horizontal else _column_strip
        tiles += strip(2 * x, 2 * (x + w), ny, rng.randrange(2))
        x += w
        horizontal = not horizontal
    return tiles, "strips " + "/".join(map(str, widths))


def _course_heights(ny: int, rng: random.Random) -> list[int]:
    """Course heights from ``COURSE_ROWS`` summing to ``ny`` (>= 2)."""
    heights: list[int] = []
    left = ny
    while left:
        heights.append(left if left <= 3 else 2 if left == 4 else rng.choice(COURSE_ROWS))
        left -= heights[-1]
    return heights


@cache
def column_fills(rows: int, inmask: int, last: bool) -> tuple[Fill, ...]:
    """Every way to cover one course column whose rows in ``inmask`` are already covered from the left.

    Kinds per row: ``half`` (half mat, top or bottom row only), ``down`` (vertical mat to the next row),
    ``right`` (horizontal mat into the next column, not in the ``last`` column) or ``""`` (covered).
    """
    fills: list[Fill] = []

    def extend(y: int, kinds: tuple[str, ...], right: int, down: int, halves: int) -> None:
        if y == rows:
            fills.append((kinds, right, down, halves))
            return
        if inmask >> y & 1:
            extend(y + 1, (*kinds, ""), right, down, halves)
            return
        if y in (0, rows - 1):
            extend(y + 1, (*kinds, "half"), right, down, halves + 1)
        if y + 1 < rows and not inmask >> (y + 1) & 1:
            extend(y + 2, (*kinds, "down", ""), right, down | 1 << y, halves)
        if not last:
            extend(y + 1, (*kinds, "right"), right | 1 << y, down, halves)

    extend(0, (), 0, 0, 0)
    return tuple(fills)


def _no_four_corners(rows: int, inmask: int, down_before: int, down: int) -> bool:
    """True if at every inner point of a column's left edge some two of the four cells share a mat."""
    joined = inmask | inmask >> 1 | down_before | down
    return all(joined >> y & 1 for y in range(rows - 1))


def course_tiles(rows: int, columns: int, rng: random.Random) -> list[Tile]:
    """A random tatami tiling of a ``rows x columns`` strip, as unit-grid rectangles.

    Column by column the state is (rows covered from the left, vertical joins in the previous column);
    backward sums of ``HALF_MAT_WEIGHT ** half mats`` over all completions weight the forward choices.
    """

    def options(x: int, inmask: int, down_before: int) -> Iterator[tuple[Fill, float]]:
        for fill in column_fills(rows, inmask, x == columns - 1):
            if x == 0 or _no_four_corners(rows, inmask, down_before, fill[2]):
                yield fill, HALF_MAT_WEIGHT ** fill[3]

    totals: list[dict[tuple[int, int], float]] = [{} for _ in range(columns + 1)]
    totals[columns] = {(0, v): 1.0 for v in range(1 << (rows - 1))}
    for x in range(columns - 1, -1, -1):
        for inmask in range(1 << rows):
            for down_before in range(1 << (rows - 1)) if x else (0,):
                total = sum(w * totals[x + 1].get((f[1], f[2]), 0.0) for f, w in options(x, inmask, down_before))
                if total > 0:
                    totals[x][(inmask, down_before)] = total
    if (0, 0) not in totals[0]:
        raise AssertionError(f"no tatami tiling of a {rows} x {columns} course")

    tiles: list[Tile] = []
    state = (0, 0)
    for x in range(columns):
        choices = [(f, w * totals[x + 1].get((f[1], f[2]), 0.0)) for f, w in options(x, *state)]
        kinds, right, down, _ = rng.choices([f for f, _ in choices], weights=[w for _, w in choices])[0]
        for y, kind in enumerate(kinds):
            if kind == "half":
                tiles.append((x, y, x + 1, y + 1))
            elif kind == "down":
                tiles.append((x, y, x + 1, y + 2))
            elif kind == "right":
                tiles.append((x, y, x + 2, y + 1))
        state = (right, down)
    return tiles


def _mixed_halfmats(nx: int, ny: int, rng: random.Random) -> tuple[list[Tile], str]:
    heights = _course_heights(ny, rng)
    shifted = rng.randrange(2) == 1
    tiles: list[Tile] = []
    y = 0
    for rows in heights:
        offset = -1 if shifted else 0
        for x0, y0, x1, y1 in course_tiles(rows, nx + 1 if shifted else nx, rng):
            tiles.append((max(0, offset + 2 * x0), 2 * (y + y0), min(2 * nx, offset + 2 * x1), 2 * (y + y1)))
        y += rows
        shifted = not shifted
    return tiles, "courses " + "/".join(map(str, heights))


LAYOUT_BUILDERS: dict[str, Callable[[int, int, random.Random], tuple[list[Tile], str]]] = {
    "running_bond": _running_bond,
    "auspicious_random": _auspicious,
    "vertical_strips": _vertical_strips,
    "herringbone_tatami": _herringbone,
    "mixed_halfmats": _mixed_halfmats,
}


def layout_tiles(p: TatamiParams) -> tuple[list[Tile], str]:
    """The layout's tiles on the half-unit grid (exactly covering ``2 nx x 2 ny``) and a structure label."""
    nx, ny = fit(p)
    return LAYOUT_BUILDERS[p.layout](nx, ny, random.Random(p.seed))


# Validation and assembly --------------------------------------------------------------------------


def min_unit_mm(p: TatamiParams) -> float:
    """Smallest fitted unit whose narrowest piece (a half mat, or half of one when shifted) keeps a hole."""
    piece = p.seam_mm + 2 * fillet_radius(CORNER_MM, p.min_gap_mm) + HOLE_MARGIN_MM
    return piece * (2 if p.layout in FINE_LAYOUTS else 1)


def _validate(p: TatamiParams) -> None:
    if p.layout not in LAYOUTS:
        raise ValueError(f"unknown layout {p.layout!r}; use one of {', '.join(LAYOUTS)}")
    if p.seam_mm < p.min_feature_mm:
        raise ValueError(
            f"seam_mm {p.seam_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use seam_mm >= {p.min_feature_mm:g}"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    spans = (x1 - x0, y1 - y0)
    low = min_unit_mm(p)
    high = min(spans) / (MIN_UNITS - 0.5)
    # above ``span / (n + 0.5)`` at most n = floor(span / low) units are fitted, each >= low
    need = max(span / (math.floor(span / low) + 0.5) for span in spans)
    if need > high:
        raise ValueError(
            f"seam_mm {p.seam_mm:g} is too wide for the {p.layout} layout on this sheet: pieces large enough to keep a"
            f" hole would not repeat {MIN_UNITS} times across the inner area; use a thinner seam_mm"
        )
    if p.mat_mm > high:
        raise ValueError(
            f"mat_mm {p.mat_mm:g} is too large: fewer than {MIN_UNITS} half mats would span the inner area;"
            f" use mat_mm <= {math.floor(high * 10) / 10:g}"
        )
    if p.mat_mm <= 0 or min(span / n for span, n in zip(spans, fit(p))) < low:
        raise ValueError(
            f"mat_mm {p.mat_mm:g} is too small for the {p.layout} layout: its narrowest pieces must keep a hole at least"
            f" min_gap {p.min_gap_mm:g} mm wide inside the {p.seam_mm:g} mm seam;"
            f" use mat_mm >= {math.floor(need * 10) / 10 + 0.1:g}"
        )


def _piece_kind(tile: Tile) -> str:
    w, h = tile[2] - tile[0], tile[3] - tile[1]
    if {w, h} == {2, 4}:
        return "mats"
    return "half_mats" if w == h == 2 else "cut_mats"


def generate(params: TatamiParams) -> Pattern:
    """Build the tatami pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    nx, ny = fit(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    hx, hy = (x1 - x0) / (2 * nx), (y1 - y0) / (2 * ny)
    tiles, structure = layout_tiles(p)
    cells = [box(x0 + a * hx, y0 + b * hy, x0 + c * hx, y0 + d * hy) for a, b, c, d in tiles]
    holes = cells_to_holes(
        cells,
        line_mm=p.seam_mm,
        radius_mm=fillet_radius(CORNER_MM, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    inner_area = (x1 - x0) * (y1 - y0)
    material = 1 - sum(ShapelyPolygon(hole).area for hole in holes) / inner_area
    lo, hi = COVERAGE_RANGE
    if not lo <= material <= hi:
        raise ValueError(
            f"material fraction {material:.3f} is outside {lo:g}..{hi:g}; use "
            + ("a wider seam_mm or a smaller mat_mm" if material < lo else "a thinner seam_mm or a larger mat_mm")
            + f" than {p.seam_mm:g} / {p.mat_mm:g} mm"
        )
    counts = {"mats": 0, "half_mats": 0, "cut_mats": 0}
    for tile in tiles:
        counts[_piece_kind(tile)] += 1
    meta: dict[str, object] = {
        "layout": p.layout,
        "structure": structure,
        "mat_mm": round(p.mat_mm, 4),
        "unit_x_mm": round(2 * hx, 4),
        "unit_y_mm": round(2 * hy, 4),
        "seam_mm": round(p.seam_mm, 4),
        "seed": p.seed,
        **counts,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "tatami", meta)
