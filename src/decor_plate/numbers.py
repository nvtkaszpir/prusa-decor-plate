"""Number-theory plots: primes on the Ulam and Sacks spirals, Vogel's sunflower, Ford circles, Pascal mod n.

Each ``plot`` turns a classic mathematical picture into white holes in the solid inner sheet:

* ``ulam`` -- Stanislaw Ulam's square spiral (1963): integers wound outward on a square grid of
  ``pitch_mm`` cells. Every cell is a rounded square window of side ``dot_mm`` except the primes,
  which stay solid, so the primes read as black squares lining up on the famous diagonals, exactly
  like the usual black-on-white rendering.
  https://en.wikipedia.org/wiki/Ulam_spiral
* ``sacks`` -- Robert Sacks' Archimedean number spiral (1994): integer ``n`` sits at polar
  ``(pitch * sqrt(n), 2 pi sqrt(n))``, so every perfect square lies on the positive x axis and the
  turns are ``pitch_mm`` apart. Each prime is an elongated dot: a ``dot_mm`` wide dash along the
  spiral covering ``SACKS_DASH`` of the arc on each side of its position (round dots this sparse
  would leave the sheet almost solid).
  https://www.numberspiral.com/ , https://mathworld.wolfram.com/PrimeSpiral.html
* ``phyllotaxis`` -- Helmut Vogel's sunflower model (1979): floret ``n`` at polar
  ``(c sqrt(n), n * 137.508 deg)`` (the golden angle), with ``c`` chosen so the florets have the
  density of a hexagonal grid of ``pitch_mm``. Floret dots grow from the smallest cuttable size at
  the centre to ``dot_mm`` at the corners, each capped by its nearest-neighbour distance.
  https://mathworld.wolfram.com/VogelSpiral.html ,
  https://www.algorithmicbotany.org/papers/abop/abop-ch4.pdf
* ``ford_circles`` -- Lester Ford's circles (1938): for every reduced fraction ``p/q`` a circle of
  radius ``1/(2 q^2)`` tangent to the number line at ``p/q``; Farey neighbours are tangent. The unit
  interval (= row height) is about ``FORD_UNIT_PITCHES * pitch_mm``, fitted so whole rows fill the
  height, and tiled along x; rows alternate between sitting on and hanging from their baseline, so
  neighbouring rows mirror each other.
  https://mathworld.wolfram.com/FordCircle.html , https://en.wikipedia.org/wiki/Ford_circle
* ``pascal_mod`` -- Pascal's triangle modulo ``modulus`` on a triangular lattice of ``pitch_mm``;
  zero residues stay solid, residue ``r`` is a dot whose size grows with ``r`` (modulus 2 gives the
  Sierpinski triangle). Upright triangles of ``R = modulus^k`` rows, the self-similar period by
  Lucas' theorem, alternate with point-reflected triangles of ``R - 1`` rows to fill each strip.
  https://en.wikipedia.org/wiki/Pascal%27s_triangle#Pascal's_triangle_modulo_n ,
  https://en.wikipedia.org/wiki/Lucas%27s_theorem

Why the contest rules hold:

* feature width: lattice plots (``ulam``, ``pascal_mod``) keep ``dot_mm <= pitch_mm - min_feature``;
  ``phyllotaxis`` caps each dot at its nearest-neighbour distance minus ``min_feature``, so two
  dots ``i, j`` satisfy ``d_i / 2 + d_j / 2 + min_feature <= dist(i, j)``; Ford circles have
  disjoint interiors and are each shrunk by ``min_feature / 2``; ``sacks`` dashes are filtered with
  ``separated``. Every hole polygon is inscribed in its true shape, so bridges only get wider;
* gap width: every kept dot, dash and circle is at least ``min_gap / INSCRIBED_WIDTH + DOT_MARGIN_MM`` across, and
  shapes crossing the inner edge are clipped and opened with ``open_holes``;
* connectivity: holes are disjoint and simply connected inside the solid inner rectangle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import QUAD_SEGS, coords, fillet_radius, hole_pattern, inner_bounds, open_holes, separated
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))
"""Vogel's divergence angle, ~137.508 degrees."""

SACKS_DASH = 0.4
"""Half-length of a Sacks prime dash, in integers along the spiral."""

SACKS_SAMPLES = 9
"""Points per Sacks dash centre line."""

FORD_UNIT_PITCHES = 30
"""Target Ford unit interval (= row height) in multiples of ``pitch_mm``; rounded so whole rows fill the height."""

INSCRIBED_WIDTH = math.cos(math.pi / (4 * QUAD_SEGS))
"""Narrowest width of a buffered circle polygon relative to the true diameter."""

DOT_MARGIN_MM = 0.1
"""Extra diameter of the smallest dot so rasterization never cuts it below ``min_gap``."""

Bounds = tuple[float, float, float, float]


@dataclass(frozen=True)
class NumbersParams:
    # which number-theory picture to draw
    plot: Literal["ulam", "sacks", "phyllotaxis", "ford_circles", "pascal_mod"] = "phyllotaxis"
    # grid / spiral-turn spacing (Ford row height ~ FORD_UNIT_PITCHES * pitch)
    pitch_mm: float = 4.0
    # largest dot diameter (Sacks dash width, Ulam window side)
    dot_mm: float = 2.4
    # modulus of Pascal's triangle (pascal_mod only)
    modulus: int = 3
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _min_dot(p: NumbersParams) -> float:
    """Smallest dot diameter: its inscribed polygon stays ``min_gap`` wide with a rasterization margin."""
    return p.min_gap_mm / INSCRIBED_WIDTH + DOT_MARGIN_MM


def _validate(p: NumbersParams) -> None:
    if p.dot_mm < _min_dot(p):
        raise ValueError(f"dot_mm {p.dot_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm; use dot_mm >= {_min_dot(p):.3g}")
    if p.pitch_mm < p.dot_mm + p.min_feature_mm:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves less than min_feature {p.min_feature_mm:g} mm between {p.dot_mm:g} mm dots;"
            f" use pitch_mm >= {p.dot_mm + p.min_feature_mm:g}"
        )
    if p.modulus < 2:
        raise ValueError(f"modulus {p.modulus} has no non-zero residues; use modulus >= 2")


def is_prime(n: np.ndarray) -> np.ndarray:
    """Boolean primality of non-negative integers (sieve up to ``n.max()``)."""
    top = int(n.max()) + 1
    sieve = np.ones(max(top, 2), dtype=bool)
    sieve[:2] = False
    for k in range(2, math.isqrt(top) + 1):
        if sieve[k]:
            sieve[k * k :: k] = False
    return sieve[n]


def ulam_xy(n: np.ndarray) -> np.ndarray:
    """(N, 2) integer grid position of each ``n >= 1`` on the Ulam spiral (x right, y up; 2 is right of 1)."""
    n = np.asarray(n, dtype=np.int64)
    k = np.ceil((np.sqrt(n) - 1) / 2).astype(np.int64)
    side = 2 * k
    end = (2 * k + 1) ** 2  # last number of ring k, at (k, -k)
    off = end - n  # steps back from the ring's end, anticlockwise from the bottom right corner
    x = np.select([off <= side, off <= 2 * side, off <= 3 * side], [k - off, -k, -k + (off - 2 * side)], k)
    y = np.select([off <= side, off <= 2 * side, off <= 3 * side], [-k, -k + (off - side), k], k - (off - 3 * side))
    return np.column_stack([x, y])


def _ulam(p: NumbersParams, bounds: Bounds) -> np.ndarray:
    x0, y0, x1, y1 = bounds
    reach = math.ceil(max(x1 - x0, y1 - y0) / 2 / p.pitch_mm) + 1
    n = np.arange(1, (2 * reach + 1) ** 2 + 1)
    grid = ulam_xy(n[~is_prime(n)])
    cx, cy = (x0 + x1) / 2 + grid[:, 0] * p.pitch_mm, (y0 + y1) / 2 - grid[:, 1] * p.pitch_mm
    r = fillet_radius(0.0, p.min_gap_mm)
    half = p.dot_mm / 2 - r
    return shapely.buffer(shapely.box(cx - half, cy - half, cx + half, cy + half), r, quad_segs=QUAD_SEGS)


def _reach(bounds: Bounds, margin: float) -> float:
    """Distance from the inner centre to its corners, plus ``margin``."""
    x0, y0, x1, y1 = bounds
    return math.hypot(x1 - x0, y1 - y0) / 2 + margin


def sacks_xy(u: np.ndarray, pitch: float) -> np.ndarray:
    """(N, 2) offsets from the centre of spiral parameter ``u = sqrt(n)`` (radius ``pitch * u``, angle ``2 pi u``)."""
    return np.column_stack([pitch * u * np.cos(2 * math.pi * u), pitch * u * np.sin(2 * math.pi * u)])


def _sacks(p: NumbersParams, bounds: Bounds) -> np.ndarray:
    x0, y0, x1, y1 = bounds
    n = np.arange(2, math.ceil((_reach(bounds, p.pitch_mm) / p.pitch_mm) ** 2) + 1)
    n = n[is_prime(n)]
    u = np.sqrt(n[:, None] + np.linspace(-SACKS_DASH, SACKS_DASH, SACKS_SAMPLES)[None, :])
    xy = sacks_xy(u.ravel(), p.pitch_mm).reshape(len(n), SACKS_SAMPLES, 2) + ((x0 + x1) / 2, (y0 + y1) / 2)
    dashes = shapely.buffer(shapely.linestrings(xy), p.dot_mm / 2, quad_segs=QUAD_SEGS)
    return dashes[separated(list(dashes), p.min_feature_mm)]


def vogel_xy(count: int, scale: float) -> np.ndarray:
    """(count, 2) offsets of Vogel florets ``n = 1..count``: radius ``scale * sqrt(n)``, angle ``n * GOLDEN_ANGLE``."""
    n = np.arange(1, count + 1)
    r, theta = scale * np.sqrt(n), n * GOLDEN_ANGLE
    return np.column_stack([r * np.cos(theta), r * np.sin(theta)])


def _phyllotaxis(p: NumbersParams, bounds: Bounds) -> np.ndarray:
    x0, y0, x1, y1 = bounds
    scale = p.pitch_mm * math.sqrt(math.sqrt(3) / (2 * math.pi))  # one floret per hexagonal cell area
    reach = _reach(bounds, 0.0)
    xy = vogel_xy(math.ceil(((reach + p.pitch_mm) / scale) ** 2), scale)
    nearest = cKDTree(xy).query(xy, k=2)[0][:, 1]
    d_min = _min_dot(p)
    radius = np.hypot(xy[:, 0], xy[:, 1])
    d = np.minimum(d_min + (p.dot_mm - d_min) * np.minimum(radius / reach, 1.0), nearest - p.min_feature_mm)
    keep = d >= d_min
    centres = shapely.points(xy[keep] + ((x0 + x1) / 2, (y0 + y1) / 2))
    return shapely.buffer(centres, d[keep] / 2, quad_segs=QUAD_SEGS)


def ford_circles(q_max: int) -> list[tuple[int, int]]:
    """Reduced fractions ``p/q`` in ``[0, 1)`` with ``q <= q_max``; circle centre ``(p/q, 1/(2q^2))``, radius ``1/(2q^2)``."""
    return [(num, q) for q in range(1, q_max + 1) for num in range(q) if math.gcd(num, q) == 1]


def _ford(p: NumbersParams, bounds: Bounds) -> np.ndarray:
    x0, y0, x1, y1 = bounds
    rows = max(1, round((y1 - y0) / (FORD_UNIT_PITCHES * p.pitch_mm)))
    unit = (y1 - y0) / rows
    shrink = p.min_feature_mm / 2
    q_max = math.isqrt(math.floor(unit / (_min_dot(p) + p.min_feature_mm)))  # unit / q^2 - min_feature >= min dot
    fractions = ford_circles(q_max)
    cx = (x0 + x1) / 2
    tiles = range(-math.ceil((x1 - x0) / 2 / unit) - 1, math.ceil((x1 - x0) / 2 / unit) + 1)
    xs, ys, rs = [], [], []
    for row in range(rows):
        band = y0 + row * unit
        for num, q in fractions:
            r = unit / (2 * q * q)
            y = band + unit - r if row % 2 == 0 else band + r  # sit on the baseline / hang from it
            for t in tiles:
                xs.append(cx + (t + num / q) * unit)
                ys.append(y)
                rs.append(r - shrink)
    return shapely.buffer(shapely.points(xs, ys), rs, quad_segs=QUAD_SEGS)


def pascal_mod(rows: int, modulus: int) -> list[list[int]]:
    """Rows ``0..rows-1`` of Pascal's triangle modulo ``modulus``."""
    table = [[1]]
    for _ in range(1, rows):
        prev = table[-1]
        table.append([1, *((a + b) % modulus for a, b in zip(prev, prev[1:])), 1])
    return table[:rows]


def _period(rows: int, modulus: int) -> int:
    """Largest power of ``modulus`` that fits in ``rows``; raises ``ValueError`` if not even one does."""
    if modulus > rows:
        raise ValueError(f"modulus {modulus} needs {modulus} rows but only {rows} fit; use modulus <= {rows} or a smaller pitch_mm")
    period = modulus
    while period * modulus <= rows:
        period *= modulus
    return period


def pascal_cells(p: NumbersParams, bounds: Bounds) -> tuple[np.ndarray, np.ndarray]:
    """Triangular-lattice centres covering ``bounds`` and their residues (upright triangles apex-up at the top)."""
    x0, y0, x1, y1 = bounds
    h = p.pitch_mm * math.sqrt(3) / 2
    count = math.floor((y1 - y0) / h)
    period = _period(count, p.modulus)
    table = pascal_mod(period, p.modulus)
    half = (x1 - x0) / 2 / p.pitch_mm + 1
    xy, residues = [], []
    for g in range(count):
        strip, i = divmod(g, period)
        offset = strip * period / 2 - i / 2  # strip apexes shift by period / 2 so rows interleave
        for t in range(math.ceil(-half - offset), math.floor(half - offset) + 1):
            u = t % period
            residue = table[i][u] if u <= i else table[period - 2 - i][u - i - 1]
            xy.append(((x0 + x1) / 2 + (offset + t) * p.pitch_mm, (y0 + y1) / 2 + (g - (count - 1) / 2) * h))
            residues.append(residue)
    return np.array(xy), np.array(residues)


def _pascal(p: NumbersParams, bounds: Bounds) -> np.ndarray:
    xy, residues = pascal_cells(p, bounds)
    d_min = _min_dot(p)
    step = (p.dot_mm - d_min) / (p.modulus - 2) if p.modulus > 2 else 0.0
    keep = residues > 0
    d = p.dot_mm - (p.modulus - 1 - residues[keep]) * step
    return shapely.buffer(shapely.points(xy[keep]), d / 2, quad_segs=QUAD_SEGS)


PLOTS = {"ulam": _ulam, "sacks": _sacks, "phyllotaxis": _phyllotaxis, "ford_circles": _ford, "pascal_mod": _pascal}


def _place(shapes: np.ndarray, inner: ShapelyPolygon, p: NumbersParams) -> list[Polygon]:
    """Holes inside ``inner``: whole shapes as they are, edge-crossing ones clipped and opened."""
    shapes = shapes[shapely.intersects(inner, shapes)]
    full = shapely.covers(inner, shapes)
    clipped = shapely.intersection(shapes[~full], inner)
    holes = [coords(s) for s in shapes[full]]
    holes += open_holes(clipped, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    return holes


def generate(params: NumbersParams) -> Pattern:
    """Build the number plot; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    if p.plot not in PLOTS:
        raise ValueError(f"unknown plot {p.plot!r}; use one of {', '.join(PLOTS)}")
    _validate(p)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    holes = _place(PLOTS[p.plot](p, bounds), shapely.box(*bounds), p)
    meta: dict[str, object] = {
        "plot": p.plot,
        "pitch_mm": round(p.pitch_mm, 4),
        "dot_mm": round(p.dot_mm, 4),
        "modulus": p.modulus,
        "dots": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "numbers", meta)
