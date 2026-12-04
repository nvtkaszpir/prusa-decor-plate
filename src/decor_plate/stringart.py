"""String art pattern: straight black "strings" whose crowded crossings draw curved envelopes, tiled over the sheet.

String art makes curves out of straight lines only: every string is a tangent of the curve it
helps to draw, and the curve appears as the envelope of the family. The black strokes form the
material network; the white faces between them become holes opened to the minimum gap. Where
strings converge, faces are too narrow to cut and the opening fills them black. Pegs must sit at
least ``line_mm + min_gap_mm`` apart (``peg_pitch``) so neighbouring strings start with a cuttable
gap, and if the opening would still remove more than ``1 - MIN_WHITE_KEPT`` of the white, a
``ValueError`` asks for a larger ``cell_mm``, fewer ``strings`` or a thinner ``line_mm``.

Styles (``cell_mm`` is the lattice period, ``strings`` sets the string count per motif):

- ``parabola_corners``: the classic school exercise. Pegs at equal steps along two edges that meet
  at a corner ``O``; peg ``k`` on one edge is tied to peg ``n - k`` on the other. Segment
  ``O + (1 - t)(A - O) -> O + t(B - O)`` is the de Casteljau construction of the quadratic Bezier
  ``(1 - t)^2 A + 2 t (1 - t) O + t^2 B``, so the strings envelope a parabola (``strings`` pegs per
  cell edge). Every cell carries two families at opposite corners, alternating diagonals in a
  checkerboard, so four hatched corners meet as a star at every other lattice vertex and the white
  lenses between the parabolas gather into four-petal flowers around the remaining vertices.
- ``cardioid``: chord multiplication on a ring of ``2 * strings`` pegs - peg ``k`` is tied to peg
  ``m k mod N``. ``m = 2`` envelopes a cardioid, ``m = 3`` a nephroid (catacaustics of a circle,
  https://mathworld.wolfram.com/Cardioid.html, https://mathworld.wolfram.com/Nephroid.html). Cells
  alternate cardioid / nephroid in a checkerboard and the cardioids turn their cusp row by row. Each
  ring touches the black cell borders, so the chords, rings and grid form one network.
- ``grid_weave``: crossing envelopes - all four corners of every cell carry a full-edge parabola
  family (``strings`` pegs per edge), so the four families weave through each other, every lattice
  vertex becomes a hatched star and each cell centre keeps a pointed, cushion-shaped white.
- ``pegs_tangent``: seeded Poisson-disc pegs (black discs of random radius) with a string wrapped
  around every pair of Delaunay neighbours, i.e. both outer common tangents of the two peg circles;
  ``strings`` sets the peg density (Poisson spacing ``2 cell_mm / sqrt(strings)``).
- ``spiral_web``: the "whirl" or pursuit construction - inside each square cell a square is drawn
  whose corners sit a fixed fraction along the previous square's edges, ``strings`` times. The
  nested edges envelope four logarithmic spirals (the four-bug pursuit problem,
  https://mathworld.wolfram.com/MiceProblem.html); cells alternate handedness so neighbouring
  whirls form pinwheels.

References: Generative Art Index, "Tangent arcs" (https://generative-art-index.vercel.app/algorithm/tangent-arcs/)
and its algorithm index (https://generative-art-index.vercel.app/algorithm); Wikipedia, "String art"
(https://en.wikipedia.org/wiki/String_art) and "Envelope (mathematics)"
(https://en.wikipedia.org/wiki/Envelope_(mathematics)); Mathologer, "Times Tables, Mandelbrot and
the Heart of Mathematics" (chord multiplication); R. Bridson, "Fast Poisson disk sampling in
arbitrary dimensions", SIGGRAPH 2007 sketches (Poisson-disc sampling). Implemented from these
mathematical descriptions; no code was copied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from scipy.spatial import Delaunay
from shapely import MultiLineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Style = Literal["parabola_corners", "cardioid", "grid_weave", "pegs_tangent", "spiral_web"]

MIN_WHITE_KEPT = 0.6
"""Fraction of the white between strings that must survive the min-gap opening."""
MIN_STRINGS = 4
"""Fewest strings per motif that still draw a recognisable envelope."""
MIN_CELL_LINES = 10
"""Smallest cell as a multiple of ``line_mm``."""
WHIRL_STEP = 0.14
"""Fraction along each edge where the next nested square of ``spiral_web`` puts its corner."""
PEG_RADIUS = (0.12, 0.25)
"""Peg disc radius range as fractions of the Poisson-disc spacing."""
PEG_EDGE_MAX = 2.2
"""Longest wrapped Delaunay edge as a multiple of the peg spacing (drops thin hull triangles)."""
POISSON_TRIES = 30
"""Candidates tried around each active sample in Bridson's Poisson-disc sampler."""
RING_SEGMENTS = 128
"""Segments of a peg ring circle."""

Segments = np.ndarray
"""Array of shape ``(k, 2, 2)``: ``k`` segments of two ``(x, y)`` endpoints."""


@dataclass(frozen=True)
class StringartParams:
    style: Style = "parabola_corners"  # parabola_corners | cardioid | grid_weave | pegs_tangent | spiral_web
    cell_mm: float = 60.0  # lattice period / motif size
    line_mm: float = 1.5  # black string width
    strings: int = 12  # strings per motif (pegs per edge, ring pegs / 2, nested squares, peg density)
    seed: int = 0  # peg layout of pegs_tangent
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def envelope(o: np.ndarray, a: np.ndarray, b: np.ndarray, n: int) -> Segments:
    """The ``n - 1`` strings of a corner family: tangents of the quadratic Bezier ``A -> B`` with control ``O``.

    String ``k`` joins ``O + (1 - t)(A - O)`` and ``O + t(B - O)`` for ``t = k / n``.
    """
    t = np.arange(1, n)[:, None] / n
    o, a, b = np.asarray(o, float), np.asarray(a, float), np.asarray(b, float)
    return np.stack((o + (1 - t) * (a - o), o + t * (b - o)), axis=1)


def chords(pegs: int, multiplier: int) -> list[tuple[int, int]]:
    """Distinct chords ``k -> multiplier * k mod pegs`` of a times-table string figure (loops skipped)."""
    pairs = {tuple(sorted((k, multiplier * k % pegs))) for k in range(pegs)}
    return sorted((i, j) for i, j in pairs if i != j)


def outer_tangents(c1: np.ndarray, r1: float, c2: np.ndarray, r2: float) -> Segments:
    """Both outer common tangent segments of two disjoint circles, from circle 1 to circle 2."""
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    d = c2 - c1
    dist = float(np.hypot(*d))
    u = d / dist
    perp = np.array([-u[1], u[0]])
    cos_a = (r1 - r2) / dist
    sin_a = math.sqrt(1 - cos_a * cos_a)
    segments = []
    for side in (1.0, -1.0):
        n = cos_a * u + side * sin_a * perp
        segments.append((c1 + r1 * n, c2 + r2 * n))
    return np.array(segments)


def whirl(square: np.ndarray, step: float, levels: int) -> Segments:
    """Edges of ``levels`` nested polygons, each with corners ``step`` along the previous polygon's edges."""
    poly = np.asarray(square, float)
    edges = []
    for _ in range(levels):
        nxt = np.roll(poly, -1, axis=0)
        edges.append(np.stack((poly, nxt), axis=1))
        poly = poly + step * (nxt - poly)
    return np.concatenate(edges)


def poisson_disc(rng: np.random.Generator, bounds: tuple[float, float, float, float], spacing: float) -> np.ndarray:
    """Bridson's Poisson-disc sampling: points in ``bounds`` at least ``spacing`` apart, filling it densely."""
    x0, y0, x1, y1 = bounds
    size = spacing / math.sqrt(2)
    nx, ny = math.ceil((x1 - x0) / size), math.ceil((y1 - y0) / size)
    grid = -np.ones((ny, nx), dtype=int)
    points: list[np.ndarray] = []

    def add(p: np.ndarray) -> None:
        grid[int((p[1] - y0) / size), int((p[0] - x0) / size)] = len(points)
        points.append(p)

    def free(p: np.ndarray) -> bool:
        if not (x0 <= p[0] < x1 and y0 <= p[1] < y1):
            return False
        gx, gy = int((p[0] - x0) / size), int((p[1] - y0) / size)
        near = grid[max(gy - 2, 0) : gy + 3, max(gx - 2, 0) : gx + 3]
        return all(np.hypot(*(points[k] - p)) >= spacing for k in near[near >= 0])

    add(np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)]))
    active = [0]
    while active:
        slot = int(rng.integers(len(active)))
        base = points[active[slot]]
        for _ in range(POISSON_TRIES):
            angle, radius = rng.uniform(0, 2 * math.pi), spacing * math.sqrt(rng.uniform(1, 4))
            q = base + radius * np.array([math.cos(angle), math.sin(angle)])
            if free(q):
                active.append(len(points))
                add(q)
                break
        else:
            active.pop(slot)
    return np.array(points)


def _cells(bounds: tuple[float, float, float, float], cell: float) -> list[tuple[int, int, float, float]]:
    """``(i, j, x, y)`` of the square cells (top-left corner ``x, y``) covering ``bounds``, a vertex at its centre."""
    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ix = range(math.floor((x0 - cx) / cell), math.ceil((x1 - cx) / cell))
    jy = range(math.floor((y0 - cy) / cell), math.ceil((y1 - cy) / cell))
    return [(i, j, cx + i * cell, cy + j * cell) for j in jy for i in ix]


def _square(x: float, y: float, c: float) -> np.ndarray:
    return np.array([(x, y), (x + c, y), (x + c, y + c), (x, y + c)])


def _borders(sq: np.ndarray) -> Segments:
    return np.stack((sq, np.roll(sq, -1, axis=0)), axis=1)


def _corner_families(sq: np.ndarray, corners: tuple[int, ...], strings: int) -> list[Segments]:
    return [_borders(sq), *(envelope(sq[k], sq[k - 1], sq[(k + 1) % 4], strings) for k in corners)]


def _parabola_corners(i: int, j: int, x: float, y: float, c: float, strings: int) -> list[Segments]:
    return _corner_families(_square(x, y, c), (0, 2) if (i + j) % 2 == 0 else (1, 3), strings)


def _grid_weave(i: int, j: int, x: float, y: float, c: float, strings: int) -> list[Segments]:
    return _corner_families(_square(x, y, c), (0, 1, 2, 3), strings)


def _cardioid(i: int, j: int, x: float, y: float, c: float, strings: int) -> list[Segments]:
    sq = _square(x, y, c)
    pegs = 2 * strings
    multiplier = 2 if (i + j) % 2 == 0 else 3
    turn = math.pi * (j % 2) if multiplier == 2 else math.pi / 2
    angles = turn + 2 * math.pi * np.arange(pegs) / pegs
    centre, radius = np.array([x + c / 2, y + c / 2]), c / 2
    ring = centre + radius * np.column_stack((np.cos(angles), np.sin(angles)))
    pairs = np.array(chords(pegs, multiplier))
    circle = 2 * math.pi * np.arange(RING_SEGMENTS + 1) / RING_SEGMENTS
    rim = centre + radius * np.column_stack((np.cos(circle), np.sin(circle)))
    return [
        _borders(sq),
        np.stack((rim[:-1], rim[1:]), axis=1),
        np.stack((ring[pairs[:, 0]], ring[pairs[:, 1]]), axis=1),
    ]


def _spiral_web(i: int, j: int, x: float, y: float, c: float, strings: int) -> list[Segments]:
    sq = _square(x, y, c)
    if (i + j) % 2:
        sq = sq[::-1]  # mirrored handedness on the checkerboard's other colour
    return [whirl(sq, WHIRL_STEP, strings)]


def _pegs(
    params: StringartParams, bounds: tuple[float, float, float, float]
) -> tuple[list[Segments], list[ShapelyPolygon]]:
    rng = np.random.default_rng(params.seed)
    spacing = 2 * params.cell_mm / math.sqrt(params.strings)
    x0, y0, x1, y1 = bounds
    centres = poisson_disc(rng, (x0 - spacing, y0 - spacing, x1 + spacing, y1 + spacing), spacing)
    lo, hi = (max(f * spacing, params.min_feature_mm / 2) for f in PEG_RADIUS)
    radii = rng.uniform(lo, hi, len(centres))
    edges = {
        tuple(sorted((int(s[a]), int(s[b])))) for s in Delaunay(centres).simplices for a, b in ((0, 1), (1, 2), (2, 0))
    }
    segments = [
        outer_tangents(centres[a], radii[a], centres[b], radii[b])
        for a, b in sorted(edges)
        if np.hypot(*(centres[a] - centres[b])) <= PEG_EDGE_MAX * spacing
    ]
    discs = [Point(*p).buffer(r, quad_segs=16) for p, r in zip(centres, radii, strict=True)]
    return segments, discs


CELL_MOTIFS = {
    "parabola_corners": _parabola_corners,
    "grid_weave": _grid_weave,
    "cardioid": _cardioid,
    "spiral_web": _spiral_web,
}


def strings_network(params: StringartParams) -> tuple[BaseGeometry, int]:
    """The buffered string network (with peg discs) clipped to the inner rectangle, and the number of strings."""
    bounds = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    discs: list[ShapelyPolygon] = []
    if params.style == "pegs_tangent":
        segments, discs = _pegs(params, bounds)
    else:
        motif, c = CELL_MOTIFS[params.style], params.cell_mm
        segments = [s for i, j, x, y in _cells(bounds, c) for s in motif(i, j, x, y, c, params.strings)]
    lines = np.concatenate(segments)
    strokes = MultiLineString([tuple(map(tuple, s)) for s in lines]).buffer(params.line_mm / 2, quad_segs=8)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    return shapely.union_all([strokes, *discs]).intersection(inner), len(lines)


def peg_pitch(params: StringartParams) -> float:
    """Spacing of neighbouring pegs (where strings start apart); it must leave room for a line and a gap."""
    c, n = params.cell_mm, params.strings
    if params.style == "cardioid":
        return math.pi * c / (2 * n)  # 2 n pegs around a ring of radius c / 2
    if params.style == "spiral_web":
        return WHIRL_STEP * c  # the next square's corner along the previous edge
    if params.style == "pegs_tangent":
        return (1 - 2 * PEG_RADIUS[1]) * 2 * c / math.sqrt(n)  # clearance between the largest neighbouring discs
    return c / n


def generate(params: StringartParams) -> Pattern:
    if params.line_mm < params.min_feature_mm:
        raise ValueError(f"line_mm {params.line_mm:g} is below min feature {params.min_feature_mm:g} mm")
    if params.strings < MIN_STRINGS:
        raise ValueError(f"strings {params.strings} is too few to draw an envelope; use at least {MIN_STRINGS}")
    if params.cell_mm < MIN_CELL_LINES * params.line_mm:
        raise ValueError(
            f"cell_mm {params.cell_mm:g} must be at least {MIN_CELL_LINES} x line_mm "
            f"({MIN_CELL_LINES * params.line_mm:g} mm); use a bigger cell_mm"
        )
    pitch = peg_pitch(params)
    if pitch < params.line_mm + params.min_gap_mm:
        raise ValueError(
            f"{params.style} strings are too dense: pegs {pitch:.3g} mm apart leave no "
            f"{params.min_gap_mm:g} mm gap beside a {params.line_mm:g} mm line; use a bigger cell_mm or fewer strings"
        )
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    network, count = strings_network(params)
    holes = strokes_to_holes(
        network, inner, radius_mm=fillet_radius(0, params.min_gap_mm), min_feature_mm=params.min_feature_mm
    )
    white = inner.area - network.area
    kept = sum(ShapelyPolygon(h).area for h in holes)
    if white <= 0 or kept < MIN_WHITE_KEPT * white:
        share = kept / white if white > 0 else 0.0
        raise ValueError(
            f"{params.style} strings are too dense: only {share:.0%} of the white survives the "
            f"{params.min_gap_mm:g} mm gap rule; use a bigger cell_mm, fewer strings or a thinner line_mm"
        )
    meta: dict[str, object] = {
        "style": params.style,
        "cell_mm": round(params.cell_mm, 4),
        "line_mm": round(params.line_mm, 4),
        "strings": params.strings,
        "seed": params.seed,
        "string_count": count,
        "white_kept": round(kept / white, 4),
    }
    return hole_pattern(params.width_mm, params.height_mm, params.frame_mm, holes, "stringart", meta)
