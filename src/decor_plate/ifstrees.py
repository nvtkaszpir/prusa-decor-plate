"""IFS trees: branching fractals from Larry Riddle's *Classic Iterated Function Systems*, tiled in rows.

Sources:

* fractal index: https://larryriddle.agnesscott.org/ifs/fractalIndex.htm
* Pythagorean tree: https://larryriddle.agnesscott.org/ifs/pythagorean/pythTree.htm
* symmetric binary trees: https://larryriddle.agnesscott.org/ifs/pythagorean/symbinarytree.htm
* pentadendrite: https://larryriddle.agnesscott.org/ifs/pentaden/penta.htm
* McWorter's pentigree: https://larryriddle.agnesscott.org/ifs/pentigre/pentigre2.htm
* B. B. Mandelbrot and M. Frame, "The canopy and shortest path in a self-contacting fractal tree",
  The Mathematical Intelligencer 21 (2), 1999 (self-contacting and golden binary trees).

Trees (``tree``):

* ``pythagoras`` - the 45 degree Pythagorean tree: a square, a right isosceles triangle on its top
  edge and two squares on the triangle's legs, recursively. Drawn as black outlines (``line_mm``
  strokes along every square edge), so squares and triangles are white holes; squares too small for
  a hole stay solid black leaves.
* ``binary_60``, ``binary_120``, ``golden_144`` - symmetric binary trees (a trunk splits into two
  branches at +-theta to its extension, each ``r`` times as long) with theta = 60, 120 and 144
  degrees. All three use the self-contacting ratio ``r = 1 / phi`` (Riddle: ``r_sc`` for 90..135
  degrees is ``1 / (sqrt(2 - 3 cos^2 theta) - cos theta)``, for 135..180 degrees ``-1 / (2 cos theta)``;
  both give ``1 / phi`` here, and so does 60 degrees: the golden trees of Mandelbrot and Frame).
  Black strokes taper from the trunk to ``line_mm`` at the twigs.
* ``pentadendrite``, ``pentigree`` - six-segment generator curves replacing every segment
  recursively (turtle directions ``A, A+72, A, A-144, A-72, A`` with ``r = sqrt((6 - sqrt 5) / 31)``,
  ``A = 11.8186`` degrees, and ``36, 108, -36, -108, -36, 36`` with ``r = (3 - sqrt 5) / 2``); the
  pentadendrite / pentigree IFS attractors are their limits. Drawn as black ``line_mm`` strokes.

Tiling (rule 4.4, no single centred motif): ``size_mm`` is the limit canopy width of a tree
(rounded so a whole number fills the inner width), which sets the scale. The trees stand in rows,
odd rows shifted half a tree; binary trees one drawn canopy apart (outermost twigs meet),
Pythagorean trees one limit canopy apart. Every row stands on a black base band spanning the inner
width (the bottom row on the frame), with each trunk rooted in its band. The curves run in rows of ``size_mm`` long motifs from the left to the right frame, odd rows
shifted half a motif, so every row is one stroke chain touching both side frames.

Why the contest rules hold:

* feature width: every stroke and band is >= ``line_mm`` >= ``min_feature_mm`` wide;
* gap width and connectivity: the holes are the white regions between strokes opened with a disk of
  radius >= min_gap / 2 (``geometry.strokes_to_holes``), so they are disjoint and simply connected
  inside the solid inner rectangle and different white regions are separated by whole strokes;
* every tree is connected and rooted in a band or the frame, every curve row is connected and runs
  from frame to frame, so clipping to the inner area leaves only pieces that touch the frame.

``depth = 0`` picks the deepest level whose smallest element stays printable: for the Pythagorean
tree the squares above the last level still hold a hole and the last ones are >= ``line_mm``; for
binary trees the twigs are >= ``line_mm`` long and every twig tip is ``line_mm + min_gap_mm`` away
from every stroke it does not join (its own fork, or a stroke it lands on at a self-contact); for the
curves the segments are >= ``line_mm + min_gap_mm`` long.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

Tree = Literal["pythagoras", "binary_60", "binary_120", "golden_144", "pentadendrite", "pentigree"]

PHI = (1 + math.sqrt(5)) / 2
BINARY_ANGLES = {"binary_60": 60.0, "binary_120": 120.0, "golden_144": 144.0}
"""Branch angle theta (degrees from the trunk's extension) of the symmetric binary trees."""
BINARY_RATIO = 1 / PHI
"""Self-contacting scaling ratio of all three binary trees."""

PENTADENDRITE_R = math.sqrt((6 - math.sqrt(5)) / 31)
CURVE_STEPS: dict[str, tuple[float, tuple[float, ...]]] = {
    "pentadendrite": (PENTADENDRITE_R, (0.0, 72.0, 0.0, -144.0, -72.0, 0.0)),
    "pentigree": ((3 - math.sqrt(5)) / 2, (36.0, 108.0, -36.0, -108.0, -36.0, 36.0)),
}
"""``(r, segment directions in degrees)`` of the six-segment generators (pentadendrite: plus ``A``)."""

TAPER = 0.1
"""Binary tree stroke width as a fraction of the branch length (never below ``line_mm``)."""
LIMIT_LEVELS = 14
"""Levels used to measure the limit extents of the motifs (the remainder is negligible)."""
HOLE_MARGIN_MM = 0.1
"""Extra square side beyond line and fillet before a Pythagorean square is cut as a hole."""


@dataclass(frozen=True)
class IfstreesParams:
    tree: Tree = "pythagoras"  # pythagoras (outlined squares), binary_60 / binary_120 / golden_144 (golden binary trees), pentadendrite / pentigree (generator curves)
    size_mm: float = 60.0  # motif width: tree canopy width or curve motif length
    line_mm: float = 1.8  # black stroke width (binary trunks taper down to it)
    depth: int = 0  # recursion levels; 0 = deepest printable
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _pentadendrite_angle() -> float:
    """Start angle ``A`` (degrees) so the six unit steps end on the positive x-axis."""
    _, dirs = CURVE_STEPS["pentadendrite"]
    end = sum(complex(math.cos(math.radians(d)), math.sin(math.radians(d))) for d in dirs)
    return -math.degrees(math.atan2(end.imag, end.real))


PENTADENDRITE_A_DEG = _pentadendrite_angle()


def _generator(tree: str) -> tuple[float, np.ndarray]:
    """``(r, vertices)`` of a curve generator on the unit segment ``0 -> 1`` (complex, y up)."""
    r, dirs = CURVE_STEPS[tree]
    offset = PENTADENDRITE_A_DEG if tree == "pentadendrite" else 0.0
    steps = r * np.exp(1j * np.radians(np.array(dirs) + offset))
    return r, np.concatenate([[0], np.cumsum(steps)])


def curve(tree: str, depth: int) -> np.ndarray:
    """Vertices (complex, y up) of the generator curve on ``0 -> 1`` after ``depth`` replacements."""
    _, gen = _generator(tree)
    pts = np.array([0, 1], dtype=complex)
    for _ in range(depth):
        a, d = pts[:-1, None], np.diff(pts)[:, None]
        pts = np.concatenate([(a + d * gen[None, :-1]).ravel(), pts[-1:]])
    return pts


def binary_segments(tree: str, depth: int) -> tuple[np.ndarray, np.ndarray]:
    """``(segments (n, 2) complex, level per segment)`` of a binary tree: trunk ``0 -> i``, ``depth`` branchings."""
    theta = math.radians(BINARY_ANGLES[tree])
    tips = np.array([1j])
    dirs = np.array([1j])
    segs = [np.array([[0, 1j]])]
    levels = [np.zeros(1, dtype=int)]
    length = 1.0
    for level in range(1, depth + 1):
        length *= BINARY_RATIO
        dirs = np.concatenate([dirs * np.exp(1j * theta), dirs * np.exp(-1j * theta)])
        starts = np.concatenate([tips, tips])
        tips = starts + length * dirs
        segs.append(np.stack([starts, tips], axis=1))
        levels.append(np.full(len(tips), level))
    return np.concatenate(segs), np.concatenate(levels)


def pythagoras_squares(depth: int) -> np.ndarray:
    """``(n, 4)`` complex corners (y up) of the squares of levels ``0..depth``; trunk is the unit square."""
    base, edge = np.array([0j]), np.array([1 + 0j])
    out = []
    for level in range(depth + 1):
        normal = edge * 1j
        out.append(np.stack([base, base + edge, base + edge + normal, base + normal], axis=1))
        if level == depth:
            break
        top = base + normal
        apex = top + (edge + normal) / 2
        base = np.concatenate([top, apex])
        edge = np.concatenate([(edge + normal) / 2, (edge - normal) / 2])
    return np.concatenate(out)


def _extent(points: np.ndarray) -> tuple[float, float, float, float]:
    return float(points.real.min()), float(points.imag.min()), float(points.real.max()), float(points.imag.max())


@cache
def limit_extent(tree: str) -> tuple[float, float, float, float]:
    """``(xmin, ymin, xmax, ymax)`` of the (near-)limit motif in unit coordinates (y up)."""
    if tree == "pythagoras":
        return _extent(pythagoras_squares(LIMIT_LEVELS).ravel())
    if tree in BINARY_ANGLES:
        segs, _ = binary_segments(tree, LIMIT_LEVELS)
        return _extent(segs.ravel())
    return _extent(curve(tree, 6))


def _check(p: IfstreesParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.size_mm <= 0:
        raise ValueError(f"size_mm must be > 0, got {p.size_mm:g}; try 60")
    if p.depth < 0:
        raise ValueError(f"depth must be >= 0 (0 = deepest printable), got {p.depth}")


def _scale(p: IfstreesParams) -> float:
    """Unit-to-mm scale: the limit tree canopy (or one curve motif) is about ``size_mm`` wide.

    The motif count per inner width is rounded so a whole number of limit motifs fills the width.
    """
    x0, _, x1, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    cols = max(1, round((x1 - x0) / p.size_mm))
    ex0, _, ex1, _ = limit_extent(p.tree)
    span = ex1 - ex0 if p.tree not in CURVE_STEPS else 1.0
    return (x1 - x0) / cols / span


def _fits(p: IfstreesParams, scale: float, depth: int) -> bool:
    """Whether the smallest element at ``depth`` is printable.

    Pythagorean tree: the squares above the last level still hold a hole and the last (solid) ones
    are >= ``line_mm``. Binary trees: the twigs are >= ``line_mm`` long and their tips (which crowd
    each other in self-contacting trees) leave a ``min_gap_mm`` gap between their strokes. Curves: a
    segment spans a stroke and a gap.
    """
    if p.tree == "pythagoras":
        side = scale * math.sqrt(0.5) ** depth
        hole = p.line_mm + 2 * fillet_radius(0.0, p.min_gap_mm) + HOLE_MARGIN_MM
        return side >= p.line_mm and side * math.sqrt(2) >= hole
    if p.tree in BINARY_ANGLES:
        twig = scale * BINARY_RATIO**depth
        reach = p.line_mm + p.min_gap_mm
        if twig < p.line_mm or twig * 2 * math.sin(math.radians(BINARY_ANGLES[p.tree])) < reach:
            return False
        segs, levels = binary_segments(p.tree, depth)
        segs = segs * scale
        lines = shapely.linestrings(np.stack([segs.real, segs.imag], axis=-1))
        newest = np.flatnonzero(levels == depth)
        tips = shapely.points(np.stack([segs[newest, 1].real, segs[newest, 1].imag], axis=-1))
        tip_idx, seg_idx = shapely.STRtree(lines).query(tips, predicate="dwithin", distance=reach)
        # the twig's own fork (parent, sibling, itself) and strokes the tip lands on (the tree's
        # self-contacts) join it; every other stroke must stay a full gap away from the tip
        ends, twigs = segs[seg_idx], segs[newest[tip_idx]]
        joined = shapely.distance(tips[tip_idx], lines[seg_idx]) < 1e-6
        for point in (twigs[:, 0], twigs[:, 1]):
            joined |= (np.abs(ends[:, 0] - point) < 1e-6) | (np.abs(ends[:, 1] - point) < 1e-6)
        return bool(joined.all())
    r, _ = CURVE_STEPS[p.tree]
    return scale * r**depth >= p.line_mm + p.min_gap_mm


def max_depth(p: IfstreesParams) -> int:
    """Deepest printable level for these params (0 when not even one level fits)."""
    _check(p)
    scale = _scale(p)
    depth = 0
    while _fits(p, scale, depth + 1) and depth < LIMIT_LEVELS:
        depth += 1
    return depth


def effective_depth(p: IfstreesParams) -> int:
    deepest = max_depth(p)
    if deepest == 0:
        raise ValueError(
            f"size_mm {p.size_mm:g} is too small for one {p.tree} level with line {p.line_mm:g} mm and"
            f" min_gap {p.min_gap_mm:g} mm; use a larger size_mm or a thinner line"
        )
    if p.depth > deepest:
        raise ValueError(
            f"depth {p.depth} is too deep: the smallest {p.tree} elements would drop below the printable"
            f" minimum; use depth <= {deepest} or a larger size_mm"
        )
    return p.depth or deepest


def _to_sheet(z: np.ndarray, ox: float, oy: float, scale: float) -> np.ndarray:
    """Unit complex coordinates (y up) -> sheet ``(..., 2)`` mm coordinates (y down) at origin ``(ox, oy)``."""
    return np.stack([ox + scale * z.real, oy - scale * z.imag], axis=-1)


def _motif_points(tree: str, depth: int) -> np.ndarray:
    """Unit vertices (complex, y up, trunk base centred on 0) of a tree drawn to ``depth``."""
    if tree == "pythagoras":
        return pythagoras_squares(depth) - 0.5
    segs, _ = binary_segments(tree, depth)
    return segs


def _tree_rows(p: IfstreesParams, scale: float, depth: int) -> tuple[list[float], list[np.ndarray]]:
    """``(baselines y, trunk x per row)``: rows of trees standing on bands, odd rows shifted half a tree.

    Binary trees are one drawn canopy width apart, so the outermost twigs of neighbours meet;
    Pythagorean trees are one limit canopy width apart (the limit canopies would just touch), which
    leaves breathing room between the drawn ones. Rows are one drawn tree height or more apart,
    fitted to the inner height; the trees are symmetric about their trunks, centred on the sheet.
    """
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    ex0, ey0, ex1, ey1 = _extent(_motif_points(p.tree, depth).ravel())
    if p.tree == "pythagoras":
        lx0, _, lx1, _ = limit_extent(p.tree)
        ex0, ex1 = lx0, lx1
    pitch_x = scale * (ex1 - ex0)
    height = scale * (ey1 - min(ey0, 0.0))
    rows = max(1, math.floor((y1 - y0) / height))
    pitch_y = (y1 - y0) / rows
    baselines = [y1 - k * pitch_y for k in range(rows)]
    half = math.ceil((x1 - x0) / pitch_x / 2) + 1
    trunks = [(x0 + x1) / 2 + pitch_x * (np.arange(-half, half + 1) + (0.5 if k % 2 else 0.0)) for k in range(rows)]
    return baselines, trunks


def _bands(p: IfstreesParams, baselines: list[float], width: float) -> list[BaseGeometry]:
    x0, _, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return [shapely.box(x0, b - width / 2, x1, b + width / 2) for b in baselines if b < y1]


def strokes(p: IfstreesParams) -> BaseGeometry:
    """The black strokes (bands, outlines, branches or curves) before clipping to the inner area."""
    depth = effective_depth(p)
    scale = _scale(p)
    if p.tree in CURVE_STEPS:
        return _curve_strokes(p, depth, scale)
    baselines, trunks = _tree_rows(p, scale, depth)
    if p.tree == "pythagoras":
        squares = _motif_points(p.tree, depth)
        radius = fillet_radius(0.0, p.min_gap_mm)
        sides = scale * np.abs(squares[:, 1] - squares[:, 0])
        solid = sides - p.line_mm < 2 * radius + HOLE_MARGIN_MM
        geoms = _bands(p, baselines, p.line_mm)
        for b, xs in zip(baselines, trunks, strict=True):
            for x in xs:
                # the trunk square's base edge sits on the band centre line
                polys = shapely.polygons(_to_sheet(squares, x, b, scale))
                geoms.extend(shapely.buffer(polys[solid], p.line_mm / 2, join_style="mitre"))
                geoms.extend(shapely.buffer(shapely.boundary(polys[~solid]), p.line_mm / 2, join_style="mitre"))
        return shapely.union_all(geoms)
    segs, levels = binary_segments(p.tree, depth)
    widths = np.maximum(p.line_mm, TAPER * scale * BINARY_RATIO**levels)
    geoms = _bands(p, baselines, float(widths[0]))
    for b, xs in zip(baselines, trunks, strict=True):
        for x in xs:
            lines = shapely.linestrings(_to_sheet(segs, x, b, scale))
            geoms.extend(shapely.buffer(lines, widths / 2, quad_segs=6))
    return shapely.union_all(geoms)


def _curve_strokes(p: IfstreesParams, depth: int, scale: float) -> BaseGeometry:
    """Rows of generator curves from frame to frame, odd rows shifted half a motif.

    The rows are one drawn curve height apart, fitted to the inner height.
    """
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    unit = curve(p.tree, depth)
    _, ey0, _, ey1 = _extent(unit)
    height = scale * (ey1 - ey0)
    rows = max(1, round((y1 - y0) / height))
    pitch_y = (y1 - y0) / rows
    cols = round((x1 - x0) / scale)
    lines = []
    for k in range(rows):
        base = y0 + k * pitch_y + (pitch_y - height) / 2 + scale * ey1
        start = x0 - (scale / 2 if k % 2 else 0.0)
        count = cols + (1 if k % 2 else 0)
        row = np.concatenate([unit[:-1] + i for i in range(count)] + [unit[-1:] + count - 1])
        lines.append(shapely.linestrings(_to_sheet(row, start, base, scale)))
    return shapely.union_all(shapely.buffer(lines, p.line_mm / 2, quad_segs=6))


def generate(params: IfstreesParams) -> Pattern:
    """Build the IFS tree rows; raises ``ValueError`` if the minimum feature/gap or coverage rules cannot be met."""
    p = params
    depth = effective_depth(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    radius = fillet_radius(0.0, p.min_gap_mm)
    holes = strokes_to_holes(strokes(p), inner, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    cut = float(shapely.area([ShapelyPolygon(h) for h in holes]).sum()) / inner.area
    low, high = 1 - COVERAGE_RANGE[1], 1 - COVERAGE_RANGE[0]
    if not low <= cut <= high:
        raise ValueError(
            f"the {p.tree} holes cut {cut:.1%} of the inner area (allowed {low:.0%}..{high:.0%});"
            f" use a {'smaller line_mm or larger size_mm' if cut < low else 'larger line_mm or smaller size_mm'}"
        )
    meta: dict[str, object] = {
        "tree": p.tree,
        "size_mm": round(p.size_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "depth": depth,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "ifstrees", meta)
