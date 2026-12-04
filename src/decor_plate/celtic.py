"""Celtic knotwork: a plait of white ribbons on black, with black bridges where a strand passes under.

Mercat/Cromwell construction: the inner rectangle is split into ``cells_x x cells_y`` grid cells of
at least ``cell_mm``.  Every grid edge either carries a crossing at its midpoint or is a break-line;
border edges are always breaks and each interior edge is one with probability ``breaks``.  Inside a
cell the strand cuts off each corner with an arc between the midpoints of the corner's two edges:
it leaves a crossing along the cell diagonal, and at a break the arcs on the same side of it join in
a U-turn whose apex stays ``d`` = a quarter of the smaller cell side away from the break-line.  A
cell whose four edges are all breaks would hold a ring without crossings, so one of its interior
edges is turned back into a crossing.  The arcs are cubic Bézier curves (exact straight diagonals
between crossings, quarter circles around a cell centre between two breaks).

``symmetry`` mirrors the break-lines across the vertical (x) and/or horizontal (y) centre line: the
grid fits the inner rectangle exactly, so only the edges of one half or quarter are drawn at random
and copied to their mirror images, and a ring fix-up turns a whole orbit of mirrored edges back into
crossings.  The ribbons are then mirror-symmetric; a mirror swaps over and under at every crossing
(a crossing on the mirror line cannot be its own mirror image), while 'xy' is also symmetric under
the 180° rotation about the sheet centre, crossings included.

Crossings alternate over/under along every strand (an arc's two ends always get opposite states,
a break flips the state and a crossing keeps it).  Strands are cut into pieces running from one
under-crossing to the next; a piece is its centreline buffered by ``ribbon / 2``, minus at both ends
the over-strand buffered by ``ribbon / 2 + bridge``.

Why the contest rules hold:

* feature width: centrelines of different ribbon passes are >= half the smaller cell side apart
  (parallel diagonals, facing U-turns 2 d, rings around a cell centre 2 (h - d)), so
  ``cell >= 2 (ribbon + min_feature)`` leaves >= min_feature of black between them; an under-strand
  stops ``bridge >= min_feature`` short of the over-strand ribbon;
* gap width: every piece is opened with a disk of radius >= min_gap / 2;
* safety net: of two pieces still closer than min_feature only the larger one is kept;
* connectivity: pieces are disjoint, simply connected strand segments inside the inner rectangle, so
  the material is one region together with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, open_holes, separated
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

KAPPA = 4 / 3 * math.tan(math.pi / 8) / math.sqrt(2)
"""Bézier handle length as a fraction of the chord: break-to-break arcs become exact quarter circles."""

ARC_SAMPLES = 16
"""Polyline segments per corner arc."""

JOIN_TOLERANCE_MM = 1e-3
"""Simplification tolerance that removes the notches where buffered arcs of one piece meet."""

Arc = tuple[int, int, int, int]
"""``(i, j, di, dj)``: the arc of cell ``(i, j)`` cutting off its corner node ``(i + di, j + dj)``."""

Symmetry = Literal["xy", "x", "y", "none"]


@dataclass(frozen=True)
class CelticParams:
    cell_mm: float = 14.0  # plait grid cell
    ribbon_mm: float = 2.6  # white ribbon width
    bridge_mm: float = 1.6  # black gap around the over-strand where the under-strand passes
    breaks: float = 0.15  # probability of a break-line per grid edge (0 = pure plait)
    symmetry: Symmetry = "xy"  # mirror the break-line layout across the vertical (x) and/or horizontal (y) centre line of the sheet
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Grid:
    x0: float
    y0: float
    sx: float
    sy: float
    h_break: np.ndarray  # (cells_x, cells_y + 1): edge from node (i, j) to (i + 1, j)
    v_break: np.ndarray  # (cells_x + 1, cells_y): edge from node (i, j) to (i, j + 1)

    @property
    def apex_mm(self) -> float:
        """Distance of a U-turn apex from its break-line."""
        return min(self.sx, self.sy) / 4


@dataclass(frozen=True)
class _Piece:
    arcs: list[Arc]
    start: tuple[Arc, bool]  # first arc and whether its under-crossing end is on a horizontal edge
    end: tuple[Arc, bool]


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _round_down(value: float) -> float:
    return math.floor(round(value * 10, 9)) / 10


def _cells(length_mm: float, cell_mm: float) -> int:
    return math.floor(round(length_mm / cell_mm, 9))


def _validate(p: CelticParams, inner_w: float, inner_h: float) -> None:
    min_ribbon = 2 * fillet_radius(0.0, p.min_gap_mm)
    if p.ribbon_mm < min_ribbon:
        raise ValueError(
            f"ribbon_mm {p.ribbon_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm plus arc margin;"
            f" use ribbon_mm >= {_round_up(min_ribbon):g}"
        )
    if p.bridge_mm < p.min_feature_mm:
        raise ValueError(
            f"bridge_mm {p.bridge_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use bridge_mm >= {p.min_feature_mm:g}"
        )
    if not 0 <= p.breaks <= 1:
        raise ValueError(f"breaks {p.breaks:g} is not a probability; use 0 <= breaks <= 1")
    if p.symmetry not in get_args(Symmetry):
        raise ValueError(f"unknown symmetry {p.symmetry!r}; use one of {', '.join(get_args(Symmetry))}")
    min_cell = 2 * (p.ribbon_mm + p.min_feature_mm)
    if p.cell_mm < min_cell:
        raise ValueError(
            f"cell_mm {p.cell_mm:g} leaves less than min_feature {p.min_feature_mm:g} mm of black between"
            f" parallel {p.ribbon_mm:g} mm ribbons; use cell_mm >= {_round_up(min_cell):g}"
        )
    max_bridge = p.cell_mm / 2 - p.ribbon_mm
    if p.bridge_mm > max_bridge:
        raise ValueError(
            f"bridge_mm {p.bridge_mm:g} cuts away the whole ribbon between neighbouring crossings of"
            f" {p.cell_mm:g} mm cells; use bridge_mm <= {_round_down(max_bridge):g}"
            f" or cell_mm >= {_round_up(2 * (p.ribbon_mm + p.bridge_mm)):g}"
        )
    if _cells(inner_w, p.cell_mm) * _cells(inner_h, p.cell_mm) < 2:
        max_cell = max(min(inner_w / 2, inner_h), min(inner_w, inner_h / 2))
        raise ValueError(
            f"inner area {inner_w:g} x {inner_h:g} mm fits fewer than 2 plait cells of {p.cell_mm:g} mm;"
            f" use cell_mm <= {_round_down(max_cell):g}"
        )


def _mirror_axes(symmetry: Symmetry) -> tuple[int, ...]:
    """Edge-array axes mirrored by ``symmetry`` (axis 0 runs along x, axis 1 along y)."""
    return {"xy": (0, 1), "x": (0,), "y": (1,), "none": ()}[symmetry]


def _mirrored(edges: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    """``edges`` with its second half along each of ``axes`` replaced by the mirror image of the first."""
    for axis in axes:
        k = np.arange(edges.shape[axis])
        edges = np.take(edges, np.minimum(k, k[::-1]), axis=axis)
    return edges


def _orbit(edges: np.ndarray, index: tuple[int, int], axes: tuple[int, ...]) -> list[tuple[int, int]]:
    """``index`` into ``edges`` and its mirror images along ``axes``."""
    a, b = index
    xs = {a, edges.shape[0] - 1 - a} if 0 in axes else {a}
    ys = {b, edges.shape[1] - 1 - b} if 1 in axes else {b}
    return [(x, y) for x in xs for y in ys]


def break_lines(
    nx: int, ny: int, probability: float, symmetry: Symmetry, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Random interior break-lines plus the border, mirrored per ``symmetry``; no cell has four breaks.

    Returns ``(h_break, v_break)``: ``h_break[i, j]`` (shape ``(nx, ny + 1)``) is the edge from node
    ``(i, j)`` to ``(i + 1, j)`` and ``v_break[i, j]`` (shape ``(nx + 1, ny)``) the one to ``(i, j + 1)``.
    """
    axes = _mirror_axes(symmetry)
    h_break = _mirrored(rng.random((nx, ny + 1)) < probability, axes)
    v_break = _mirrored(rng.random((nx + 1, ny)) < probability, axes)
    h_break[:, [0, ny]] = True
    v_break[[0, nx], :] = True
    for j in range(ny):
        for i in range(nx):
            if h_break[i, j] and h_break[i, j + 1] and v_break[i, j] and v_break[i + 1, j]:
                interior = [(h_break, (i, r)) for r in (j, j + 1) if 0 < r < ny]
                interior += [(v_break, (c, j)) for c in (i, i + 1) if 0 < c < nx]
                edges, index = interior[int(rng.integers(len(interior)))]
                for mirror in _orbit(edges, index, axes):
                    edges[mirror] = False
    return h_break, v_break


def _is_break(g: _Grid, arc: Arc, h_end: bool) -> bool:
    i, j, di, dj = arc
    return bool(g.h_break[i, j + dj] if h_end else g.v_break[i + di, j])


def _is_over(arc: Arc, h_end: bool) -> bool:
    """Over/under state of an arc end at a crossing (down-right diagonals are over on horizontal edges)."""
    _, _, di, dj = arc
    return h_end != (di == dj)


def _flip(arc: Arc, h_end: bool) -> Arc:
    """The arc of the same cell sharing this end's edge (joined to it when the edge is a break)."""
    i, j, di, dj = arc
    return (i, j, 1 - di, dj) if h_end else (i, j, di, 1 - dj)


def _across(arc: Arc, h_end: bool) -> Arc:
    """The arc continuing this one straight through the crossing at this end's edge."""
    i, j, di, dj = arc
    if h_end:
        return (i, j + 2 * dj - 1, 1 - di, 1 - dj)
    return (i + 2 * di - 1, j, 1 - di, 1 - dj)


def _junction(arc: Arc, h_end: bool) -> tuple[bool, int, int]:
    i, j, di, dj = arc
    return (True, i, j + dj) if h_end else (False, i + di, j)


def _end(c: np.ndarray, a: np.ndarray, b: np.ndarray, apex_mm: float, broken: bool) -> tuple[np.ndarray, np.ndarray]:
    """Arc endpoint on the edge from corner ``c`` towards ``c + 2a`` and its direction into the arc."""
    if broken:
        return c + a + apex_mm * b / np.linalg.norm(b), -a / np.linalg.norm(a)
    return c + a, (b - a) / np.linalg.norm(b - a)


def _curve(g: _Grid, arc: Arc) -> np.ndarray:
    """Centreline of ``arc`` from its horizontal-edge end to its vertical-edge end."""
    i, j, di, dj = arc
    c = np.array([g.x0 + (i + di) * g.sx, g.y0 + (j + dj) * g.sy])
    a = np.array([(1 - 2 * di) * g.sx / 2, 0.0])
    b = np.array([0.0, (1 - 2 * dj) * g.sy / 2])
    p0, l0 = _end(c, a, b, g.apex_mm, _is_break(g, arc, True))
    p3, l3 = _end(c, b, a, g.apex_mm, _is_break(g, arc, False))
    k = KAPPA * float(np.linalg.norm(p3 - p0))
    p1, p2 = p0 + k * l0, p3 + k * l3
    t = np.linspace(0.0, 1.0, ARC_SAMPLES + 1)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3


def _all_arcs(nx: int, ny: int) -> list[Arc]:
    return [(i, j, di, dj) for j in range(ny) for i in range(nx) for dj in (0, 1) for di in (0, 1)]


def _trace(g: _Grid, start: Arc, h_start: bool) -> _Piece:
    """Follow the strand from the under-crossing at ``start``'s end ``h_start`` to the next under-crossing."""
    arcs = [start]
    arc, h_in = start, h_start
    while True:
        h_out = not h_in
        broken = _is_break(g, arc, h_out)
        if not broken and not _is_over(arc, h_out):
            return _Piece(arcs, (start, h_start), (arc, h_out))
        arc = _flip(arc, h_out) if broken else _across(arc, h_out)
        h_in = h_out
        arcs.append(arc)


def _pieces(g: _Grid, arcs: list[Arc]) -> list[_Piece]:
    pieces: list[_Piece] = []
    done: set[Arc] = set()
    for arc in arcs:
        for h_end in (True, False):
            if arc not in done and not _is_break(g, arc, h_end) and not _is_over(arc, h_end):
                piece = _trace(g, arc, h_end)
                pieces.append(piece)
                done.update(piece.arcs)
    return pieces


def _piece_shape(
    piece: _Piece, curves: dict[Arc, np.ndarray], cutters: dict[tuple[bool, int, int], BaseGeometry], ribbon_mm: float
) -> BaseGeometry:
    """The piece's ribbon: its arcs buffered, the end arcs cut back from the over-strand, smoothed at the joins.

    Uniting separately buffered arcs leaves microscopic notches where two arcs meet; a dilation by
    min_feature / 2 closes over such a notch into a sub-minimum material tongue, so the union is
    simplified by ``JOIN_TOLERANCE_MM`` to remove them.  Only the end arcs are cut: a strand may pass
    over its own under-crossing elsewhere in the piece.
    """
    ribbons = [LineString(curves[arc]).buffer(ribbon_mm / 2) for arc in piece.arcs]
    ribbons[0] = ribbons[0].difference(cutters[_junction(*piece.start)])
    ribbons[-1] = ribbons[-1].difference(cutters[_junction(*piece.end)])
    return shapely.union_all(ribbons).simplify(JOIN_TOLERANCE_MM)


def _cutters(
    g: _Grid, pieces: list[_Piece], curves: dict[Arc, np.ndarray], reach_mm: float
) -> dict[tuple[bool, int, int], BaseGeometry]:
    """For every under-crossing: the over-strand's two arcs buffered by ``reach_mm``."""
    cutters: dict[tuple[bool, int, int], BaseGeometry] = {}
    for piece in pieces:
        for arc, h_end in (piece.start, piece.end):
            key = _junction(arc, h_end)
            if key not in cutters:
                over = _flip(arc, h_end)
                cutters[key] = MultiLineString([curves[over], curves[_across(over, h_end)]]).buffer(reach_mm)
    return cutters


def generate(params: CelticParams) -> Pattern:
    """Build the knotwork pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    _validate(p, x1 - x0, y1 - y0)
    nx, ny = _cells(x1 - x0, p.cell_mm), _cells(y1 - y0, p.cell_mm)
    h_break, v_break = break_lines(nx, ny, p.breaks, p.symmetry, np.random.default_rng(p.seed))
    g = _Grid(x0, y0, (x1 - x0) / nx, (y1 - y0) / ny, h_break, v_break)

    arcs = _all_arcs(nx, ny)
    curves = {arc: _curve(g, arc) for arc in arcs}
    pieces = _pieces(g, arcs)
    cutters = _cutters(g, pieces, curves, p.ribbon_mm / 2 + p.bridge_mm)
    shapes = [_piece_shape(piece, curves, cutters, p.ribbon_mm) for piece in pieces]
    cut = open_holes(shapes, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    shapes_cut = [ShapelyPolygon(c) for c in cut]
    holes: list[Polygon] = [cut[i] for i in separated(shapes_cut, p.min_feature_mm)]

    meta: dict[str, object] = {
        "cells_x": nx,
        "cells_y": ny,
        "cell_w_mm": round(g.sx, 4),
        "cell_h_mm": round(g.sy, 4),
        "ribbon_mm": p.ribbon_mm,
        "bridge_mm": p.bridge_mm,
        "breaks": p.breaks,
        "symmetry": p.symmetry,
        "break_lines": int(h_break[:, 1:-1].sum() + v_break[1:-1, :].sum()),
        "crossings": len(cutters),
        "pieces": len(holes),
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "celtic", meta)
