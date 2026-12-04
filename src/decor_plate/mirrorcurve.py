"""Mirror curves: closed curves bouncing between two-sided mirrors in a square grid, cut white with black bridges.

Mathematics after Slavik Jablan, 'Mirror Curves' (Bridges 2001, pp. 233-246,
https://archive.bridgesmathart.org/2001/bridges2001-233.html; VisMath version
http://www.mi.sanu.ac.rs/vismath/mir/index.html) and 'Modularity in Art'
(http://www.mi.sanu.ac.rs/vismath/jablan/d3.htm), which formalise the mirror-curve construction
Paulus Gerdes described for the lusona sand drawings ('Geometry from Africa', MAA 1999; 'Lunda
Geometry', 2007).  Only the generic mathematical construction is used; no particular drawing is
reproduced.

The inner rectangle is split into ``cells_x x cells_y`` square-ish cells of at least ``cell_mm``.
A ray of light starts at an edge midpoint, runs at 45 degrees to the next edge midpoint and goes on
through every midpoint unless a two-sided mirror stands there.  A grid edge is one of

* a crossing (no mirror): the curve goes straight through, so two passes cross at the midpoint;
* a mirror along the edge (``ALONG``): the curve bounces back into its own cell (a U-turn whose
  apex stays ``d`` = a quarter of the smaller cell side away from the edge);
* a mirror across the edge, perpendicular to it at its midpoint (``ACROSS``): the curve passes into
  the neighbouring cell but bounces off the mirror (apex ``d`` beside the midpoint).

The sheet border is a mirror along every border edge, so all curves are closed.  Each cell holds four
corner arcs, cubic Bézier curves between the points where the curve meets the cell's edges (exact
straight diagonals between two crossings, exact quarter circles or straight lines between two
mirrors), so the curve has no corners.

Mirror placement is drawn on one square module of ``MODULE`` cells (``CHECKER_MODULE`` for
``checker``) that is symmetric under the eight symmetries of the square (no chirality, so no
pinwheels) and repeated across the sheet (rule 4.4).  The module lattice is centred on the sheet and,
unless the modules fit exactly, both margins hold between half a module and a whole one, so no thin
sliver of a module is left along the frame:

* ``none`` — no mirror but the sheet border: one plain plait;
* ``border`` — mirrors along every module border: a field of separate square knots;
* ``random`` — a random (seeded) mirror kind, or none, for every symmetry orbit of module edges;
* ``checker`` — a checkerboard of 2 x 2 cell blocks whose 'black' blocks hold a cross of four
  mirrors along the edges meeting at their centre: small knots woven into a plait;
* ``ring`` — two concentric closed squares of mirrors around each module centre: a braided ring
  around a small knot, the rings joined by plaited bands.

A closed curve without crossings would be a white ring around a black island.  Such a curve is
removed by turning one of its interior mirrors into a crossing, together with all symmetric and
periodic copies of that mirror; a crossing added this way never creates a new crossing-free curve.

Over/under alternates along every curve: an arc's two ends get opposite states, a crossing keeps the
state and either mirror flips it (it joins the arcs of two corners of different diagonal parity).
Curves are cut into pieces from one under-crossing to the next; a piece is its centreline buffered by
``band / 2``, minus at both ends the over-strand buffered by ``band / 2 + bridge``.

Why the contest rules hold:

* feature width: centrelines of different passes are >= half the smaller cell side apart (parallel
  diagonals, facing apexes 2 d, rings around a cell centre or a node 2 d), so
  ``cell >= 2 (band + min_feature)`` leaves >= min_feature of black between them; an under-strand
  stops ``bridge >= min_feature`` short of the over-strand band;
* gap width: every piece is opened with a disk of radius >= min_gap / 2;
* safety net: of two pieces still closer than min_feature only the larger one is kept;
* connectivity: every curve has a crossing, so pieces are disjoint, simply connected strand segments
  inside the inner rectangle and the material is one region together with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import Literal, get_args

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    open_holes,
    separated,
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

Mirrors = Literal["none", "border", "random", "checker", "ring"]

CROSSING, ALONG, ACROSS = 0, 1, 2
"""Grid edge states: no mirror, a mirror along the edge, a mirror across the edge at its midpoint."""

MODULE = 6
"""Cells per side of the repeated mirror module."""

CHECKER_MODULE = 4
"""Cells per side of the ``checker`` module: two by two blocks of 2 x 2 cells."""

RANDOM_MIRRORS = 0.4
"""Probability that a symmetry orbit of module edges holds a mirror in the ``random`` layout."""

KAPPA = 4 / 3 * math.tan(math.pi / 8) / math.sqrt(2)
"""Bézier handle length as a fraction of the chord: mirror-to-mirror arcs become exact quarter circles."""

ARC_SAMPLES = 16
"""Polyline segments per corner arc."""

Arc = tuple[int, int, int, int]
"""``(i, j, di, dj)``: the arc of cell ``(i, j)`` cutting off its corner node ``(i + di, j + dj)``."""

Step = tuple[Arc, bool]
"""An arc on a curve and whether the curve enters it at its horizontal-edge end."""

Junction = tuple[bool, int, int]
"""A grid edge: ``(True, i, j)`` runs from node ``(i, j)`` to ``(i + 1, j)``, ``(False, i, j)`` to ``(i, j + 1)``."""

EdgeKey = tuple[int, int, int]
"""A module edge ``(kind, i, j)``: kind 0 horizontal, 1 vertical, coordinates modulo the module size."""


@dataclass(frozen=True)
class MirrorcurveParams:
    cell_mm: float = 12.0  # mirror grid cell
    band_mm: float = 2.6  # white curve band width
    bridge_mm: float = 1.6  # black gap around the over-strand where the under-strand passes
    mirrors: Mirrors = "random"  # mirror placement in each module: none, module borders, random, checkerboard blocks or concentric rings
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
    h_edge: np.ndarray
    v_edge: np.ndarray

    @property
    def apex_mm(self) -> float:
        """Distance of a mirror bounce apex from the mirror."""
        return min(self.sx, self.sy) / 4


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _round_down(value: float) -> float:
    return math.floor(round(value * 10, 9)) / 10


def _cells(length_mm: float, cell_mm: float) -> int:
    return math.floor(round(length_mm / cell_mm, 9))


def _validate(p: MirrorcurveParams, inner_w: float, inner_h: float) -> None:
    if p.mirrors not in get_args(Mirrors):
        raise ValueError(f"unknown mirrors {p.mirrors!r}; use one of {', '.join(get_args(Mirrors))}")
    min_band = 2 * fillet_radius(0.0, p.min_gap_mm)
    if p.band_mm < min_band:
        raise ValueError(
            f"band_mm {p.band_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm plus arc margin;"
            f" use band_mm >= {_round_up(min_band):g}"
        )
    if p.bridge_mm < p.min_feature_mm:
        raise ValueError(
            f"bridge_mm {p.bridge_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use bridge_mm >= {p.min_feature_mm:g}"
        )
    min_cell = 2 * (p.band_mm + p.min_feature_mm)
    if p.cell_mm < min_cell:
        raise ValueError(
            f"cell_mm {p.cell_mm:g} leaves less than min_feature {p.min_feature_mm:g} mm of black between"
            f" parallel {p.band_mm:g} mm bands; use cell_mm >= {_round_up(min_cell):g}"
        )
    max_bridge = p.cell_mm / 2 - p.band_mm
    if p.bridge_mm > max_bridge:
        raise ValueError(
            f"bridge_mm {p.bridge_mm:g} cuts away the whole band between neighbouring crossings of"
            f" {p.cell_mm:g} mm cells; use bridge_mm <= {_round_down(max_bridge):g}"
            f" or cell_mm >= {_round_up(2 * (p.band_mm + p.bridge_mm)):g}"
        )
    if _cells(inner_w, p.cell_mm) < 2 or _cells(inner_h, p.cell_mm) < 2:
        raise ValueError(
            f"inner area {inner_w:g} x {inner_h:g} mm fits fewer than 2 x 2 cells of {p.cell_mm:g} mm;"
            f" use cell_mm <= {_round_down(min(inner_w, inner_h) / 2):g}"
        )


# --- mirror layout --------------------------------------------------------------------------------


def _images(key: EdgeKey, m: int) -> set[EdgeKey]:
    """``key`` under the eight symmetries of the periodic ``m x m`` module (reflections in its lines and diagonal)."""
    orbit = {key}
    todo = [key]
    while todo:
        kind, i, j = todo.pop()
        mirror_x = (0, (-i - 1) % m, j) if kind == 0 else (1, -i % m, j)
        diagonal = (1 - kind, j, i)
        for image in (mirror_x, diagonal):
            if image not in orbit:
                orbit.add(image)
                todo.append(image)
    return orbit


@cache
def _orbits(m: int) -> tuple[tuple[EdgeKey, ...], ...]:
    """The edges of an ``m x m`` module grouped into symmetry orbits, in a fixed order."""
    seen: set[EdgeKey] = set()
    orbits: list[tuple[EdgeKey, ...]] = []
    for kind in (0, 1):
        for j in range(m):
            for i in range(m):
                if (kind, i, j) not in seen:
                    orbit = tuple(sorted(_images((kind, i, j), m)))
                    seen.update(orbit)
                    orbits.append(orbit)
    return tuple(orbits)


def module_cells(mirrors: Mirrors) -> int:
    """Cells per side of the repeated mirror module."""
    return CHECKER_MODULE if mirrors == "checker" else MODULE


def _module_state(mirrors: Mirrors, key: EdgeKey, m: int) -> int:
    """State of a module edge in the deterministic layouts.

    ``key`` is in module coordinates: lines ``0 .. m - 1``, a horizontal edge ``(0, i, j)`` spans
    x in ``[i, i + 1]`` on line ``y = j``.  The layouts are folded to one octant around the module
    centre ``(m / 2, m / 2)``: ``a`` is the distance of the edge's line from the centre and ``b`` the
    distance of the edge's far end from the centre along the line (both in cells).
    """
    kind, i, j = key
    centre = m / 2
    line, start = (j, i) if kind == 0 else (i, j)
    a = abs(line - centre)
    b = max(abs(start - centre), abs(start + 1 - centre))
    if mirrors == "border":
        return ALONG if a == centre else CROSSING
    if mirrors == "checker":
        # A checkerboard of 2 x 2 cell blocks centred on the nodes (0, 0) and (m/2, m/2): the
        # 'black' blocks hold a cross of mirrors along the four edges meeting at their centre.
        return ALONG if (a, b) in ((0, 1), (centre, centre)) else CROSSING
    if mirrors == "ring":
        # Two concentric closed squares of mirrors: a braided annulus around a small centre knot.
        return ALONG if a == 2 and b <= 2 or a == 1 and b <= 1 else CROSSING
    return CROSSING


def module_layout(mirrors: Mirrors, rng: np.random.Generator) -> dict[EdgeKey, int]:
    """Edge state for every module edge, symmetric under the eight symmetries of the square."""
    m = module_cells(mirrors)
    layout: dict[EdgeKey, int] = {}
    for orbit in _orbits(m):
        if mirrors == "random":
            state = int(rng.choice((ALONG, ACROSS))) if rng.random() < RANDOM_MIRRORS else CROSSING
        else:
            state = _module_state(mirrors, orbit[0], m)
        layout.update(dict.fromkeys(orbit, state))
    return layout


def _offset(cells: int, m: int) -> int:
    """Module phase: the first module line, so both margins hold between ``m / 2`` and ``m`` cells."""
    rest = cells % m
    return (rest + m) // 2 if rest else 0


def _module_keys(nx: int, ny: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Module orbit index of every grid edge: shapes ``(nx, ny + 1)`` and ``(nx + 1, ny)``."""
    index = {key: n for n, orbit in enumerate(_orbits(m)) for key in orbit}
    ox, oy = _offset(nx, m), _offset(ny, m)
    h = np.array([[index[0, (i - ox) % m, (j - oy) % m] for j in range(ny + 1)] for i in range(nx)])
    v = np.array([[index[1, (i - ox) % m, (j - oy) % m] for j in range(ny)] for i in range(nx + 1)])
    return h, v


def _interior(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    h = np.ones((nx, ny + 1), dtype=bool)
    v = np.ones((nx + 1, ny), dtype=bool)
    h[:, [0, ny]] = False
    v[[0, nx], :] = False
    return h, v


def mirror_layout(mirrors: Mirrors, nx: int, ny: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Edge states of the whole grid: the module tiled, the sheet border mirrored, no crossing-free curve.

    Returns ``(h_edge, v_edge)``: ``h_edge[i, j]`` (shape ``(nx, ny + 1)``) is the edge from node
    ``(i, j)`` to ``(i + 1, j)`` and ``v_edge[i, j]`` (shape ``(nx + 1, ny)``) the one to ``(i, j + 1)``.
    """
    m = module_cells(mirrors)
    layout = module_layout(mirrors, rng)
    orbits = _orbits(m)
    states = np.array([layout[orbit[0]] for orbit in orbits], dtype=np.int8)
    h_orbit, v_orbit = _module_keys(nx, ny, m)
    h_inner, v_inner = _interior(nx, ny)
    h_edge = np.where(h_inner, states[h_orbit], ALONG).astype(np.int8)
    v_edge = np.where(v_inner, states[v_orbit], ALONG).astype(np.int8)
    while True:
        bare = [curve for curve in trace_curves(h_edge, v_edge) if not crossing_visits(h_edge, v_edge, curve)]
        if not bare:
            return h_edge, v_edge
        # Turn the interior mirror of the first bare curve with the fewest copies into a crossing.
        candidates: set[int] = set()
        for arc, h_in in bare[0]:
            for h_end in (h_in, not h_in):
                horizontal, i, j = _junction(arc, h_end)
                if horizontal and h_inner[i, j]:
                    candidates.add(int(h_orbit[i, j]))
                elif not horizontal and v_inner[i, j]:
                    candidates.add(int(v_orbit[i, j]))
        orbit = min(candidates, key=lambda n: (len(orbits[n]), n))
        h_edge[(h_orbit == orbit) & h_inner] = CROSSING
        v_edge[(v_orbit == orbit) & v_inner] = CROSSING


# --- curve topology -------------------------------------------------------------------------------


def _junction(arc: Arc, h_end: bool) -> Junction:
    i, j, di, dj = arc
    return (True, i, j + dj) if h_end else (False, i + di, j)


def _state(h_edge: np.ndarray, v_edge: np.ndarray, arc: Arc, h_end: bool) -> int:
    horizontal, i, j = _junction(arc, h_end)
    return int(h_edge[i, j] if horizontal else v_edge[i, j])


def _is_over(arc: Arc, h_end: bool) -> bool:
    """Over/under state of an arc end at a crossing (down-right diagonals are over on horizontal edges)."""
    _, _, di, dj = arc
    return h_end != (di == dj)


def _flip(arc: Arc, h_end: bool) -> Arc:
    """The arc of the same cell sharing this end's edge (joined to it by a mirror along the edge)."""
    i, j, di, dj = arc
    return (i, j, 1 - di, dj) if h_end else (i, j, di, 1 - dj)


def _across(arc: Arc, h_end: bool) -> Arc:
    """The arc continuing this one straight through the crossing at this end's edge."""
    i, j, di, dj = arc
    if h_end:
        return (i, j + 2 * dj - 1, 1 - di, 1 - dj)
    return (i + 2 * di - 1, j, 1 - di, 1 - dj)


def _beside(arc: Arc, h_end: bool) -> Arc:
    """The arc of the neighbouring cell around the same corner node (joined by a mirror across the edge)."""
    i, j, di, dj = arc
    if h_end:
        return (i, j + 2 * dj - 1, di, 1 - dj)
    return (i + 2 * di - 1, j, 1 - di, dj)


def _next(arc: Arc, h_end: bool, state: int) -> Arc:
    if state == CROSSING:
        return _across(arc, h_end)
    return _flip(arc, h_end) if state == ALONG else _beside(arc, h_end)


def trace_curves(h_edge: np.ndarray, v_edge: np.ndarray) -> list[list[Step]]:
    """Every closed curve as its arcs in order, each with the end the curve enters it by."""
    nx, ny = h_edge.shape[0], v_edge.shape[1]
    seen: set[Arc] = set()
    curves: list[list[Step]] = []
    for j in range(ny):
        for i in range(nx):
            for start in ((i, j, 0, 0), (i, j, 1, 0), (i, j, 0, 1), (i, j, 1, 1)):
                if start in seen:
                    continue
                curve: list[Step] = []
                arc, h_in = start, True
                while not curve or arc != start:
                    curve.append((arc, h_in))
                    seen.add(arc)
                    h_out = not h_in
                    arc, h_in = _next(arc, h_out, _state(h_edge, v_edge, arc, h_out)), h_out
                curves.append(curve)
    return curves


def crossing_visits(h_edge: np.ndarray, v_edge: np.ndarray, curve: list[Step]) -> list[tuple[Junction, bool]]:
    """The crossings ``curve`` passes in order, each with whether the curve goes over there."""
    return [
        (_junction(arc, not h_in), _is_over(arc, not h_in))
        for arc, h_in in curve
        if _state(h_edge, v_edge, arc, not h_in) == CROSSING
    ]


def _pieces(h_edge: np.ndarray, v_edge: np.ndarray, curve: list[Step]) -> list[list[Step]]:
    """``curve`` cut at its under-crossings; each piece runs from one under-crossing to the next."""
    cuts = [
        k
        for k, (arc, h_in) in enumerate(curve)
        if _state(h_edge, v_edge, arc, not h_in) == CROSSING and not _is_over(arc, not h_in)
    ]
    n = len(curve)
    return [
        [curve[(start + 1 + k) % n] for k in range((end - start - 1) % n + 1)]
        for start, end in zip(cuts, cuts[1:] + cuts[:1], strict=True)
    ]


# --- geometry -------------------------------------------------------------------------------------


def _end(c: np.ndarray, a: np.ndarray, b: np.ndarray, apex_mm: float, state: int) -> tuple[np.ndarray, np.ndarray]:
    """Arc endpoint on the edge from corner ``c`` towards ``c + 2a`` and its direction into the arc."""
    a_hat, b_hat = a / np.linalg.norm(a), b / np.linalg.norm(b)
    if state == ALONG:
        return c + a + apex_mm * b_hat, -a_hat
    if state == ACROSS:
        return c + a - apex_mm * a_hat, b_hat
    return c + a, (b - a) / np.linalg.norm(b - a)


def _curve(g: _Grid, arc: Arc) -> np.ndarray:
    """Centreline of ``arc`` from its horizontal-edge end to its vertical-edge end."""
    i, j, di, dj = arc
    c = np.array([g.x0 + (i + di) * g.sx, g.y0 + (j + dj) * g.sy])
    a = np.array([(1 - 2 * di) * g.sx / 2, 0.0])
    b = np.array([0.0, (1 - 2 * dj) * g.sy / 2])
    p0, l0 = _end(c, a, b, g.apex_mm, _state(g.h_edge, g.v_edge, arc, True))
    p3, l3 = _end(c, b, a, g.apex_mm, _state(g.h_edge, g.v_edge, arc, False))
    k = KAPPA * float(np.linalg.norm(p3 - p0))
    p1, p2 = p0 + k * l0, p3 + k * l3
    t = np.linspace(0.0, 1.0, ARC_SAMPLES + 1)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3


def _cutter(curves: dict[Arc, np.ndarray], arc: Arc, h_end: bool, reach_mm: float) -> BaseGeometry:
    """The over-strand at the under-crossing ending ``arc`` at ``h_end``, buffered by ``reach_mm``."""
    over = _flip(arc, h_end)
    return MultiLineString([curves[over], curves[_across(over, h_end)]]).buffer(reach_mm)


def _piece_shape(piece: list[Step], curves: dict[Arc, np.ndarray], band_mm: float, reach_mm: float) -> BaseGeometry:
    bands = [LineString(curves[arc]).buffer(band_mm / 2) for arc, _ in piece]
    (first, h_first), (last, h_last) = piece[0], piece[-1]
    bands[0] = bands[0].difference(_cutter(curves, first, h_first, reach_mm))
    bands[-1] = bands[-1].difference(_cutter(curves, last, not h_last, reach_mm))
    return shapely.union_all(bands)


def generate(params: MirrorcurveParams) -> Pattern:
    """Build the mirror-curve pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    _validate(p, x1 - x0, y1 - y0)
    nx, ny = _cells(x1 - x0, p.cell_mm), _cells(y1 - y0, p.cell_mm)
    h_edge, v_edge = mirror_layout(p.mirrors, nx, ny, np.random.default_rng(p.seed))
    g = _Grid(x0, y0, (x1 - x0) / nx, (y1 - y0) / ny, h_edge, v_edge)

    curves = trace_curves(h_edge, v_edge)
    centrelines = {arc: _curve(g, arc) for curve in curves for arc, _ in curve}
    # The margin absorbs polygon approximation and coordinate rounding, so a bridge of exactly
    # min_feature is not mistaken for a too-thin one.
    reach = p.band_mm / 2 + p.bridge_mm + FILLET_MARGIN_MM
    shapes = [
        _piece_shape(piece, centrelines, p.band_mm, reach)
        for curve in curves
        for piece in _pieces(h_edge, v_edge, curve)
    ]
    cut = open_holes(shapes, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    holes: list[Polygon] = [cut[i] for i in separated([ShapelyPolygon(c) for c in cut], p.min_feature_mm)]

    meta: dict[str, object] = {
        "cells_x": nx,
        "cells_y": ny,
        "cell_w_mm": round(g.sx, 4),
        "cell_h_mm": round(g.sy, 4),
        "module_cells": module_cells(p.mirrors),
        "band_mm": p.band_mm,
        "bridge_mm": p.bridge_mm,
        "mirrors": p.mirrors,
        "mirrors_along": int((h_edge[:, 1:-1] == ALONG).sum() + (v_edge[1:-1, :] == ALONG).sum()),
        "mirrors_across": int((h_edge == ACROSS).sum() + (v_edge == ACROSS).sum()),
        "curves": len(curves),
        "crossings": int((h_edge == CROSSING).sum() + (v_edge == CROSSING).sum()),
        "pieces": len(holes),
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "mirrorcurve", meta)
