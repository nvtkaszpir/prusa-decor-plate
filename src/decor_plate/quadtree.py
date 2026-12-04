"""Quadtree: recursive subdivision compositions, every leaf cell a white hole in black lines.

Sources:

* Generative Art Index, "Quadtree / Recursive Quad Split",
  https://generative-art-index.vercel.app/algorithm/quadtree/ (split a cell into four quadrants
  until a criterion or a coin flip stops it; random decisions give irregular nested grids), and
  "Fractal / Recursive Subdivision", https://generative-art-index.vercel.app/algorithm/fractal-recursion/.
* R. A. Finkel, J. L. Bentley, "Quad trees: a data structure for retrieval on composite keys",
  Acta Informatica 4 (1974), https://doi.org/10.1007/BF00288933.
* J. L. Bentley, "Multidimensional binary search trees used for associative searching",
  CACM 18 (1975), https://doi.org/10.1145/361002.361007 (k-d tree: alternating axis splits).
* Golden rectangle whirl: https://mathworld.wolfram.com/GoldenRectangle.html (cutting a square off
  a golden rectangle leaves a smaller golden rectangle; repeating it turning one way spirals in).

Variants (``split``), all built from the same guillotine subdivision engine:

* ``quad``: an exact-fit grid of near-square root cells, each recursively split into four quadrants.
  The decision is driven by a smooth seeded noise field (a few random plane waves, rank-normalised
  to a uniform value ``u`` in [0, 1]): a cell splits while ``u`` at its centre is below a threshold
  that starts at ``density`` and decays per level, so fine and coarse regions drift across the
  sheet. Lines are thicker the shallower the split (root grid twice ``line_mm``).
* ``mondrian``: generic random binary splits of the whole inner area. The axis favours the longer
  side; cut positions snap to a ``min_cell_mm / 2`` lattice so lines in different branches align,
  line weights are drawn at random (some 1.6x or 2.2x ``line_mm``) and a few leaves stay solid
  black. A grid composition in the spirit of neo-plasticism, not a replica of any painting.
* ``golden``: an exact-fit grid of near-golden (1 : phi) tiles; each tile whirls in by cutting
  ``1/phi`` of its long side off alternating sides (left, top, right, bottom, ...) until the cells
  reach ``min_cell_mm``. Neighbouring tiles mirror each other; with probability ``density`` a tile
  picks a random seeded orientation instead. Tile borders are drawn twice as thick.
* ``kd_random``: k-d tree style splits that alternate axis with depth at random ratios
  (0.2 .. 0.8 of the cell); line weight decreases with depth.
* ``circle_quad``: the ``quad`` subdivision with uniform lines, every leaf showing the largest
  circle that fits inside its cell instead of a rounded rectangle.

Construction and why the contest rules hold:

* every cut is a line of width ``w >= line_mm >= min_feature``; a leaf's hole is its cell inset by
  half the width of the line on each side (``line_mm / 2`` along the frame). Each cell side lies
  on exactly one cut line (guillotine subdivision), so holes of neighbouring cells are at least
  that line's width apart and never touch.
* a cut is only made when both children keep a hole extent of at least
  ``min_cell_mm - line_mm >= 2 * fillet_radius`` along the cut axis, so every rectangle hole is
  wide enough; rectangles are opened with the fillet radius (``open_holes``) which only rounds
  their corners. Circles have a diameter of at least the same extent.
* holes are disjoint, simply connected and inside the inner rectangle, so the material stays one
  connected region with the frame. The material fraction is checked against ``COVERAGE_RANGE``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from shapely import Point, box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import coords, fillet_radius, hole_pattern, inner_bounds, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)
from decor_plate.validate import COVERAGE_RANGE

Split = Literal["quad", "mondrian", "golden", "kd_random", "circle_quad"]

MAX_CELL_FACTOR = 8.0
"""Cells longer than ``MAX_CELL_FACTOR * min_cell_mm`` always split, so the whole sheet is subdivided."""

DECAY = 0.75
"""Split threshold factor per halving of the cell below the maximum cell size."""

PHI = (1 + math.sqrt(5)) / 2

MONDRIAN_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 1.6, 2.2)
"""Line weights (x ``line_mm``) drawn per mondrian cut."""

MONDRIAN_SOLID = 0.1
"""Probability that a mondrian leaf stays solid black."""

KD_RATIO = (0.2, 0.8)
"""Range of the random kd_random cut ratio."""

NOISE_WAVES = 4
NOISE_SAMPLES = 64


@dataclass(frozen=True)
class QuadtreeParams:
    split: Split = "mondrian"  # quad (noise-driven 4-way splits), mondrian (random binary splits, varied line weights), golden (tiled golden-rectangle whirls), kd_random (alternating axis splits at random ratios), circle_quad (quadtree with a circle hole per leaf)
    min_cell_mm: float = 6.0  # smallest cell, measured between line centres of base-width lines
    line_mm: float = 2.0  # base width of the black lines; some cuts are drawn thicker
    density: float = 0.6  # split probability (quad/circle_quad: noise threshold; golden: chance a tile is randomly oriented)
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Cell:
    """Cell between line centres ``(x0, y0, x1, y1)`` with the half widths of its left/top/right/bottom lines."""

    x0: float
    y0: float
    x1: float
    y1: float
    hl: float
    ht: float
    hr: float
    hb: float
    depth: int = 0

    @property
    def size(self) -> float:
        return max(self.x1 - self.x0, self.y1 - self.y0)

    def hole(self) -> tuple[float, float, float, float]:
        return self.x0 + self.hl, self.y0 + self.ht, self.x1 - self.hr, self.y1 - self.hb

    def cut_range(self, axis: int, w: float, min_hole: float) -> tuple[float, float]:
        """Feasible centre positions of a cut of width ``w`` across ``axis`` (0 = vertical line at x)."""
        if axis == 0:
            return self.x0 + self.hl + w / 2 + min_hole, self.x1 - self.hr - w / 2 - min_hole
        return self.y0 + self.ht + w / 2 + min_hole, self.y1 - self.hb - w / 2 - min_hole

    def cut(self, axis: int, s: float, w: float) -> tuple[_Cell, _Cell]:
        d, h = self.depth + 1, w / 2
        if axis == 0:
            return (
                _Cell(self.x0, self.y0, s, self.y1, self.hl, self.ht, h, self.hb, d),
                _Cell(s, self.y0, self.x1, self.y1, h, self.ht, self.hr, self.hb, d),
            )
        return (
            _Cell(self.x0, self.y0, self.x1, s, self.hl, self.ht, self.hr, h, d),
            _Cell(self.x0, s, self.x1, self.y1, self.hl, h, self.hr, self.hb, d),
        )


def _min_hole(p: QuadtreeParams) -> float:
    return p.min_cell_mm - p.line_mm


def _validate(p: QuadtreeParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if not 0.0 <= p.density <= 1.0:
        raise ValueError(f"density must be within [0, 1], got {p.density:g}; use e.g. density=0.6")
    need = p.line_mm + 2 * fillet_radius(0.0, p.min_gap_mm)
    if p.min_cell_mm < need:
        raise ValueError(
            f"min_cell_mm {p.min_cell_mm:g} leaves holes narrower than min_gap {p.min_gap_mm:g} mm inside"
            f" {p.line_mm:g} mm lines; use min_cell_mm >= {math.ceil(need * 10) / 10:g}"
        )


def _grid(bounds: tuple[float, float, float, float], cell_w: float, cell_h: float, half: float, edge: float) -> list[_Cell]:
    """Exact-fit grid of root cells close to ``cell_w x cell_h``; inner lines ``2 * half`` wide, frame side ``edge``."""
    x0, y0, x1, y1 = bounds
    nx = max(1, round((x1 - x0) / cell_w))
    ny = max(1, round((y1 - y0) / cell_h))
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    return [
        _Cell(
            float(xs[i]), float(ys[j]), float(xs[i + 1]), float(ys[j + 1]),
            edge if i == 0 else half, edge if j == 0 else half,
            edge if i == nx - 1 else half, edge if j == ny - 1 else half,
        )
        for j in range(ny)
        for i in range(nx)
    ]


def _noise(bounds: tuple[float, float, float, float], rng: np.random.Generator) -> Callable[[float, float], float]:
    """Smooth field of a few random plane waves, rank-normalised to a uniform value in [0, 1]."""
    x0, y0, x1, y1 = bounds
    extent = max(x1 - x0, y1 - y0)
    angles = rng.uniform(0, 2 * math.pi, NOISE_WAVES)
    k = 2 * math.pi / (extent * rng.uniform(0.35, 0.9, NOISE_WAVES))
    kx, ky, phase = k * np.cos(angles), k * np.sin(angles), rng.uniform(0, 2 * math.pi, NOISE_WAVES)

    def raw(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.cos(np.multiply.outer(x, kx) + np.multiply.outer(y, ky) + phase).sum(axis=-1)

    gx, gy = np.meshgrid(np.linspace(x0, x1, NOISE_SAMPLES), np.linspace(y0, y1, NOISE_SAMPLES))
    ranks = np.sort(raw(gx.ravel(), gy.ravel()))
    return lambda x, y: float(np.searchsorted(ranks, raw(np.array(x), np.array(y)))) / len(ranks)


def _threshold(p: QuadtreeParams, size: float) -> float:
    """Split probability of a cell: 1 above the maximum cell size, then ``density`` decaying per halving."""
    max_cell = MAX_CELL_FACTOR * p.min_cell_mm
    if size > max_cell:
        return 1.0
    return p.density * DECAY ** math.log2(max_cell / size)


def _quad_cut(cell: _Cell, w: float, min_hole: float) -> list[_Cell] | None:
    """Four quadrants of ``cell`` with cuts of width ``w`` near its centre, or ``None`` if they do not fit."""
    cuts = []
    for axis, mid in ((0, (cell.x0 + cell.x1) / 2), (1, (cell.y0 + cell.y1) / 2)):
        lo, hi = cell.cut_range(axis, w, min_hole)
        if lo > hi:
            return None
        cuts.append(min(max(mid, lo), hi))
    return [q for half in cell.cut(0, cuts[0], w) for q in half.cut(1, cuts[1], w)]


def _quad(p: QuadtreeParams, rng: np.random.Generator) -> list[_Cell]:
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    noise = _noise(bounds, rng)
    root = 2 * MAX_CELL_FACTOR * p.min_cell_mm
    circles = p.split == "circle_quad"
    thick = 1.0 if circles else 2.0
    stack = _grid(bounds, root, root, thick * p.line_mm / 2, p.line_mm / 2)
    leaves: list[_Cell] = []
    while stack:
        cell = stack.pop()
        w = p.line_mm * (1.0 if circles else max(1.0, 1.5 - 0.25 * (cell.depth // 2)))  # a quad cut is two binary cuts
        u = noise((cell.x0 + cell.x1) / 2, (cell.y0 + cell.y1) / 2)
        quads = _quad_cut(cell, w, _min_hole(p)) if u < _threshold(p, cell.size) else None
        if quads is None:
            leaves.append(cell)
        else:
            stack.extend(quads)
    return leaves


def _binary(p: QuadtreeParams, rng: np.random.Generator) -> tuple[list[_Cell], list[_Cell]]:
    """Leaves and solid leaves of the mondrian / kd_random binary subdivisions."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    edge = p.line_mm / 2
    first = 0 if x1 - x0 >= y1 - y0 else 1
    stack = [_Cell(x0, y0, x1, y1, edge, edge, edge, edge)]
    lattice = p.min_cell_mm / 2
    leaves: list[_Cell] = []
    solid: list[_Cell] = []
    while stack:
        cell = stack.pop()
        go = rng.random() < _threshold(p, cell.size)
        if p.split == "mondrian":
            w_x, w_y = cell.x1 - cell.x0, cell.y1 - cell.y0
            axis = 0 if rng.random() < w_x**2 / (w_x**2 + w_y**2) else 1
            weight = float(rng.choice(MONDRIAN_WEIGHTS))
            ratio = rng.random()
        else:
            axis = (first + cell.depth) % 2
            weight = max(1.0, 2.0 - 0.35 * cell.depth)
            ratio = rng.uniform(*KD_RATIO)
        children = None
        if go:
            for ax in (axis, 1 - axis):
                for w in dict.fromkeys((weight * p.line_mm, p.line_mm)):
                    lo, hi = cell.cut_range(ax, w, _min_hole(p))
                    start = x0 if ax == 0 else y0
                    if p.split == "mondrian":
                        ks = range(math.ceil((lo - start) / lattice - 1e-9), math.floor((hi - start) / lattice + 1e-9) + 1)
                        if not ks:
                            continue
                        s = start + lattice * ks[min(int(ratio * len(ks)), len(ks) - 1)]
                    else:
                        if lo > hi:
                            continue
                        a, b = (cell.x0, cell.x1) if ax == 0 else (cell.y0, cell.y1)
                        s = min(max(a + ratio * (b - a), lo), hi)
                    children = cell.cut(ax, s, w)
                    break
                if children is not None or (p.split == "kd_random" and _threshold(p, cell.size) < 1.0):
                    break  # kd_random only turns to the other axis when the cell must split
        if children is not None:
            stack.extend(reversed(children))
        elif p.split == "mondrian" and rng.random() < MONDRIAN_SOLID:
            solid.append(cell)
        else:
            leaves.append(cell)
    return leaves, solid


def _golden(p: QuadtreeParams, rng: np.random.Generator) -> list[_Cell]:
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    short = MAX_CELL_FACTOR * p.min_cell_mm
    tiles = _grid(bounds, PHI * short, short, p.line_mm, p.line_mm / 2)
    nx = round((bounds[2] - bounds[0]) / (tiles[0].x1 - tiles[0].x0))
    leaves: list[_Cell] = []
    for t, tile in enumerate(tiles):
        row, col = divmod(t, nx)
        left, top = col % 2 == 0, row % 2 == 0
        if rng.random() < p.density:
            left, top = bool(rng.random() < 0.5), bool(rng.random() < 0.5)
        cell, step = tile, 0
        while True:
            axis = 0 if cell.x1 - cell.x0 >= cell.y1 - cell.y0 else 1
            low = left if axis == 0 else top  # carve the square from the low (left/top) side
            w = p.line_mm * max(1.0, 1.5 - 0.25 * step)
            a, b = (cell.x0, cell.x1) if axis == 0 else (cell.y0, cell.y1)
            s = a + (b - a) / PHI if low else b - (b - a) / PHI
            lo, hi = cell.cut_range(axis, w, _min_hole(p))
            if not lo <= s <= hi:
                leaves.append(cell)
                break
            first, second = cell.cut(axis, s, w)
            square, cell = (first, second) if low else (second, first)
            leaves.append(square)
            if axis == 0:
                left = not left
            else:
                top = not top
            step += 1
    return leaves


def _circle(cell: _Cell) -> Polygon:
    hx0, hy0, hx1, hy1 = cell.hole()
    r = min(hx1 - hx0, hy1 - hy0) / 2
    disk = Point((hx0 + hx1) / 2, (hy0 + hy1) / 2).buffer(r, quad_segs=max(8, math.ceil(2 * r)))
    return coords(disk)


def _holes(p: QuadtreeParams) -> tuple[list[Polygon], int]:
    rng = np.random.default_rng(p.seed)
    solid: list[_Cell] = []
    if p.split in ("quad", "circle_quad"):
        leaves = _quad(p, rng)
    elif p.split == "golden":
        leaves = _golden(p, rng)
    else:
        leaves, solid = _binary(p, rng)
    if p.split == "circle_quad":
        return [_circle(c) for c in leaves], len(leaves)
    holes = open_holes(
        (box(*c.hole()) for c in leaves),
        inset_mm=0.0,
        radius_mm=fillet_radius(0.0, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    return holes, len(leaves) + len(solid)


def generate(params: QuadtreeParams) -> Pattern:
    """Build the subdivision pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    holes, cells = _holes(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    material = 1.0 - sum(ShapelyPolygon(h).area for h in holes) / ((x1 - x0) * (y1 - y0))
    if not COVERAGE_RANGE[0] <= material <= COVERAGE_RANGE[1]:
        hint = "a smaller min_cell_mm or thinner line_mm" if material > COVERAGE_RANGE[1] else "a thicker line_mm or smaller min_cell_mm"
        raise ValueError(f"{p.split} subdivision leaves {material:.0%} material, outside {COVERAGE_RANGE}; use {hint}")
    meta: dict[str, object] = {
        "split": p.split,
        "min_cell_mm": round(p.min_cell_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "density": round(p.density, 4),
        "seed": p.seed,
        "cells": cells,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "quadtree", meta)
