"""Square packing: white square (or triangle) holes of many sizes packed edge to edge in black.

Sources:

* shimmers generative sketch book (C. Gelinas), sketches "square-packing" and "spiral-pack",
  https://dgtized.github.io/shimmers/ (idea only: squares of decreasing size packed into the gaps
  left by larger ones, and shapes packed along a spiral; no code is taken from the artwork repo).
* Wikipedia, "Squaring the square", https://en.wikipedia.org/wiki/Squaring_the_square, and
  A. J. W. Duijvestijn, "Simple perfect squared square of lowest order", J. Combin. Theory B 25
  (1978) 240-243, https://doi.org/10.1016/0095-8956(78)90041-2 (21 unequal squares tile a square
  of side 112; Bouwkamp code [50,35,27][8,19][15,17,11][6,24][29,25,9,2][7,18][16][42][4,37][33],
  catalogued at http://www.squaring.net/sq/ss/spss/o21/spsso21.html).
* Wikipedia, "Packing problems", https://en.wikipedia.org/wiki/Packing_problems, and "Random
  sequential adsorption", https://en.wikipedia.org/wiki/Random_sequential_adsorption (greedy
  random placement, largest first, until no more shapes fit).

Variants (``packing``):

* ``random_squares``: axis-aligned squares from ``max_mm`` down to ``min_mm`` in geometric size
  levels, placed at random free spots, largest first. Every level but the last fills only a share
  of the free area, so all sizes appear; the smallest level saturates the remaining space.
* ``squared_square``: Duijvestijn's order-21 perfect squared square, scaled so its largest square
  is about ``max_mm`` and tiled across the sheet (whole tiles across the width, clipped evenly at
  top and bottom); each tile takes one of the eight square symmetries at random. Squares too small
  for a ``min_mm`` hole stay solid black.
* ``rotated_squares``: the ``random_squares`` packing with every square turned by a random angle.
* ``spiral_squares``: a grid of tiles about ``4 * max_mm`` wide, each holding squares strung along
  a spiral whose pitch is the local square size plus the gap; squares grow from ``min_mm`` at the
  centre to ``max_mm / 2`` at the tile's inscribed circle and turn with the spiral. Neighbouring
  spirals wind in opposite directions; rotated random squares fill the tile corners and the gaps
  between turns.
* ``triangles``: the random packing with equilateral triangles pointing up or down.

Construction and why the contest rules hold:

* every hole is a convex polygon inside the inner area inset by ``gap_mm / 2``; placement is
  checked on a raster of the forbidden zone (all points within ``gap_mm`` of a placed hole) with a
  half-pixel-diagonal margin on both sides, which guarantees any two holes stay >= ``gap_mm >=
  min_feature`` apart (squared-square cells are inset by ``gap_mm / 2``, so neighbours keep the gap).
* holes are opened with the fillet radius (``open_holes``): corners round off and every hole is at
  least ``2 * fillet_radius >= min_gap`` wide; ``min_mm`` is validated so even the smallest square
  or triangle survives the opening.
* holes are disjoint, simply connected and inside the inner rectangle, so the material stays one
  connected region with the frame. The material fraction is checked against ``COVERAGE_RANGE``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import ndimage
from shapely import box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, open_holes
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

Packing = Literal["random_squares", "squared_square", "rotated_squares", "spiral_squares", "triangles"]

DUIJVESTIJN = (50, 35, 27, 8, 19, 15, 17, 11, 6, 24, 29, 25, 9, 2, 7, 18, 16, 42, 4, 37, 33)
"""Bouwkamp order of Duijvestijn's simple perfect squared square of order 21 (side 112)."""

DUIJVESTIJN_SIDE = 112

RASTER_MM = 0.25
"""Pixel size of the placement raster."""

LEVEL_RATIO = 0.8
"""Size ratio between consecutive packing levels."""

LEVEL_SHARE = 0.15
"""Share of the free area (in hole area) a non-final level may fill."""

SPIRAL_TILE = 4.0
"""Spiral tile size in multiples of ``max_mm``."""

SPIRAL_STEP_MM = 0.25
"""Arc length step when walking a spiral."""

SPIRAL_FILL = 0.5
"""Largest spiral square and largest fill square, as a fraction of ``max_mm``."""

SQRT3 = math.sqrt(3.0)


@dataclass(frozen=True)
class SquarepackParams:
    packing: Packing = "random_squares"  # random_squares (axis-aligned greedy packing), squared_square (tiled Duijvestijn perfect squared square), rotated_squares (randomly turned squares), spiral_squares (squares growing along tiled spirals), triangles (equilateral triangles up/down)
    max_mm: float = 30.0  # side of the largest square / triangle hole
    min_mm: float = 3.0  # side of the smallest square / triangle hole
    gap_mm: float = 1.8  # black gap between neighbouring holes
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def duijvestijn() -> list[tuple[int, int, int]]:
    """Squares ``(x, y, side)`` of the order-21 squared square, decoded from its Bouwkamp order.

    Each square goes to the left end of the topmost (then leftmost) segment of the filled skyline.
    """
    sky = [[0, DUIJVESTIJN_SIDE, 0]]  # segments [x, width, filled depth]
    squares = []
    for s in DUIJVESTIJN:
        i = min(range(len(sky)), key=lambda k: (sky[k][2], sky[k][0]))
        x, w, d = sky[i]
        squares.append((x, d, s))
        sky[i : i + 1] = [[x, s, d + s]] + ([[x + s, w - s, d]] if w > s else [])
        merged: list[list[int]] = []
        for seg in sky:
            if merged and merged[-1][2] == seg[2]:
                merged[-1][1] += seg[1]
            else:
                merged.append(seg)
        sky = merged
    return squares


def _min_side(p: SquarepackParams) -> float:
    """Smallest square / triangle side that keeps a hole after opening with the fillet radius."""
    r = fillet_radius(0.0, p.min_gap_mm)
    return 2 * SQRT3 * r if p.packing == "triangles" else 2 * r


def _validate(p: SquarepackParams) -> None:
    if p.gap_mm < p.min_feature_mm:
        raise ValueError(
            f"gap_mm {p.gap_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use gap_mm >= {p.min_feature_mm:g}"
        )
    need = _min_side(p)
    if p.min_mm < need:
        raise ValueError(
            f"min_mm {p.min_mm:g} leaves {p.packing} holes narrower than min_gap {p.min_gap_mm:g} mm;"
            f" use min_mm >= {math.ceil(need * 10) / 10:g}"
        )
    if p.max_mm < p.min_mm:
        raise ValueError(f"max_mm {p.max_mm:g} is below min_mm {p.min_mm:g}; use max_mm >= {p.min_mm:g}")


def _shape(kind: str, cx: float, cy: float, side: float, angle: float) -> np.ndarray:
    """Vertices of a square or an equilateral triangle centred at ``(cx, cy)``, turned by ``angle``."""
    if kind == "triangles":
        r = side / SQRT3  # circumradius
        a = angle + np.array([0.0, 2 * math.pi / 3, 4 * math.pi / 3])
        return np.column_stack((cx + r * np.cos(a), cy + r * np.sin(a)))
    h = side / 2
    c, s = math.cos(angle), math.sin(angle)
    local = np.array([(-h, -h), (h, -h), (h, h), (-h, h)])
    return np.column_stack((cx + local[:, 0] * c - local[:, 1] * s, cy + local[:, 0] * s + local[:, 1] * c))


def _inradius(kind: str, side: float) -> float:
    return side / (2 * SQRT3) if kind == "triangles" else side / 2


def _distance(verts: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Euclidean distance from points to a convex polygon (0 inside)."""
    best = np.full(np.broadcast_shapes(x.shape, y.shape), np.inf)
    inside = np.ones(best.shape, dtype=bool)
    edges = np.roll(verts, -1, axis=0) - verts
    orient = 1.0 if float(np.sum(verts[:, 0] * edges[:, 1] - verts[:, 1] * edges[:, 0])) > 0 else -1.0
    for (ax, ay), (ex, ey) in zip(verts.tolist(), edges.tolist(), strict=True):
        px, py = x - ax, y - ay
        t = np.clip((px * ex + py * ey) / (ex * ex + ey * ey), 0.0, 1.0)
        best = np.minimum(best, np.hypot(px - t * ex, py - t * ey))
        inside &= orient * (ex * py - ey * px) >= 0
    return np.where(inside, 0.0, best)


def _offset(verts: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Largest signed distance from points to the edge lines of a convex polygon, a lower bound of ``_distance``."""
    edges = np.roll(verts, -1, axis=0) - verts
    orient = 1.0 if float(np.sum(verts[:, 0] * edges[:, 1] - verts[:, 1] * edges[:, 0])) > 0 else -1.0
    out = None
    for (ax, ay), (ex, ey) in zip(verts.tolist(), edges.tolist(), strict=True):
        k = orient / math.hypot(ex, ey)
        d = (x - ax) * (ey * k) - (y - ay) * (ex * k)
        out = d if out is None else np.maximum(out, d)
    return out


class _Packer:
    """Greedy placement of convex holes inside ``area`` that keeps every pair >= ``gap`` apart.

    ``forbidden`` marks pixel centres within ``gap + PAD`` of a placed hole; a candidate is accepted
    when no pixel centre within ``PAD`` of it is forbidden (``PAD`` = half a pixel diagonal), which
    rules out any pair of points closer than ``gap``.
    """

    def __init__(self, area: tuple[float, float, float, float], gap: float) -> None:
        self.area, self.gap, self.h = area, gap, RASTER_MM
        self.pad = RASTER_MM / math.sqrt(2) + 1e-9
        x0, y0, x1, y1 = area
        self.ox, self.oy = x0 - self.h, y0 - self.h
        self.nx = math.ceil((x1 - x0) / self.h) + 2
        self.ny = math.ceil((y1 - y0) / self.h) + 2
        self.forbidden = np.zeros((self.ny, self.nx), dtype=bool)
        self.holes: list[np.ndarray] = []

    def _window(self, verts: np.ndarray, pad: float, *, exact: bool) -> tuple[slice, slice, np.ndarray] | None:
        """Pixel centres within ``pad`` of the polygon (``exact=False``: a superset bounded by its offset edges)."""
        h = self.h
        (bx0, by0), (bx1, by1) = verts.min(axis=0) - pad, verts.max(axis=0) + pad
        i0, i1 = max(0, math.ceil((bx0 - self.ox) / h - 0.5)), min(self.nx, math.floor((bx1 - self.ox) / h - 0.5) + 1)
        j0, j1 = max(0, math.ceil((by0 - self.oy) / h - 0.5)), min(self.ny, math.floor((by1 - self.oy) / h - 0.5) + 1)
        if i0 >= i1 or j0 >= j1:
            return None
        xs = self.ox + (np.arange(i0, i1) + 0.5) * h
        ys = self.oy + (np.arange(j0, j1) + 0.5) * h
        dist = _distance if exact else _offset
        mask = dist(verts, xs[None, :], ys[:, None]) <= pad
        return slice(j0, j1), slice(i0, i1), mask

    def _pixel(self, x: float, y: float) -> tuple[int, int]:
        return int((y - self.oy) / self.h), int((x - self.ox) / self.h)

    def fits(self, verts: np.ndarray, bounds: tuple[float, float, float, float] | None = None) -> bool:
        x0, y0, x1, y1 = bounds or self.area
        (vx0, vy0), (vx1, vy1) = verts.min(axis=0), verts.max(axis=0)
        if vx0 < x0 or vy0 < y0 or vx1 > x1 or vy1 > y1:
            return False
        # quick reject: the pixels holding the vertices and the centroid are part of the footprint
        for x, y in (*verts.tolist(), verts.mean(axis=0).tolist()):
            if self.forbidden[self._pixel(x, y)]:
                return False
        window = self._window(verts, self.pad, exact=False)
        return window is None or not self.forbidden[window[0], window[1]][window[2]].any()

    def place(self, verts: np.ndarray) -> None:
        self.holes.append(verts)
        window = self._window(verts, self.gap + self.pad, exact=True)
        if window is not None:
            self.forbidden[window[0], window[1]] |= window[2]

    def fill(self, kind: str, sizes: np.ndarray, rng: np.random.Generator, *, rotate: bool) -> None:
        """Place shapes level by level, largest first, at random free pixel centres."""
        h = self.h
        x0, y0, x1, y1 = self.area
        xs = self.ox + (np.arange(self.nx) + 0.5) * h
        ys = self.oy + (np.arange(self.ny) + 0.5) * h
        for level, side in enumerate(sizes):
            inr = _inradius(kind, side)
            clear = ndimage.distance_transform_edt(np.pad(~self.forbidden, 1))[1:-1, 1:-1] * h
            alive = clear > inr
            alive &= ((xs >= x0 + inr) & (xs <= x1 - inr))[None, :]
            alive &= ((ys >= y0 + inr) & (ys <= y1 - inr))[:, None]
            order = rng.permutation(np.flatnonzero(alive))
            if level < len(sizes) - 1:
                budget = math.ceil(LEVEL_SHARE * (~self.forbidden).sum() * h * h / (side * side))
            else:
                budget = len(order)
            if kind == "triangles":
                angles = math.pi / 2 + math.pi * rng.integers(0, 2, len(order))
            elif rotate:
                angles = rng.uniform(0.0, math.pi / 2, len(order))
            else:
                angles = np.zeros(len(order))
            dead = np.zeros(self.ny * self.nx, dtype=bool)
            placed = 0
            for idx, angle in zip(order.tolist(), angles.tolist(), strict=True):
                if placed >= budget:
                    break
                if dead[idx]:
                    continue
                j, i = divmod(idx, self.nx)
                cx, cy = float(xs[i]), float(ys[j])
                verts = _shape(kind, cx, cy, side, angle)
                if not self.fits(verts):
                    continue
                self.place(verts)
                placed += 1
                # candidates whose inscribed disk comes within gap of this hole's inscribed disk cannot fit
                reach = 2 * inr + self.gap
                k = math.ceil(reach / h)
                ii = np.arange(max(0, i - k), min(self.nx, i + k + 1))
                jj = np.arange(max(0, j - k), min(self.ny, j + k + 1))
                near = (xs[ii][None, :] - cx) ** 2 + (ys[jj][:, None] - cy) ** 2 < reach * reach
                dead.reshape(self.ny, self.nx)[jj[0] : jj[-1] + 1, ii[0] : ii[-1] + 1] |= near


def _levels(max_mm: float, min_mm: float) -> np.ndarray:
    n = 1 if max_mm <= min_mm else math.ceil(math.log(max_mm / min_mm) / math.log(1 / LEVEL_RATIO)) + 1
    return np.geomspace(max_mm, min_mm, n)


def _spirals(p: SquarepackParams, packer: _Packer, rng: np.random.Generator) -> int:
    """String growing squares along one spiral per tile; returns the number of tiles."""
    x0, y0, x1, y1 = packer.area
    tile = SPIRAL_TILE * p.max_mm
    nx, ny = max(1, round((x1 - x0) / tile)), max(1, round((y1 - y0) / tile))
    tw, th = (x1 - x0) / nx, (y1 - y0) / ny
    radius = min(tw, th) / 2
    corner = math.hypot(tw, th) / 2
    g, largest = p.gap_mm, max(p.min_mm, SPIRAL_FILL * p.max_mm)
    for row in range(ny):
        for col in range(nx):
            cx, cy = x0 + (col + 0.5) * tw, y0 + (row + 0.5) * th
            bounds = (x0 + col * tw, y0 + row * th, x0 + (col + 1) * tw, y0 + (row + 1) * th)
            turn = 1.0 if (row + col) % 2 == 0 else -1.0
            theta, r = float(rng.uniform(0.0, 2 * math.pi)), 0.0
            last: tuple[float, float, float] | None = None  # x, y, side of the last placed square
            while r <= corner:
                side = p.min_mm + (largest - p.min_mm) * min(1.0, r / radius)
                x, y = cx + r * math.cos(theta), cy + r * math.sin(theta)
                if last is None or math.hypot(x - last[0], y - last[1]) >= (last[2] + side) / 2 + g:
                    # tangent direction of the outward spiral
                    pitch = (side + g) / (2 * math.pi)
                    angle = theta + turn * math.atan2(max(r, 1e-9), pitch)
                    verts = _shape("squares", x, y, side, angle)
                    if packer.fits(verts, bounds):
                        packer.place(verts)
                        last = (x, y, side)
                # step SPIRAL_STEP_MM along the arc; the radius grows by one pitch per turn
                pitch = (side + g) / (2 * math.pi)
                dtheta = SPIRAL_STEP_MM / math.hypot(max(r, pitch), pitch)
                theta += turn * dtheta
                r += pitch * dtheta
    return nx * ny


def _squared_square(p: SquarepackParams, rng: np.random.Generator) -> tuple[list[ShapelyPolygon], int]:
    """Inset cells of the tiled squared square whose holes are at least ``min_mm`` wide; returns cells too."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    largest = max(DUIJVESTIJN)
    unit = (p.max_mm + p.gap_mm) / largest
    n = max(1, round((x1 - x0) / (DUIJVESTIJN_SIDE * unit)))
    tile = (x1 - x0) / n
    unit = tile / DUIJVESTIJN_SIDE
    rows = math.ceil((y1 - y0) / tile - 1e-9)
    top = (y0 + y1) / 2 - rows * tile / 2
    inner = box(x0, y0, x1, y1)
    half = p.gap_mm / 2
    squares = duijvestijn()
    holes: list[ShapelyPolygon] = []
    cells = 0
    for row in range(rows):
        for col in range(n):
            sym = int(rng.integers(0, 8))
            for sx, sy, s in squares:
                u0, v0, u1, v1 = sx, sy, sx + s, sy + s
                if sym & 1:  # mirror across the vertical axis
                    u0, u1 = DUIJVESTIJN_SIDE - u1, DUIJVESTIJN_SIDE - u0
                if sym & 2:  # mirror across the horizontal axis
                    v0, v1 = DUIJVESTIJN_SIDE - v1, DUIJVESTIJN_SIDE - v0
                if sym & 4:  # transpose
                    u0, v0, u1, v1 = v0, u0, v1, u1
                cell = box(x0 + col * tile + u0 * unit, top + row * tile + v0 * unit,
                           x0 + col * tile + u1 * unit, top + row * tile + v1 * unit).intersection(inner)
                if cell.is_empty or cell.area == 0:
                    continue
                cells += 1
                bx0, by0, bx1, by1 = cell.bounds
                if min(bx1 - bx0, by1 - by0) - 2 * half >= p.min_mm:
                    holes.append(box(bx0 + half, by0 + half, bx1 - half, by1 - half))
    return holes, cells


def _holes(p: SquarepackParams) -> tuple[list[Polygon], int]:
    rng = np.random.default_rng(p.seed)
    if p.packing == "squared_square":
        shapes, cells = _squared_square(p, rng)
    else:
        x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
        half = p.gap_mm / 2
        packer = _Packer((x0 + half, y0 + half, x1 - half, y1 - half), p.gap_mm)
        if p.packing == "spiral_squares":
            cells = _spirals(p, packer, rng)
            packer.fill("squares", _levels(max(p.min_mm, SPIRAL_FILL * p.max_mm), p.min_mm), rng, rotate=True)
        else:
            kind = "triangles" if p.packing == "triangles" else "squares"
            packer.fill(kind, _levels(p.max_mm, p.min_mm), rng, rotate=p.packing == "rotated_squares")
            cells = len(packer.holes)
        shapes = [ShapelyPolygon(v) for v in packer.holes]
    holes = open_holes(shapes, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    return holes, cells


def generate(params: SquarepackParams) -> Pattern:
    """Build the packing pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    holes, cells = _holes(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    material = 1.0 - sum(ShapelyPolygon(h).area for h in holes) / ((x1 - x0) * (y1 - y0))
    if not COVERAGE_RANGE[0] <= material <= COVERAGE_RANGE[1]:
        hint = "a narrower gap_mm or a larger max_mm" if material > COVERAGE_RANGE[1] else "a wider gap_mm"
        raise ValueError(f"{p.packing} packing leaves {material:.0%} material, outside {COVERAGE_RANGE}; use {hint}")
    meta: dict[str, object] = {
        "packing": p.packing,
        "max_mm": round(p.max_mm, 4),
        "min_mm": round(p.min_mm, 4),
        "gap_mm": round(p.gap_mm, 4),
        "seed": p.seed,
        "cells": cells,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "squarepack", meta)
