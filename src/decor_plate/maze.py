"""Perfect maze pattern: black passages (material) separated by white walls (gaps).

The inner area (sheet minus frame) is an exact-fit lattice per axis of ``n``
square-ish cells and ``n + 1`` walls, with the outermost walls lying directly
against the frame.  Every cell is material; a randomized depth-first search
carves a spanning tree over the cells and each carved wall becomes a material
bridge between its two cells.  Wall-junction posts are never bridged, so they
stay white.  Two openings cut the outer wall (above the top-left cell and below
the bottom-right cell) and join the passage tree to the frame, making the
material one connected region; the white walls may enclose each other freely.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from decor_plate.geometry import frame_rects, inner_bounds, rect
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

EPS = 1e-9

Cell = tuple[int, int]


@dataclass(frozen=True)
class MazeParams:
    passage_mm: float = 3.0
    wall_mm: float = 2.0
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _fit(inner: float, passage: float, wall: float) -> tuple[int, float, float]:
    """Cell count, cell size and wall size with ``n * cell + (n + 1) * wall == inner`` at the requested ratio.

    ``n`` is rounded down, so the fitted cell and wall never shrink below the requested sizes.
    """
    n = max(1, int((inner - wall) / (passage + wall)))
    ratio = wall / passage
    cell = inner / (n + (n + 1) * ratio)
    return n, cell, cell * ratio


def _fits(p: MazeParams, passage: float, wall: float) -> bool:
    for inner in (p.width_mm - 2 * p.frame_mm, p.height_mm - 2 * p.frame_mm):
        _, cell, gap = _fit(inner, passage, wall)
        if cell < p.min_feature_mm - EPS or gap < p.min_gap_mm - EPS:
            return False
    return True


def _suggest(start: float, fits: Callable[[float], bool]) -> float | None:
    """Smallest value on a 0.1 mm grid from ``start`` for which ``fits(value)`` holds, if any within reach."""
    base = math.ceil(start * 10) / 10
    for k in range(1000):
        value = round(base + k / 10, 1)
        if fits(value):
            return value
    return None


def _infeasible(p: MazeParams, axis: str, inner: float, cell: float, wall: float) -> ValueError:
    if cell < p.min_feature_mm - EPS:
        what = f"passage {cell:.3f} mm is below min_feature {p.min_feature_mm:g} mm"
        value = _suggest(max(p.passage_mm, p.min_feature_mm), lambda v: _fits(p, v, p.wall_mm))
        hint = f"; use passage_mm >= {value:g}" if value is not None else ""
    else:
        what = f"wall {wall:.3f} mm is below min_gap {p.min_gap_mm:g} mm"
        value = _suggest(max(p.wall_mm, p.min_gap_mm), lambda v: _fits(p, p.passage_mm, v))
        hint = f"; use wall_mm >= {value:g}" if value is not None else ""
    return ValueError(
        f"{what} (passage_mm={p.passage_mm:g}, wall_mm={p.wall_mm:g} fitted to the {inner:g} mm inner {axis}){hint}"
    )


def _carve(nx: int, ny: int, rng: random.Random) -> list[tuple[Cell, Cell]]:
    """Spanning-tree edges of the ``nx`` x ``ny`` cell grid by iterative randomized depth-first search from (0, 0)."""
    visited = {(0, 0)}
    stack: list[Cell] = [(0, 0)]
    edges: list[tuple[Cell, Cell]] = []
    while stack:
        i, j = stack[-1]
        options = [
            (a, b)
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1))
            if 0 <= a < nx and 0 <= b < ny and (a, b) not in visited
        ]
        if not options:
            stack.pop()
            continue
        nxt = rng.choice(options)
        visited.add(nxt)
        edges.append(((i, j), nxt))
        stack.append(nxt)
    return edges


def _validate(p: MazeParams) -> None:
    if p.passage_mm <= 0:
        raise ValueError(f"passage_mm must be > 0, got {p.passage_mm}")
    if p.wall_mm <= 0:
        raise ValueError(f"wall_mm must be > 0, got {p.wall_mm}")
    inner_bounds(p.width_mm, p.height_mm, p.frame_mm)


def generate(params: MazeParams) -> Pattern:
    """Build the maze pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    w, h, f = p.width_mm, p.height_mm, p.frame_mm
    inner_w, inner_h = w - 2 * f, h - 2 * f
    nx, cell_w, wall_x = _fit(inner_w, p.passage_mm, p.wall_mm)
    ny, cell_h, wall_y = _fit(inner_h, p.passage_mm, p.wall_mm)
    for axis, inner, cell, wall in (("width", inner_w, cell_w, wall_x), ("height", inner_h, cell_h, wall_y)):
        if cell < p.min_feature_mm - EPS or wall < p.min_gap_mm - EPS:
            raise _infeasible(p, axis, inner, cell, wall)

    # Cell spans per axis; wall k lies between cell k-1 and cell k (wall 0 and wall n touch the frame).
    xs = [(f + wall_x + i * (cell_w + wall_x), f + wall_x + i * (cell_w + wall_x) + cell_w) for i in range(nx)]
    ys = [(f + wall_y + j * (cell_h + wall_y), f + wall_y + j * (cell_h + wall_y) + cell_h) for j in range(ny)]

    polygons: list[Polygon] = frame_rects(w, h, f)
    polygons.extend(rect(x0, y0, x1, y1) for y0, y1 in ys for x0, x1 in xs)
    for (i, j), (a, b) in _carve(nx, ny, random.Random(p.seed)):
        lo_i, hi_i, lo_j, hi_j = min(i, a), max(i, a), min(j, b), max(j, b)
        if lo_i != hi_i:
            polygons.append(rect(xs[lo_i][1], ys[j][0], xs[hi_i][0], ys[j][1]))
        else:
            polygons.append(rect(xs[i][0], ys[lo_j][1], xs[i][1], ys[hi_j][0]))
    polygons.append(rect(xs[0][0], f, xs[0][1], ys[0][0]))
    polygons.append(rect(xs[-1][0], ys[-1][1], xs[-1][1], h - f))

    meta: dict[str, object] = {
        "nx": nx,
        "ny": ny,
        "cell_w_mm": round(cell_w, 4),
        "cell_h_mm": round(cell_h, 4),
        "passage_mm": round(min(cell_w, cell_h), 4),
        "wall_mm": round(min(wall_x, wall_y), 4),
        "seed": p.seed,
    }
    return Pattern(width_mm=w, height_mm=h, polygons=tuple(polygons), name="maze", meta=meta)
