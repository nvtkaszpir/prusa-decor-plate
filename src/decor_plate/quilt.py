"""Patchwork quilt: traditional pieced blocks tiled over the sheet, light patches cut out, seams black.

Source: Wikimedia Commons, Category:Geometric patterns
(https://commons.wikimedia.org/wiki/Category:Geometric_patterns), subcategory Quilting
(https://commons.wikimedia.org/wiki/Category:Quilting); background on pieced blocks in
https://en.wikipedia.org/wiki/Patchwork and https://en.wikipedia.org/wiki/Quilt.

Every block is a set of patches in the unit square, each marked dark or light fabric. Light patches
become holes (inset by half the seam with ``cells_to_holes``, so neighbouring holes stay ``seam_mm``
apart); dark patches stay solid and merge with the seams. As every hole is surrounded by seam, the
black is one connected region by construction. Blocks are fitted to the inner area as a whole number
per axis (close to ``block_mm``), like a quilt top sewn from whole blocks.

Blocks:

* ``log_cabin``: a centre square ("hearth", dark) wrapped by three rounds of logs, light on two adjacent
  sides and dark on the other two; blocks are turned per 2x2 group (light-and-dark setting) so the
  dark halves join into diamonds.
* ``flying_geese``: four geese per block, each a light isosceles triangle on dark sky; columns
  alternate between flying up and down.
* ``nine_patch``: a 3x3 checkerboard (dark corners and centre) alternating with plain light blocks,
  so the dark squares chain diagonally (single Irish chain look).
* ``ohio_star``: 3x3 grid with dark corners, a light centre and quarter-square-triangle units whose
  triangles on the block edge are dark ground; the rest form a light eight-pointed star.
* ``pinwheel``: four half-square-triangle units, the dark halves turned a quarter each about the
  block centre (plain triangles, no hooked arms).
* ``drunkards_path``: 2x2 units of a quarter-circle "pie" in one corner with colours swapped in a
  checkerboard; each unit is turned by a seeded random quarter turn, so the arcs wander.
* ``bear_paw``: 7x7 grid: four paws (light pad, two light/dark half-square-triangle claws per outer
  side, dark corner square) separated by dark sashing around a light centre square. The block has
  many small patches, so it spans 2x2 ``block_mm``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np
import shapely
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

Block = Literal["log_cabin", "flying_geese", "nine_patch", "ohio_star", "pinwheel", "drunkards_path", "bear_paw"]
Point = tuple[float, float]
Patch = tuple[tuple[Point, ...], bool]
"""Patch outline in unit-square coordinates (y down) and whether it is dark fabric (solid black)."""

LOG_ROUNDS = 3
"""Rounds of four logs around the log cabin hearth."""

GEESE = 4
"""Flying geese units stacked in one block."""

PIE_RADIUS = 2 / 3
"""Drunkard's path quarter-circle radius per unit side."""

ARC_SEGMENTS = 24
"""Straight segments approximating the drunkard's path quarter circle."""

BEAR_PAW_GRID = 7
"""Units across a bear paw block."""

SPAN: dict[str, int] = {"bear_paw": 2}
"""Block side in multiples of ``block_mm`` (1 when absent)."""

HOLE_MARGIN_MM = 0.1
"""Extra patch in-radius beyond half seam and fillet so every light patch keeps a visible hole."""


@dataclass(frozen=True)
class QuiltParams:
    block: Block = "log_cabin"  # log_cabin | flying_geese | nine_patch | ohio_star | pinwheel | drunkards_path | bear_paw
    block_mm: float = 40.0  # nominal block side; blocks are fitted to a whole number per axis
    seam_mm: float = 1.8  # width of the black seam between neighbouring patches
    seed: int = 0  # random quarter turns of the drunkards_path units
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _square(x0: float, y0: float, x1: float, y1: float) -> tuple[Point, ...]:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _turn(pts: tuple[Point, ...], quarter_turns: int) -> tuple[Point, ...]:
    """Rotate unit-square points by quarter turns about the square's centre."""
    for _ in range(quarter_turns % 4):
        pts = tuple((1.0 - y, x) for x, y in pts)
    return pts


def _turned(patches: list[Patch], quarter_turns: int) -> list[Patch]:
    return [(_turn(pts, quarter_turns), dark) for pts, dark in patches]


def _log_cabin() -> list[Patch]:
    w = 1 / (2 * LOG_ROUNDS + 1)
    x0 = y0 = LOG_ROUNDS * w
    x1 = y1 = x0 + w
    patches: list[Patch] = [(_square(x0, y0, x1, y1), True)]
    for _ in range(LOG_ROUNDS):
        patches.append((_square(x0, y1, x1, y1 + w), False))  # light below
        y1 += w
        patches.append((_square(x1, y0, x1 + w, y1), False))  # light right
        x1 += w
        patches.append((_square(x0, y0 - w, x1, y0), True))  # dark above
        y0 -= w
        patches.append((_square(x0 - w, y0, x0, y1), True))  # dark left
        x0 -= w
    return patches


def _flying_geese() -> list[Patch]:
    patches: list[Patch] = []
    for k in range(GEESE):
        top, bottom = k / GEESE, (k + 1) / GEESE
        patches.append((((0.0, bottom), (1.0, bottom), (0.5, top)), False))
        patches.append((((0.0, top), (0.5, top), (0.0, bottom)), True))
        patches.append((((0.5, top), (1.0, top), (1.0, bottom)), True))
    return patches


def _nine_patch() -> list[Patch]:
    t = 1 / 3
    return [
        (_square(gx * t, gy * t, (gx + 1) * t, (gy + 1) * t), (gx + gy) % 2 == 0)
        for gy in range(3)
        for gx in range(3)
    ]


def _ohio_star() -> list[Patch]:
    t = 1 / 3
    patches: list[Patch] = []
    for gy in range(3):
        for gx in range(3):
            x0, y0, x1, y1 = gx * t, gy * t, (gx + 1) * t, (gy + 1) * t
            if (gx + gy) % 2 == 0:  # dark corners, light centre
                patches.append((_square(x0, y0, x1, y1), gx != 1))
                continue
            c = ((x0 + x1) / 2, (y0 + y1) / 2)
            out = (c[0] - 0.5, c[1] - 0.5)
            corners = _square(x0, y0, x1, y1)
            for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
                mid = ((a[0] + b[0]) / 2 - c[0], (a[1] + b[1]) / 2 - c[1])
                outer = mid[0] * out[0] + mid[1] * out[1] > 1e-9
                patches.append(((a, b, c), outer))  # all but the triangle on the block edge belong to the star
    return patches


def _pinwheel() -> list[Patch]:
    quadrant: list[Patch] = [
        (((0.0, 0.0), (0.5, 0.0), (0.5, 0.5)), True),
        (((0.0, 0.0), (0.5, 0.5), (0.0, 0.5)), False),
    ]
    return [patch for k in range(4) for patch in _turned(quadrant, k)]


def _drunkards_unit(quarter_turns: int, dark_pie: bool) -> list[Patch]:
    """One unit square: the pie in corner ``(0, 0)`` and the rest, turned by ``quarter_turns``."""
    r = PIE_RADIUS
    arc = tuple(
        (r * math.cos(a), r * math.sin(a)) for a in np.linspace(0.0, math.pi / 2, ARC_SEGMENTS + 1).tolist()
    )
    pie = ((0.0, 0.0), *arc)
    rest = ((1.0, 0.0), (1.0, 1.0), (0.0, 1.0), *arc[::-1])
    return _turned([(pie, dark_pie), (rest, not dark_pie)], quarter_turns)


def _drunkards_path(turns: tuple[int, int, int, int] = (0, 0, 0, 0)) -> list[Patch]:
    """2x2 units, ``turns`` in row-major order; pies are dark on even checkerboard units."""
    patches: list[Patch] = []
    for k, quarter_turns in enumerate(turns):
        ux, uy = k % 2, k // 2
        for pts, dark in _drunkards_unit(quarter_turns, (ux + uy) % 2 == 0):
            patches.append((tuple(((ux + x) / 2, (uy + y) / 2) for x, y in pts), dark))
    return patches


def _bear_paw() -> list[Patch]:
    u = 1 / BEAR_PAW_GRID

    def sq(a: float, b: float, c: float, d: float) -> tuple[Point, ...]:
        return _square(a * u, b * u, c * u, d * u)

    quadrant: list[Patch] = [(sq(0, 0, 1, 1), True), (sq(1, 1, 3, 3), False)]  # dark corner, light pad
    for a in (1, 2):
        claw = ((a * u, u), ((a + 1) * u, u), ((a + 1) * u, 0.0))
        ground = ((a * u, 0.0), ((a + 1) * u, 0.0), (a * u, u))
        for pts, dark in ((claw, False), (ground, True)):
            quadrant.append((pts, dark))
            quadrant.append((tuple((y, x) for x, y in pts), dark))  # mirrored side claw
    quadrant.append((sq(3, 0, 4, 3), True))  # sashing strip
    patches = [patch for k in range(4) for patch in _turned(quadrant, k)]
    patches.append((sq(3, 3, 4, 4), False))
    return patches


_TEMPLATES = {
    "log_cabin": _log_cabin,
    "flying_geese": _flying_geese,
    "nine_patch": _nine_patch,
    "ohio_star": _ohio_star,
    "pinwheel": _pinwheel,
    "drunkards_path": _drunkards_path,
    "bear_paw": _bear_paw,
}

LOG_CABIN_TURNS = ((0, 1), (3, 2))
"""Quarter turns of log cabin blocks by ``(row % 2, column % 2)``: light-and-dark setting."""


def block_patches(block: Block) -> tuple[Patch, ...]:
    """Patches of one ``block`` in its basic orientation, in unit-square coordinates."""
    return tuple(_TEMPLATES[block]())


def _arranged(block: Block, i: int, j: int, turns: np.ndarray | None) -> list[Patch]:
    """Patches of the block in column ``i``, row ``j`` of the quilt, turned or swapped per the setting."""
    if block == "log_cabin":
        return _turned(_log_cabin(), LOG_CABIN_TURNS[j % 2][i % 2])
    if block == "flying_geese":
        return _turned(_flying_geese(), 2 * (i % 2))
    if block == "nine_patch" and (i + j) % 2 == 1:
        return [(_square(0.0, 0.0, 1.0, 1.0), False)]
    if block == "drunkards_path" and turns is not None:
        unit = turns[2 * j : 2 * j + 2, 2 * i : 2 * i + 2].ravel().tolist()
        return _drunkards_path((unit[0], unit[1], unit[2], unit[3]))
    return _TEMPLATES[block]()


@cache
def inradius_ratio(block: Block) -> float:
    """In-radius of the smallest light patch of ``block`` per unit block side."""
    return min(
        shapely.maximum_inscribed_circle(ShapelyPolygon(pts), tolerance=1e-6).length
        for pts, dark in block_patches(block)
        if not dark
    )


def _fit(inner_mm: float, block_mm: float) -> int:
    return max(1, round(inner_mm / block_mm))


def _grid(p: QuiltParams, block_mm: float) -> tuple[int, int, float, float]:
    """``(columns, rows, block width, block height)`` of whole blocks close to ``block_mm`` filling the inner area."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    side = SPAN.get(p.block, 1) * block_mm
    nx, ny = _fit(x1 - x0, side), _fit(y1 - y0, side)
    return nx, ny, (x1 - x0) / nx, (y1 - y0) / ny


def _validate(p: QuiltParams) -> None:
    if p.seam_mm < p.min_feature_mm:
        raise ValueError(
            f"seam_mm {p.seam_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use seam_mm >= {p.min_feature_mm:g}"
        )
    if p.block_mm <= 0:
        raise ValueError(f"block_mm must be > 0, got {p.block_mm:g}; use e.g. block_mm = 40")
    inner_x0, inner_y0, inner_x1, inner_y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    need = (p.seam_mm / 2 + fillet_radius(0.0, p.min_gap_mm) + HOLE_MARGIN_MM) / inradius_ratio(p.block)

    def fits(block_mm: float) -> bool:
        _, _, bw, bh = _grid(p, block_mm)
        return min(bw, bh) >= need

    if fits(p.block_mm):
        return
    largest = max(inner_x1 - inner_x0, inner_y1 - inner_y0) / SPAN.get(p.block, 1)
    candidate = math.ceil(p.block_mm * 2) / 2
    while candidate <= largest and not fits(candidate):
        candidate += 0.5
    hint = (
        f"use block_mm >= {candidate:g}"
        if candidate <= largest
        else f"use a thinner seam_mm (>= {p.min_feature_mm:g}) or a larger sheet"
    )
    raise ValueError(
        f"block_mm {p.block_mm:g} is too small for the {p.block} block: its smallest light patch must keep a"
        f" hole of min_gap {p.min_gap_mm:g} mm inside the {p.seam_mm:g} mm seams"
        f" (fitted blocks need a side >= {need:.1f} mm); {hint}"
    )


def _cells(p: QuiltParams, nx: int, ny: int, bw: float, bh: float) -> Iterator[ShapelyPolygon]:
    """Light patches of every block, in sheet millimetres."""
    x0, y0, _, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    turns = (
        np.random.default_rng(p.seed).integers(0, 4, size=(2 * ny, 2 * nx)) if p.block == "drunkards_path" else None
    )
    for j in range(ny):
        for i in range(nx):
            for pts, dark in _arranged(p.block, i, j, turns):
                if not dark:
                    yield ShapelyPolygon([(x0 + (i + x) * bw, y0 + (j + y) * bh) for x, y in pts])


def generate(params: QuiltParams) -> Pattern:
    """Build the quilt pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    nx, ny, bw, bh = _grid(p, p.block_mm)
    holes = cells_to_holes(
        _cells(p, nx, ny, bw, bh),
        line_mm=p.seam_mm,
        radius_mm=fillet_radius(0.0, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    meta: dict[str, object] = {
        "block": p.block,
        "block_mm": round(p.block_mm, 4),
        "seam_mm": round(p.seam_mm, 4),
        "seed": p.seed,
        "blocks_x": nx,
        "blocks_y": ny,
        "block_width_mm": round(bw, 4),
        "block_height_mm": round(bh, 4),
        "patches": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "quilt", meta)
