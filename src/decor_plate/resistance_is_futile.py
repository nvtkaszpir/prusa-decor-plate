"""Dense mechanical "starship hull" surface built from generic greebles.

The family name is a pop-culture (Star Trek, Borg) reference only; that name may be a
trademark. The pattern reproduces no franchise artwork, logo or particular design: it is the
generic model-makers' technique of *greebling* (Wikipedia, "Greeble",
https://en.wikipedia.org/wiki/Greeble) - covering a surface with small panels, pipes, vents and
boxes - produced by recursive rectangular subdivision (Wikipedia, "Guillotine partition",
https://en.wikipedia.org/wiki/Guillotine_partition).

The inner area is tiled by a grid of modules of about ``module_mm``. A seeded palette of a few
module designs is repeated over the grid (with random 180 degree turns), so the surface is
continuous over the whole sheet (rule 4.4). Each module is split into panels; each panel gets a
greeble: a plain window, a grille of slots, a vent array, node boxes, an alcove (U-shaped cut
around a black tongue, which is greebled again), or a dog-bone conduit with end pads.

Styles:

* ``cube_hull``: deep subdivision with every greeble kind mixed;
* ``conduits``: modules banded by bundles of long pipe slots that line up from module to module,
  the bands between them greebled;
* ``alcoves``: mostly nested alcoves;
* ``grid_nodes``: a regular grid of node boxes with straight or L-shaped channel stubs (at most
  two stubs, never a cross or pinwheel);
* ``vents``: shallow subdivision filled with grilles and vent arrays.

Why the rules hold: every hole is a union of axis-parallel rectangles at least ``slot`` =
``min_gap + 0.5`` mm wide. Every panel's interior is inset by half the black ``line`` =
``min_feature + 0.5`` mm from its panel border, so holes of different panels are >= ``line``
apart, and holes inside one panel are placed with ``line`` spacing by construction. Holes are
disjoint and simply connected and lie inside the inner rectangle, so the black stays one region
with the frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import box

from decor_plate.geometry import coords, hole_pattern, inner_bounds
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Style = Literal["cube_hull", "conduits", "alcoves", "grid_nodes", "vents"]
Rect = tuple[float, float, float, float]

MARGIN_MM = 0.5
"""Extra width added to the minimum feature / gap for raster safety."""

PALETTE = 3
"""Distinct module designs repeated over the sheet."""

MIN_MODULE_UNITS = 4
"""A module must hold at least this many ``slot + line`` units per side."""


@dataclass(frozen=True)
class ResistanceIsFutileParams:
    # surface look: cube_hull | conduits | alcoves | grid_nodes | vents
    style: Style = "cube_hull"
    # target side of one repeated module
    module_mm: float = 40.0
    # random seed for the module designs and their placement
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


class _Greebler:
    """Builds hole shapes (shapely geometries) inside panel interiors with ``line`` spacing."""

    def __init__(self, rng: np.random.Generator, line: float, slot: float) -> None:
        self.rng = rng
        self.line = line
        self.slot = slot

    # -- primitive fills; ``r`` is a panel interior, holes may touch its border --------------
    def array(self, r: Rect, tx: float, ty: float) -> list[shapely.Geometry]:
        """Grid of rectangles of about ``tx`` x ``ty`` filling ``r`` with ``line`` gaps."""
        x0, y0, x1, y1 = r
        L = self.line
        nx = max(1, math.floor((x1 - x0 + L) / (tx + L)))
        ny = max(1, math.floor((y1 - y0 + L) / (ty + L)))
        cw = (x1 - x0 - (nx - 1) * L) / nx
        ch = (y1 - y0 - (ny - 1) * L) / ny
        return [
            box(x0 + i * (cw + L), y0 + j * (ch + L), x0 + i * (cw + L) + cw, y0 + j * (ch + L) + ch)
            for i in range(nx)
            for j in range(ny)
        ]

    def window(self, r: Rect) -> list[shapely.Geometry]:
        return [box(*r)]

    def grille(self, r: Rect, along_x: bool | None = None, wide: float = 1.0) -> list[shapely.Geometry]:
        w, h = r[2] - r[0], r[3] - r[1]
        if along_x is None:
            along_x = w >= h
        sw = self.slot * self.rng.uniform(1.0, 1.0 + wide)
        return self.array(r, 1e9, sw) if along_x else self.array(r, sw, 1e9)

    def vents(self, r: Rect) -> list[shapely.Geometry]:
        w, h = r[2] - r[0], r[3] - r[1]
        length = self.slot * self.rng.uniform(2.5, 5.0)
        return self.array(r, length, self.slot) if w >= h else self.array(r, self.slot, length)

    def nodes(self, r: Rect) -> list[shapely.Geometry]:
        s = self.slot * self.rng.uniform(1.0, 2.5)
        return self.array(r, s, s)

    def alcove(self, r: Rect, depth: int) -> list[shapely.Geometry]:
        """U-shaped cut around a black tongue attached to one side; the tongue is greebled again."""
        x0, y0, x1, y1 = r
        s, L = self.slot, self.line
        side = int(self.rng.integers(4))
        # normalise: tongue attached at the top (y0) of a frame (u0, v0, u1, v1)
        flip = side % 2 == 1
        u0, v0, u1, v1 = (y0, x0, y1, x1) if flip else (x0, y0, x1, y1)
        if u1 - u0 < 2 * s + L or v1 - v0 < s + L:
            return self.window(r)
        top = side >= 2  # tongue attached at v1 instead of v0
        if top:
            v0, v1 = -v1, -v0
        parts = [(u0, v0, u0 + s, v1), (u1 - s, v0, u1, v1), (u0, v1 - s, u1, v1)]
        inner = (u0 + s + L, v0, u1 - s - L, v1 - s - L)

        def back(q: Rect) -> Rect:
            a0, b0, a1, b1 = q
            if top:
                b0, b1 = -b1, -b0
            return (b0, a0, b1, a1) if flip else (a0, b0, a1, b1)

        holes: list[shapely.Geometry] = [shapely.union_all([box(*back(p)) for p in parts])]
        if inner[2] - inner[0] >= s and inner[3] - inner[1] >= s and depth > 0:
            holes += self.fill(back(inner), {"alcove": 3, "nodes": 2, "grille": 2, "blank": 1}, depth - 1)
        return holes

    def dogbone(self, r: Rect) -> list[shapely.Geometry]:
        """A conduit slot along the long axis ending in square pads."""
        x0, y0, x1, y1 = r
        s = self.slot
        w, h = x1 - x0, y1 - y0
        pad = min(2 * s, min(w, h))
        if max(w, h) < 2 * pad + s:
            return self.window(r)
        if w >= h:
            cy = (y0 + y1) / 2
            shapes = [box(x0, cy - pad / 2, x0 + pad, cy + pad / 2), box(x1 - pad, cy - pad / 2, x1, cy + pad / 2)]
            shapes.append(box(x0, cy - s / 2, x1, cy + s / 2))
        else:
            cx = (x0 + x1) / 2
            shapes = [box(cx - pad / 2, y0, cx + pad / 2, y0 + pad), box(cx - pad / 2, y1 - pad, cx + pad / 2, y1)]
            shapes.append(box(cx - s / 2, y0, cx + s / 2, y1))
        return [shapely.union_all(shapes)]

    def node_stub(self, r: Rect) -> list[shapely.Geometry]:
        """A centred node box with one straight-through channel or one L-shaped pair of stubs."""
        x0, y0, x1, y1 = r
        s = self.slot
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(s, min(x1 - x0, y1 - y0) * self.rng.uniform(0.25, 0.4)) / 2
        shapes = [box(cx - half, cy - half, cx + half, cy + half)]
        hs = s / 2
        stubs = {
            "e": box(cx, cy - hs, x1, cy + hs),
            "w": box(x0, cy - hs, cx, cy + hs),
            "s": box(cx - hs, cy, cx + hs, y1),
            "n": box(cx - hs, y0, cx + hs, cy),
        }
        kind = int(self.rng.integers(5))
        chosen = ("ew", "ns", "en", "ws", "e")[kind]
        shapes += [stubs[c] for c in chosen]
        return [shapely.union_all(shapes)]

    # -- recursion -------------------------------------------------------------------------
    def fill(self, r: Rect, weights: dict[str, float], depth: int) -> list[shapely.Geometry]:
        kinds = list(weights)
        p = np.array([weights[k] for k in kinds], dtype=float)
        kind = kinds[int(self.rng.choice(len(kinds), p=p / p.sum()))]
        fills: dict[str, Callable[[], list[shapely.Geometry]]] = {
            "window": lambda: self.window(r),
            "grille": lambda: self.grille(r),
            "vents": lambda: self.vents(r),
            "nodes": lambda: self.nodes(r),
            "alcove": lambda: self.alcove(r, depth),
            "dogbone": lambda: self.dogbone(r),
            "blank": lambda: [],
        }
        return fills[kind]()

    def panels(self, r: Rect, depth: int, stop: float) -> list[Rect]:
        """Guillotine split of the panel ``r`` (a panel, not an interior) into leaf panels."""
        x0, y0, x1, y1 = r
        w, h = x1 - x0, y1 - y0
        least = 2 * self.slot + 2 * self.line
        if depth <= 0 or self.rng.random() < stop:
            return [r]
        along_x = w >= h if self.rng.random() < 0.8 else w < h
        size = w if along_x else h
        if size < 2 * least:
            along_x = not along_x
            size = w if along_x else h
            if size < 2 * least:
                return [r]
        t = self.rng.uniform(0.3, 0.7)
        cut = min(max(size * t, least), size - least)
        if along_x:
            a, b = (x0, y0, x0 + cut, y1), (x0 + cut, y0, x1, y1)
        else:
            a, b = (x0, y0, x1, y0 + cut), (x0, y0 + cut, x1, y1)
        return self.panels(a, depth - 1, stop) + self.panels(b, depth - 1, stop)

    def interior(self, r: Rect) -> Rect:
        h = self.line / 2
        return (r[0] + h, r[1] + h, r[2] - h, r[3] - h)


MIXES: dict[str, dict[str, float]] = {
    "cube_hull": {"window": 1.5, "grille": 2, "vents": 1.5, "nodes": 1.5, "alcove": 1.5, "dogbone": 1, "blank": 1},
    "alcoves": {"alcove": 6, "window": 1, "nodes": 1.5, "grille": 1.5},
    "vents": {"grille": 3.5, "vents": 4.5, "window": 1, "blank": 1},
    "conduits": {"nodes": 2, "vents": 2, "dogbone": 1.5, "window": 1, "blank": 1},
}
DEPTH = {"cube_hull": (4, 0.1), "alcoves": (3, 0.15), "vents": (2, 0.0), "conduits": (2, 0.2)}


def _module(g: _Greebler, style: str, tw: float, th: float) -> list[shapely.Geometry]:
    """Hole shapes of one module design in module-local coordinates ``[0, tw] x [0, th]``."""
    holes: list[shapely.Geometry] = []
    full = (0.0, 0.0, tw, th)
    if style == "grid_nodes":
        k = max(1, math.floor(min(tw, th) / (4 * g.slot + g.line)))
        k = min(k, 4)
        cw, ch = tw / k, th / k
        for i in range(k):
            for j in range(k):
                r = g.interior((i * cw, j * ch, (i + 1) * cw, (j + 1) * ch))
                roll = g.rng.random()
                if roll < 0.65:
                    holes += g.node_stub(r)
                elif roll < 0.85:
                    holes += g.nodes(r)
        return holes
    if style == "conduits":
        # horizontal bands at fixed module-relative positions so pipes line up across modules
        unit = g.slot + g.line
        band = max(2, min(4, math.floor(th / 3 / unit))) * unit
        holes += g.array(g.interior((0.0, 0.0, tw, band)), 1e9, g.slot)
        y = band
        depth, stop = DEPTH[style]
        for leaf in g.panels((0.0, y, tw, th), depth, stop):
            holes += g.fill(g.interior(leaf), MIXES[style], 1)
        return holes
    depth, stop = DEPTH[style]
    for leaf in g.panels(full, depth, stop):
        holes += g.fill(g.interior(leaf), MIXES[style], 2)
    return holes


def _check(p: ResistanceIsFutileParams) -> tuple[float, float, Rect]:
    if p.min_feature_mm <= 0 or p.min_gap_mm <= 0:
        raise ValueError("min_feature_mm and min_gap_mm must be positive")
    line = p.min_feature_mm + MARGIN_MM
    slot = p.min_gap_mm + MARGIN_MM
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    least = MIN_MODULE_UNITS * (slot + line)
    if p.module_mm < least:
        raise ValueError(f"module_mm {p.module_mm:g} is too small for the greebles; use module_mm >= {least:g}")
    x0, y0, x1, y1 = bounds
    if min(x1 - x0, y1 - y0) < least:
        raise ValueError(f"inner area is smaller than one {least:g} mm module; use a larger sheet or a thinner frame")
    return line, slot, bounds


def generate(params: ResistanceIsFutileParams) -> Pattern:
    line, slot, (x0, y0, x1, y1) = _check(params)
    nx = max(1, round((x1 - x0) / params.module_mm))
    ny = max(1, round((y1 - y0) / params.module_mm))
    tw, th = (x1 - x0) / nx, (y1 - y0) / ny
    rng = np.random.default_rng(params.seed)
    g = _Greebler(rng, line, slot)
    designs = [_module(g, params.style, tw, th) for _ in range(PALETTE)]
    holes: list[Polygon] = []
    turn_allowed = params.style != "conduits"
    for i in range(nx):
        for j in range(ny):
            d = designs[int(rng.integers(PALETTE))]
            turn = turn_allowed and rng.random() < 0.5
            ox, oy = x0 + i * tw, y0 + j * th
            for shape in d:
                if turn:
                    shape = shapely.transform(shape, lambda c: np.column_stack([tw - c[:, 0], th - c[:, 1]]))
                shape = shapely.transform(shape, lambda c, ox=ox, oy=oy: c + (ox, oy))
                holes.append(coords(shapely.normalize(shape)))
    return hole_pattern(
        params.width_mm,
        params.height_mm,
        params.frame_mm,
        holes,
        "resistance_is_futile",
        {"style": params.style, "module_mm": params.module_mm, "seed": params.seed, "modules": (nx, ny)},
    )
