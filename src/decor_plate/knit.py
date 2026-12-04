"""Knitted fabric: white stitch loops in a black sheet, like a close-up of a hand-knit swatch.

The face of knitting is a grid of stitch columns (wales) and rows (courses). A knit stitch shows
as a "V" of two leaning loop legs, a purl stitch as a horizontal bump; the classic textures are
knit/purl arrangements of that grid:

* ``stockinette`` - every stitch knit: columns of nested Vs
  (https://sarahmaker.com/stockinette-stitch);
* ``rib`` - 2x2 ribbing, two knit columns then two purl columns
  (https://www.iamcountryside.com/homesteading/knitting-stitches-edgings,
  https://www.knitpro.eu/en/blog/easy-knitting-stitches-for-beginners);
* ``seed`` - knit and purl alternate in every row and column, a checkerboard of Vs and bumps
  (https://www.studioknitsf.com/stitch-patterns-beginner);
* ``garter`` - every row knit, so the face is ridges of purl bumps offset by half a stitch
  (https://www.studioknitsf.com/stitch-patterns-beginner);
* ``cable`` - a C4F rope cable: four-stitch knit panels on a purl background whose two halves
  cross, the strand moving right in front, every ``cable_rows`` rows
  (https://www.astraknots.com/cabling---cable-4-front-c4f.html,
  https://www.marymaxim.com/blogs/tutorials/how-to-knit-cables-for-beginners).

Construction: stitch cells tile the plane. Row boundary ``k`` is a V-shaped chevron (dipping at the
column centre) where it separates two knit stitches of a column and a straight line elsewhere, so
all profiles meet at the column edges. A knit cell between two chevrons is a V-shaped hole with two
leaning legs; a purl cell between straight boundaries is a horizontal oval. In ``seed`` no two knit
stitches touch vertically, so a knit cell is flat-topped and a notch from its top centre splits it
into the two loops of the stitch. Garter rows are bounded by counter-phased sinusoids; cutting
each course at its narrow points leaves brick-offset lens-shaped bumps. Cable crossing rows have
straight boundaries; each strand's cells are moved by a continuous horizontal shift ``x += D(y)``
over them (so they still tile and the crossing stitches become slanted bars), and the strand behind
is cut away where the front strand covers it.

Why the contest rules hold: the cells do not overlap, so ``cells_to_holes`` (inset by half the
``line_mm`` border, then opened with a disk of radius > ``min_gap / 2``) leaves holes >= ``line_mm``
apart, wide enough, and simply connected (a seed notch is a black peninsula >= ``line_mm`` wide);
``separated`` drops any hole closer than ``min_feature`` (guarding the polyline approximation of
the cable shift). Disjoint simply connected holes inside the solid inner rectangle keep the
material one region with the frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import FILLET_MARGIN_MM, cells_to_holes, fillet_radius, hole_pattern, inner_bounds, separated
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Stitch = Literal["stockinette", "rib", "seed", "cable", "garter"]

ROW_RATIO = 0.75
"""Row (course) height relative to the stitch width."""

DIP_RATIO = 0.45
"""Depth of a chevron boundary at the column centre relative to the stitch width."""

CABLE_DIP_RATIO = 0.25
"""Shallower cable chevrons: the stitch above a crossing has a straight bottom under a chevron top."""

GARTER_ROW_RATIO = 0.45
"""Garter ridge pitch relative to the stitch width."""

GARTER_WAVE_RATIO = 0.08
"""Amplitude of the counter-phased garter row boundaries relative to the stitch width."""

NOTCH_RATIO = 0.35
"""Depth of the notch splitting a flat-topped knit stitch, relative to its height at the column centre."""

NOTCH_HALF_MM = 0.005
"""Half width of the cut that becomes the notch (the ``line_mm`` inset widens it)."""

CORNER_RATIO = 0.35
"""Loop corner radius relative to the narrowest hole width."""

RIB_REPEAT = 4
"""2x2 rib: columns ``0, 1`` knit, ``2, 3`` purl."""

CABLE_REPEAT = 6
"""Cable layout: two purl background columns then a four-stitch cable panel."""

CABLE_PURL = 2
"""Purl background columns before each cable panel."""

STRAND = 2
"""Stitches per cable strand (C4F crosses two over two)."""

CROSS_ROWS = 3
"""Rows over which the two cable strands swap places."""

SAMPLES = 16
"""Boundary samples per half stitch (keeps the column centre and edges as vertices)."""

SEGMENT_MM = 0.25
"""Longest edge before the cable shift bends a cell."""


@dataclass(frozen=True)
class KnitParams:
    # knit/purl arrangement of the fabric
    stitch: Stitch = "stockinette"
    # stitch (column) width
    stitch_mm: float = 7.0
    # black border between neighbouring loops
    line_mm: float = 1.6
    # rows from one cable crossing to the next (cable only)
    cable_rows: int = 8
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Grid:
    """Stitch grid: column ``c`` spans ``x0 + c * w``, row ``k`` starts at ``y0 + k * h``."""

    stitch: Stitch
    x0: float
    y0: float
    w: float
    h: float
    cols: range
    rows: range
    period: int


Boundary = Callable[[int, np.ndarray], np.ndarray]
"""``(k, x) -> y`` of the upper boundary of row ``k``."""


def _thinnest_ratio(stitch: Stitch) -> float:
    """Narrowest cell width relative to the stitch width (before the ``line_mm`` inset)."""
    match stitch:
        case "garter":
            return GARTER_ROW_RATIO + 2 * GARTER_WAVE_RATIO
        case "seed":
            return min(0.5, (1 - NOTCH_RATIO) * ROW_RATIO)
        case "cable":
            # chevron-topped straight-bottomed stitch; a crossing stitch is sheared by STRAND / (CROSS_ROWS * ROW_RATIO)
            slanted = 1 / math.hypot(1, STRAND / (CROSS_ROWS * ROW_RATIO))
            return min(ROW_RATIO - CABLE_DIP_RATIO, ROW_RATIO * math.cos(math.atan(2 * CABLE_DIP_RATIO)), slanted)
        case _:
            return ROW_RATIO * math.cos(math.atan(2 * DIP_RATIO))


def _validate(p: KnitParams) -> None:
    if p.stitch not in get_args(Stitch):
        raise ValueError(f"unknown stitch {p.stitch!r}; use one of {', '.join(get_args(Stitch))}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    smallest = (p.line_mm + p.min_gap_mm + 2 * FILLET_MARGIN_MM) / _thinnest_ratio(p.stitch)
    if p.stitch_mm < smallest:
        raise ValueError(
            f"stitch_mm {p.stitch_mm:g} leaves {p.stitch} loops narrower than min_gap {p.min_gap_mm:g} mm"
            f" between {p.line_mm:g} mm lines; use stitch_mm >= {smallest:.4g}"
        )
    if p.cable_rows <= CROSS_ROWS:
        raise ValueError(f"cable_rows {p.cable_rows} leaves no straight rows between crossings; use cable_rows >= {CROSS_ROWS + 1}")


def _grid(p: KnitParams, bounds: tuple[float, float, float, float]) -> _Grid:
    """Grid centred on the inner area, with spare rows/columns around it."""
    x0, y0, x1, y1 = bounds
    w = p.stitch_mm
    h = (GARTER_ROW_RATIO if p.stitch == "garter" else ROW_RATIO) * w
    nc = math.ceil((x1 - x0) / 2 / w) + 1
    nr = math.ceil((y1 - y0) / 2 / h) + 2
    return _Grid(p.stitch, (x0 + x1) / 2, (y0 + y1) / 2, w, h, range(-nc, nc), range(-nr, nr), p.cable_rows)


def _in_panel(c: int) -> bool:
    """Whether column ``c`` belongs to a cable panel."""
    return c % CABLE_REPEAT >= CABLE_PURL


def _is_knit(g: _Grid, k: int, c: int) -> bool:
    """Whether stitch ``(k, c)`` shows as a knit V (cable crossing stitches do not: they are sheared bars)."""
    match g.stitch:
        case "stockinette":
            return True
        case "rib":
            return c % RIB_REPEAT < RIB_REPEAT // 2
        case "seed":
            return (k + c) % 2 == 0
        case "cable":
            return _in_panel(c) and k % g.period < g.period - CROSS_ROWS
        case _:
            return False


def _boundary(g: _Grid) -> Boundary:
    if g.stitch == "garter":
        a = GARTER_WAVE_RATIO * g.w
        return lambda k, x: g.y0 + k * g.h + a * np.cos(2 * math.pi * (x - g.x0) / g.w + k * math.pi)
    s = (CABLE_DIP_RATIO if g.stitch == "cable" else DIP_RATIO) * g.w

    def chevron(k: int, x: np.ndarray) -> np.ndarray:
        u = (x - g.x0) / g.w
        cols = np.floor(u).astype(int)
        dips = np.array([_is_knit(g, k - 1, int(c)) and _is_knit(g, k, int(c)) for c in cols], dtype=float)
        return g.y0 + k * g.h + s * dips * (1 - np.abs(2 * (u - cols) - 1))

    return chevron


def _cell(boundary: Boundary, k: int, xa: float, w: float) -> ShapelyPolygon:
    """Region of row ``k`` between ``xa`` and ``xa + w``, bounded by the row boundaries ``k`` and ``k + 1``."""
    x = np.linspace(xa, xa + w, 2 * SAMPLES + 1)
    top = np.column_stack([x, boundary(k, x)])
    bottom = np.column_stack([x, boundary(k + 1, x)])[::-1]
    return ShapelyPolygon(np.concatenate([top, bottom]))


def _notched(boundary: Boundary, k: int, xa: float, w: float) -> ShapelyPolygon:
    """Flat-topped knit stitch: the cell with a centre notch from its top, splitting it into two loops."""
    cell = _cell(boundary, k, xa, w)
    cx = np.array([xa + w / 2])
    top, bottom = boundary(k, cx)[0], boundary(k + 1, cx)[0]
    notch = shapely.box(cx[0] - NOTCH_HALF_MM, top - w, cx[0] + NOTCH_HALF_MM, top + NOTCH_RATIO * (bottom - top))
    return cell.difference(notch)


def _fabric_cells(g: _Grid, boundary: Boundary) -> list[ShapelyPolygon]:
    """All cells except the cable panels."""
    cells: list[ShapelyPolygon] = []
    for k in g.rows:
        for c in g.cols:
            xa = g.x0 + c * g.w
            match g.stitch:
                case "garter":
                    cells.append(_cell(boundary, k, xa + (k % 2) * g.w / 2, g.w))
                case "seed" if _is_knit(g, k, c):
                    cells.append(_notched(boundary, k, xa, g.w))
                case "cable" if _in_panel(c):
                    pass
                case _:
                    cells.append(_cell(boundary, k, xa, g.w))
    return cells


def _shifted(cells: list[ShapelyPolygon], shift: Callable[[np.ndarray], np.ndarray]) -> list[ShapelyPolygon]:
    """Cells moved by ``x += shift(y)``; densified first so straight edges bend with the shift."""
    dense = shapely.segmentize(np.array(cells, dtype=object), SEGMENT_MM)
    moved = shapely.transform(dense, lambda xy: xy + np.column_stack([shift(xy[:, 1]), np.zeros(len(xy))]))
    return moved.tolist()


def _cable_cells(g: _Grid, boundary: Boundary) -> list[ShapelyPolygon]:
    """C4F rope cables: in every period the left strand crosses right in front of the right strand."""
    span = STRAND * g.w
    cells: list[ShapelyPolygon] = []
    first = g.rows.start - g.rows.start % g.period
    for c in (c for c in g.cols if c % CABLE_REPEAT == CABLE_PURL):
        for kp in range(first, g.rows.stop, g.period):
            # crossing rows have straight boundaries, so the shift starts and ends on them
            y_start = g.y0 + (kp + g.period - CROSS_ROWS) * g.h
            y_end = g.y0 + (kp + g.period) * g.h

            def strand(i: int, sign: float) -> list[ShapelyPolygon]:
                cols = range(c + i * STRAND, c + (i + 1) * STRAND)
                plain = [_cell(boundary, k, g.x0 + col * g.w, g.w) for k in range(kp, kp + g.period) for col in cols]
                return _shifted(plain, lambda y: sign * span * np.clip((y - y_start) / (y_end - y_start), 0.0, 1.0))

            front, back = strand(0, 1.0), strand(1, -1.0)
            cells.extend(front)
            cells.extend(shapely.difference(np.array(back, dtype=object), shapely.union_all(front)).tolist())
    return cells


def generate(params: KnitParams) -> Pattern:
    """Build the knitted fabric; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    g = _grid(p, bounds)
    boundary = _boundary(g)
    cells = _fabric_cells(g, boundary)
    if p.stitch == "cable":
        cells.extend(_cable_cells(g, boundary))

    clipped = shapely.intersection(np.array(cells, dtype=object), shapely.box(*bounds))
    thinnest = _thinnest_ratio(p.stitch) * p.stitch_mm - p.line_mm
    radius = fillet_radius(CORNER_RATIO * thinnest, p.min_gap_mm)
    holes = cells_to_holes(
        clipped[~shapely.is_empty(clipped)].tolist(), line_mm=p.line_mm, radius_mm=radius, min_feature_mm=p.min_feature_mm
    )
    kept: list[Polygon] = [holes[i] for i in separated([ShapelyPolygon(h) for h in holes], p.min_feature_mm)]

    meta: dict[str, object] = {
        "stitch": p.stitch,
        "stitch_mm": round(p.stitch_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "cable_rows": p.cable_rows,
        "row_mm": round(g.h, 4),
        "loops": len(kept),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, kept, "knit", meta)
