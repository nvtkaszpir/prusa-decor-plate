"""Perforated: industrial perforated-sheet hole patterns punched on exact-fit, centred layouts.

Sources (standard and decorative perforation catalogues): Marco Specialty Steel hole patterns
(https://www.marcospecialtysteel.com/perforated-hole-patterns/), Grating Pacific slotted and
ornamental patterns (https://gratingpacific.com/wp-content/uploads/2020/09/Perforated-Metals-Slotted-Hole-Ornamental-Patterns.pdf),
McNICHOLS Cloverleaf 2051 drawing (https://assets.mcnichols.com/content/dam/mcnichols/cad-drawings/16820020.pdf)
and the Grecian decorative perforation (Accurate Screen spec sheet,
https://accuratescreen.ca/assets/spec-sheets/64e170c3a0/Decorative-Grecian.PDF; Ferrier drawing,
http://ferrierwire.com/files/industrial/design-perforated-metal-747524.pdf).

Holes (``size_mm`` is the hole size, ``bridge_mm`` the narrowest metal between two holes):

* ``round_60``: round holes of diameter ``size`` on 60 degree staggered centres ``size + bridge`` apart.
* ``round_square``: round holes on straight (square) centres ``size + bridge`` apart.
* ``slot_staggered``: obround slots ``size`` wide and ``SLOT_LENGTH_RATIO * size`` long, side
  staggered: rows ``size + bridge`` apart, every other row shifted by half the slot pitch.
* ``square``: square holes of side ``size`` on straight centres ``size + bridge`` apart.
* ``hexagon``: regular hexagons ``size`` across flats on a honeycomb lattice, flats ``bridge`` apart.
* ``cloverleaf``: four overlapping circles (lobes of radius ``size / (2 (1 + LOBE_OFFSET))`` whose
  centres sit ``LOBE_OFFSET`` radii out on the axes, ``size`` across) on 45 degree staggered centres,
  so diagonal neighbours interlock with ``bridge`` between their facing lobes.
* ``grecian``: square cells, each cut into four right isosceles triangles pointing at its centre by
  an X of metal ``bridge`` wide (the cell squares are ``bridge`` apart too); ``size`` is the triangle
  base. The X runs along the diagonals, so no hooked-cross shape can appear.

Layout: one period (``pitch_x`` x ``pitch_y``; staggered layouts shift every other row by half
``pitch_x``) is stretched so a whole number of periods fills the inner area exactly, and rows and
columns are centred in it. Straight layouts thus end in whole holes; staggered rows end in holes
sheared through by the frame, as on stock sheets without end margins.

Why the contest rules hold:

* feature width: the nominal pitch keeps every pair of holes ``bridge`` apart (lobes of the
  cloverleaf: centre distance minus radii; grecian: every triangle is its quarter cell inset by
  ``bridge / 2``) and stretching only moves holes apart; clipped holes are subsets of their shapes.
  The cloverleaf's black notches between two lobes are wedges wider than 90 degrees (``LOBE_OFFSET``
  < 1), which hold a disk right up to their rounded tip;
* gap width: every hole goes through ``open_holes`` with the fillet radius, and ``size`` is checked so
  a full hole keeps its shape after it; clipped edge holes too narrow to keep are dropped;
* connectivity: holes are disjoint and simply connected (cloverleaf: union of discs all containing
  its centre) inside the solid inner rectangle;
* coverage: the inner material fraction is measured and ``ValueError`` raised outside
  ``COVERAGE_RANGE`` (with ``COVERAGE_MARGIN``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
import shapely.affinity
from shapely import box
from shapely.geometry import LineString, Point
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

Hole = Literal["round_60", "round_square", "slot_staggered", "square", "hexagon", "cloverleaf", "grecian"]

CIRCLE_SEGS = 16
"""Segments per quarter circle of round hole outlines."""

INSCRIBED_WIDTH = math.cos(math.pi / (4 * CIRCLE_SEGS))
"""Narrowest width of a round outline relative to its circle's diameter."""

SLOT_LENGTH_RATIO = 3.0
"""Slot length relative to its width."""

LOBE_OFFSET = 0.9
"""Cloverleaf lobe centre distance from the hole centre relative to the lobe radius (< 1 keeps the centre cut)."""

LOBE_RADIUS = 1 / (2 * (1 + LOBE_OFFSET))
"""Cloverleaf lobe radius relative to the hole size."""

COVERAGE_MARGIN = 0.01
"""Distance kept from the ends of ``COVERAGE_RANGE`` so rasterization cannot push the fraction out."""

NARROWEST = {
    "round_60": INSCRIBED_WIDTH,
    "round_square": INSCRIBED_WIDTH,
    "slot_staggered": INSCRIBED_WIDTH,
    "square": 1.0,
    "hexagon": 1.0,
    "cloverleaf": 2 * LOBE_RADIUS * INSCRIBED_WIDTH,
    "grecian": math.sqrt(2) - 1,
}
"""Narrowest part of a hole (round outline, lobe, triangle in-circle) relative to ``size``."""


@dataclass(frozen=True)
class PerforatedParams:
    hole: Hole = "round_60"  # hole shape and layout
    size_mm: float = 5.0  # hole size: diameter, slot width, side, across flats, clover span, grecian triangle base
    bridge_mm: float = 2.0  # min metal between holes
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class Layout:
    """Nominal period of a hole layout and the hole outlines around one centre."""

    pitch_x: float
    pitch_y: float
    staggered: bool
    shapes: tuple[ShapelyPolygon, ...]


def _circle(x: float, y: float, r: float) -> ShapelyPolygon:
    return Point(x, y).buffer(r, quad_segs=CIRCLE_SEGS)


def _hexagon(across_flats: float) -> ShapelyPolygon:
    r = across_flats / math.sqrt(3)  # circumradius; vertices up and down, flats left and right
    return ShapelyPolygon([(r * math.cos(a), r * math.sin(a)) for a in np.radians(30 + 60 * np.arange(6)).tolist()])


def _layout(hole: Hole, s: float, b: float) -> Layout:
    p = s + b
    match hole:
        case "round_60":
            return Layout(p, p * math.sqrt(3) / 2, True, (_circle(0, 0, s / 2),))
        case "round_square":
            return Layout(p, p, False, (_circle(0, 0, s / 2),))
        case "slot_staggered":
            half = (SLOT_LENGTH_RATIO - 1) * s / 2
            slot = LineString([(-half, 0), (half, 0)]).buffer(s / 2, quad_segs=CIRCLE_SEGS)
            return Layout(SLOT_LENGTH_RATIO * s + b, p, True, (slot,))
        case "square":
            return Layout(p, p, False, (box(-s / 2, -s / 2, s / 2, s / 2),))
        case "hexagon":
            return Layout(p, p * math.sqrt(3) / 2, True, (_hexagon(s),))
        case "cloverleaf":
            r = LOBE_RADIUS * s
            c = LOBE_OFFSET * r
            lobes = [_circle(c * dx, c * dy, r) for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1))]
            # Diagonal neighbours (a, a) apart: facing lobes (c, 0) and (a, a - c) are sqrt(2) (a - c) apart.
            a = c + (2 * r + b) / math.sqrt(2)
            return Layout(2 * a, a, True, (shapely.union_all(lobes),))
        case "grecian":
            cell = s + b * (1 + math.sqrt(2))  # quarter-cell triangle inset by b / 2 has base s
            h = cell / 2
            quarter = ShapelyPolygon([(0, 0), (-h, -h), (h, -h)]).buffer(-b / 2, join_style="mitre")
            triangles = tuple(shapely.affinity.rotate(quarter, 90 * k, origin=(0, 0)) for k in range(4))
            return Layout(cell, cell, False, triangles)
        case _:
            raise ValueError(
                f"unknown hole {hole!r}; use round_60, round_square, slot_staggered, square, hexagon, cloverleaf or grecian"
            )


def _validate(p: PerforatedParams, radius: float) -> None:
    if p.bridge_mm < p.min_feature_mm:
        raise ValueError(
            f"bridge_mm {p.bridge_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use bridge_mm >= {p.min_feature_mm:g}"
        )
    narrowest = NARROWEST[p.hole]
    if p.size_mm * narrowest < 2 * radius:
        need = math.ceil(2 * radius / narrowest * 100) / 100
        raise ValueError(
            f"{p.hole} holes of size_mm {p.size_mm:g} are narrower than min_gap {p.min_gap_mm:g} mm;"
            f" use size_mm >= {need:g}"
        )


def _centres(
    layout: Layout, bounds: tuple[float, float, float, float]
) -> tuple[np.ndarray, float, float, int, int]:
    """Hole centres of the stretched, centred layout (one ring beyond the edges) and the effective period."""
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    nx, ny = math.floor(w / layout.pitch_x), math.floor(h / layout.pitch_y)
    if nx < 1 or ny < 1:
        raise ValueError(
            f"inner area {w:g} x {h:g} mm is smaller than one {layout.pitch_x:.4g} x {layout.pitch_y:.4g} mm"
            " period of the layout; use a smaller size_mm or bridge_mm"
        )
    px, py = w / nx, h / ny
    rows = np.arange(-1, ny + 1)
    shift = np.where(layout.staggered & (rows % 2 == 1), 0.0, 0.5)
    i = np.arange(-1, nx + 1)
    xs = x0 + (i[None, :] + shift[:, None]) * px
    ys = np.broadcast_to(y0 + (rows[:, None] + 0.5) * py, xs.shape)
    return np.column_stack((xs.ravel(), ys.ravel())), px, py, nx, ny


def generate(params: PerforatedParams) -> Pattern:
    """Build the perforated pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    radius = fillet_radius(0.0, p.min_gap_mm)
    layout = _layout(p.hole, p.size_mm, p.bridge_mm)
    _validate(p, radius)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    centres, px, py, nx, ny = _centres(layout, bounds)
    inner = box(*bounds)

    # Whole holes are all the same: open the outlines once, then translate them to every centre inside.
    protos = [np.array(h) for h in open_holes(layout.shapes, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)]
    holes: list[Polygon] = []
    clipped: list[ShapelyPolygon] = []
    x0, y0, x1, y1 = bounds
    for shape, proto in zip(layout.shapes, protos, strict=True):
        sx0, sy0, sx1, sy1 = shape.bounds
        lo, hi = centres + (sx0, sy0), centres + (sx1, sy1)
        whole = (lo[:, 0] >= x0) & (lo[:, 1] >= y0) & (hi[:, 0] <= x1) & (hi[:, 1] <= y1)
        cut = ~whole & (hi[:, 0] > x0) & (hi[:, 1] > y0) & (lo[:, 0] < x1) & (lo[:, 1] < y1)
        moved = np.round(proto[None, :, :] + centres[whole][:, None, :], 4)
        holes += [tuple(map(tuple, hole)) for hole in moved.tolist()]
        clipped += [shapely.affinity.translate(shape, x, y).intersection(inner) for x, y in centres[cut].tolist()]
    holes += open_holes(clipped, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)

    material = 1 - float(shapely.area([ShapelyPolygon(h) for h in holes]).sum()) / inner.area
    low, high = COVERAGE_RANGE[0] + COVERAGE_MARGIN, COVERAGE_RANGE[1] - COVERAGE_MARGIN
    if not low <= material <= high:
        fix = "a larger size_mm or a smaller bridge_mm" if material > high else "a smaller size_mm or a larger bridge_mm"
        raise ValueError(
            f"{p.hole} holes leave {material:.1%} of the inner area solid, outside the coverage range"
            f" {low:.0%}-{high:.0%}; use {fix}"
        )

    meta: dict[str, object] = {
        "hole": p.hole,
        "size_mm": round(p.size_mm, 4),
        "bridge_mm": round(p.bridge_mm, 4),
        "pitch_x_mm": round(px, 4),
        "pitch_y_mm": round(py, 4),
        "columns": nx,
        "rows": ny,
        "holes": len(holes),
        "material": round(material, 4),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "perforated", meta)
