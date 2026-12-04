"""Slicer infill curves as decor: one-layer infill paths drawn as black strokes on white.

The extruded path of a 3D-printing infill pattern is stroked ``line_mm`` wide; neighbouring passes
of the path are ``spacing_mm`` apart (centre to centre), so the white gaps are
``spacing_mm - line_mm`` wide. Patterns (see https://help.prusa3d.com/article/infill-patterns_177130
and https://www.orcaslicer.com/wiki/print_settings/strength/strength_settings_patterns.html):

* ``concentric``: rectangles inset from the inner rectangle every ``spacing_mm`` (tracing the perimeter
  like the slicer), the innermost one collapsed into a centre bar when it fits. A vertical connector
  from the top frame down the centre line joins every ring, as slicers connect infill lines;
* ``archimedean_chords``: an Archimedean spiral ``r = spacing (1 + theta / 2 pi)`` around the inner
  centre, approximated by chords whose sagitta stays below ``CHORD_TOLERANCE_MM``;
* ``octagram_spiral``: shape after PrusaSlicer's Octagram spiral infill. Each turn is the outline of
  the regular star polygon {8/3} (8 tips at ``pi/8 + k pi/4``, notches on the axes and diagonals); every
  star edge lies on a line at distance ``h`` from the centre, and ``h`` grows by ``spacing_mm`` per turn
  (linearly per vertex), so parallel edges of consecutive turns are ``spacing_mm`` apart;
* ``hilbert_curve``: the Hilbert curve (``decor_plate.hilbert.d2xy``) on a square grid of pitch
  ``spacing_mm``, centred on the inner area and large enough to cover it, ends extended one pitch out.

Why the contest rules hold: strokes are at least ``min_feature`` wide, clipped to the inner rectangle
and the white rest is opened with a disk of radius >= ``min_gap / 2`` (``strokes_to_holes``), so every
gap is wide enough and the material only grows. Each path is one connected curve reaching beyond the
inner rectangle, so every clipped piece of its stroke touches the frame (concentric: the connector
crosses every ring and starts on the frame); the material is one region with the frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely import LinearRing, LineString, box
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.hilbert import d2xy
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

CHORD_TOLERANCE_MM = 0.05
"""Largest sagitta of an ``archimedean_chords`` chord (deviation from the true spiral)."""

MAX_CHORD_ANGLE = math.pi / 8
"""Largest angle one ``archimedean_chords`` chord may span (near the centre)."""

STAR_STEPS = 16
"""Vertices per ``octagram_spiral`` turn: 8 tips and 8 notches."""

NOTCH_RADIUS = math.sqrt(2)
"""Notch distance from the centre per unit edge-line distance ``h`` of an {8/3} star."""

TIP_RADIUS = 1 / math.cos(3 * math.pi / 8)
"""Tip distance from the centre per unit edge-line distance ``h`` of an {8/3} star."""

Bounds = tuple[float, float, float, float]


@dataclass(frozen=True)
class InfillcurveParams:
    pattern: Literal["concentric", "archimedean_chords", "octagram_spiral", "hilbert_curve"] = "octagram_spiral"  # infill path
    spacing_mm: float = 4.0  # centre distance between neighbouring passes of the path
    line_mm: float = 1.8  # black extrusion width
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _reach(b: Bounds, p: InfillcurveParams) -> float:
    """Distance from the inner centre beyond which a path point's stroke cannot touch the inner area."""
    x0, y0, x1, y1 = b
    return math.hypot(x1 - x0, y1 - y0) / 2 + p.line_mm + p.spacing_mm


def _ring_insets(b: Bounds, p: InfillcurveParams) -> list[float]:
    """Centre-line insets of the concentric rings whose interior stays >= min gap wide."""
    x0, y0, x1, y1 = b
    short = min(x1 - x0, y1 - y0)
    first = p.spacing_mm - p.line_mm / 2
    count = math.floor((short - 2 * first - p.line_mm - p.min_gap_mm) / (2 * p.spacing_mm)) + 1
    return [first + k * p.spacing_mm for k in range(max(count, 0))]


def _concentric(b: Bounds, p: InfillcurveParams) -> BaseGeometry:
    x0, y0, x1, y1 = b
    insets = _ring_insets(b, p)
    half = p.line_mm / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    pieces = [
        LinearRing(box(x0 + d, y0 + d, x1 - d, y1 - d).exterior.coords).buffer(half, join_style="mitre")
        for d in insets
    ]
    # the ring collapsed onto the medial axis: a bar along the long side, its centre line at inset `core`
    core = min(x1 - x0, y1 - y0) / 2
    end = insets[-1]
    if core - insets[-1] - p.line_mm >= p.min_gap_mm:
        dx, dy = (x1 - x0) / 2 - core, (y1 - y0) / 2 - core
        pieces.append(box(cx - dx - half, cy - dy - half, cx + dx + half, cy + dy + half))
        end = core
    pieces.append(LineString([(cx, y0), (cx, y0 + end)]).buffer(half, cap_style="flat"))
    return shapely.union_all(pieces)


def _archimedean_chords(b: Bounds, p: InfillcurveParams) -> BaseGeometry:
    x0, y0, x1, y1 = b
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    reach = _reach(b, p)
    points = [(cx, cy)]
    theta, r = 0.0, p.spacing_mm
    while True:
        points.append((cx + r * math.cos(theta), cy + r * math.sin(theta)))
        if r >= reach:
            return LineString(points).buffer(p.line_mm / 2)
        theta += min(MAX_CHORD_ANGLE, 2 * math.acos(1 - CHORD_TOLERANCE_MM / r))
        r = p.spacing_mm * (1 + theta / (2 * math.pi))


def octagram_vertices(b: Bounds, p: InfillcurveParams) -> np.ndarray:
    """``(n, 2)`` centre-line vertices of the octagram spiral, from the inner centre outwards."""
    x0, y0, x1, y1 = b
    turns = math.ceil(_reach(b, p) / (NOTCH_RADIUS * p.spacing_mm)) + 1
    j = np.arange(turns * STAR_STEPS + 1)
    h = p.spacing_mm * j / STAR_STEPS
    radius = h * np.where(j % 2 == 0, NOTCH_RADIUS, TIP_RADIUS)
    angle = j * (2 * math.pi / STAR_STEPS)
    return np.column_stack(((x0 + x1) / 2 + radius * np.cos(angle), (y0 + y1) / 2 + radius * np.sin(angle)))


def _octagram_spiral(b: Bounds, p: InfillcurveParams) -> BaseGeometry:
    return LineString(octagram_vertices(b, p)).buffer(p.line_mm / 2)


def hilbert_layout(b: Bounds, p: InfillcurveParams) -> tuple[int, float, float]:
    """``(order, ox, oy)``: smallest Hilbert order whose grid of pitch ``spacing_mm`` covers the inner area,
    and the top-left corner of that grid centred on the inner area."""
    x0, y0, x1, y1 = b
    order = max(1, math.ceil(math.log2(max(x1 - x0, y1 - y0) / p.spacing_mm)))
    side = (1 << order) * p.spacing_mm
    return order, (x0 + x1 - side) / 2, (y0 + y1 - side) / 2


def _hilbert_curve(b: Bounds, p: InfillcurveParams) -> BaseGeometry:
    order, ox, oy = hilbert_layout(b, p)
    n, s = 1 << order, p.spacing_mm
    centres = [(ox + (x + 0.5) * s, oy + (y + 0.5) * s) for x, y in (d2xy(order, d) for d in range(n * n))]
    # d2xy runs from cell (0, 0) to (n - 1, 0): both ends leave the grid one pitch out through its top row
    path = LineString([(centres[0][0], oy - s / 2), *centres, (centres[-1][0], oy - s / 2)])
    return path.buffer(p.line_mm / 2, cap_style="square", join_style="mitre")


PATHS: dict[str, Callable[[Bounds, InfillcurveParams], BaseGeometry]] = {
    "concentric": _concentric,
    "archimedean_chords": _archimedean_chords,
    "octagram_spiral": _octagram_spiral,
    "hilbert_curve": _hilbert_curve,
}


def _validate(p: InfillcurveParams, b: Bounds) -> None:
    if p.pattern not in PATHS:
        raise ValueError(f"pattern must be one of {', '.join(PATHS)}, got {p.pattern!r}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is below min feature {p.min_feature_mm:g} mm")
    need = p.line_mm + p.min_gap_mm
    if p.spacing_mm < need:
        raise ValueError(
            f"spacing_mm {p.spacing_mm:g} leaves white gaps of {p.spacing_mm - p.line_mm:g} mm, below min gap"
            f" {p.min_gap_mm:g} mm; use spacing_mm >= {need:g}"
        )
    if p.pattern == "concentric" and not _ring_insets(b, p):
        raise ValueError(
            f"inner area {b[2] - b[0]:g} x {b[3] - b[1]:g} mm is too small for one concentric ring"
            f" at spacing {p.spacing_mm:g} mm"
        )


def strokes(params: InfillcurveParams) -> BaseGeometry:
    """The black infill strokes clipped to the inner area (``ValueError`` for impossible params)."""
    b = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    _validate(params, b)
    return PATHS[params.pattern](b, params).intersection(box(*b))


def generate(params: InfillcurveParams) -> Pattern:
    p = params
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(
        strokes(p), inner, radius_mm=fillet_radius(0, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    meta: dict[str, object] = {
        "pattern": p.pattern,
        "spacing_mm": round(p.spacing_mm, 4),
        "line_mm": round(p.line_mm, 4),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "infillcurve", meta)
