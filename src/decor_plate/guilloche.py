"""Guilloché rosettes: interlaced spirograph curves as a black stroke lattice (banknote engraving look).

Each rosette is ``strands`` copies of one hypotrochoid - the path of a pen at distance ``d``
from the centre of a circle of radius ``r`` rolling inside a fixed circle of radius
``lobes * r`` - rotated evenly through one petal. In complex form

    z(t) = A e^(it) + B e^(-i (lobes - 1) t),    A = (lobes - 1) r,  B = d,

which closes after one turn with ``lobes`` loops whose distance from the centre swings between
``A - B`` and ``A + B``. ``A`` and ``B`` are fixed so the curve spans ``INNER_RATIO`` to 1 of the
rosette radius. Rosettes sit on a hexagonal lattice (one on the sheet centre) whose period is
``PERIOD_RATIO`` of their diameter, so neighbouring rosettes overlap and their curves cross.

Why the contest rules hold:

* feature width: strokes are the curves buffered by ``line_mm / 2`` (>= min feature);
* gap width and connectivity: holes are the white regions between strokes opened with a disk of
  radius >= min_gap / 2 (``geometry.strokes_to_holes``), disjoint and simply connected inside
  the solid inner rectangle; strokes of rosettes cut by the inner edge run into the frame;
* where curves converge the opening drops slivers too narrow to cut. The design must survive it
  on one lattice period: the opening may drop at most ``1 - MIN_KEPT_SHARE`` of the white area,
  and the holes left must cover at least ``MIN_CUT_SHARE`` of the period (small rosettes merge into
  solid black with only the centre holes left). Otherwise ``generate`` raises, suggesting a
  larger ``rosette_mm``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

INNER_RATIO = 0.35
"""Closest approach of each curve to its rosette centre, as a share of the rosette radius."""

PERIOD_RATIO = 0.85
"""Hexagonal lattice period as a share of the rosette diameter: neighbours overlap and cross."""

MIN_KEPT_SHARE = 0.6
"""Least share of the white area that must survive the min-gap opening."""

MIN_CUT_SHARE = 0.25
"""Least share of the area that must be cut out after the opening (the rosette centres alone give < 0.16)."""

SEGMENT_MM = 0.4
"""Upper bound on the length of the polyline segments approximating each curve."""

ROSETTE_SEARCH_STEP = 1.1
"""Growth factor when searching a feasible ``rosette_mm`` to suggest."""


@dataclass(frozen=True)
class GuillocheParams:
    rosette_mm: float = 50.0  # rosette diameter; the hexagonal lattice period is 0.85 of it so neighbours overlap
    lobes: int = 5  # petals per rosette: ratio of the fixed to the rolling circle of the hypotrochoid
    strands: int = 3  # copies of the curve per rosette, rotated evenly through one petal
    line_mm: float = 1.6  # width of the black strokes
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def period(p: GuillocheParams) -> float:
    """Distance between neighbouring rosette centres."""
    return p.rosette_mm * PERIOD_RATIO


def rosette_curves(p: GuillocheParams) -> np.ndarray:
    """(strands, n, 2) closed hypotrochoids of one rosette centred on the origin (rings without the closing point)."""
    radius = p.rosette_mm / 2
    a = radius * (1 + INNER_RATIO) / 2
    b = radius * (1 - INNER_RATIO) / 2
    length = 2 * math.pi * (a + (p.lobes - 1) * b)  # bounds the arc length: |z'| <= A + (lobes - 1) B
    t = np.linspace(0.0, 2 * math.pi, math.ceil(length / SEGMENT_MM), endpoint=False)
    turns = np.exp(2j * math.pi * np.arange(p.strands) / (p.strands * p.lobes))
    z = turns[:, None] * (a * np.exp(1j * t) + b * np.exp(-1j * (p.lobes - 1) * t))[None, :]
    return np.stack([z.real, z.imag], axis=-1)


def lattice(p: GuillocheParams, bounds: tuple[float, float, float, float], origin: tuple[float, float]) -> np.ndarray:
    """(N, 2) centres of the hexagonal lattice through ``origin`` whose rosettes reach into ``bounds``."""
    x0, y0, x1, y1 = bounds
    ox, oy = origin
    radius = p.rosette_mm / 2
    step, row = period(p), period(p) * math.sqrt(3) / 2
    rows = np.arange(math.floor((y0 - radius - oy) / row), math.ceil((y1 + radius - oy) / row) + 1)
    cols = np.arange(math.floor((x0 - radius - ox) / step) - 1, math.ceil((x1 + radius - ox) / step) + 1)
    j, i = np.meshgrid(rows, cols, indexing="ij")
    xs = (ox + (i + (j % 2) / 2) * step).ravel()
    ys = (oy + j * row).ravel()
    dx = np.maximum.reduce([x0 - xs, np.zeros_like(xs), xs - x1])
    dy = np.maximum.reduce([y0 - ys, np.zeros_like(ys), ys - y1])
    return np.column_stack([xs, ys])[np.hypot(dx, dy) < radius]


def _network(p: GuillocheParams, bounds: tuple[float, float, float, float], origin: tuple[float, float]) -> BaseGeometry:
    """Buffered curves of every lattice rosette reaching into ``bounds`` (not clipped)."""
    centres = lattice(p, bounds, origin)
    curves = centres[:, None, None, :] + rosette_curves(p)[None, :, :, :]
    rings = shapely.linearrings(curves.reshape(-1, *curves.shape[2:]))
    return shapely.union_all(shapely.buffer(rings, p.line_mm / 2))


def strokes(p: GuillocheParams) -> BaseGeometry:
    """The black stroke network clipped to the area inside the frame, lattice centred on the sheet."""
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    return _network(p, inner.bounds, (p.width_mm / 2, p.height_mm / 2)).intersection(inner)


def _radius(p: GuillocheParams) -> float:
    return fillet_radius(0.0, p.min_gap_mm)


@dataclass(frozen=True)
class Survival:
    """How much of the white design of one lattice period survives the min-gap opening."""

    kept: float  # share of the white area between the strokes kept as holes
    cut: float  # share of the period area cut out as holes

    @property
    def ok(self) -> bool:
        return self.kept >= MIN_KEPT_SHARE and self.cut >= MIN_CUT_SHARE


def survival(p: GuillocheParams) -> Survival:
    """Measure the opening on one lattice period.

    The period cell holds two rosettes (one centred, four quarters in its corners); the opening is
    local, so white regions are opened on a patch one period wider that holds every region
    reaching into the cell whole.
    """
    step = period(p)
    half_w, half_h = step / 2, step * math.sqrt(3) / 2
    cell = shapely.box(-half_w, -half_h, half_w, half_h)
    patch = shapely.box(-half_w - step, -half_h - step, half_w + step, half_h + step)
    network = _network(p, patch.bounds, (0.0, 0.0))
    white = cell.difference(network).area
    if white == 0:
        return Survival(kept=0.0, cut=0.0)
    holes = strokes_to_holes(network, patch, radius_mm=_radius(p), min_feature_mm=p.min_feature_mm)
    kept = shapely.union_all([ShapelyPolygon(h) for h in holes]).intersection(cell).area
    return Survival(kept=kept / white, cut=kept / cell.area)


def _validate(p: GuillocheParams) -> Survival:
    """Raise ``ValueError`` for infeasible params; return how much of the design survives the opening."""
    if p.rosette_mm <= 0:
        raise ValueError(f"rosette_mm must be > 0, got {p.rosette_mm:g}; try 50")
    if p.lobes < 3:
        raise ValueError(f"lobes must be >= 3 for a petalled hypotrochoid, got {p.lobes}; try 5")
    if p.strands < 1:
        raise ValueError(f"strands must be >= 1, got {p.strands}; try 3")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    s = survival(p)
    if not s.ok:
        rosette = p.rosette_mm * ROSETTE_SEARCH_STEP
        while not survival(replace(p, rosette_mm=rosette)).ok:
            rosette *= ROSETTE_SEARCH_STEP
        loss = (
            f"gaps narrower than min_gap {p.min_gap_mm:g} mm would drop {1 - s.kept:.0%} of the white area"
            f" (at most {1 - MIN_KEPT_SHARE:.0%})"
            if s.kept < MIN_KEPT_SHARE
            else f"merged strokes would leave only {s.cut:.0%} of the area cut out (at least {MIN_CUT_SHARE:.0%})"
        )
        raise ValueError(
            f"curves of {p.strands} strands x {p.lobes} lobes in a {p.rosette_mm:g} mm rosette crowd too close for"
            f" {p.line_mm:g} mm lines: {loss}; use fewer strands or lobes, or rosette_mm >= {math.ceil(rosette):g}"
        )
    return s


def generate(params: GuillocheParams) -> Pattern:
    """Build the rosette lattice; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    s = _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(strokes(p), inner, radius_mm=_radius(p), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "rosette_mm": round(p.rosette_mm, 4),
        "lobes": p.lobes,
        "strands": p.strands,
        "line_mm": round(p.line_mm, 4),
        "period_mm": round(period(p), 4),
        "kept_share": round(s.kept, 4),
        "cut_share": round(s.cut, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "guilloche", meta)
