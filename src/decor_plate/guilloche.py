"""Guilloché: interlaced spirograph curves or sine strands as a black stroke lattice (banknote engraving look).

Styles (rosette curves after MathWorld "Guilloché Pattern"; sine waves "each a little ahead of its
neighbour" after lakolam.com/generators/guilloche; barleycorn after horopedia.org/guilloche-engine-turning):

* ``rosette``: each rosette is ``strands`` copies of one hypotrochoid - the path of a pen at
  distance ``d`` from the centre of a circle of radius ``r`` rolling inside a fixed circle of
  radius ``lobes * r`` - rotated evenly through one petal. In complex form

      z(t) = A e^(it) + B e^(i f t),    f = -(lobes - 1),

  which closes after one turn with ``lobes`` loops on the outside, its distance from the centre
  swinging between ``A - B`` and ``A + B``. ``A`` and ``B`` are fixed so the curve spans
  ``INNER_RATIO`` to 1 of the rosette radius;
* ``epitrochoid``: the circle rolls outside the fixed one, ``f = lobes + 1``: broad outward arches
  with the loops turned inwards, spanning ``EPI_INNER_RATIO`` to 1, so a large open centre is
  ringed by a chain of small loops;
* ``wave``: horizontal bands of ``strands`` sine strands, phase-shifted evenly through one wave,
  that twist into a rope; bands are ``BAND_PITCH_RATIO`` amplitudes apart so a wavy channel
  separates them;
* ``border``: engine-turned barleycorn - sine rows ``BORDER_PITCH_RATIO`` amplitudes apart,
  alternately in anti-phase, so each row crosses both neighbours into staggered grains.

Rosettes sit on a hexagonal lattice (one on the sheet centre) whose period is ``PERIOD_RATIO``
(``EPI_PERIOD_RATIO``) of their diameter, so neighbouring rosettes overlap and their curves cross.
Sine strands have wavelength ``rosette_mm`` and amplitude ``WAVE_AMPLITUDE_RATIO`` of it, and
are centred on the sheet.

Why the contest rules hold:

* feature width: strokes are the curves buffered by ``line_mm / 2`` (>= min feature);
* gap width and connectivity: holes are the white regions between strokes opened with a disk of
  radius >= min_gap / 2 (``geometry.strokes_to_holes``), disjoint and simply connected inside
  the solid inner rectangle; sine strands run into both side frames, strokes of rosettes cut by
  the inner edge run into the frame, and the rosette lattice must be one connected network
  (sparse rosettes whose curves miss their neighbours raise);
* where curves converge the opening drops slivers too narrow to cut. The design must survive it
  on one period: the opening may drop at most ``1 - MIN_KEPT_SHARE`` of the white area, and the
  holes left must cover at least ``MIN_CUT_SHARE`` of the period (small rosettes merge into
  solid black with only the centre holes left). Otherwise ``generate`` raises, suggesting a
  larger ``rosette_mm``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Style = Literal["rosette", "epitrochoid", "wave", "border"]

LATTICE_STYLES: tuple[Style, ...] = ("rosette", "epitrochoid")
"""Styles placing rosettes on a hexagonal lattice; the others draw horizontal sine strands."""

INNER_RATIO = 0.35
"""Closest approach of each hypotrochoid to its rosette centre, as a share of the rosette radius."""

EPI_INNER_RATIO = 0.5
"""Closest approach of each epitrochoid to its rosette centre, as a share of the rosette radius."""

PERIOD_RATIO = 0.85
"""Hexagonal lattice period of hypotrochoid rosettes as a share of their diameter: neighbours overlap and cross."""

EPI_PERIOD_RATIO = 0.9
"""Lattice period of epitrochoid rosettes: their outer arches only need to cross the neighbours' arches."""

WAVE_AMPLITUDE_RATIO = 0.25
"""Amplitude of the sine strands as a share of their wavelength."""

BAND_PITCH_RATIO = 2.4
"""Distance between wave bands in amplitudes: > 2, so a wavy channel always parts neighbouring bands."""

BORDER_PITCH_RATIO = 0.8
"""Distance between barleycorn rows in amplitudes: < 2, so anti-phase neighbours cross."""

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
    style: Style = "rosette"  # rosette | epitrochoid (inner loops) | wave (rope bands) | border (barleycorn)
    rosette_mm: float = 50.0  # rosette diameter, lattice period 0.85 (epitrochoid 0.9) of it; wave/border: wavelength
    lobes: int = 5  # petals per rosette: ratio of the fixed to the rolling circle (rosette/epitrochoid only)
    strands: int = 3  # copies of the curve per rosette, rotated evenly through one petal (wave: sine strands per band)
    line_mm: float = 1.6  # width of the black strokes
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def period(p: GuillocheParams) -> float:
    """Distance between neighbouring rosette centres."""
    return p.rosette_mm * (EPI_PERIOD_RATIO if p.style == "epitrochoid" else PERIOD_RATIO)


def rosette_curves(p: GuillocheParams) -> np.ndarray:
    """(strands, n, 2) closed hypo-/epitrochoids of one rosette centred on the origin (rings without the closing point)."""
    radius = p.rosette_mm / 2
    inner = EPI_INNER_RATIO if p.style == "epitrochoid" else INNER_RATIO
    freq = p.lobes + 1 if p.style == "epitrochoid" else -(p.lobes - 1)
    a = radius * (1 + inner) / 2
    b = radius * (1 - inner) / 2
    length = 2 * math.pi * (a + abs(freq) * b)  # bounds the arc length: |z'| <= A + |f| B
    t = np.linspace(0.0, 2 * math.pi, math.ceil(length / SEGMENT_MM), endpoint=False)
    turns = np.exp(2j * math.pi * np.arange(p.strands) / (p.strands * p.lobes))
    z = turns[:, None] * (a * np.exp(1j * t) + b * np.exp(1j * freq * t))[None, :]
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


def amplitude(p: GuillocheParams) -> float:
    """Amplitude of the sine strands (wavelength ``rosette_mm``)."""
    return p.rosette_mm * WAVE_AMPLITUDE_RATIO


def row_pitch(p: GuillocheParams) -> float:
    """Distance between neighbouring wave bands or barleycorn rows."""
    return amplitude(p) * (BAND_PITCH_RATIO if p.style == "wave" else BORDER_PITCH_RATIO)


def strand_rows(p: GuillocheParams, y0: float, y1: float, oy: float) -> tuple[np.ndarray, np.ndarray]:
    """Centre heights and phases of the sine strands in rows through ``oy`` whose strokes cover ``[y0, y1]``."""
    pitch = row_pitch(p)
    reach = amplitude(p) + p.line_mm / 2
    j = np.arange(math.floor((y0 - reach - oy) / pitch), math.ceil((y1 + reach - oy) / pitch) + 1)
    if p.style == "wave":
        return np.repeat(oy + j * pitch, p.strands), np.tile(2 * math.pi * np.arange(p.strands) / p.strands, len(j))
    return oy + j * pitch, math.pi * (j % 2)


def strand_curves(
    p: GuillocheParams, bounds: tuple[float, float, float, float], origin: tuple[float, float]
) -> np.ndarray:
    """(N, n, 2) polylines ``y = c + A sin(2 pi (x - ox) / rosette_mm + phase)`` running past both sides of ``bounds``."""
    x0, y0, x1, y1 = bounds
    ox, oy = origin
    centres, phases = strand_rows(p, y0, y1, oy)
    a, k = amplitude(p), 2 * math.pi / p.rosette_mm
    length = (x1 - x0 + 2 * p.line_mm) * math.hypot(1.0, a * k)  # bounds the arc length: |y'| <= A k
    x = np.linspace(x0 - p.line_mm, x1 + p.line_mm, math.ceil(length / SEGMENT_MM) + 1)
    y = centres[:, None] + a * np.sin(k * (x - ox)[None, :] + phases[:, None])
    return np.stack([np.broadcast_to(x, y.shape), y], axis=-1)


def _network(p: GuillocheParams, bounds: tuple[float, float, float, float], origin: tuple[float, float]) -> BaseGeometry:
    """Buffered curves of every lattice rosette or sine strand reaching into ``bounds`` (not clipped)."""
    if p.style in LATTICE_STYLES:
        curves = lattice(p, bounds, origin)[:, None, None, :] + rosette_curves(p)[None, :, :, :]
        lines = shapely.linearrings(curves.reshape(-1, *curves.shape[2:]))
    else:
        lines = shapely.linestrings(strand_curves(p, bounds, origin))
    return shapely.union_all(shapely.buffer(lines, p.line_mm / 2))


def strokes(p: GuillocheParams) -> BaseGeometry:
    """The black stroke network clipped to the area inside the frame, centred on the sheet."""
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    return _network(p, inner.bounds, (p.width_mm / 2, p.height_mm / 2)).intersection(inner)


def _radius(p: GuillocheParams) -> float:
    return fillet_radius(0.0, p.min_gap_mm)


def cell_size(p: GuillocheParams) -> tuple[float, float]:
    """(width, height) of one period of the design, centred on a rosette or on a phase-0 strand at x = 0."""
    if p.style in LATTICE_STYLES:
        return period(p), period(p) * math.sqrt(3)  # two rosettes: one centred, four quarters in the corners
    rows = 1 if p.style == "wave" else 2  # barleycorn rows alternate their phase
    return p.rosette_mm, rows * row_pitch(p)


@dataclass(frozen=True)
class Survival:
    """How much of the white design of one period survives the min-gap opening."""

    kept: float  # share of the white area between the strokes kept as holes
    cut: float  # share of the period area cut out as holes

    @property
    def ok(self) -> bool:
        return self.kept >= MIN_KEPT_SHARE and self.cut >= MIN_CUT_SHARE


def _patch(p: GuillocheParams) -> tuple[ShapelyPolygon, ShapelyPolygon]:
    """One period cell centred on the origin and a patch one cell width wider on every side."""
    w, h = cell_size(p)
    cell = shapely.box(-w / 2, -h / 2, w / 2, h / 2)
    return cell, shapely.box(-w * 1.5, -h / 2 - w, w * 1.5, h / 2 + w)


def survival(p: GuillocheParams) -> Survival:
    """Measure the opening on one period.

    The opening is local, so white regions are opened on a patch one cell width wider that holds
    every region reaching into the cell whole (sine channels between wave bands are cut by its edge).
    """
    cell, patch = _patch(p)
    network = _network(p, patch.bounds, (0.0, 0.0))
    white = cell.difference(network).area
    if white == 0:
        return Survival(kept=0.0, cut=0.0)
    holes = strokes_to_holes(network, patch, radius_mm=_radius(p), min_feature_mm=p.min_feature_mm)
    kept = shapely.union_all([ShapelyPolygon(h) for h in holes]).intersection(cell).area
    return Survival(kept=kept / white, cut=kept / cell.area)


def _crowding(p: GuillocheParams) -> tuple[str, str]:
    """What crowds the design and which knobs thin it out, for the crowding error."""
    if p.style in LATTICE_STYLES:
        what = f"curves of {p.strands} strands x {p.lobes} lobes in a {p.rosette_mm:g} mm {p.style}"
        return what, "fewer strands or lobes, or "
    if p.style == "wave":
        return f"{p.strands} wave strands per band of {p.rosette_mm:g} mm wavelength", "fewer strands, or "
    return f"barleycorn rows of {p.rosette_mm:g} mm wavelength", ""


def _validate(p: GuillocheParams) -> Survival:
    """Raise ``ValueError`` for infeasible params; return how much of the design survives the opening."""
    if p.rosette_mm <= 0:
        raise ValueError(f"rosette_mm must be > 0, got {p.rosette_mm:g}; try 50")
    if p.style in LATTICE_STYLES and p.lobes < 3:
        raise ValueError(f"lobes must be >= 3 for a petalled {p.style}, got {p.lobes}; try 5")
    if p.style != "border" and p.strands < 1:
        raise ValueError(f"strands must be >= 1, got {p.strands}; try 3")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.style in LATTICE_STYLES and _network(p, _patch(p)[1].bounds, (0.0, 0.0)).geom_type != "Polygon":
        raise ValueError(
            f"{p.style} rosettes of {p.strands} strands x {p.lobes} lobes do not reach their neighbours, leaving"
            " black islands; use more strands or lobes"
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
        what, fix = _crowding(p)
        raise ValueError(
            f"{what} crowd too close for {p.line_mm:g} mm lines: {loss}; use {fix}rosette_mm >= {math.ceil(rosette):g}"
        )
    return s


def _shape_meta(p: GuillocheParams) -> dict[str, object]:
    if p.style in LATTICE_STYLES:
        return {"lobes": p.lobes, "strands": p.strands, "period_mm": round(period(p), 4)}
    sines = {"amplitude_mm": round(amplitude(p), 4), "row_pitch_mm": round(row_pitch(p), 4)}
    return {"strands": p.strands, **sines} if p.style == "wave" else sines


def generate(params: GuillocheParams) -> Pattern:
    """Build the guilloché lattice; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    s = _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(strokes(p), inner, radius_mm=_radius(p), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "style": p.style,
        "rosette_mm": round(p.rosette_mm, 4),
        **_shape_meta(p),
        "line_mm": round(p.line_mm, 4),
        "kept_share": round(s.kept, 4),
        "cut_share": round(s.cut, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "guilloche", meta)
