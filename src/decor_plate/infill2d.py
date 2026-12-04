"""2D slicer infill patterns: the extruded lines of one or two layers drawn as black strokes.

The patterns follow the public descriptions and preview images of the infill types of PrusaSlicer
(help.prusa3d.com, "Infill patterns"), OrcaSlicer (wiki, "Patterns") and UltiMaker Cura ("Infill
settings"); the geometry is our own construction from those descriptions, not slicer code.
``angle_deg`` turns every pattern (counter-clockwise on the sheet) except ``monotonic`` and
``cross``, whose orientation is fixed; ``spacing_mm`` is the distance between neighbouring parallel
lines, scaled per pattern as noted:

* ``rectilinear`` (Prusa/Orca): two consecutive layers, at ``angle`` and ``angle + 90``; each
  layer is one zig-zag path whose parallel lines are joined at alternating ends along a rail one
  gap inside the frame (slicers "connect infill lines"), so the rails outline the area;
* ``aligned_rectilinear`` (Prusa/Orca): every layer prints the same direction: one set of parallel
  lines at ``angle``;
* ``monotonic`` (Orca top surface): dense horizontal lines at the smallest legal pitch
  (``line + min white gap``), fitted so the frame edges act as the outermost lines;
* ``zig_zag`` (Orca): one continuous zig-zag path at ``angle`` (the rectilinear layer alone);
* ``cross_zag`` (Orca): two layers of zig-zag lines phase-shifted by half a period (the shift
  step), so they cross into chains of diamonds; chains are ``2 * spacing`` apart and each zig-zag
  runs at 45 degrees to the chain axis with an amplitude of half the spacing;
* ``locked_zag`` (Orca): a zig-zag skeleton (lines at ``angle``) locked into a denser skin: a band
  ``SKIN_DEPTH_PITCHES * spacing`` deep along the frame with lines at ``angle + 90`` at the
  densest legal pitch, closed by a rail around the core;
* ``line`` (Prusa/Orca): rectilinear-like lines that are not parallel: neighbours lean
  alternately by ``+tilt`` and ``-tilt``, the largest tilt that keeps every white gap legal;
* ``grid``: both directions, ``angle`` and ``angle + 90``, crossing in one layer;
* ``triangles``: three directions 60 degrees apart, crossing at common points, each set
  ``TRIANGLE_PITCH * spacing`` apart (as much material as the two ``grid`` sets);
* ``tri_hexagon`` (Cura/Orca): three directions, the third shifted by half its pitch so no three
  lines meet: the trihexagonal tiling of hexagons and triangles (pitch twice the triangles pitch);
* ``stars`` (Prusa): the triangle lines shifted by a third of the pitch, so every hexagon is
  ringed by star points of two sizes (pitch three times the triangles pitch); the smallest
  triangles of both shifted patterns match the ``triangles`` cells;
* ``cross_hatch`` (Orca): two consecutive transition layers of its linear "gyroid": trapezoid
  waves (45 degree ramps, flats one spacing long) whose neighbours are mirrored and share their
  flats, the second layer turned by 90 degrees and shifted a quarter period: octagons and diamonds;
* ``lattice_2d`` (Orca 2D/lateral lattice): one slice through its two sets of tilted walls: lines
  at ``angle`` in pairs, alternately ``(1 - LATTICE_SKEW) * spacing`` and
  ``(1 + LATTICE_SKEW) * spacing`` apart;
* ``honeycomb`` (Prusa): zig-zag rows meeting in a hexagon network, walls ``spacing`` apart;
* ``cross`` (Cura): the space-filling Sierpinski curve (Cura's cross infill is a Sierpinski-type
  fractal): one closed loop of crossing arms, scaled into the inner area one gap from the frame at
  the order whose closest approach is nearest to ``spacing`` and tied to the frame by one spoke.

Why the contest rules hold:

* feature and gap width: strokes are ``line_mm`` >= min feature wide and every designed white gap
  is >= ``2 * fillet + HOLE_MARGIN_MM`` (``ValueError`` otherwise); the white regions are then
  opened with a disk of radius >= ``min_gap / 2`` (see ``decor_plate.geometry``), so slivers where
  lines meet the frame at a slant stay black;
* connectivity: every open line ends in the frame, zig-zag paths start and end in it, and every
  closed shape (rails, the Sierpinski loop) is crossed by or joined to a line or spoke that reaches
  it, so the strokes and the frame form one region.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, NamedTuple, get_args

import numpy as np
import shapely
from shapely import LinearRing, LineString, Point, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

InfillPattern = Literal[
    "rectilinear",
    "aligned_rectilinear",
    "monotonic",
    "zig_zag",
    "cross_zag",
    "locked_zag",
    "line",
    "grid",
    "triangles",
    "tri_hexagon",
    "stars",
    "cross_hatch",
    "lattice_2d",
    "honeycomb",
    "cross",
]
PATTERNS: tuple[str, ...] = get_args(InfillPattern)

HOLE_MARGIN_MM = 0.1
"""Extra white width beyond the opening diameter, so designed gaps survive the opening visibly."""

SKIN_DEPTH_PITCHES = 2.0
"""Depth of the locked_zag skin band in spacings."""

LATTICE_SKEW = 0.4
"""lattice_2d pairing: neighbouring lines are alternately (1 -/+ skew) * spacing apart."""

STARS_SHIFT = 1 / 3
"""Shift of the third stars family as a fraction of its pitch (tri_hexagon uses 1/2)."""

TRIANGLE_PITCH = 1.5
"""Pitch of each triangles family in spacings: three sets then use as much material as two grid sets."""

MAX_SIERPINSKI_ORDER = 8
TILT_STEPS = 40
"""Bisection steps for the line pattern's tilt."""

WHITE_PER_SPACING: dict[str, float] = {
    "rectilinear": 1.0,
    "aligned_rectilinear": 1.0,
    "zig_zag": 1.0,
    "cross_zag": math.sqrt(0.5),
    "locked_zag": 1.0,
    "line": 1.0,
    "grid": 1.0,
    "triangles": 2 / 3 * TRIANGLE_PITCH,
    "tri_hexagon": 2 / 3 * TRIANGLE_PITCH,
    "stars": 2 / 3 * TRIANGLE_PITCH,
    "cross_hatch": math.sqrt(0.5),
    "lattice_2d": 1 - LATTICE_SKEW,
    "honeycomb": 1.0,
    "cross": 1.0,
    "monotonic": 0.0,
}
"""Narrowest designed white width is ``k * spacing - line`` (0: the pattern derives its own pitch).

Triangles: twice the inradius ``pitch / 3`` of their smallest cells; cross_zag: the diamond side
``spacing / sqrt(2)``; cross_hatch: the slots between the octagons are ``spacing / sqrt(2)`` wide
(its smallest cells, ``(sqrt(2) - 1) * spacing`` across, may stay solid knots).
"""


@dataclass(frozen=True)
class Infill2dParams:
    pattern: InfillPattern = "grid"  # slicer infill pattern (see module docstring)
    spacing_mm: float = 6.0  # line pitch: distance between neighbouring parallel line centres
    line_mm: float = 1.8  # extrusion width: black stroke width
    angle_deg: float = 45.0  # base direction of the first line set, counter-clockwise from +x
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Sheet:
    x0: float
    y0: float
    x1: float
    y1: float
    reach: float  # half the sheet diagonal: lines this long from the centre cross the whole sheet
    frame: float

    @property
    def centre(self) -> np.ndarray:
        return np.array([(self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2])


class Layout(NamedTuple):
    lines: list[LineString]  # centrelines, running on into the frame (strokes are clipped to the inner area)
    meta: dict[str, object]  # pattern-specific effective values (pitches, tilt, order)


def _min_white(p: Infill2dParams) -> float:
    return 2 * fillet_radius(0.0, p.min_gap_mm) + HOLE_MARGIN_MM


def _validate(p: Infill2dParams) -> None:
    if p.pattern not in PATTERNS:
        raise ValueError(f"unknown pattern {p.pattern!r}; use one of {', '.join(PATTERNS)}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm")
    k = WHITE_PER_SPACING[p.pattern]
    need = p.line_mm + _min_white(p)
    if k and k * p.spacing_mm < need:
        raise ValueError(
            f"spacing_mm {p.spacing_mm:g} leaves white gaps below min_gap {p.min_gap_mm:g} mm in {p.pattern};"
            f" use spacing_mm >= {math.ceil(round(need / k * 100, 6)) / 100:g}"
        )


def _dirs(angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit vector along ``angle_deg`` (counter-clockwise on the y-down sheet) and its normal."""
    a = math.radians(angle_deg)
    return np.array([math.cos(a), -math.sin(a)]), np.array([math.sin(a), math.cos(a)])


def _offsets(reach: float, pitch: float, offset: float) -> np.ndarray:
    return np.arange(math.ceil((-reach - offset) / pitch), math.floor((reach - offset) / pitch) + 1) * pitch + offset


def _family(sheet: _Sheet, angle_deg: float, pitch: float, offset: float = 0.0) -> list[LineString]:
    """Parallel lines at ``angle_deg``, ``pitch`` apart, one at ``offset`` from the centre, crossing the sheet."""
    u, n = _dirs(angle_deg)
    c, r = sheet.centre, sheet.reach
    return [LineString([c + n * d - u * r, c + n * d + u * r]) for d in _offsets(r, pitch, offset)]


def _wave(sheet: _Sheet, angle_deg: float, offset: float, step: float, profile: Callable[[np.ndarray], np.ndarray]) -> LineString:
    """Polyline along ``angle_deg`` at ``offset``, displaced along the normal by ``profile(m)`` at ``t = m * step``."""
    u, n = _dirs(angle_deg)
    m = np.arange(math.floor(-sheet.reach / step) - 1, math.ceil(sheet.reach / step) + 2)
    d = offset + profile(m)
    return LineString(sheet.centre + np.outer(m * step, u) + np.outer(d, n))


def _arc(ring: LineString, a: Point, b: Point) -> list[tuple[float, float]]:
    """Points of the shorter way from ``a`` to ``b`` along the closed ``ring``."""
    length = ring.length
    pa, pb = ring.project(a), ring.project(b)
    doubled = LineString(list(ring.coords) + list(ring.coords)[1:])
    forward = (pb - pa) % length
    if forward <= length / 2:
        return list(substring(doubled, pa, pa + forward).coords)
    return list(substring(doubled, pb, pb + length - forward).coords)[::-1]


def _rail_inset(p: Infill2dParams) -> float:
    """Centre of a rail or curve hull that leaves one full white gap (``spacing - line``) along the frame."""
    return p.spacing_mm - p.line_mm / 2


def _serpentine(sheet: _Sheet, angle_deg: float, pitch: float, inset: float) -> LineString:
    """One zig-zag path: parallel chords inside a rail rectangle ``inset`` inside the frame, joined at alternating ends.

    Neighbouring chord ends on one side are joined along the rail; both path ends run straight on
    into the frame.
    """
    u, _ = _dirs(angle_deg)
    if min(sheet.x1 - sheet.x0, sheet.y1 - sheet.y0) - 2 * inset < pitch:
        raise ValueError("inner area is too small for a zig-zag path one gap inside the frame; reduce spacing_mm")
    rail = box(sheet.x0 + inset, sheet.y0 + inset, sheet.x1 - inset, sheet.y1 - inset)
    ring = LineString(rail.exterior.coords)
    chords: list[tuple[np.ndarray, np.ndarray]] = []
    for line in _family(sheet, angle_deg, pitch):
        clip = line.intersection(rail)
        if isinstance(clip, LineString) and clip.length > 0:
            a, b = np.asarray(clip.coords)[[0, -1]]
            chords.append((a, b) if np.dot(b - a, u) > 0 else (b, a))
    out = [chords[0][0] - u * (inset + sheet.frame)]
    for i, (a, b) in enumerate(chords):
        start, end = (a, b) if i % 2 == 0 else (b, a)
        if i:
            out.extend(_arc(ring, Point(out[-1]), Point(start)))
        out.extend([start, end])
    out.append(out[-1] + (u if len(chords) % 2 else -u) * (inset + sheet.frame))
    return LineString(out)


def _rectilinear(p: Infill2dParams, sheet: _Sheet) -> Layout:
    return Layout([_serpentine(sheet, p.angle_deg + d, p.spacing_mm, _rail_inset(p)) for d in (0.0, 90.0)], {})


def _zig_zag(p: Infill2dParams, sheet: _Sheet) -> Layout:
    return Layout([_serpentine(sheet, p.angle_deg, p.spacing_mm, _rail_inset(p))], {})


def _aligned_rectilinear(p: Infill2dParams, sheet: _Sheet) -> Layout:
    return Layout(_family(sheet, p.angle_deg, p.spacing_mm), {})


def _monotonic(p: Infill2dParams, sheet: _Sheet) -> Layout:
    span = sheet.y1 - sheet.y0 + p.line_mm
    count = math.floor(span / (p.line_mm + _min_white(p)))
    if count < 2:
        raise ValueError(f"inner height {sheet.y1 - sheet.y0:g} mm leaves no room for a monotonic line")
    pitch = span / count
    xa, xb = sheet.x0 - sheet.frame, sheet.x1 + sheet.frame
    ys = sheet.y0 - p.line_mm / 2 + pitch * np.arange(1, count)
    return Layout([LineString([(xa, y), (xb, y)]) for y in ys], {"pitch_mm": round(pitch, 4)})


def _cross_zag(p: Infill2dParams, sheet: _Sheet) -> Layout:
    s = p.spacing_mm
    lines = [
        _wave(sheet, p.angle_deg, d, s, lambda m, sign=sign: sign * (s / 2) * (1 - 2 * (m % 2)))
        for d in _offsets(sheet.reach, 2 * s, 0.0)
        for sign in (1.0, -1.0)
    ]
    return Layout(lines, {})


def _locked_zag(p: Infill2dParams, sheet: _Sheet) -> Layout:
    depth = SKIN_DEPTH_PITCHES * p.spacing_mm
    if min(sheet.x1 - sheet.x0, sheet.y1 - sheet.y0) - 2 * depth < p.spacing_mm:
        raise ValueError(f"inner area is too small for a {depth:g} mm locked_zag skin band; reduce spacing_mm")
    core = box(sheet.x0 + depth, sheet.y0 + depth, sheet.x1 - depth, sheet.y1 - depth)
    pitch = p.line_mm + _min_white(p)
    sheet_box = box(sheet.x0 - sheet.frame, sheet.y0 - sheet.frame, sheet.x1 + sheet.frame, sheet.y1 + sheet.frame)
    band = sheet_box.difference(core)
    skin = [g for line in _family(sheet, p.angle_deg + 90, pitch) for g in _parts(line.intersection(band))]
    rail = LineString(core.exterior.coords)
    return Layout([*_family(sheet, p.angle_deg, p.spacing_mm), *skin, rail], {"skin_pitch_mm": round(pitch, 4)})


def _parts(geom: BaseGeometry) -> list[LineString]:
    return [g for g in getattr(geom, "geoms", [geom]) if isinstance(g, LineString) and not g.is_empty]


def _tilted(sheet: _Sheet, p: Infill2dParams, tilt_deg: float) -> list[LineString]:
    """Lines through the axis points ``k * spacing``, leaning alternately by ``-/+ tilt_deg``, clipped to the inner area."""
    _, n = _dirs(p.angle_deg)
    c, r = sheet.centre, sheet.reach
    inner = box(sheet.x0, sheet.y0, sheet.x1, sheet.y1)
    lines = []
    for k, d in enumerate(_offsets(r, p.spacing_mm, 0.0)):
        v, _ = _dirs(p.angle_deg + (tilt_deg if k % 2 else -tilt_deg))
        clip = LineString([c + n * d - v * 2 * r, c + n * d + v * 2 * r]).intersection(inner)
        if isinstance(clip, LineString) and clip.length > 0:
            lines.append(clip)
    return lines


def _line(p: Infill2dParams, sheet: _Sheet) -> Layout:
    """Largest alternating tilt (bisection) keeping neighbouring centrelines ``line + min white`` apart."""
    need = p.line_mm + _min_white(p)

    def fits(tilt: float) -> bool:
        clipped = _tilted(sheet, p, tilt)
        return min(a.distance(b) for a, b in zip(clipped, clipped[1:])) >= need

    lo, hi = 0.0, 45.0
    for _ in range(TILT_STEPS):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    return Layout([_extend(line, sheet.frame) for line in _tilted(sheet, p, lo)], {"tilt_deg": round(lo, 4)})


def _extend(line: LineString, by: float) -> LineString:
    """A clipped segment lengthened at both ends so it runs on into the frame."""
    a, b = np.asarray(line.coords)[[0, -1]]
    v = (b - a) / np.linalg.norm(b - a)
    return LineString([a - v * by, b + v * by])


def _grid(p: Infill2dParams, sheet: _Sheet) -> Layout:
    return Layout([*_family(sheet, p.angle_deg, p.spacing_mm), *_family(sheet, p.angle_deg + 90, p.spacing_mm)], {})


def _three(p: Infill2dParams, sheet: _Sheet, shift: float) -> Layout:
    """Three families 60 degrees apart, the third shifted by ``shift`` of the pitch.

    The pitch is chosen so the smallest triangles (inradius ``min(shift, 1 - shift) * pitch / 3``)
    match the unshifted ``triangles`` cells.
    """
    base = TRIANGLE_PITCH * p.spacing_mm
    pitch = base / min(shift, 1 - shift) if shift else base
    lines = [
        line
        for i, offset in enumerate((0.0, 0.0, shift * pitch))
        for line in _family(sheet, p.angle_deg + 60 * i, pitch, offset)
    ]
    return Layout(lines, {"pitch_mm": round(pitch, 4)})


def _cross_hatch(p: Infill2dParams, sheet: _Sheet) -> Layout:
    s = p.spacing_mm

    def profile(phase: int, sign: float) -> Callable[[np.ndarray], np.ndarray]:
        # period 4 s: flat +s/2, ramp down, flat -s/2, ramp up (vertices every s)
        return lambda m: sign * (s / 2) * np.where((m + phase) % 4 < 2, 1.0, -1.0)

    lines = [
        _wave(sheet, p.angle_deg + 90 * layer, k * s, s, profile(layer, 1.0 - 2 * (k % 2)))
        for layer in (0, 1)
        for k in np.arange(math.floor(-sheet.reach / s), math.ceil(sheet.reach / s) + 1)
    ]
    return Layout(lines, {})


def _lattice_2d(p: Infill2dParams, sheet: _Sheet) -> Layout:
    half = (1 - LATTICE_SKEW) * p.spacing_mm / 2
    lines = [*_family(sheet, p.angle_deg, 2 * p.spacing_mm, -half), *_family(sheet, p.angle_deg, 2 * p.spacing_mm, half)]
    return Layout(lines, {})


def _honeycomb(p: Infill2dParams, sheet: _Sheet) -> Layout:
    """Hexagons with flat-to-flat ``spacing`` (pointy along the normal): zig-zag rows plus the walls between them."""
    s = p.spacing_mm
    side = s / math.sqrt(3)
    u, n = _dirs(p.angle_deg)
    c = sheet.centre
    lines: list[LineString] = []
    for j in range(math.floor(-sheet.reach / (1.5 * side)) - 1, math.ceil(sheet.reach / (1.5 * side)) + 2):
        base = 1.5 * side * j - side / 2
        lines.append(_wave(sheet, p.angle_deg, base, s / 2, lambda m, j=j: np.where((m + j) % 2 == 0, -side / 2, 0.0)))
        for m in range(math.floor(-sheet.reach / (s / 2)) - 1, math.ceil(sheet.reach / (s / 2)) + 2):
            if (m + j) % 2:
                t = m * s / 2
                lines.append(LineString([c + u * t + n * base, c + u * t + n * (base + side)]))
    return Layout(lines, {})


def sierpinski(order: int) -> np.ndarray:
    """Vertices of the closed Sierpinski curve of ``order`` (unit steps on the 45 degree lattice); the last joins the first.

    L-system: axiom ``F--XF--F--XF``, ``X -> XF+G+XF--F--XF+G+X``, 45 degree turns, F and G step forward.
    """
    rule = "F--XF--F--XF"
    for _ in range(order):
        rule = rule.replace("X", "XF+G+XF--F--XF+G+X")
    steps = np.array([(math.cos(math.radians(45 * k)), math.sin(math.radians(45 * k))) for k in range(8)])
    heading, points = 0, [np.zeros(2)]
    for ch in rule:
        if ch in "FG":
            points.append(points[-1] + steps[heading % 8])
        elif ch in "+-":
            heading += 1 if ch == "+" else -1
    return np.array(points[:-1])  # the final step returns to the start


def _cross(p: Infill2dParams, sheet: _Sheet) -> Layout:
    """Sierpinski loop turned by 45 degrees (its diamond hull becomes a rectangle) and scaled into the inset area.

    Non-neighbouring parts of the curve are one step apart, so after scaling the closest approach is
    the smaller axis scale; the order is the valid one closest to ``spacing``.
    """
    need = p.line_mm + _min_white(p)
    inset = _rail_inset(p)
    w, h = sheet.x1 - sheet.x0 - 2 * inset, sheet.y1 - sheet.y0 - 2 * inset
    candidates: list[tuple[float, int, float, np.ndarray]] = []
    for order in range(1, MAX_SIERPINSKI_ORDER + 1):
        pts = sierpinski(order) @ (np.array([[1, -1], [1, 1]]) / math.sqrt(2))
        scale = np.array([w, h]) / np.ptp(pts, axis=0)
        if scale.min() < need:
            break
        placed = (pts - pts.min(axis=0)) * scale + [sheet.x0 + inset, sheet.y0 + inset]
        candidates.append((abs(scale.min() - p.spacing_mm), order, float(scale.min()), placed))
    if not candidates:
        raise ValueError(f"inner area is too small for the cross pattern with line_mm {p.line_mm:g}")
    _, order, pitch, pts = min(candidates, key=lambda cand: cand[:2])
    left = pts[np.isclose(pts[:, 0], pts[:, 0].min())]
    anchor = left[np.argmin(np.abs(left[:, 1] - sheet.centre[1]))]
    spoke = LineString([anchor, (sheet.x0 - sheet.frame, anchor[1])])
    return Layout([LinearRing(pts), spoke], {"order": order, "pitch_mm": round(pitch, 4)})


BUILDERS: dict[str, Callable[[Infill2dParams, _Sheet], Layout]] = {
    "rectilinear": _rectilinear,
    "aligned_rectilinear": _aligned_rectilinear,
    "monotonic": _monotonic,
    "zig_zag": _zig_zag,
    "cross_zag": _cross_zag,
    "locked_zag": _locked_zag,
    "line": _line,
    "grid": _grid,
    "triangles": lambda p, sheet: _three(p, sheet, 0.0),
    "tri_hexagon": lambda p, sheet: _three(p, sheet, 0.5),
    "stars": lambda p, sheet: _three(p, sheet, STARS_SHIFT),
    "cross_hatch": _cross_hatch,
    "lattice_2d": _lattice_2d,
    "honeycomb": _honeycomb,
    "cross": _cross,
}


def _sheet(p: Infill2dParams) -> _Sheet:
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return _Sheet(x0, y0, x1, y1, math.hypot(p.width_mm, p.height_mm) / 2, p.frame_mm)


def layout(params: Infill2dParams) -> Layout:
    """Centrelines of the pattern (unclipped) and its pattern-specific meta; raises ``ValueError`` for impossible params."""
    _validate(params)
    return BUILDERS[params.pattern](params, _sheet(params))


def _strokes(lines: list[LineString], p: Infill2dParams) -> BaseGeometry:
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    return shapely.union_all(shapely.buffer(np.array(lines, dtype=object), p.line_mm / 2)).intersection(inner)


def strokes(params: Infill2dParams) -> BaseGeometry:
    """The black extrusion strokes clipped to the inner area."""
    return _strokes(layout(params).lines, params)


def generate(params: Infill2dParams) -> Pattern:
    """Build the infill pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    lines, extra = layout(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(
        _strokes(lines, p), inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    meta: dict[str, object] = {
        "pattern": p.pattern,
        "spacing_mm": round(p.spacing_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "angle_deg": round(p.angle_deg, 4),
        **extra,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "infill2d", meta)
