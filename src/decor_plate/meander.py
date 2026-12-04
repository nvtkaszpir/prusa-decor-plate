"""Greek key (meander): black key lines on a square unit grid, every line anchored to the frame.

The inner area is split into ``nx x ny`` grid units of ``ux x uy`` (``unit_mm`` rounded up so whole
units fit, so the frame edges lie on grid lines). All key lines are orthogonal polylines through grid
points, drawn ``line_mm`` wide (mitre joins, square caps); lines that do not meet are at least one
unit apart, so every white gap is at least ``unit - line`` wide.

* ``bands``: horizontal bands between straight black rules spanning the inner width. Each band is
  one continuous running meander from the left frame to the right frame: every motif is a double
  rectangular spiral whose inward arm winds ``turns`` times and whose outward arm returns between
  its windings onto the baseline leading to the next motif (``4 turns - 1`` units tall, ``4 turns``
  units per period).
* ``grid``: horizontal rails ``4 turns + 1`` units apart, each spanning the inner width. Every cell
  between two rails holds two interlocking square spirals of ``turns`` windings, one hanging from
  each rail (the upper one is the lower one turned by 180 degrees).
* ``spiral``: the Aegean running spiral (Bronze Age spiral friezes, Immerwahr, *Aegean Painting in
  the Bronze Age*): bands between rules, each one continuous chain of S-shaped double spirals
  built from semicircles (two interleaved arms of ``turns + 1/2`` windings, one unit apart), every
  other spiral mirrored and joined to its neighbours by half-unit semicircular links.
* ``diagonal``: the ``bands`` meander frieze turned by 45 degrees and clipped by the frame (an
  all-over oblique key, cf. Calder Loth, "The Complex Greek Meander", classicist.org); units keep
  ``unit_mm`` exactly, as the grid no longer has to fit the frame edges.

No style may produce four-armed, rotationally symmetric hooked crosses (swastika-like keys): bands
and chains are one-dimensional friezes, and grid cells hold only two keys related by a half turn.

Why the contest rules hold:

* feature and gap width: strokes are ``line_mm`` >= min feature wide; parallel lines that do not
  meet are >= one unit apart, so white gaps are >= ``unit - line`` >= min gap; the white regions are
  then opened with a disk of radius >= ``min_gap / 2`` (see ``decor_plate.geometry``);
* connectivity: band lines, spiral chains and rails cross both side frames (``diagonal``: two
  opposite frame sides) and every key starts on a rail; strokes clipped at the frame keep every
  clipped piece on the frame, so all material is one region.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

import math

import shapely
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Style = Literal["bands", "grid", "spiral", "diagonal"]
Point = tuple[int, int]
XY = tuple[float, float]
ARC_STEP = 0.15  # max arc length (units) per polyline segment of the spiral curves


@dataclass(frozen=True)
class MeanderParams:
    style: Style = "bands"  # bands: meander friezes; grid: interlocking keys; spiral: running spirals; diagonal: at 45°
    unit_mm: float = 3.6  # grid unit (line + gap)
    line_mm: float = 1.9  # black line width
    turns: int = 2  # spiral turns of each key
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def key_size(turns: int) -> int:
    """Units per band pitch (meander height plus one unit to each rule) and per grid cell side."""
    return 4 * turns + 1


def meander_motif(turns: int) -> list[Point]:
    """One period of the running meander in units, y up: starts at ``(0, 0)`` on the baseline, ends at ``(1, 0)``.

    The inward arm winds clockwise on even offsets from the motif box ``[0, n] x [1, n]`` (``n = 4 turns - 1``),
    the outward arm returns on the odd offsets in between; the next period starts at ``(4 turns, 0)``.
    """
    n = 4 * turns - 1
    inward: list[Point] = [(0, 0)]
    for k in range(turns):
        inward += [(2 * k, n - 2 * k), (n - 2 * k, n - 2 * k), (n - 2 * k, 2 * k + 1), (2 * k + 2, 2 * k + 1)]
    inward.append((2 * turns, 2 * turns))
    outward: list[Point] = [(1, 0)]
    for k in range(turns - 1):
        m = n - 2 * k - 1
        outward += [(2 * k + 1, m), (m, m), (m, 2 * k + 2), (2 * k + 3, 2 * k + 2)]
    outward.append((2 * turns - 1, 2 * turns))
    return inward + outward[::-1]  # the outward arm (traced inwards here) ends at the centre (2 turns, 2 turns)


def key_arm(turns: int) -> list[Point]:
    """Square spiral in a ``key_size`` cell, y up: starts on the lower rail at ``(0, 0)``, winds clockwise inwards.

    Its 180 degree turn about the cell centre, ``(size - 1 - x, size - y)``, hangs from the upper rail and
    fills the odd offsets between its windings.
    """
    size = key_size(turns)
    arm: list[Point] = [(0, 0)]
    for k in range(turns):
        top, right, bottom = size - 1 - 2 * k, size - 2 - 2 * k, 2 + 2 * k
        arm += [(2 * k, top), (right, top), (right, bottom), (bottom, bottom)]
    return arm


def spiral_windings(turns: int) -> int:
    """Semicircles per arm of a running-spiral S (``turns + 1/2`` windings); odd, so both arms end on the axis."""
    return 2 * turns + 1


def band_pitch(style: Style, turns: int) -> int:
    """Units from rule to rule of a ``spiral`` band, else the key size (band pitch / grid cell side)."""
    return 2 * spiral_windings(turns) + 1 if style == "spiral" else key_size(turns)


def _arc(cx: float, cy: float, r: float, start: float, stop: float) -> list[XY]:
    """Polyline on the circle ``(cx, cy, r)`` from angle ``start`` to ``stop`` (radians), both ends included."""
    n = max(4, math.ceil(abs(stop - start) * r / ARC_STEP))
    angles = (start + (stop - start) * i / n for i in range(n + 1))
    return [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angles]


def double_spiral(turns: int) -> list[XY]:
    """S-shaped double spiral centred at the origin, y up: from ``(-k, 0)`` through the centre to ``(k, 0)``.

    Arm ``i = 1..k`` (``k = spiral_windings``) is a semicircle of radius ``i - 1/2`` about ``(1/2, 0)`` (odd ``i``,
    upper half) or ``(-1/2, 0)`` (even ``i``, lower half), so consecutive windings of one arm are two units apart;
    the other arm is its half turn, which fills the odd offsets between them. The outer end ``(k, 0)`` heads down.
    """
    arm: list[XY] = [(0.0, 0.0)]
    for i in range(1, spiral_windings(turns) + 1):
        arm += _arc(0.5 if i % 2 else -0.5, 0.0, i - 0.5, (2 - i) * math.pi, (1 - i) * math.pi)[1:]
    return [(-x, -y) for x, y in arm[::-1]] + arm[1:]


def running_spiral(turns: int) -> list[XY]:
    """One period (``2 (2k + 1)`` units) of the running-spiral chain on the axis ``y = 0``, from ``(-k, 0)``.

    A spiral at ``x = 0``, a lower half-unit link to the mirrored spiral at ``x = 2k + 1`` and an upper link to the
    next period; the outer windings of neighbouring spirals and the links stay one unit apart.
    """
    k = spiral_windings(turns)
    s = double_spiral(turns)
    gap = 2 * k + 1
    link_low = _arc(k + 0.5, 0.0, 0.5, math.pi, 2 * math.pi)
    mirrored = [(x + gap, -y) for x, y in s]
    link_high = _arc(gap + k + 0.5, 0.0, 0.5, math.pi, 0.0)
    return s + link_low[1:-1] + mirrored + link_high[1:-1]


def _units(p: MeanderParams) -> tuple[int, int, float, float]:
    """``(nx, ny, ux, uy)``: whole grid units inside the frame and their size; validates the params.

    The size is fitted to the frame edges, except for ``diagonal``, which keeps ``unit_mm``.
    """
    if p.style not in get_args(Style):
        raise ValueError(f"style must be one of {', '.join(get_args(Style))}, got {p.style!r}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is below min feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.unit_mm - p.line_mm < p.min_gap_mm:
        raise ValueError(
            f"unit_mm {p.unit_mm:g} - line_mm {p.line_mm:g} leaves white gaps below min gap {p.min_gap_mm:g} mm;"
            f" use unit_mm >= {p.line_mm + p.min_gap_mm:g}"
        )
    if p.turns < 1:
        raise ValueError(f"turns must be >= 1, got {p.turns}")
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    nx, ny = int((x1 - x0) // p.unit_mm), int((y1 - y0) // p.unit_mm)
    size = band_pitch(p.style, p.turns)
    if min(nx, ny) < size:
        raise ValueError(
            f"inner area {x1 - x0:g} x {y1 - y0:g} mm holds {nx} x {ny} units of {p.unit_mm:g} mm, fewer than the"
            f" {size} x {size} units one {p.style} band of {p.turns} turns needs; use fewer turns or unit_mm <="
            f" {min(x1 - x0, y1 - y0) / size:.3g}"
        )
    if p.style == "diagonal":
        return nx, ny, p.unit_mm, p.unit_mm  # turned bands need no fit to the frame edges
    return nx, ny, (x1 - x0) / nx, (y1 - y0) / ny


def _band_lines(turns: int, nx: int, ny: int) -> list[list[Point]]:
    """Rules and running meanders of the whole-band stack, centred; meanders run past both side frames."""
    pitch, period, height = key_size(turns), 4 * turns, 4 * turns - 1
    bands = ny // pitch
    first = (ny - bands * pitch) // 2
    shift = (nx - height) // 2 % period  # a motif sits in the middle of the band
    motif = meander_motif(turns)
    periods = range(-2, nx // period + 2)
    end_x = shift + periods.stop * period
    lines = [[(-1, first + k * pitch), (nx + 1, first + k * pitch)] for k in range(bands + 1)]
    for k in range(bands):
        base = first + k * pitch + 1
        path = [(shift + m * period + x, base + y) for m in periods for x, y in motif]
        lines.append([*path, (end_x, base)])
    return lines


def _grid_lines(turns: int, nx: int, ny: int) -> list[list[Point]]:
    """Rails and interlocking key pairs covering the inner area, a cell centred; keys are clipped by the frame."""
    size = key_size(turns)
    arm = key_arm(turns)
    sx, sy = (nx - size) // 2 % size, (ny - size) // 2 % size
    rows = range(-1, ny // size + 1)
    lines = [[(-1, sy + j * size), (nx + 1, sy + j * size)] for j in range(rows.start, rows.stop + 1)]
    for j in rows:
        for i in range(-1, nx // size + 1):
            ox, oy = sx + i * size, sy + j * size
            lines.append([(ox + x, oy + y) for x, y in arm])
            lines.append([(ox + size - 1 - x, oy + size - y) for x, y in arm])
    return lines


def _spiral_lines(turns: int, nx: int, ny: int) -> list[list[XY]]:
    """Rules and running-spiral chains of the whole-band stack, centred; chains run past both side frames."""
    k = spiral_windings(turns)
    pitch = band_pitch("spiral", turns)
    period = 2 * pitch
    bands = ny // pitch
    first = (ny - bands * pitch) // 2
    shift = nx // 2 % period  # a spiral sits in the middle of the band
    chain = running_spiral(turns)
    periods = range(-1, nx // period + 2)
    lines: list[list[XY]] = [[(-1, first + j * pitch), (nx + 1, first + j * pitch)] for j in range(bands + 1)]
    for j in range(bands):
        axis = first + j * pitch + k + 0.5
        lines.append([(shift + m * period + x, axis + y) for m in periods for x, y in chain])
    return lines


def _diagonal_lines(p: MeanderParams) -> list[list[XY]]:
    """The ``bands`` frieze over a square covering the inner area, turned by 45 degrees about its centre, in mm."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    n = math.ceil(math.hypot(x1 - x0, y1 - y0) / p.unit_mm) + 2 * key_size(p.turns)
    cx, cy, c = (x0 + x1) / 2, (y0 + y1) / 2, p.unit_mm / math.sqrt(2)
    return [
        [(cx + (x - y) * c, cy + (x + y - n) * c) for x, y in line] for line in _band_lines(p.turns, n, n)
    ]


def _layout(p: MeanderParams) -> list[list[XY]]:
    """Key polylines in mm; validates the params."""
    nx, ny, ux, uy = _units(p)
    if p.style == "diagonal":
        return _diagonal_lines(p)
    unit_lines: Sequence[Sequence[XY]]
    if p.style == "spiral":
        unit_lines = _spiral_lines(p.turns, nx, ny)
    else:
        unit_lines = (_band_lines if p.style == "bands" else _grid_lines)(p.turns, nx, ny)
    x0, y0, _, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return [[(x0 + x * ux, y0 + y * uy) for x, y in line] for line in unit_lines]


def strokes(params: MeanderParams) -> BaseGeometry:
    """Union of the black key strokes, clipped to the inner area."""
    p = params
    lines = [shapely.LineString(line) for line in _layout(p)]
    # turned keys get round corners: sharp 90 degree corners pointing along the pixel grid rasterize too thin
    corner = "round" if p.style == "diagonal" else "mitre"
    buffered = shapely.buffer(lines, p.line_mm / 2, cap_style="square", join_style=corner)
    return shapely.union_all(buffered).intersection(inner_box(p.width_mm, p.height_mm, p.frame_mm))


def generate(params: MeanderParams) -> Pattern:
    """Build the meander pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _, _, ux, uy = _units(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(
        strokes(p), inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    meta: dict[str, object] = {
        "style": p.style,
        "unit_x_mm": round(ux, 4),
        "unit_y_mm": round(uy, 4),
        "line_mm": round(p.line_mm, 4),
        "turns": p.turns,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "meander", meta)
