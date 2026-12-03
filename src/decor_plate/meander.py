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

Why the contest rules hold:

* feature and gap width: strokes are ``line_mm`` >= min feature wide; parallel lines that do not
  meet are >= one unit apart, so white gaps are >= ``unit - line`` >= min gap; the white regions are
  then opened with a disk of radius >= ``min_gap / 2`` (see ``decor_plate.geometry``);
* connectivity: band lines and rails cross both side frames and every key starts on a rail; strokes
  clipped at the frame keep every clipped piece on the frame, so all material is one region.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import shapely
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Style = Literal["bands", "grid"]
Point = tuple[int, int]


@dataclass(frozen=True)
class MeanderParams:
    style: Style = "bands"  # bands: horizontal meander bands stacked; grid: interlocking key spirals filling the plane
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


def _units(p: MeanderParams) -> tuple[int, int, float, float]:
    """``(nx, ny, ux, uy)``: whole grid units inside the frame and their fitted size; validates the params."""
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
    size = key_size(p.turns)
    if min(nx, ny) < size:
        raise ValueError(
            f"inner area {x1 - x0:g} x {y1 - y0:g} mm holds {nx} x {ny} units of {p.unit_mm:g} mm, fewer than the"
            f" {size} x {size} units one key of {p.turns} turns needs; use fewer turns or unit_mm <="
            f" {min(x1 - x0, y1 - y0) / size:.3g}"
        )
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


def strokes(params: MeanderParams) -> BaseGeometry:
    """Union of the black key strokes, clipped to the inner area."""
    p = params
    nx, ny, ux, uy = _units(p)
    unit_lines = (_band_lines if p.style == "bands" else _grid_lines)(p.turns, nx, ny)
    x0, y0, _, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    lines = [shapely.LineString([(x0 + x * ux, y0 + y * uy) for x, y in line]) for line in unit_lines]
    buffered = shapely.buffer(lines, p.line_mm / 2, cap_style="square", join_style="mitre")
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
