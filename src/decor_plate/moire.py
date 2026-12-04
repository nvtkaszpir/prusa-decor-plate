"""Moiré: the beat fringes that appear where two fine gratings are overlaid.

Two almost identical line layers laid on top of each other produce broad dark and light bands
(the moiré) far coarser than either grating: where the lines of both layers coincide the gaps stay
open, where they interleave the gaps close up. See I. Amidror's moiré demonstration kit
(https://lspwww.epfl.ch/publications/books/moire/kit1.html), the overview at
https://en.wikipedia.org/wiki/Moir%C3%A9_pattern and the Fresnel zone plate at
https://en.wikipedia.org/wiki/Zone_plate .

The sheet is the UNION of both black layers, so crossing lines form one connected network:

* ``rotated_lines`` - two straight gratings of pitch ``pitch_mm`` turned ``angle_deg`` against each
  other; the beat bands are ``pitch / (2 sin(angle / 2))`` apart;
* ``circles_offset`` - two concentric ring sets whose centres sit one beat length apart, giving the
  hyperbolic fringes of offset circles; every ring is crossed by rings of the other set;
* ``radial_lines`` - a radial (Siemens-star) grating over a straight grating tilted by ``angle_deg``;
  spokes are added level by level outwards so their spacing stays between one and two pitches;
* ``zone_plate`` - black Fresnel zone-plate rings (zone radii ``sqrt(n)``, open centre) over a straight
  grating tilted by ``angle_deg``; the zone period sweeps outwards through the grating pitch;
* ``wave_beat`` - two gratings of identical sine-wave lines whose pitches differ slightly (vernier
  moiré), so the lines drift from coinciding to interleaving and back over one beat length.

Narrow white slivers where lines nearly coincide are removed by ``strokes_to_holes`` (an opening
with the minimum gap) and turn into the solid black fringes. The look is rejected with a
``ValueError`` if the remaining white is too little to show the fringes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

Effect = Literal["rotated_lines", "circles_offset", "radial_lines", "zone_plate", "wave_beat"]

GAP_MARGIN_MM = 0.1
"""Extra white needed between two neighbouring lines of one grating beyond the minimum gap."""

MAX_ANGLE_DEG = 30.0
"""Largest ``angle_deg``: beyond it the beat is no coarser than the gratings themselves."""

MIN_ANGLE_DEG = 1.0
"""Smallest ``angle_deg``: below it the beat length exceeds the sheet."""

MAX_MATERIAL = 0.85
"""Highest material fraction that still shows open fringes between the merged ones."""

RING_QUAD_SEGS = 64
"""Segments per quarter circle of the rings (sub-0.02 mm sagitta on the whole sheet)."""

RADIAL_BASE_SPOKES = 16
"""Spokes reaching the hub of ``radial_lines``; more are inserted outwards as the spacing grows."""

WAVE_PITCHES = 12.0
"""Wavelength of the ``wave_beat`` sine lines in pitches."""

WAVE_AMPLITUDE = 1.0
"""Wave amplitude of ``wave_beat`` as a fraction of the pitch."""

WAVE_STEP_MM = 0.5
"""Sampling step of the wave lines."""

ZONE_PERIOD_GAPS = 1.25
"""Outermost zone-plate half period (black or white band) as a multiple of ``max(line, min gap)``."""


@dataclass(frozen=True)
class MoireParams:
    effect: Effect = "rotated_lines"  # rotated_lines | circles_offset | radial_lines | zone_plate | wave_beat
    pitch_mm: float = 4.0  # line spacing of each grating
    line_mm: float = 1.6  # black line width
    angle_deg: float = 6.0  # moiré strength: grating crossing angle / tilt; sets the beat length
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: MoireParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is below the minimum feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}")
    need = p.line_mm + p.min_gap_mm + GAP_MARGIN_MM
    if p.pitch_mm < need:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves gaps under {p.min_gap_mm:g} mm between {p.line_mm:g} mm lines;"
            f" use pitch_mm >= {need:g} or a thinner line_mm"
        )
    if not MIN_ANGLE_DEG <= p.angle_deg <= MAX_ANGLE_DEG:
        raise ValueError(f"angle_deg {p.angle_deg:g} is out of range; use {MIN_ANGLE_DEG:g}-{MAX_ANGLE_DEG:g}")


def _beat(p: MoireParams) -> float:
    """Moiré band spacing of two gratings of pitch ``pitch_mm`` crossing at ``angle_deg``."""
    return p.pitch_mm / (2 * math.sin(math.radians(p.angle_deg) / 2))


def _grating(cx: float, cy: float, angle_deg: float, pitch: float, reach: float) -> list[LineString]:
    """Straight lines through a ``reach`` disc around the centre, direction ``angle_deg`` from horizontal."""
    a = math.radians(angle_deg)
    dx, dy = math.cos(a), math.sin(a)
    nx, ny = -dy, dx
    n = math.ceil(reach / pitch)
    return [
        LineString([(cx + k * pitch * nx - reach * dx, cy + k * pitch * ny - reach * dy),
                    (cx + k * pitch * nx + reach * dx, cy + k * pitch * ny + reach * dy)])
        for k in range(-n, n + 1)
    ]


def _rings(cx: float, cy: float, radii: list[float], width: float | list[float]) -> list[BaseGeometry]:
    widths = width if isinstance(width, list) else [width] * len(radii)
    out: list[BaseGeometry] = []
    for r, w in zip(radii, widths, strict=True):
        outer = Point(cx, cy).buffer(r + w / 2, quad_segs=RING_QUAD_SEGS)
        out.append(outer if r <= w / 2 else outer.difference(Point(cx, cy).buffer(r - w / 2, quad_segs=RING_QUAD_SEGS)))
    return out


def _lines(lines: list[LineString], width: float) -> list[BaseGeometry]:
    return [g.buffer(width / 2, cap_style="flat") for g in lines]


def _rotated_lines(p: MoireParams, cx: float, cy: float, reach: float) -> list[BaseGeometry]:
    half = p.angle_deg / 2
    lines = _grating(cx, cy, half, p.pitch_mm, reach) + _grating(cx, cy, -half, p.pitch_mm, reach)
    return _lines(lines, p.line_mm)


def _circles_offset(p: MoireParams, cx: float, cy: float, reach: float) -> list[BaseGeometry]:
    d = _beat(p)
    shapes: list[BaseGeometry] = []
    for sx in (-0.5, 0.5):
        ox = cx + sx * d
        # Radii k * pitch (k >= 1): ring r meets a ring of the other set with radius in [d - r, d + r].
        radii = [k * p.pitch_mm for k in range(1, math.ceil((reach + d) / p.pitch_mm) + 1)]
        shapes += _rings(ox, cy, radii, p.line_mm)
    return shapes


def _radial_lines(p: MoireParams, cx: float, cy: float, reach: float) -> list[BaseGeometry]:
    hub = p.pitch_mm * RADIAL_BASE_SPOKES / (2 * math.pi)
    levels = max(0, math.ceil(math.log2(reach / hub)))
    total = RADIAL_BASE_SPOKES * 2**levels
    spokes: list[LineString] = []
    for i in range(total):
        # The 2-adic order of i decides the level at which the spoke starts (spacing reaches one pitch).
        level = levels - ((i & -i).bit_length() - 1) if i else 0
        start = hub * 2**max(level, 0)
        if start >= reach:
            continue
        a = 2 * math.pi * i / total
        spokes.append(LineString([(cx + start * math.cos(a), cy + start * math.sin(a)),
                                  (cx + reach * math.cos(a), cy + reach * math.sin(a))]))
    shapes = _lines(spokes, p.line_mm)
    shapes.append(Point(cx, cy).buffer(hub + p.line_mm / 2, quad_segs=RING_QUAD_SEGS))
    return shapes + _lines(_grating(cx, cy, 90 + p.angle_deg, p.pitch_mm, reach), p.line_mm)


def _zone_plate(p: MoireParams, cx: float, cy: float, reach: float, corner: float) -> list[BaseGeometry]:
    # Zone radii r_n = sqrt(n * lam); the half period near r is lam / (2 r). Pick lam so the outermost
    # band in the sheet (at the farthest corner) is still wide enough for black and white alike.
    band = ZONE_PERIOD_GAPS * max(p.line_mm, p.min_gap_mm + GAP_MARGIN_MM)
    lam = 2 * band * corner
    n_max = math.ceil(reach**2 / lam) + 1
    radii, widths = [], []
    for n in range(1, n_max, 2):  # black zones [r_n, r_{n+1}] for odd n; the central disc stays open
        r0, r1 = math.sqrt(n * lam), math.sqrt((n + 1) * lam)
        radii.append((r0 + r1) / 2)
        widths.append(r1 - r0)
    shapes = _rings(cx, cy, radii, widths)
    return shapes + _lines(_grating(cx, cy, p.angle_deg, p.pitch_mm, reach), p.line_mm)


def _wave(x0: float, x1: float, y: float, amplitude: float, wavelength: float, phase: float) -> LineString:
    xs = np.linspace(x0, x1, max(2, math.ceil((x1 - x0) / WAVE_STEP_MM) + 1))
    ys = y + amplitude * np.sin(2 * math.pi * xs / wavelength + phase)
    return LineString(np.column_stack([xs, ys]))


def _wave_beat(p: MoireParams, cx: float, cy: float, x0: float, y0: float, x1: float, y1: float) -> list[BaseGeometry]:
    # Identical sine waves, the second grating's pitch longer by one pitch per beat length, so the
    # lines drift from coinciding (open bands) to interleaving (merged black bands) every beat.
    beat = _beat(p)
    wavelength = WAVE_PITCHES * p.pitch_mm
    amplitude = WAVE_AMPLITUDE * p.pitch_mm
    phase = -2 * math.pi * cx / wavelength
    lines: list[LineString] = []
    for pitch in (p.pitch_mm, p.pitch_mm * beat / (beat - p.pitch_mm)):
        n = math.ceil((y1 - y0) / 2 / pitch) + 2
        lines += [_wave(x0 - 1, x1 + 1, cy + k * pitch, amplitude, wavelength, phase) for k in range(-n, n + 1)]
    return _lines(lines, p.line_mm)


def _holes(p: MoireParams) -> list[ShapelyPolygon]:
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    cx, cy = p.width_mm / 2, p.height_mm / 2
    corner = math.hypot(x1 - x0, y1 - y0) / 2
    reach = corner + p.pitch_mm
    if p.effect == "rotated_lines":
        shapes = _rotated_lines(p, cx, cy, reach)
    elif p.effect == "circles_offset":
        shapes = _circles_offset(p, cx, cy, reach)
    elif p.effect == "radial_lines":
        shapes = _radial_lines(p, cx, cy, reach)
    elif p.effect == "zone_plate":
        shapes = _zone_plate(p, cx, cy, reach, corner)
    else:
        shapes = _wave_beat(p, cx, cy, x0, y0, x1, y1)
    strokes = shapely.union_all(shapes).intersection(inner)
    radius = fillet_radius(p.min_gap_mm / 2, p.min_gap_mm)
    return [ShapelyPolygon(h) for h in strokes_to_holes(strokes, inner, radius_mm=radius, min_feature_mm=p.min_feature_mm)]


def generate(params: MoireParams) -> Pattern:
    """Overlay the two gratings of ``params.effect``; raises ``ValueError`` if the rules or the look fail."""
    p = params
    _validate(p)
    holes = _holes(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    material = 1 - sum(h.area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= min(high, MAX_MATERIAL):
        raise ValueError(
            f"effect {p.effect!r} with pitch_mm {p.pitch_mm:g} and line_mm {p.line_mm:g} leaves {material:.0%} material"
            f" (allowed {low:.0%}-{min(high, MAX_MATERIAL):.0%}), so the fringes vanish; use a larger pitch_mm or a thinner line_mm"
        )
    meta: dict[str, object] = {
        "effect": p.effect,
        "pitch_mm": round(p.pitch_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "angle_deg": round(p.angle_deg, 4),
        "width_mm": round(p.width_mm, 4),
        "height_mm": round(p.height_mm, 4),
        "frame_mm": round(p.frame_mm, 4),
        "min_feature_mm": round(p.min_feature_mm, 4),
        "min_gap_mm": round(p.min_gap_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, [tuple(h.exterior.coords)[:-1] for h in holes], "moire", meta)
