"""Art Nouveau / Jugendstil ornaments: whiplash vines, peacock feathers, stem grids, lily ogees and squares.

Every motif is a network of black lines ``line_mm`` wide drawn on a lattice of tiles ``unit_mm`` wide,
centred on the sheet; the white regions between the lines become the holes (``geometry.strokes_to_holes``).
The motifs use only the generic vocabulary of the style - "long, sinuous, organic lines", the
"whiplash" curve, stylised plants and flowers, peacock feathers, and the later geometric, grid-based
Glasgow and Vienna Secession manner (https://en.wikipedia.org/wiki/Art_Nouveau;
https://en.wikipedia.org/wiki/Whiplash_(design)); none replicates a particular designer's work:

* ``whiplash``: parallel wavy vines ``unit`` apart (period ``WAVE_PERIOD * unit``); from every outward
  bend of a vine a tendril whips in an S-curve (a cubic Bezier) into the gap and ends in a free spiral
  curl, tendrils alternating right and left so the curls of neighbouring vines interleave;
* ``peacock``: overlapping feathers in offset rows like scales (circles of radius ``unit / 2``, each row
  in front of the one above). Every visible feather carries a central spine from its pivot at the
  bottom cusp, pairs of barbs, and an oval white eye ringed by a black outline with a solid black pupil
  on the spine;
* ``glasgow_grid``: columns ``unit`` apart of tall double-line stems, each crowned every
  ``GLASGOW_PERIOD * unit`` by a small 3 x 3 grid of squares; between the columns, staggered by half a
  period, hang tall pointed-oval leaves tied to both stems by a horizontal bar;
* ``lily_lattice``: an ogee lattice of two mirrored families of sine curves (columns ``unit`` apart,
  period ``OGEE_PERIOD * unit``), each ogee cell holding a stylised lily/tulip: a three-pointed cup on
  a stem rising from the cell's bottom point, with two curved leaves;
* ``secession_squares``: a square grid of pitch ``unit``; every cell holds a concentric square and a
  central 3 x 3 grid of small squares whose inner lines run on to the cell edges, the cells alternately
  blackening the four corner squares or the centre square (checkerboard).

Why the contest rules hold: every white region lies between black lines ``line_mm`` (>= min feature)
wide, buffered with round caps and joins so curls, tips and corners leave no thin black spikes, and
``strokes_to_holes`` opens each region with a disk of radius >= ``min_gap / 2`` (dropping slivers such
as the tangent points of the ogees or the barb roots) and keeps the pieces one region splits into
``min_feature`` apart. Every closed outline is tied to the rest of the network (eye rings by the spine,
leaves by their bar, tulip cups by their stem), and the holes are disjoint and simply connected inside
the solid inner rectangle, so the material is one region with the frame. ``generate`` raises if the
narrowest designed white band of the motif cannot hold the minimum gap.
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

from decor_plate.geometry import (
    QUAD_SEGS,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    strokes_to_holes,
)
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

Motif = Literal["whiplash", "peacock", "glasgow_grid", "lily_lattice", "secession_squares"]

CURVE_POINTS = 48
"""Samples per Bezier curve, spiral or ellipse quarter."""

BAND_MARGIN_MM = 0.1
"""Extra white width the narrowest designed band needs beyond the minimum gap."""

WAVE_PERIOD = 1.5
"""Vertical period of the whiplash vines as a fraction of the unit (vine spacing)."""

WAVE_AMPLITUDE = 0.12
"""Sideways swing of a whiplash vine as a fraction of the unit."""

CURL_RADIUS = 0.15
"""Outer radius of a whiplash curl as a fraction of the unit."""

CURL_SWEEP = 1.5 * math.pi
"""Angle a whiplash curl turns through while its radius shrinks to ``CURL_END`` of the outer radius."""

CURL_END = 0.3
"""Inner end radius of a whiplash curl as a fraction of its outer radius."""

EYE_RX = 0.32
"""Horizontal semi-axis of a peacock eye as a fraction of the feather radius."""

EYE_RY = 0.38
"""Vertical semi-axis of a peacock eye as a fraction of the feather radius."""

EYE_Y = -0.3
"""Eye centre below (positive) or above (negative) the feather circle's centre, as a fraction of its radius."""

PUPIL = 0.35
"""Semi-axes of the solid black pupil as a fraction of the eye's."""

BARBS = (0.75, 0.45)
"""Barb roots on the spine below the circle centre, as fractions of the feather radius."""

BARB_ANGLE_DEG = 50.0
"""Angle of the barbs from the spine."""

GLASGOW_PERIOD = 2.0
"""Vertical spacing of the grids on a stem as a fraction of the unit."""

STEM_GAP = 0.12
"""Distance between the two lines of a stem, as a fraction of the unit; also the small grid's pitch."""

LEAF_HALF_WIDTH = 0.17
"""Half width of a pointed-oval leaf as a fraction of the unit."""

LEAF_HALF_HEIGHT = 0.5
"""Half height of a pointed-oval leaf as a fraction of the unit."""

OGEE_PERIOD = 2.4
"""Vertical period of the lily ogee curves as a fraction of the unit (column spacing)."""

LILY_CUP = 0.18
"""Half width of a lily cup as a fraction of the unit."""

SQUARE_PITCH = 0.11
"""Pitch of the small secession squares as a fraction of the unit."""

SQUARE_RING = 0.33
"""Half side of the concentric secession square as a fraction of the unit."""


@dataclass(frozen=True)
class ArtnouveauParams:
    motif: Motif = "whiplash"  # whiplash | peacock | glasgow_grid | lily_lattice | secession_squares
    unit_mm: float = 36.0  # lattice size: vine / stem / ogee column spacing, feather diameter, square cell
    line_mm: float = 1.8  # width of the black lines
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _bands(motif: Motif) -> tuple[tuple[float, float], ...]:
    """Narrow designed white bands as ``(unit fraction, line count)``: the band is ``fraction * unit - count * line``."""
    match motif:
        case "whiplash":
            return ((CURL_RADIUS * (1 - CURL_END), 1.0),)
        case "peacock":
            return ((EYE_RX * (1 - PUPIL) / 2, 1.0),)
        case "glasgow_grid":
            return ((STEM_GAP, 1.0),)
        case "lily_lattice":
            return ((LILY_CUP, 1.0),)
        case "secession_squares":
            return ((SQUARE_PITCH, 1.0),)


def _validate(p: ArtnouveauParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    need = 2 * fillet_radius(0.0, p.min_gap_mm) + BAND_MARGIN_MM
    required = max((need + count * p.line_mm) / fraction for fraction, count in _bands(p.motif))
    if p.unit_mm < required:
        raise ValueError(
            f"unit_mm {p.unit_mm:g} is too small for motif {p.motif!r} with {p.line_mm:g} mm lines: its narrowest"
            f" white band would be under min_gap {p.min_gap_mm:g} mm; use unit_mm >= {math.ceil(required * 10) / 10:g}"
        )


def _steps(centre: float, pitch: float, lo: float, hi: float) -> range:
    """Lattice indices ``k`` whose positions ``centre + k * pitch`` cover ``[lo, hi]`` with one spare on each side."""
    return range(math.floor((lo - centre) / pitch) - 1, math.ceil((hi - centre) / pitch) + 2)


def _bezier(*ctrl: tuple[float, float]) -> np.ndarray:
    """Points on the cubic Bezier curve with the four control points ``ctrl``."""
    t = np.linspace(0.0, 1.0, CURVE_POINTS)[:, None]
    p0, p1, p2, p3 = (np.array(c) for c in ctrl)
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3


def _ellipse(cx: float, cy: float, rx: float, ry: float) -> ShapelyPolygon:
    a = np.linspace(0.0, 2 * math.pi, 4 * CURVE_POINTS, endpoint=False)
    return ShapelyPolygon(np.column_stack((cx + rx * np.cos(a), cy + ry * np.sin(a))))


def _whiplash(p: ArtnouveauParams, x0: float, y0: float, x1: float, y1: float) -> list[BaseGeometry]:
    u, h, a, r = p.unit_mm, WAVE_PERIOD * p.unit_mm, WAVE_AMPLITUDE * p.unit_mm, CURL_RADIUS * p.unit_mm
    cx, cy = p.width_mm / 2, p.height_mm / 2
    ys = np.linspace(y0 - h, y1 + h, max(2, math.ceil((y1 - y0 + 2 * h) / h * CURVE_POINTS)))
    theta = np.linspace(0.0, CURL_SWEEP, CURVE_POINTS)
    radius = r * (1 - (1 - CURL_END) * theta / CURL_SWEEP)
    lines: list[BaseGeometry] = []
    for i in _steps(cx, u, x0, x1):
        xv = cx + u * i
        lines.append(LineString(np.column_stack((xv + a * np.sin(2 * math.pi * (ys - cy) / h), ys))))
        for k in _steps(cy, h, y0, y1):
            for d, phase in ((1.0, 0.25), (-1.0, 0.75)):
                # Tendril from the vine's outward bend (direction d) into the gap, ending in a curl.
                sx, sy = xv + d * a, cy + h * (k + phase)
                ccx, ccy = xv + d * 0.5 * u, sy - 0.25 * u
                ex, ey = ccx + d * r, ccy
                whip = _bezier((sx, sy), (sx + d * 0.35 * u, sy + 0.1 * u), (ex, ey + 0.3 * u), (ex, ey))
                curl = np.column_stack((ccx + d * radius * np.cos(theta), ccy - radius * np.sin(theta)))
                lines.append(LineString(np.vstack((whip, curl[1:]))))
    return lines


def _peacock(p: ArtnouveauParams, x0: float, y0: float, x1: float, y1: float) -> list[BaseGeometry]:
    r = p.unit_mm / 2
    cx, cy = p.width_mm / 2, p.height_mm / 2
    barb = math.radians(BARB_ANGLE_DEG)
    lines: list[BaseGeometry] = []
    for j in _steps(cy, r, y0, y1):
        shift = r if j % 2 else 0.0
        for i in _steps(cx + shift, 2 * r, x0, x1):
            x, y = cx + shift + 2 * r * i, cy + r * j
            disk = Point(x, y).buffer(r, quad_segs=CURVE_POINTS)
            front = [Point(x + dx, y + dy).buffer(r, quad_segs=CURVE_POINTS) for dx, dy in ((-r, r), (r, r), (0, 2 * r))]
            cell = disk.difference(shapely.union_all(front))
            lines.append(cell.boundary)
            ey = y + EYE_Y * r
            eye = _ellipse(x, ey, EYE_RX * r, EYE_RY * r)
            lines.append(eye.exterior)
            lines.append(_ellipse(x, ey, PUPIL * EYE_RX * r, PUPIL * EYE_RY * r))
            lines.append(LineString([(x, y + r), (x, ey)]))
            for root in BARBS:
                for side in (-1, 1):
                    ray = LineString([(x, y + root * r), (x + side * 2 * r * math.sin(barb), y + root * r - 2 * r * math.cos(barb))])
                    lines.append(ray.intersection(cell).difference(eye))
    return lines


def _pointed_oval(x: float, y: float, half_w: float, half_h: float) -> ShapelyPolygon:
    """Vesica-like leaf: two circular arcs through ``(x, y -+ half_h)`` bulging ``half_w`` sideways."""
    rad = (half_h**2 + half_w**2) / (2 * half_w)
    span = math.asin(half_h / rad)
    a = np.linspace(-span, span, 2 * CURVE_POINTS)
    right = np.column_stack((x + half_w - rad + rad * np.cos(a), y + rad * np.sin(a)))
    left = np.column_stack((2 * x - right[:, 0], right[:, 1]))[::-1]
    return ShapelyPolygon(np.vstack((right, left)))


def _glasgow_grid(p: ArtnouveauParams, x0: float, y0: float, x1: float, y1: float) -> list[BaseGeometry]:
    u, h, g = p.unit_mm, GLASGOW_PERIOD * p.unit_mm, STEM_GAP * p.unit_mm
    cx, cy = p.width_mm / 2, p.height_mm / 2
    lines: list[BaseGeometry] = []
    for i in _steps(cx, u, x0, x1):
        x = cx + u * i
        for s in (-1, 1):
            lines.append(LineString([(x + s * g / 2, y0 - h), (x + s * g / 2, y1 + h)]))
        for k in _steps(cy, h, y0, y1):
            y = cy + h * k
            for m in range(4):
                off = (m - 1.5) * g
                lines.append(LineString([(x + off, y - 1.5 * g), (x + off, y + 1.5 * g)]))
                lines.append(LineString([(x - 1.5 * g, y + off), (x + 1.5 * g, y + off)]))
            ly, lx = y + h / 2, x + u / 2
            lines.append(_pointed_oval(lx, ly, LEAF_HALF_WIDTH * u, LEAF_HALF_HEIGHT * u).exterior)
            lines.append(LineString([(x + g / 2, ly), (x + u - g / 2, ly)]))
    return lines


def _tulip(x: float, ym: float, w: float) -> ShapelyPolygon:
    """Lily cup ``2 * w`` wide: a rounded bowl below ``ym`` and three pointed petals above it."""
    a = np.linspace(0.0, math.pi, CURVE_POINTS)
    bowl = np.column_stack((x + w * np.cos(a), ym + 0.9 * w * np.sin(a)))
    top = [(x - 1.1 * w, ym - 0.9 * w), (x - 0.4 * w, ym - 0.35 * w), (x, ym - 1.15 * w), (x + 0.4 * w, ym - 0.35 * w), (x + 1.1 * w, ym - 0.9 * w)]
    return ShapelyPolygon(np.vstack((bowl, top)))


def _lily_lattice(p: ArtnouveauParams, x0: float, y0: float, x1: float, y1: float) -> list[BaseGeometry]:
    u, h, w = p.unit_mm, OGEE_PERIOD * p.unit_mm, LILY_CUP * p.unit_mm
    cx, cy = p.width_mm / 2, p.height_mm / 2
    ys = np.linspace(y0 - h, y1 + h, max(2, math.ceil((y1 - y0 + 2 * h) / h * 2 * CURVE_POINTS)))
    wave = 0.5 * u * np.sin(2 * math.pi * (ys - cy) / h)
    lines: list[BaseGeometry] = []
    for i in _steps(cx, u, x0, x1):
        x = cx + u * i
        lines.append(LineString(np.column_stack((x + wave, ys))))
        lines.append(LineString(np.column_stack((x - wave, ys))))
        for k in _steps(cy, h / 2, y0, y1):
            # Cells are centred on the curves' widest swing, a quarter period from each crossing.
            y = cy + h / 2 * k + h / 4
            ym = y - 0.05 * u
            lines.append(_tulip(x, ym, w).exterior)
            lines.append(LineString([(x, y + h / 4), (x, ym + 0.9 * w)]))
            for s in (-1, 1):
                lines.append(LineString(_bezier((x, y + 0.45 * u), (x + s * 0.12 * u, y + 0.45 * u), (x + s * 0.24 * u, y + 0.35 * u), (x + s * 0.26 * u, y + 0.2 * u))))
    return lines


def _secession_squares(p: ArtnouveauParams, x0: float, y0: float, x1: float, y1: float) -> list[BaseGeometry]:
    u, q, ring = p.unit_mm, SQUARE_PITCH * p.unit_mm, SQUARE_RING * p.unit_mm
    cx, cy = p.width_mm / 2, p.height_mm / 2
    lines: list[BaseGeometry] = []
    for i in _steps(cx, u, x0, x1):
        lines.append(LineString([(cx + u * (i + 0.5), y0 - u), (cx + u * (i + 0.5), y1 + u)]))
    for j in _steps(cy, u, y0, y1):
        lines.append(LineString([(x0 - u, cy + u * (j + 0.5)), (x1 + u, cy + u * (j + 0.5))]))
    for i in _steps(cx, u, x0, x1):
        for j in _steps(cy, u, y0, y1):
            x, y = cx + u * i, cy + u * j
            lines.append(shapely.box(x - ring, y - ring, x + ring, y + ring).exterior)
            for m in range(4):
                off = (m - 1.5) * q
                reach = u / 2 if m in (1, 2) else 1.5 * q
                lines.append(LineString([(x + off, y - reach), (x + off, y + reach)]))
                lines.append(LineString([(x - reach, y + off), (x + reach, y + off)]))
            if (i + j) % 2:
                lines.extend(shapely.box(x + sx * q, y + sy * q, x + sx * 1.5 * q, y + sy * 1.5 * q) for sx in (-1, 1) for sy in (-1, 1))
            else:
                lines.append(shapely.box(x - q / 2, y - q / 2, x + q / 2, y + q / 2))
    return lines


_MOTIFS = {
    "whiplash": _whiplash,
    "peacock": _peacock,
    "glasgow_grid": _glasgow_grid,
    "lily_lattice": _lily_lattice,
    "secession_squares": _secession_squares,
}


def generate(params: ArtnouveauParams) -> Pattern:
    """Build the Art Nouveau pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    lines = _MOTIFS[p.motif](p, *inner_bounds(p.width_mm, p.height_mm, p.frame_mm))
    strokes = shapely.union_all(shapely.buffer(np.array(lines, dtype=object), p.line_mm / 2, quad_segs=QUAD_SEGS))
    holes = strokes_to_holes(strokes, inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    meta: dict[str, object] = {
        "motif": p.motif,
        "unit_mm": round(p.unit_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "artnouveau", meta)
