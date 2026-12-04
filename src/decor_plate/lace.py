"""Lace: bobbin lace grounds (réseau) drawn as their thread paths on the pricking grid.

In bobbin lace the *ground* is the open mesh that fills the space between the motifs. It is worked
by pairs of threads that meet at the pins of a pricking (a card pierced on a regular grid); the stitch
made at each pin and the geometry of the grid give every ground its characteristic mesh. Here each
ground is modelled as the network of its pairs: threads and twisted pairs become black strokes, the
pinholes and openings of the mesh become white holes (via ``strokes_to_holes``). A twisted pair is two
threads wound round each other; at this scale its two strands merge into one stroke of at least the
minimum feature width, so a doubled (two-pair) section is drawn twice as wide as a single pair.

Grounds (``pin_mm`` is the distance between neighbouring pins along a pair's path):

* ``torchon`` - pins on a 45 degree diamond grid; pairs run diagonally both ways and meet at every
  pin in a half stitch, pin, half stitch, drawn as a solid round node. Openings: square diamonds,
  one per pin.
* ``kat_stitch`` - Kat stitch (Paris ground, *fond chant*): pairs run in three directions (horizontal
  and +-60 degrees) on a triangular pricking, crossing so that no three meet at one point. Openings:
  hexagons each ringed by six triangles (two triangles per hexagon).
* ``rose`` - rose ground: units of four pins (a small square) worked as a closed rose round a central
  opening; pairs leave each corner diagonally to the next unit and cross between units. Openings:
  small square rose centres and hexagons between the units (two hexagons per unit).
* ``honeycomb`` - pairs joined in honeycomb stitches at pairs of side-by-side pins: the joins are
  doubled (two pairs) horizontal sides, the single twisted pairs slanted sides. Openings: flat-topped
  hexagons.
* ``point_ground`` - Bucks point (Lille) twisted net: steep 60 degree pricking, pairs twisted all the
  way, at each pin two pairs twist round each other in a short vertical doubled section. Openings:
  tall narrow lozenges.
* ``mayflower`` - a Bucks point filling: cloth-stitch diamonds (solid, each with its pinhole) set
  in a torchon net, every 2 x 2 block of a 3 x 3 cell repeat. Openings: five net diamonds and one
  pinhole per repeat.

The mesh is a lattice centred on the sheet and clipped by the solid frame, so the pattern repeats
over the whole area; every pair is connected to every other and to the frame, so the black stays one
region.

Sources: Wikipedia, "Bobbin lace ground", https://en.wikipedia.org/wiki/Bobbin_lace_ground ;
Jo Edkins, "Lace grounds", https://www.theedkins.co.uk/jo/lace/ground.htm ; Wikipedia, "Bobbin lace",
https://en.wikipedia.org/wiki/Bobbin_lace ; Wikipedia, "Torchon lace",
https://en.wikipedia.org/wiki/Torchon_lace ; Wikipedia, "Bucks point lace",
https://en.wikipedia.org/wiki/Bucks_point_lace ; Wikipedia, "Trihexagonal tiling" (the Kat stitch
mesh), https://en.wikipedia.org/wiki/Trihexagonal_tiling . Geometry implemented from these
descriptions, no code copied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import shapely
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import QUAD_SEGS, fillet_radius, hole_pattern, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

Ground = Literal["torchon", "kat_stitch", "rose", "honeycomb", "point_ground", "mayflower"]

MIN_PIN_THREADS: dict[str, float] = {
    "torchon": 3.0,
    "kat_stitch": 3.0,
    "rose": 3.0,
    "honeycomb": 3.0,
    "point_ground": 3.5,
    "mayflower": 3.0,
}
"""Smallest ``pin_mm`` as a multiple of ``thread_mm`` per ground (smaller pins close the openings)."""

NODE_THREADS = 1.25
"""Torchon node radius as a multiple of ``thread_mm`` (the half stitch - pin - half stitch blob)."""

KAT_EDGE_PINS = 1.5
"""Kat stitch mesh edge (triangle side) as a multiple of ``pin_mm``."""

ROSE_PITCH_PINS = 2.0
"""Rose ground unit spacing as a multiple of ``pin_mm`` (each unit is a ``pin_mm`` square of four pins)."""

TWIST_PINS = 0.4
"""Length of the twisted section at each point-ground pin as a multiple of ``pin_mm``."""

POINT_ANGLE_DEG = 60.0
"""Slope of the point-ground pairs from horizontal (steep pricking)."""

MAYFLOWER_REPEAT = 3
"""Mayflower repeat in net cells; a 2 x 2 block of each repeat is a cloth-stitch diamond."""

PINHOLE_PINS = 0.2
"""Mayflower pinhole radius as a multiple of ``pin_mm`` (at least the minimum gap)."""


@dataclass(frozen=True)
class LaceParams:
    ground: Ground = "torchon"  # torchon | kat_stitch | rose | honeycomb | point_ground | mayflower
    pin_mm: float = 6.0  # pricking grid spacing (pin to pin along a pair)
    thread_mm: float = 1.6  # drawn width of one pair; doubled sections are twice as wide
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: LaceParams) -> None:
    if p.ground not in MIN_PIN_THREADS:
        raise ValueError(f"unknown ground {p.ground!r}; use one of {', '.join(MIN_PIN_THREADS)}")
    if p.thread_mm < p.min_feature_mm:
        raise ValueError(
            f"thread_mm {p.thread_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use thread_mm >= {p.min_feature_mm:g}"
        )
    need = MIN_PIN_THREADS[p.ground] * p.thread_mm
    if p.pin_mm < need:
        raise ValueError(
            f"pin_mm {p.pin_mm:g} closes the {p.ground} openings between {p.thread_mm:g} mm threads; use pin_mm >= {need:g}"
        )


def _range(reach: float, step: float) -> range:
    n = math.ceil(reach / step) + 1
    return range(-n, n + 1)


def _family(cx: float, cy: float, angle_deg: float, spacing: float, offset: float, reach: float) -> list[LineString]:
    """Parallel lines at ``angle_deg`` spaced ``spacing`` apart (shifted by ``offset`` spacings) round ``c``."""
    dx, dy = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    nx, ny = -dy, dx
    lines = []
    for k in _range(reach, spacing):
        d = (k + offset) * spacing
        px, py = cx + d * nx, cy + d * ny
        lines.append(LineString([(px - reach * dx, py - reach * dy), (px + reach * dx, py + reach * dy)]))
    return lines


def _stroke(lines: list[BaseGeometry], width: float) -> BaseGeometry:
    return shapely.union_all([g.buffer(width / 2, cap_style="flat", join_style="mitre") for g in lines])


def _diamond_xy(cx: float, cy: float, s: float, u1: float, u2: float) -> tuple[float, float]:
    """Point of diamond-net coordinates ``(u1, u2)`` (along the +-45 degree lines, ``s`` apart on the axes)."""
    return cx + (u2 - u1) * s / 2, cy + (u1 + u2) * s / 2


def _torchon(p: LaceParams, cx: float, cy: float, hx: float, hy: float) -> BaseGeometry:
    s = p.pin_mm * math.sqrt(2)
    reach = math.hypot(hx, hy)
    lines = _family(cx, cy, 45, p.pin_mm, 0, reach) + _family(cx, cy, -45, p.pin_mm, 0, reach)
    pins = [_diamond_xy(cx, cy, s, u1, u2) for u1 in _range(reach, s / 2) for u2 in _range(reach, s / 2)]
    nodes = [
        Point(x, y).buffer(NODE_THREADS * p.thread_mm, quad_segs=QUAD_SEGS)
        for x, y in pins
        if abs(x - cx) <= hx and abs(y - cy) <= hy
    ]
    return shapely.union_all([_stroke(lines, p.thread_mm), *nodes])


def _kat_stitch(p: LaceParams, cx: float, cy: float, hx: float, hy: float) -> BaseGeometry:
    # Three families spaced a*sqrt(3); shifting one by half a spacing turns the triangle grid into
    # the trihexagonal mesh with triangle and hexagon sides a. A hexagon is centred on the sheet.
    a = KAT_EDGE_PINS * p.pin_mm
    h = a * math.sqrt(3)
    reach = math.hypot(hx, hy)
    lines = (
        _family(cx, cy, 0, h, 0.5, reach)
        + _family(cx, cy, 60, h, 0.5, reach)
        + _family(cx, cy, 120, h, 0.5, reach)
    )
    return _stroke(lines, p.thread_mm)


def _rose(p: LaceParams, cx: float, cy: float, hx: float, hy: float) -> BaseGeometry:
    pitch = ROSE_PITCH_PINS * p.pin_mm
    u = p.pin_mm / 2
    reach = math.hypot(hx, hy)
    centres = [(cx + i * pitch, cy + j * pitch) for i in _range(hx, pitch) for j in _range(hy, pitch)]
    units = shapely.union_all([shapely.box(x - u, y - u, x + u, y + u) for x, y in centres])
    spacing = pitch / math.sqrt(2)
    diagonals = shapely.union_all(_family(cx, cy, 45, spacing, 0, reach) + _family(cx, cy, -45, spacing, 0, reach))
    pairs = diagonals.difference(units)
    rings = units.boundary
    return shapely.union_all(
        [
            pairs.buffer(p.thread_mm / 2, cap_style="flat", join_style="mitre"),
            rings.buffer(p.thread_mm / 2, cap_style="square", join_style="mitre"),
        ]
    )


def _honeycomb(p: LaceParams, cx: float, cy: float, hx: float, hy: float) -> BaseGeometry:
    s = p.pin_mm
    dx, dy = 1.5 * s, s * math.sqrt(3)
    joins, pairs = [], []
    for i in _range(hx, dx):
        for j in _range(hy, dy):
            x, y = cx + i * dx, cy + (j + (i % 2) / 2) * dy
            v = [(x + s * math.cos(math.radians(60 * k)), y + s * math.sin(math.radians(60 * k))) for k in range(6)]
            joins.extend(LineString([v[k], v[k + 1]]) for k in (1, 4))  # horizontal top and bottom
            pairs.extend(LineString([v[k], v[(k + 1) % 6]]) for k in (0, 2, 3, 5))
    return shapely.union_all(
        [
            shapely.union_all(pairs).buffer(p.thread_mm / 2, cap_style="round", join_style="mitre"),
            shapely.union_all(joins).buffer(p.thread_mm, cap_style="flat", join_style="mitre"),
        ]
    )


def _point_ground(p: LaceParams, cx: float, cy: float, hx: float, hy: float) -> BaseGeometry:
    w = p.pin_mm * math.cos(math.radians(POINT_ANGLE_DEG))
    twist = TWIST_PINS * p.pin_mm
    rise = p.pin_mm * math.sin(math.radians(POINT_ANGLE_DEG))
    height = rise + twist
    bars, pairs = [], []
    for i in _range(hx, w):
        for j in _range(hy, height):
            if (i + j) % 2:
                continue
            x, y = cx + i * w, cy + j * height
            bars.append(LineString([(x, y - twist / 2), (x, y + twist / 2)]))
            pairs.append(LineString([(x, y + twist / 2), (x + w, y + twist / 2 + rise)]))
            pairs.append(LineString([(x, y + twist / 2), (x - w, y + twist / 2 + rise)]))
    return shapely.union_all(
        [
            shapely.union_all(pairs).buffer(p.thread_mm / 2, cap_style="round", join_style="mitre"),
            shapely.union_all(bars).buffer(p.thread_mm, cap_style="round", join_style="mitre"),
        ]
    )


def _mayflower(p: LaceParams, cx: float, cy: float, hx: float, hy: float) -> BaseGeometry:
    s = p.pin_mm * math.sqrt(2)
    reach = math.hypot(hx, hy)
    net = _stroke(_family(cx, cy, 45, p.pin_mm, 0, reach) + _family(cx, cy, -45, p.pin_mm, 0, reach), p.thread_mm)
    pinhole = max(PINHOLE_PINS * p.pin_mm, 0.6 * p.min_gap_mm + 0.3)
    blocks, holes = [], []
    period = MAYFLOWER_REPEAT
    for m in _range(reach, period * s / 2):
        for n in _range(reach, period * s / 2):
            u1, u2 = period * m, period * n
            x, y = _diamond_xy(cx, cy, s, u1, u2)
            if abs(x - cx) > hx + s or abs(y - cy) > hy + s:
                continue
            corners = [(u1 - 1, u2 - 1), (u1 + 1, u2 - 1), (u1 + 1, u2 + 1), (u1 - 1, u2 + 1)]
            blocks.append(ShapelyPolygon([_diamond_xy(cx, cy, s, a, b) for a, b in corners]))
            holes.append(Point(x, y).buffer(pinhole, quad_segs=QUAD_SEGS))
    cloth = shapely.union_all(blocks).buffer(p.thread_mm / 2, join_style="mitre")
    return shapely.union_all([net, cloth]).difference(shapely.union_all(holes))


BUILDERS = {
    "torchon": _torchon,
    "kat_stitch": _kat_stitch,
    "rose": _rose,
    "honeycomb": _honeycomb,
    "point_ground": _point_ground,
    "mayflower": _mayflower,
}


def _holes(p: LaceParams) -> list[ShapelyPolygon]:
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    cx, cy = p.width_mm / 2, p.height_mm / 2
    margin = 3 * p.pin_mm
    hx, hy = (x1 - x0) / 2 + margin, (y1 - y0) / 2 + margin
    window = shapely.box(cx - hx, cy - hy, cx + hx, cy + hy)
    threads = BUILDERS[p.ground](p, cx, cy, hx, hy).intersection(window)
    radius = fillet_radius(p.min_gap_mm / 2, p.min_gap_mm)
    holes = strokes_to_holes(threads.intersection(inner), inner, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    return [ShapelyPolygon(h) for h in holes]


def generate(params: LaceParams) -> Pattern:
    """Draw the bobbin lace ``params.ground``; raises ``ValueError`` if the rules cannot be met."""
    p = params
    _validate(p)
    holes = _holes(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    material = 1 - sum(h.area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not holes or not low <= material <= high:
        raise ValueError(
            f"ground {p.ground!r} with pin_mm {p.pin_mm:g} and thread_mm {p.thread_mm:g} leaves {material:.0%} material"
            f" (allowed {low:.0%}-{high:.0%}); use a pin_mm between {MIN_PIN_THREADS[p.ground] * p.thread_mm:g}"
            f" and about {12 * p.thread_mm:g}"
        )
    meta: dict[str, object] = {
        "ground": p.ground,
        "pin_mm": round(p.pin_mm, 4),
        "thread_mm": round(p.thread_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(
        p.width_mm, p.height_mm, p.frame_mm, [tuple(h.exterior.coords)[:-1] for h in holes], "lace", meta
    )
