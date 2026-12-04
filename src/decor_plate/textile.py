"""Classic textile prints as stencils: houndstooth, argyle, chevron, gingham, tartan and pinstripe.

Every variant is a set of hole-source cells that never overlap; ``cells_to_holes`` insets each cell by
half of ``line_mm`` (so different cells stay ``line_mm`` apart) and opens it with a disk of radius
>= ``min_gap / 2``. A final per-hole closing with radius >= ``min_feature / 2`` rounds the hole's
reflex corners, i.e. the sharp black tips that houndstooth teeth, chevron bends and argyle overcheck
crossings would otherwise leave. Each hole is simply connected and the holes are disjoint, so the
material stays one region together with the frame.

* ``houndstooth``: the straight-lined "limit" pied-de-poule of Feijs, white where
  ``(x - y) mod 2 < 1 ? x mod 4 < 2 : y mod 4 < 2`` (2/2 twill of 4-and-4 coloured warp and weft as
  the thread count grows), see https://archive.bridgesmathart.org/2012/bridges2012-299.pdf and
  https://www.magnificent-tessellation.com/houndstooth. The white pieds (four-pointed broken checks,
  one per ``2 * unit`` repeat) touch their neighbours only at points and become the holes.
  ``unit_mm`` is the check size.
* ``argyle``: lozenges in a diagonal checkerboard with the thin intercrossing overcheck lines through
  every diamond centre, parallel to the diamond sides (https://en.wikipedia.org/wiki/Argyle_(pattern),
  https://tkga.org/article/argyle-for-socks-by-catherine-berry). White diamonds are quartered by the
  black overcheck; black diamonds carry it as a white cross that stops ``line_mm`` short of their sides.
  Diamonds are ``2 * unit`` wide and ``3 * unit`` tall.
* ``chevron``: zig-zag stripes of equal black and white width at 45 degrees
  (https://www.thespruce.com/guide-to-common-fabric-patterns-and-types-3862921); white bands run from the
  left to the right frame, ``unit`` is the stripe repeat and the bend amplitude.
* ``gingham``: a balanced plain-weave check of equal stripes (https://en.wikipedia.org/wiki/Gingham,
  https://cameo.mfa.org/wiki/Gingham) in its three woven tones: white squares where two light stripes
  cross, a half-tone grid of white dots where a light stripe crosses a dark one, solid black elsewhere.
  ``unit`` is the check size.
* ``tartan``: a symmetrical (reflective) sett, a thread count of alternating dark and light stripes
  mirrored at both pivots and used for warp and weft alike
  (https://www.tartanregister.gov.uk/threadcount, https://en.wikipedia.org/wiki/Tartan); ``seed``
  draws the stripe widths. Light-light crossings are white rectangles; a light stripe crossing a
  dark one shows as a dashed band of thin white strips along the light stripe, bridged at every
  crossing.
* ``pinstripe``: thin white vertical pinstripes (https://en.wikipedia.org/wiki/Pinstripe), ``unit / 2``
  apart, broken by ``line_mm`` bridges every ``4 * unit`` at staggered (golden-ratio) heights.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
from shapely import affinity, box
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import QUAD_SEGS, cells_to_holes, coords, fillet_radius, hole_pattern, inner_box
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

TextilePattern = Literal["houndstooth", "argyle", "chevron", "gingham", "tartan", "pinstripe"]

HOLE_MARGIN_MM = 0.1
"""Extra width beyond the opening diameter so the narrowest intended hole survives the opening."""

PIED = ((-1, 0), (0, 1), (0, 2), (2, 4), (2, 3), (1, 2), (2, 2), (2, 1), (3, 2), (4, 2), (2, 0), (1, 0), (0, -1), (0, 0))
"""White limit pied in Feijs' units (check 2, repeat 4); its square body is ``[0, 2] x [0, 2]``."""

PIED_REPEAT = 4
PIED_CHECK = 2

PIED_TOOTH = 1 / math.sqrt(2)
"""Width of the pied's slanted teeth, in pied units."""

ARGYLE_WIDTH = 2.0
ARGYLE_HEIGHT = 3.0
"""Argyle diamond size in units."""

ARGYLE_QUARTER_INRADIUS = (ARGYLE_WIDTH / 4) * (ARGYLE_HEIGHT / 4) / math.hypot(ARGYLE_WIDTH / 4, ARGYLE_HEIGHT / 4)
"""Inradius of an argyle quarter diamond, in units."""

CHEVRON_STRIPE = 0.5 / math.sqrt(2)
"""Perpendicular width of each chevron stripe (half the repeat, at 45 degrees), in units."""

GINGHAM_DOTS = 3
"""Half-tone dots per gingham check side (fewer if they would not fit)."""

TARTAN_DARK = (0.25, 0.5, 1.0, 1.5)
TARTAN_LIGHT = (0.25, 0.5, 1.0)
"""Stripe widths a tartan sett draws from, in units."""

TARTAN_GROUND = (1.0, 1.5)
"""Width of the sett's main light stripe, in units, so every sett has large light crossings."""

TARTAN_HALF_SETT = (2, 3)
"""Light stripes per half sett (pivot to pivot)."""

TARTAN_STRIP = 2.0
"""Pitch of the strips in a dashed tartan band, in line widths."""

PINSTRIPE_PITCH = 0.5
PINSTRIPE_DASH = 4.0
"""Pinstripe spacing and bridge period, in units."""

GOLDEN = (math.sqrt(5) - 1) / 2

CIRCLE_QUAD_SEGS = 16


@dataclass(frozen=True)
class TextileParams:
    pattern: TextilePattern = "houndstooth"  # houndstooth | argyle | chevron | gingham | tartan | pinstripe
    unit_mm: float = 16.0  # check size / repeat scale of the print
    line_mm: float = 1.8  # black line between neighbouring holes (also argyle overcheck and bridges)
    seed: int = 0  # random tartan sett
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _radius(p: TextileParams) -> float:
    return fillet_radius(0.0, p.min_gap_mm)


def _smallest_hole_mm(p: TextileParams) -> float:
    """Narrowest white the opening must keep: one opening diameter plus a margin."""
    return 2 * _radius(p) + HOLE_MARGIN_MM


def _required_unit_mm(p: TextileParams) -> float:
    """Smallest ``unit_mm`` at which the variant's narrowest intended white (and black) survives."""
    hole, line = _smallest_hole_mm(p), p.line_mm
    match p.pattern:
        case "houndstooth":
            return (line + hole) * PIED_CHECK / PIED_TOOTH
        case "argyle":
            return (line + hole) / (2 * ARGYLE_QUARTER_INRADIUS)
        case "chevron":
            return max(hole, line) / CHEVRON_STRIPE
        case "gingham":
            return line + hole
        case "tartan":
            return (line + hole) / min(TARTAN_LIGHT)
        case "pinstripe":
            return (line + _pinstripe_width_mm(p)) / PINSTRIPE_PITCH


def _validate(p: TextileParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    required = _required_unit_mm(p)
    if p.unit_mm < required:
        raise ValueError(
            f"unit_mm {p.unit_mm:g} is too small for {p.pattern!r} with line_mm {p.line_mm:g} and min_gap"
            f" {p.min_gap_mm:g} mm; use unit_mm >= {math.ceil(required * 10) / 10:g}"
        )


def _centre(p: TextileParams) -> tuple[float, float]:
    return p.width_mm / 2, p.height_mm / 2


def _span(centre: float, length: float, pitch: float) -> range:
    """Indices ``k`` whose repeats ``centre + k * pitch`` (+-1 repeat) cover ``[0, length]``."""
    n = math.ceil(length / 2 / pitch) + 1
    return range(-n, n + 1)


def _houndstooth(p: TextileParams) -> Iterator[BaseGeometry]:
    scale = p.unit_mm / PIED_CHECK
    pied = affinity.scale(ShapelyPolygon(PIED), scale, scale, origin=(0, 0))
    cx, cy = _centre(p)
    pitch = PIED_REPEAT * scale
    # the square body of the central pied sits on the sheet centre
    ox, oy = cx - p.unit_mm / 2, cy - p.unit_mm / 2
    for j in _span(cy, p.height_mm, pitch):
        for i in _span(cx, p.width_mm, pitch):
            yield affinity.translate(pied, ox + i * pitch, oy + j * pitch)


def _diamond(x: float, y: float, w: float, h: float) -> ShapelyPolygon:
    return ShapelyPolygon([(x, y - h / 2), (x + w / 2, y), (x, y + h / 2), (x - w / 2, y)])


def _argyle(p: TextileParams) -> Iterator[BaseGeometry]:
    w, h = ARGYLE_WIDTH * p.unit_mm, ARGYLE_HEIGHT * p.unit_mm
    cx, cy = _centre(p)
    # white cross in black diamonds: as wide as the black overcheck, or the narrowest hole that survives
    half_cross = (p.line_mm + max(p.line_mm, _smallest_hole_mm(p))) / 2
    for n in _span(cy, p.height_mm, h / 2):
        for m in _span(cx, p.width_mm, w / 2):
            if (m + n) % 2:
                continue
            x, y = cx + m * w / 2, cy + n * h / 2
            if m % 2 == 0:
                # white diamond quartered by the overcheck: four half-size diamonds
                for dx, dy in ((0, -h / 4), (w / 4, 0), (0, h / 4), (-w / 4, 0)):
                    yield _diamond(x + dx, y + dy, w / 2, h / 2)
            else:
                yield _diamond(x, y, w, h).intersection(_cross(x, y, w, h, half_cross))


def _cross(x: float, y: float, w: float, h: float, half_width: float) -> BaseGeometry:
    """Two strips of ``2 * half_width`` through ``(x, y)`` parallel to the sides of a ``w x h`` diamond."""
    length = math.hypot(w, h)
    strip = box(-length, -half_width, length, half_width)
    angle = math.degrees(math.atan2(h, w))
    return affinity.translate(
        affinity.rotate(strip, angle, origin=(0, 0)).union(affinity.rotate(strip, -angle, origin=(0, 0))), x, y
    )


def _chevron(p: TextileParams) -> Iterator[BaseGeometry]:
    repeat, amplitude = p.unit_mm, p.unit_mm
    cx, cy = _centre(p)
    n_bends = math.ceil(p.width_mm / 2 / amplitude) + 1
    xs = [cx + k * amplitude for k in range(-n_bends, n_bends + 1)]
    wave = [(x, (amplitude / 2 if k % 2 else -amplitude / 2)) for k, x in enumerate(xs)]
    # the white half of each repeat, widened by half a line on both sides to survive the inset
    pad = p.line_mm * math.sqrt(2) / 2
    for k in _span(cy, p.height_mm + 2 * amplitude, repeat):
        top = [(x, cy + k * repeat + dy - pad) for x, dy in wave]
        bottom = [(x, y + repeat / 2 + 2 * pad) for x, y in reversed(top)]
        yield ShapelyPolygon(top + bottom)


def _gingham(p: TextileParams) -> Iterator[BaseGeometry]:
    s = p.unit_mm
    cx, cy = _centre(p)
    dots = min(GINGHAM_DOTS, math.floor(s / (p.line_mm + _smallest_hole_mm(p))))
    pitch = s / dots
    for j in _span(cy, p.height_mm, s):
        for i in _span(cx, p.width_mm, s):
            x, y = cx + (i - 0.5) * s, cy + (j - 0.5) * s
            if i % 2 == 0 and j % 2 == 0:
                yield box(x, y, x + s, y + s)
            elif (i + j) % 2:
                for b in range(dots):
                    for a in range(dots):
                        yield Point(x + (a + 0.5) * pitch, y + (b + 0.5) * pitch).buffer(
                            pitch / 2, quad_segs=CIRCLE_QUAD_SEGS
                        )


def _sett(p: TextileParams) -> list[tuple[bool, float]]:
    """One full symmetrical sett as ``(light, width_mm)`` stripes, dark pivots at both ends of each half."""
    rng = np.random.default_rng(p.seed)
    lights = int(rng.choice(TARTAN_HALF_SETT))
    ground = int(rng.integers(lights))
    half: list[tuple[bool, float]] = []
    for k in range(lights):
        half.append((False, float(rng.choice(TARTAN_DARK))))
        half.append((True, float(rng.choice(TARTAN_GROUND if k == ground else TARTAN_LIGHT))))
    half.append((False, float(rng.choice(TARTAN_DARK))))
    stripes = half + half[-2:0:-1]
    return [(light, width * p.unit_mm) for light, width in stripes]


def _stripes(sett: list[tuple[bool, float]], centre: float, length: float) -> list[tuple[float, float, bool]]:
    """``(start, end, light)`` stripes covering ``[0, length]``, the first pivot centred on ``centre``."""
    repeat = sum(width for _, width in sett)
    start = centre - sett[0][1] / 2
    start -= math.ceil(start / repeat) * repeat
    stripes: list[tuple[float, float, bool]] = []
    while start < length:
        for light, width in sett:
            stripes.append((start, start + width, light))
            start += width
    return stripes


def _strips(a: float, b: float, line_mm: float, hole_mm: float) -> list[tuple[float, float]]:
    """Split ``[a, b]`` into equal strips about ``TARTAN_STRIP`` lines wide, each keeping a hole."""
    width = b - a
    n = max(1, min(round(width / (TARTAN_STRIP * line_mm)), math.floor(width / (line_mm + hole_mm))))
    return [(a + k * width / n, a + (k + 1) * width / n) for k in range(n)]


def _tartan(p: TextileParams) -> Iterator[BaseGeometry]:
    sett = _sett(p)
    cx, cy = _centre(p)
    hole = _smallest_hole_mm(p)
    for y0, y1, light_y in _stripes(sett, cy, p.height_mm):
        for x0, x1, light_x in _stripes(sett, cx, p.width_mm):
            if light_x and light_y:
                yield box(x0, y0, x1, y1)
            elif light_x:
                yield from (box(a, y0, b, y1) for a, b in _strips(x0, x1, p.line_mm, hole))
            elif light_y:
                yield from (box(x0, a, x1, b) for a, b in _strips(y0, y1, p.line_mm, hole))


def _pinstripe_width_mm(p: TextileParams) -> float:
    return max(p.line_mm, _smallest_hole_mm(p))


def _pinstripe(p: TextileParams) -> Iterator[BaseGeometry]:
    pitch, period = PINSTRIPE_PITCH * p.unit_mm, PINSTRIPE_DASH * p.unit_mm
    half = (p.line_mm + _pinstripe_width_mm(p)) / 2
    cx, cy = _centre(p)
    for i in _span(cx, p.width_mm, pitch):
        x = cx + (i + 0.5) * pitch
        offset = (i * GOLDEN) % 1 * period
        for j in _span(cy, p.height_mm, period):
            y = cy + j * period + offset
            yield box(x - half, y - period / 2, x + half, y + period / 2)


GENERATORS = {
    "houndstooth": _houndstooth,
    "argyle": _argyle,
    "chevron": _chevron,
    "gingham": _gingham,
    "tartan": _tartan,
    "pinstripe": _pinstripe,
}


def _rounded(holes: list[Polygon], radius_mm: float) -> list[Polygon]:
    """Close each hole with ``radius_mm`` so its reflex corners leave no black tip thinner than the minimum."""
    closed = (
        ShapelyPolygon(h).buffer(radius_mm, quad_segs=QUAD_SEGS).buffer(-radius_mm, quad_segs=QUAD_SEGS)
        for h in holes
    )
    return [coords(ShapelyPolygon(c.exterior)) for c in closed]


def generate(params: TextileParams) -> Pattern:
    """Build the textile print; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = (cell.intersection(inner) for cell in GENERATORS[p.pattern](p))
    cells = [cell for cell in clipped if not cell.is_empty]
    holes = cells_to_holes(cells, line_mm=p.line_mm, radius_mm=_radius(p), min_feature_mm=p.min_feature_mm)
    holes = _rounded(holes, fillet_radius(0.0, p.min_feature_mm))
    meta: dict[str, object] = {
        "pattern": p.pattern,
        "unit_mm": round(p.unit_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "textile", meta)
