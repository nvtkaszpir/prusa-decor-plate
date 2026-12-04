"""Kirikane: Japanese cut-gold-leaf lattices drawn as a connected network of thin black lines.

Kirikane (截金) decorates Buddhist sculpture and painting with hair-thin strips of gold leaf laid
side by side into repeating geometric lattices (Wikimedia Commons, Category:Kirikane,
https://commons.wikimedia.org/wiki/Category:Kirikane, part of Category:Geometric patterns
https://commons.wikimedia.org/wiki/Category:Geometric_patterns; https://en.wikipedia.org/wiki/Kirikane).
Each ``motif`` repeats one of the traditional lattices (monyo) with period ``unit_mm``; the gold
strips are black lines ``line_mm`` wide (segments and arcs buffered by half the width), anchored on
the sheet centre, and the white cells between them are the holes (``geometry.strokes_to_holes``):

* ``kikko_hanabishi``: tortoise-shell hexagons (kikko, https://en.wikipedia.org/wiki/Kikk%C5%8D)
  ``unit_mm`` across the flats, each holding a flower diamond (hanabishi): a diamond split into
  four rhombic petals and held on stems running to the hexagon's corners and sides.
* ``shippo_tsunagi``: the seven-treasures chain of interlocking circles of diameter ``unit_mm``
  (https://en.wikipedia.org/wiki/Shipp%C5%8D_(pattern)); every circle overlaps four neighbours,
  so the white cells are pointed lenses (petals) and curved four-pointed stars.
* ``kumo_tatewaku``: rising-steam lines (tatewaku, https://en.wikipedia.org/wiki/Tatewaku):
  vertical waves in alternating phase whose strips swell and pinch, with a cloud (kumo) of three
  lobes on a flat base line across every swelling.
* ``hishi_lattice``: a lattice of water-chestnut diamonds (hishi) ``unit_mm`` wide and
  ``HISHI_ASPECT`` as tall, each holding a smaller concentric diamond tied to the side corners.
* ``kaku_tsunagi``: connected squares (kaku tsunagi, square frames laid overlapping one another,
  https://www.natubunko.net/wagara/kotoba09f.html, https://kirakaracho.jp/en/monyo/kaku-tsunagi):
  squares ``SQUARE_SHARE * unit_mm`` wide, each stepped ``CHAIN_STEP * unit_mm`` right and down
  from the last so that neighbouring corners overlap, linked into diagonal chains every
  ``CHAIN_PITCH * unit_mm`` across. Linking only along the chains keeps the square openings
  squares (notched at two opposite corners) instead of the cross-shaped openings of a fully
  interlocked lattice.

The motifs are drawn from these published descriptions; the swastika lattice (sayagata) is
deliberately not among them.

Why the contest rules hold:

* feature width: every line is buffered to ``line_mm`` >= min feature; every line crosses or ends
  on another one, and each connected network (the whole lattice, a tatewaku wave with its clouds,
  a kaku tsunagi chain) runs past the inner edge, so clipped to the inner rectangle every piece is
  attached to the frame;
* gap width and connectivity: holes are the white cells opened with a disk of radius >= min_gap / 2
  (``geometry.strokes_to_holes``), disjoint and simply connected inside the solid inner rectangle;
  cell tips and slivers too thin to keep stay black;
* if the opening would drop a whole kind of cell (or more than ``1 - MIN_KEPT_SHARE`` of the white
  area) of a sample patch, the lattice is too fine for the lines and the minimum gap, and
  ``generate`` raises with a larger ``unit_mm``.

The geometry is implemented from scratch from the cited descriptions; no code was copied.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import QUAD_SEGS, fillet_radius, hole_pattern, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Motif = Literal["kikko_hanabishi", "shippo_tsunagi", "kumo_tatewaku", "hishi_lattice", "kaku_tsunagi"]

CORNER_MM = 0.6
"""Fillet radius of the cell corners (at least half the minimum gap is used)."""

FLOWER_HALF_WIDTH = 0.28
"""Half width of the hanabishi diamond, in hexagon widths."""

FLOWER_HALF_HEIGHT = 0.33
"""Half height of the hanabishi diamond, in hexagon widths."""

STRIP_SHARE = 0.6
"""Tatewaku strip pitch (line spacing), in units."""

WAVE_SHARE = 0.3
"""Tatewaku wave amplitude, in strip pitches."""

WAVE_PERIOD_SHARE = 1.6
"""Tatewaku wavelength, in units."""

CLOUD_LOBES = ((0.0, -0.14, 0.26), (-0.32, 0.0, 0.17), (0.32, 0.0, 0.17))
"""Cloud lobes ``(dx, dy, radius)`` in strip pitches, relative to the widest point of a swelling."""

CLOUD_BASE = 0.1
"""Depth of the cloud's flat base line below the widest point, in strip pitches."""

HISHI_ASPECT = 0.7
"""Height of a hishi diamond over its width."""

HISHI_INNER = 0.4
"""Size of the inner hishi diamond relative to its cell."""

SQUARE_SHARE = 0.7
"""Kaku tsunagi square side, in units."""

CHAIN_STEP = 0.5
"""Kaku tsunagi offset between linked squares along a chain (both right and down), in units; the
corners overlap by ``SQUARE_SHARE - CHAIN_STEP`` units."""

CHAIN_PITCH = 1.4
"""Kaku tsunagi horizontal offset between neighbouring chains, in units; their squares stay
``CHAIN_PITCH - CHAIN_STEP - SQUARE_SHARE`` units apart."""

ARC_SEGMENTS = 96
"""Polyline segments per full circle."""

PATCH_UNITS = 4.0
"""Half size, in units, of the sample patch used to check that every kind of cell survives."""

CHECK_UNITS = 2.0
"""Half size, in units, of the middle of the sample patch whose cells are checked."""

MIN_CELL_SHARE = 0.3
"""Least share of every white cell in the middle of the sample patch that must survive the opening."""

MIN_KEPT_SHARE = 0.6
"""Least share of the white area in the middle of the sample patch that must survive the opening."""

UNIT_SEARCH_STEP = 1.1
"""Growth factor when searching for a feasible ``unit_mm`` to suggest."""


@dataclass(frozen=True)
class KirikaneParams:
    # lattice: kikko_hanabishi (hexagons with flower diamonds) | shippo_tsunagi (interlocking circles) | kumo_tatewaku (rising waves with clouds) | hishi_lattice (diamonds in diamonds) | kaku_tsunagi (interlocking squares)
    motif: Motif = "shippo_tsunagi"
    # lattice period: hexagon width, circle diameter, 1/0.6 of the strip pitch, diamond width or twice the chain step
    unit_mm: float = 20.0
    # width of the black lines (the gold-leaf strips)
    line_mm: float = 1.5
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


Box = tuple[float, float, float, float]
Line = np.ndarray
"""A polyline as an (N, 2) array of ``(x, y)`` points, in motif coordinates (origin at the lattice centre)."""


def _range(lo: float, hi: float, step: float, offset: float = 0.0) -> range:
    """Integers ``k`` with ``offset + k * step`` covering ``[lo, hi]`` and one step beyond each side."""
    return range(math.floor((lo - offset) / step) - 1, math.ceil((hi - offset) / step) + 2)


def _seg(x0: float, y0: float, x1: float, y1: float) -> Line:
    return np.array([[x0, y0], [x1, y1]])


def _circle(cx: float, cy: float, r: float) -> Line:
    t = np.linspace(0.0, 2 * math.pi, ARC_SEGMENTS + 1)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])


def _kikko(u: float, box: Box) -> list[Line]:
    """Pointy-top hexagons ``u`` across the flats, each with a stemmed four-petal diamond."""
    x0, y0, x1, y1 = box
    r = u / math.sqrt(3)
    a, b = FLOWER_HALF_WIDTH * u, FLOWER_HALF_HEIGHT * u
    h = u / 2
    hexagon = np.array([[0, -r], [h, -r / 2], [h, r / 2], [0, r], [-h, r / 2], [-h, -r / 2], [0, -r]])
    flower = [
        np.array([[0, -b], [a, 0], [0, b], [-a, 0], [0, -b]]),
        _seg(-h, 0, -a, 0), _seg(a, 0, h, 0), _seg(0, -r, 0, -b), _seg(0, b, 0, r),
        _seg(a / 2, b / 2, -a / 2, -b / 2), _seg(-a / 2, b / 2, a / 2, -b / 2),
    ]
    lines: list[Line] = []
    for j in _range(y0, y1, 1.5 * r):
        shift = h if j % 2 else 0.0
        for i in _range(x0, x1, u, shift):
            c = np.array([i * u + shift, j * 1.5 * r])
            lines.append(hexagon + c)
            lines.extend(f + c for f in flower)
    return lines


def _shippo(u: float, box: Box) -> list[Line]:
    """Circles of diameter ``u`` on the centred square lattice of pitch ``u / 2`` (``i + j`` even)."""
    x0, y0, x1, y1 = box
    r = u / 2
    return [
        _circle(i * r, j * r, r)
        for j in _range(y0, y1, r)
        for i in _range(x0, x1, r)
        if (i + j) % 2 == 0
    ]


def _tatewaku(u: float, box: Box) -> list[Line]:
    """Vertical waves in alternating phase, with a three-lobed cloud on a base line in every swelling."""
    x0, y0, x1, y1 = box
    h = STRIP_SHARE * u
    amp = WAVE_SHARE * h
    period = WAVE_PERIOD_SHARE * u
    ys = np.linspace(y0 - period, y1 + period, max(2, math.ceil((y1 - y0 + 2 * period) / period * 48)) + 1)
    wave = np.cos(2 * math.pi * ys / period)

    def x_of(j: int, y: float) -> float:
        return (j - 0.5) * h + (-1) ** j * amp * math.cos(2 * math.pi * y / period)

    lines: list[Line] = [np.column_stack([(j - 0.5) * h + (-1) ** j * amp * wave, ys]) for j in _range(x0, x1, h, -0.5 * h)]
    for j in _range(x0, x1, h):
        # strip between lines j and j + 1 is widest where its lines bulge apart: cos = -1 for even j, +1 for odd j
        offset = 0.0 if j % 2 else period / 2
        for k in _range(y0, y1, period, offset):
            cx, cy = j * h, offset + k * period
            base = cy + CLOUD_BASE * h
            lobes = shapely.union_all([shapely.Point(cx + dx * h, cy + dy * h).buffer(rr * h, quad_segs=QUAD_SEGS * 2) for dx, dy, rr in CLOUD_LOBES])
            cloud = lobes.intersection(shapely.box(cx - h, cy - h, cx + h, base))
            lines.append(np.asarray(cloud.exterior.coords))
            lines.append(_seg(x_of(j, base), base, x_of(j + 1, base), base))
    return lines


def _hishi(u: float, box: Box) -> list[Line]:
    """Diamond lattice ``u`` wide, each diamond holding a smaller one tied to its side corners."""
    x0, y0, x1, y1 = box
    v = HISHI_ASPECT * u
    ya, yb = y0 - v, y1 + v
    lines: list[Line] = []
    # lattice lines 2x/u + sign * 2y/v = m (m odd), i.e. x = u/2 * (m - sign * 2y/v), as long segments across the box
    for sign in (1, -1):
        values = [2 * x / u + sign * 2 * y / v for x in (x0, x1) for y in (y0, y1)]
        for m in range(math.floor(min(values)) - 2, math.ceil(max(values)) + 3):
            if m % 2:
                lines.append(_seg(u / 2 * (m - sign * 2 * ya / v), ya, u / 2 * (m - sign * 2 * yb / v), yb))
    # cell centres (i u/2, j v/2) with i + j even
    a, b = HISHI_INNER * u / 2, HISHI_INNER * v / 2
    inner = [np.array([[0, -b], [a, 0], [0, b], [-a, 0], [0, -b]]), _seg(-u / 2, 0, -a, 0), _seg(a, 0, u / 2, 0)]
    for j in _range(y0, y1, v / 2):
        for i in _range(x0, x1, u / 2):
            if (i + j) % 2 == 0:
                c = np.array([i * u / 2, j * v / 2])
                lines.extend(f + c for f in inner)
    return lines


def _kaku(u: float, box: Box) -> list[Line]:
    """Squares ``SQUARE_SHARE * u`` wide linked corner over corner into diagonal chains."""
    x0, y0, x1, y1 = box
    s = SQUARE_SHARE * u / 2
    step, pitch = CHAIN_STEP * u, CHAIN_PITCH * u
    square = np.array([[-s, -s], [s, -s], [s, s], [-s, s], [-s, -s]])
    lines: list[Line] = []
    for m in _range(y0, y1, step):
        cy = m * step
        # square m of chain k sits at (k * pitch + cy, cy)
        for k in _range(x0 - cy, x1 - cy, pitch):
            lines.append(square + np.array([k * pitch + cy, cy]))
    return lines


MOTIFS: dict[str, Callable[[float, Box], list[Line]]] = {
    "kikko_hanabishi": _kikko,
    "shippo_tsunagi": _shippo,
    "kumo_tatewaku": _tatewaku,
    "hishi_lattice": _hishi,
    "kaku_tsunagi": _kaku,
}


def _network(motif: str, unit: float, line: float, box: Box, cx: float, cy: float) -> BaseGeometry:
    """The motif's lines covering ``box`` (sheet coordinates), centred on ``(cx, cy)`` and buffered to ``line``."""
    local = (box[0] - cx, box[1] - cy, box[2] - cx, box[3] - cy)
    lines = [shapely.LineString(pts + np.array([cx, cy])) for pts in MOTIFS[motif](unit, local)]
    return shapely.multilinestrings(lines).buffer(line / 2, quad_segs=QUAD_SEGS)


def strokes(p: KirikaneParams) -> BaseGeometry:
    """The buffered black line network of ``p`` covering the inner area (and a little beyond)."""
    x0, y0, x1, y1 = inner_box(p.width_mm, p.height_mm, p.frame_mm).bounds
    m = p.line_mm
    return _network(p.motif, p.unit_mm, p.line_mm, (x0 - m, y0 - m, x1 + m, y1 + m), p.width_mm / 2, p.height_mm / 2)


def _holes(p: KirikaneParams, network: BaseGeometry, area: shapely.Polygon) -> list:
    return strokes_to_holes(network, area, radius_mm=fillet_radius(CORNER_MM, p.min_gap_mm), min_feature_mm=p.min_feature_mm)


def _feasible(p: KirikaneParams, unit: float) -> tuple[bool, float]:
    """Whether every white cell in the middle of a sample patch keeps enough area; also the kept white share."""
    half = PATCH_UNITS * unit
    patch = shapely.box(-half, -half, half, half)
    network = _network(p.motif, unit, p.line_mm, (-half, -half, half, half), 0.0, 0.0)
    q = KirikaneParams(motif=p.motif, unit_mm=unit, line_mm=p.line_mm, min_feature_mm=p.min_feature_mm, min_gap_mm=p.min_gap_mm)
    kept = shapely.union_all([shapely.Polygon(h) for h in _holes(q, network, patch)])
    middle = shapely.box(-CHECK_UNITS * unit, -CHECK_UNITS * unit, CHECK_UNITS * unit, CHECK_UNITS * unit)
    white = middle.difference(network)
    if white.area == 0:
        return False, 0.0
    share = kept.intersection(middle).area / white.area
    cells = [c for c in shapely.get_parts(patch.difference(network)) if middle.contains(c)]
    ok = share >= MIN_KEPT_SHARE and all(kept.intersection(c).area >= MIN_CELL_SHARE * c.area for c in cells)
    return ok, share


def _validate(p: KirikaneParams) -> None:
    if p.unit_mm <= 0:
        raise ValueError(f"unit_mm must be > 0, got {p.unit_mm}")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}")
    x0, y0, x1, y1 = inner_box(p.width_mm, p.height_mm, p.frame_mm).bounds
    if min(x1 - x0, y1 - y0) < 2 * p.unit_mm:
        raise ValueError(
            f"unit_mm {p.unit_mm:g} is too large to repeat in the {x1 - x0:g} x {y1 - y0:g} mm inner area;"
            f" use unit_mm <= {min(x1 - x0, y1 - y0) / 2:g}"
        )
    ok, share = _feasible(p, p.unit_mm)
    if not ok:
        larger = p.unit_mm * UNIT_SEARCH_STEP
        while not _feasible(p, larger)[0]:
            larger *= UNIT_SEARCH_STEP
        raise ValueError(
            f"unit_mm {p.unit_mm:g} is too small for {p.line_mm:g} mm lines in {p.motif}: cells narrower than"
            f" min_gap {p.min_gap_mm:g} mm would be lost ({share:.0%} of the white area kept); use unit_mm >= {math.ceil(larger * 2) / 2:g}"
        )


def generate(params: KirikaneParams) -> Pattern:
    """Build the kirikane lattice ``params.motif``; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    holes = _holes(p, strokes(p), inner_box(p.width_mm, p.height_mm, p.frame_mm))
    meta: dict[str, object] = {
        "motif": p.motif,
        "unit_mm": round(p.unit_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "kirikane", meta)
