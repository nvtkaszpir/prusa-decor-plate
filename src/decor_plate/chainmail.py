"""Chainmail: interlinked white ring bands on black, in four classic maille weaves.

Weaves (see the M.A.I.L. weave library, https://www.mailleartisans.org/weaves/ - European 4 in 1,
Japanese 6 in 1 key=16, Japanese 4 in 1 key=18, Byzantine):

* ``european4in1``: ring centres sit on a square lattice turned by 45 degrees, centred on the sheet:
  rings of one row are ``pitch`` apart, rows are offset by half a pitch and half a pitch apart. Every
  ring links its four diagonal neighbours (``pitch / sqrt 2`` away).
* ``japanese6in1``: large rings on a triangular lattice ``2 * pitch`` apart; every pair of neighbours
  is joined by a ``ring`` connector ring at their midpoint, so each large ring holds six connectors.
* ``japanese4in1``: the same on a square lattice, each large ring holding four connectors.
* ``byzantine``: rows of box units seen from above - four rings folded into a rosette (each linked to
  its two neighbours, ``pitch / 2`` from the unit centre) - joined along the row by single connector
  rings ``pitch / sqrt 2`` from the side rings; rows are ``1.5 * pitch`` apart and offset by half a unit.

Linked rings cross twice. At every crossing one ring passes over and the other under: a ring is under
at the crossing to the right of the line towards its partner (normal ``(uy, -ux)`` of the direction
``u``), so each linked pair has one over and one under crossing (and the crossings alternate along
every ring of the regular weaves). The under ring is cut there by the over ring's band buffered by
``bridge``, so every ring falls apart into arcs and no white loop is left. The large rings of the
Japanese weaves get the radius in the middle of the range that both links them to the connectors and
keeps them min_feature apart from each other and from the connectors they do not hold.

Why the contest rules hold:

* gap width: every arc is opened with a disk of radius >= min_gap / 2 (``band`` is at least that
  disk's diameter plus the polygon arc margin), which also rounds the cut ends;
* feature width: an under arc keeps ``bridge`` >= min_feature from the band that passes over it:
  linked rings with outer radii ``r1``, ``r2`` and centres ``d`` apart satisfy
  ``d <= r1 + r2 - 2 * band - bridge`` (each band passes through the other's hole) and
  ``d >= |r1 - r2| + band + bridge`` (its far side stays outside the other ring); rings that are not
  linked stay ``d - r1 - r2`` >= min_feature apart; any remaining pair of arcs closer than
  min_feature (clipped near the frame) is pruned, keeping the larger one;
* connectivity: the arcs are disjoint, simply connected and inside the inner rectangle, so the
  material is one region together with the frame; the cuts attach the black inside each ring.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    open_holes,
    separated,
)
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

RING_QUAD_SEGS = 32
"""Segments per quarter circle of the ring polygons."""

SQRT2 = math.sqrt(2)
SQRT3 = math.sqrt(3)
EPS_MM = 1e-9
"""Float slack of the ring layout checks."""

Weave = Literal["european4in1", "japanese6in1", "japanese4in1", "byzantine"]
Point = tuple[float, float]
Ring = tuple[float, float, float]
"""Centre x, centre y and outer radius of one ring."""
Layout = tuple[list[Ring], list[tuple[int, int]]]
"""Rings and the index pairs of linked rings."""


@dataclass(frozen=True)
class ChainmailParams:
    weave: Weave = "european4in1"  # european4in1 | japanese6in1 | japanese4in1 | byzantine
    ring_mm: float = 28.0  # ring outer diameter (japanese: the connector rings; the large rings are derived)
    band_mm: float = 2.0  # white ring band width
    pitch_mm: float = 30.0  # european/byzantine: rings of a row; japanese: large ring centre to connector centre
    bridge_mm: float = 1.6  # black bridge cutting a ring where it passes under a neighbour
    corner_mm: float = 0.6  # fillet radius of the arc ends (at least half the minimum gap is used)
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Japanese:
    """A Japanese weave lattice: basis vectors in units of the large ring spacing and the steps to linked neighbours."""

    basis: tuple[Point, Point]
    steps: tuple[tuple[int, int], ...]
    connector_spacing: float
    """Distance between adjacent connector rings of one large ring, in large ring spacings."""
    unlinked_spacing: float
    """Distance from a connector ring to the nearest large ring it does not link, in large ring spacings."""


JAPANESE = {
    "japanese6in1": _Japanese(((1.0, 0.0), (0.5, SQRT3 / 2)), ((1, 0), (0, 1), (-1, 1)), 0.5, SQRT3 / 2),
    "japanese4in1": _Japanese(((1.0, 0.0), (0.0, 1.0)), ((1, 0), (0, 1)), SQRT2 / 2, math.sqrt(5) / 2),
}


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _round_down(value: float) -> float:
    """``value`` rounded down to 0.01 mm, ignoring float noise."""
    return math.floor(round(value * 100, 9)) / 100


def _arc_margin(radius_mm: float) -> float:
    """How far the ring's outer polygon edges sit inside the true circle of ``radius_mm``."""
    return radius_mm * (1 - math.cos(math.pi / (4 * RING_QUAD_SEGS)))


def _validate_european(p: ChainmailParams) -> None:
    min_ring = (p.min_feature_mm + SQRT2 * (2 * p.band_mm + p.bridge_mm)) / (SQRT2 - 1)
    if p.ring_mm < min_ring:
        raise ValueError(
            f"ring_mm {p.ring_mm:g} is too small for linked rings with {p.band_mm:g} mm bands, {p.bridge_mm:g} mm"
            f" bridges and min_feature {p.min_feature_mm:g} mm between rings of a row; use ring_mm >= {_round_up(min_ring):g}"
        )
    min_pitch = p.ring_mm + p.min_feature_mm
    if p.pitch_mm < min_pitch:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves less than min_feature {p.min_feature_mm:g} mm between neighbouring"
            f" {p.ring_mm:g} mm rings of a row; use pitch_mm >= {min_pitch:g}"
        )
    max_pitch = SQRT2 * (p.ring_mm - 2 * p.band_mm - p.bridge_mm)
    if p.pitch_mm > max_pitch:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} is too wide for diagonal neighbours to link with bridge_mm {p.bridge_mm:g}"
            f" clearance inside each ring; use pitch_mm <= {_round_down(max_pitch):g}"
        )


def _validate(p: ChainmailParams) -> None:
    if p.corner_mm < 0:
        raise ValueError(f"corner_mm must be >= 0, got {p.corner_mm:g}")
    if p.bridge_mm < p.min_feature_mm:
        raise ValueError(
            f"bridge_mm {p.bridge_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use bridge_mm >= {p.min_feature_mm:g}"
        )
    min_band = 2 * fillet_radius(p.corner_mm, p.min_gap_mm) + _arc_margin(_max_radius(p))
    if p.band_mm < min_band:
        raise ValueError(
            f"band_mm {p.band_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm (or twice corner_mm"
            f" {p.corner_mm:g}) plus arc margin; use band_mm >= {_round_up(min_band):g}"
        )
    if p.weave == "european4in1":
        _validate_european(p)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if min(x1 - x0, y1 - y0) < p.ring_mm:
        raise ValueError(
            f"the {x1 - x0:g} x {y1 - y0:g} mm area inside the frame cannot hold one {p.ring_mm:g} mm ring;"
            f" use width_mm and height_mm >= {p.ring_mm + 2 * p.frame_mm:g}"
        )


def _max_radius(p: ChainmailParams) -> float:
    """Upper bound of every ring's outer radius (Japanese large rings stay inside their connector circle)."""
    return p.pitch_mm if p.weave in JAPANESE else p.ring_mm / 2


def _large_radius(p: ChainmailParams, lattice: _Japanese) -> float:
    """Outer radius of the Japanese large rings, or ``ValueError`` if none links the connectors."""
    small, half, b, bridge = p.ring_mm / 2, p.pitch_mm, p.band_mm, p.bridge_mm
    spacing = 2 * half
    if lattice.connector_spacing * spacing < 2 * small + p.min_feature_mm:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves less than min_feature {p.min_feature_mm:g} mm between the {p.ring_mm:g} mm"
            f" connector rings of one large ring; use pitch_mm >= {_round_up((2 * small + p.min_feature_mm) / (2 * lattice.connector_spacing)):g}"
        )
    low = max(half - small + 2 * b + bridge, small - half + b + bridge)
    high = min(
        (spacing - p.min_feature_mm) / 2,
        lattice.unlinked_spacing * spacing - small - p.min_feature_mm,
        half + small - b - bridge,
    )
    if low > high:
        raise ValueError(
            f"pitch_mm {p.pitch_mm:g} leaves no room for {p.weave} large rings around {p.ring_mm:g} mm connectors"
            f" (outer radius {low:.2f} mm needed to link, at most {high:.2f} mm to stay min_feature"
            f" {p.min_feature_mm:g} mm apart); use a larger ring_mm or a smaller pitch_mm"
        )
    return (low + high) / 2


def _check_layout(layout: Layout, p: ChainmailParams) -> None:
    """``ValueError`` unless linked rings can be bridged and unlinked rings stay min_feature apart."""
    rings, links = layout
    linked = {frozenset(link) for link in links}
    reach = 2 * max(r for _, _, r in rings) + p.min_feature_mm
    points = shapely.points([(x, y) for x, y, _ in rings])
    left, right = shapely.STRtree(points).query(points, predicate="dwithin", distance=reach)
    for i, j in zip(left.tolist(), right.tolist(), strict=True):
        if i >= j:
            continue
        (xi, yi, ri), (xj, yj, rj) = rings[i], rings[j]
        d = math.hypot(xj - xi, yj - yi)
        if frozenset((i, j)) not in linked:
            if d < ri + rj + p.min_feature_mm - EPS_MM:
                raise ValueError(
                    f"{p.weave}: unlinked rings of {2 * ri:.2f} and {2 * rj:.2f} mm sit {d:.2f} mm apart, leaving less"
                    f" than min_feature {p.min_feature_mm:g} mm between them; increase pitch_mm or reduce ring_mm"
                )
        elif not abs(ri - rj) + p.band_mm + p.bridge_mm - EPS_MM <= d <= ri + rj - 2 * p.band_mm - p.bridge_mm + EPS_MM:
            raise ValueError(
                f"{p.weave}: linked rings of {2 * ri:.2f} and {2 * rj:.2f} mm sit {d:.2f} mm apart, too far or too close"
                f" to cross with {p.band_mm:g} mm bands and bridge_mm {p.bridge_mm:g}; adjust pitch_mm or ring_mm"
            )


def _centres(bounds: tuple[float, float, float, float], pitch: float, reach: float) -> dict[tuple[int, int], Point]:
    """Ring centres keyed by lattice coordinates ``(a, b)`` with ``a + b`` even, one ring on the rectangle centre.

    The centre of ``(a, b)`` is ``a`` and ``b`` half pitches from the rectangle centre; centres are kept
    within ``reach`` of the rectangle.
    """
    x0, y0, x1, y1 = bounds
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, pitch / 2
    na = math.ceil(((x1 - x0) / 2 + reach) / half)
    nb = math.ceil(((y1 - y0) / 2 + reach) / half)
    return {
        (a, b): (cx + a * half, cy + b * half)
        for b in range(-nb, nb + 1)
        for a in range(-na, na + 1)
        if (a + b) % 2 == 0
    }


def _european(bounds: tuple[float, float, float, float], p: ChainmailParams) -> Layout:
    centres = _centres(bounds, p.pitch_mm, p.ring_mm / 2 + p.bridge_mm)
    index = {key: i for i, key in enumerate(centres)}
    links = [
        (index[(a, b)], index[(a + 1, b + db)])
        for a, b in centres
        for db in (-1, 1)
        if (a + 1, b + db) in index
    ]
    return [(x, y, p.ring_mm / 2) for x, y in centres.values()], links


def _japanese(bounds: tuple[float, float, float, float], p: ChainmailParams, lattice: _Japanese) -> Layout:
    """Large rings on the lattice (one on the rectangle centre) and a connector ring between each linked pair."""
    x0, y0, x1, y1 = bounds
    cx, cy, d = (x0 + x1) / 2, (y0 + y1) / 2, 2 * p.pitch_mm
    hw, hh, reach = (x1 - x0) / 2, (y1 - y0) / 2, 2 * d
    n = math.ceil((math.hypot(hw, hh) + reach) / (lattice.basis[1][1] * d))
    (ux, uy), (vx, vy) = lattice.basis
    big = {
        (i, j): (cx + (i * ux + j * vx) * d, cy + (i * uy + j * vy) * d)
        for j in range(-n, n + 1)
        for i in range(-n, n + 1)
    }
    big = {
        key: (x, y) for key, (x, y) in big.items() if abs(x - cx) <= hw + reach and abs(y - cy) <= hh + reach
    }
    large = _large_radius(p, lattice)
    rings: list[Ring] = [(x, y, large) for x, y in big.values()]
    index = {key: i for i, key in enumerate(big)}
    links: list[tuple[int, int]] = []
    for (i, j), (x, y) in big.items():
        for di, dj in lattice.steps:
            partner = (i + di, j + dj)
            if partner not in big:
                continue
            px, py = big[partner]
            rings.append(((x + px) / 2, (y + py) / 2, p.ring_mm / 2))
            links += [(index[(i, j)], len(rings) - 1), (len(rings) - 1, index[partner])]
    return rings, links


def _byzantine(bounds: tuple[float, float, float, float], p: ChainmailParams) -> Layout:
    """Rows of four-ring rosettes (one on the rectangle centre) joined by single connector rings."""
    x0, y0, x1, y1 = bounds
    cx, cy, radius = (x0 + x1) / 2, (y0 + y1) / 2, p.ring_mm / 2
    petal, link = p.pitch_mm / 2, p.pitch_mm / SQRT2
    period, row = 2 * (petal + link), 1.5 * p.pitch_mm
    reach = p.ring_mm + period
    nk = math.ceil(((y1 - y0) / 2 + reach) / row)
    nm = math.ceil(((x1 - x0) / 2 + reach) / period)
    rings: list[Ring] = []
    links: list[tuple[int, int]] = []
    for k in range(-nk, nk + 1):
        y, shift = cy + k * row, (k % 2) * period / 2
        right = -1
        for m in range(-nm, nm + 1):
            x = cx + m * period + shift
            first = len(rings)
            # right, top, left, bottom: each petal links the next one round the rosette
            rings += [(x + petal, y, radius), (x, y - petal, radius), (x - petal, y, radius), (x, y + petal, radius)]
            links += [(first + q, first + (q + 1) % 4) for q in range(4)]
            if right >= 0:
                rings.append((x - petal - link, y, radius))
                links += [(right, len(rings) - 1), (len(rings) - 1, first + 2)]
            right = first
    return rings, links


def _layout(p: ChainmailParams) -> Layout:
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if p.weave == "european4in1":
        return _european(bounds, p)
    if p.weave == "byzantine":
        return _byzantine(bounds, p)
    return _japanese(bounds, p, JAPANESE[p.weave])


def _right_of(start: Point, end: Point, reach: float) -> ShapelyPolygon:
    """Rectangle on the side of line ``start -> end`` its normal ``(uy, -ux)`` points to, reaching ``reach`` beyond both ends."""
    (sx, sy), (ex, ey) = start, end
    d = math.hypot(ex - sx, ey - sy)
    ux, uy = (ex - sx) / d, (ey - sy) / d
    nx, ny = uy * (d + reach), -ux * (d + reach)
    s = (sx - reach * ux, sy - reach * uy)
    e = (ex + reach * ux, ey + reach * uy)
    return ShapelyPolygon([s, e, (e[0] + nx, e[1] + ny), (s[0] + nx, s[1] + ny)])


def _arcs(layout: Layout, p: ChainmailParams) -> list[ShapelyPolygon]:
    """Every ring band minus its under-crossing cuts, clipped to the inner rectangle (frame side cut off)."""
    rings, links = layout
    points = shapely.points([(x, y) for x, y, _ in rings])
    radii = [r for _, _, r in rings]
    bands = shapely.difference(
        shapely.buffer(points, radii, quad_segs=RING_QUAD_SEGS),
        shapely.buffer(points, [r - p.band_mm for r in radii], quad_segs=RING_QUAD_SEGS),
    )
    reach = max(radii)
    cuts: list[list[ShapelyPolygon]] = [[] for _ in rings]
    for i, j in links:
        for under, over in ((i, j), (j, i)):
            side = _right_of(rings[under][:2], rings[over][:2], reach)
            cuts[under].append(bands[over].intersection(side).buffer(p.bridge_mm + FILLET_MARGIN_MM))
    box = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    arcs = [band.difference(shapely.union_all(cut)).intersection(box) for band, cut in zip(bands, cuts, strict=True)]
    return [arc for arc in arcs if not arc.is_empty]


def generate(params: ChainmailParams) -> Pattern:
    """Build the chainmail pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    layout = _layout(p)
    _check_layout(layout, p)
    radius = fillet_radius(p.corner_mm, p.min_gap_mm)
    pieces = open_holes(_arcs(layout, p), inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    holes = [pieces[i] for i in separated([ShapelyPolygon(h) for h in pieces], p.min_feature_mm)]
    meta: dict[str, object] = {
        "weave": p.weave,
        "ring_mm": round(p.ring_mm, 4),
        "band_mm": round(p.band_mm, 4),
        "pitch_mm": round(p.pitch_mm, 4),
        "bridge_mm": round(p.bridge_mm, 4),
        "corner_mm": round(p.corner_mm, 4),
    }
    if p.weave in JAPANESE:
        meta["large_ring_mm"] = round(2 * _large_radius(p, JAPANESE[p.weave]), 4)
    meta["arcs"] = len(holes)
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "chainmail", meta)
