"""Tracery: Gothic window tracery as a repeating wall of panels, stone bars (black) around glass lights (white).

Bar tracery divides a window into lights by thin moulded stone bars: mullions, transoms and the
curved bars of the window head; the small arcs that point into a light are its cusps and the
lobes between them its foils (https://en.wikipedia.org/wiki/Tracery ,
https://www.lookingatbuildings.org.uk/styles/medieval/walls-and-windows/gothic-windows-and-tracery.html ).
Here the inner area is filled edge to edge with bays ``bay_mm`` wide (the count is rounded so whole
bays fit the width) stacked in rows that fit the height. The ``style`` follows the English phases:

* ``geometric`` - Geometric Decorated (c. 1245-1315): each bay is an equilateral arch holding two
  trefoil-headed lancets and, in its head, a circle with a quatrefoil, tangent to all three arches;
  circles with trefoils fill the spandrels between neighbouring arches
  (https://www.discoverstwulframs.org.uk/window-tracery/geometrical-tracery.html);
* ``reticulated`` - a net of ogee-shaped lights, pointed top and bottom and swelling at the sides,
  each cusped into four lobes; the ogee bars are the classic construction from a grid of touching
  circles, two reversed arcs of equal radius between net nodes
  (https://www.discoverstwulframs.org.uk/window-tracery/reticulated-tracery.html);
* ``flowing`` - Curvilinear (c. 1315-1360): two ogee-headed lights whose points run on in reversed
  curves to the arch apex, opening a central soufflet flanked by a mouchette and a dagger on either
  side, flames between the arches
  (https://www.lookingatbuildings.org.uk/styles/medieval/walls-and-windows/gothic-windows-and-tracery/decorated-tracery.html ,
  glossary: dagger, mouchette, soufflet);
* ``perpendicular`` - Perpendicular (c. 1350-1530) panel tracery: a grid of straight mullions and
  transoms; each tier of a bay has six short trefoil-headed panels over three tall trefoil-headed
  lights, then a band of quatrefoils in square panels; every bay edge is a heavier supermullion
  (https://www.lookingatbuildings.org.uk/styles/medieval/walls-and-windows/gothic-windows-and-tracery/perpendicular-tracery.html);
* ``rose_grid`` - small rose windows (https://en.wikipedia.org/wiki/Rose_window) ``ROSE_BAYS``
  bays across on a square grid: a solid moulded rim around an eight-lobed hub ringed by eight
  circles, each tangent to the hub, the rim and its neighbours (the "circle of circles" of early
  Gothic roses); the spaces between four roses are filled with a quatrefoiled circle tangent to all of them.

Only generic constructions are drawn (no copy of a particular window) and every motif is mirror
symmetric, so no rotating (pinwheel) emblem arises.

How the bars are drawn and why the contest rules hold:

* every bar is the centreline of a stroke ``bar_mm`` wide (supermullions ``SUPERMULLION_SHARE``
  wider); a cusped light adds the stone between its foils and its outline as a solid that is
  itself grown by half a bar, so every cusp point is rounded with radius ``bar_mm / 2``; black
  is therefore a union of disks of diameter >= ``bar_mm`` >= the minimum feature;
* the bars are a connected network: every arch, ogee and circle springs from or is tangent to
  another bar, and the network reaches the frame;
* ``geometry.strokes_to_holes`` turns the glass between the bars into holes, opened with a disk of
  radius >= ``min_gap / 2`` (sharp light tips and slivers between tangent bars stay stone, as do
  specks smaller than ``MIN_LIGHT_GAPS`` square gaps); holes are disjoint and simply connected
  inside the solid inner rectangle, so the material stays one region with the frame;
* ``bay_mm`` below ``MIN_BAY_BARS`` bars leaves no room for foils and raises ``ValueError``, as
  does a material share outside ``validate.COVERAGE_RANGE``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import shapely
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

Style = Literal["geometric", "reticulated", "flowing", "perpendicular", "rose_grid"]

MIN_BAY_BARS = 12.0
"""Smallest ``bay_mm`` as a multiple of ``bar_mm``: below it the foils close up into stone."""

ARC_STEP_MM = 0.35
"""Chord length of the polylines approximating arcs."""

BAR_QUAD_SEGS = 6
"""Segments per quarter circle of the round bar ends and joins."""

SUPERMULLION_SHARE = 1.6
"""Width of a perpendicular supermullion as a multiple of ``bar_mm``."""

SPRINGING = 0.92
"""Springing height of the equilateral bay arch below the row top, in bays (the apex sits 0.866 bay up)."""

SHAFT = 0.75
"""Nominal length of the straight lancet shafts below the springing, in bays; rows stretch it to fit the height."""

MIN_SHAFT = 0.15
"""Shortest shaft, in bays, on a sheet too low for a whole row."""

LANCET_FOIL = 0.3
"""Trefoil lobe radius of a lancet head as a share of the lancet span."""

PANEL_FOIL = 0.36
"""Trefoil lobe radius of a perpendicular panel head as a share of the panel span (flatter arch)."""

PANEL_ARCH = 0.7
"""Arc radius of a perpendicular panel head as a share of the panel span (a drop arch)."""

PANEL_HEAD_GAP = 0.12
"""Stone between a panel head's apex and the transom above, as a share of the panel span."""

PANEL_TIER = 5.2
"""Nominal height of a perpendicular tier (short panels, transom, tall lights), in light widths (three lights to a bay)."""

PANEL_UPPER = 1.2
"""Height of the short upper panels of a perpendicular tier, in light widths."""

QUATREFOIL = 0.5
"""Lobe radius of a quatrefoil as a share of its circle (lobes touch the circle, adjacent lobes overlap)."""

TREFOIL = 0.5
"""Lobe radius of a trefoil as a share of its circle."""

RETICULATION = 1.25
"""Nominal height of a reticulation unit (node to node) as a multiple of its width."""

RETICULATION_POINT = 0.46
"""Radius of the lobe running into each ogee point of a reticulation unit, as a share of the half height."""

RETICULATION_SIDE = 0.43
"""Radius of the side lobes of a reticulation unit, as a share of the half width."""

OGEE_RISE = 0.3
"""Rise of the flowing ogee sub-arches from springing to point, in bays."""

DIVIDER_AT = 0.55
"""Where a flowing divider meets the bay arch, as a share along the arch side from its springing."""

DIVIDER_SAG = 0.22
"""Downward bow of a flowing divider as a share of its chord."""

FLAME_SPREAD = 0.22
"""Half width of a flowing flame at the transom, in bays."""

ROSE_RING = 8
"""Circles ringing the hub of a rose."""

ROSE_RIM = 0.86
"""Inner radius of the solid rim of a rose as a share of its radius."""

OCTOFOIL = 0.33
"""Lobe radius of the eight-lobed rose hub as a share of its circle."""

ROSE_BAYS = 1.5
"""Rose diameter (grid pitch) in bays."""

MIN_LIGHT_GAPS = math.pi
"""Smallest light kept, in square minimum gaps (a disk of radius ``min_gap``); smaller specks stay stone."""


@dataclass(frozen=True)
class TraceryParams:
    style: Style = "reticulated"  # geometric | reticulated | flowing | perpendicular | rose_grid
    bay_mm: float = 40.0  # nominal bay width (rounded so whole bays fit the inner width)
    bar_mm: float = 2.0  # stone bar width
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


Pts = list[tuple[float, float]]


@dataclass
class Drawing:
    """Bar centrelines with their width factor, plus cusp stone solids (grown by half a bar)."""

    lines: list[tuple[Pts, float]]
    solids: list[BaseGeometry]

    def line(self, pts: Pts, factor: float = 1.0) -> None:
        self.lines.append((pts, factor))

    def cusped(self, light: BaseGeometry, foils: BaseGeometry) -> None:
        """Stone of ``light`` outside its ``foils``; the light outline must be drawn as bars too."""
        self.solids.append(light.difference(foils))


def _arc(cx: float, cy: float, r: float, t0: float, t1: float) -> Pts:
    n = max(2, math.ceil(abs(t1 - t0) * r / ARC_STEP_MM))
    return [(cx + r * math.cos(t0 + (t1 - t0) * k / n), cy + r * math.sin(t0 + (t1 - t0) * k / n)) for k in range(n + 1)]


def _circle(cx: float, cy: float, r: float) -> Pts:
    return _arc(cx, cy, r, 0.0, 2 * math.pi)


def _disc(cx: float, cy: float, r: float) -> ShapelyPolygon:
    return ShapelyPolygon(_circle(cx, cy, r)[:-1])


def _turn(t0: float, t1: float) -> float:
    """``t1`` shifted by whole turns to the nearest angle of ``t0`` (short way round)."""
    return t0 + (t1 - t0 + math.pi) % (2 * math.pi) - math.pi


def _ogee(p: tuple[float, float], q: tuple[float, float]) -> Pts:
    """Reversed curve from ``p`` to ``q``, vertical at both ends: two equal arcs meeting at the midpoint."""
    (px, py), (qx, qy) = p, q
    a, b = qx - px, qy - py
    rho = (a * a + b * b) / (4 * abs(a))
    s = math.copysign(1.0, a)
    mx, my = (px + qx) / 2, (py + qy) / 2
    c1x, c2x = px + s * rho, qx - s * rho
    t0 = math.atan2(0.0, px - c1x)
    first = _arc(c1x, py, rho, t0, _turn(t0, math.atan2(my - py, mx - c1x)))
    t1 = math.atan2(my - qy, mx - c2x)
    second = _arc(c2x, qy, rho, t1, _turn(t1, math.atan2(0.0, qx - c2x)))
    return first + second[1:]


def _arch(x0: float, x1: float, ys: float, r: float) -> Pts:
    """Two-centred pointed arch of radius ``r`` over ``[x0, x1]`` springing at ``ys``, from left to right."""
    alpha = math.acos((r - (x1 - x0) / 2) / r)
    return _arc(x0 + r, ys, r, math.pi, math.pi + alpha) + _arc(x1 - r, ys, r, -alpha, 0.0)[1:]


def _arch_rise(span: float, r: float) -> float:
    return math.sqrt(r * r - (r - span / 2) ** 2)


def _foils(cx: float, cy: float, r: float, lobes: int, share: float, start: float) -> BaseGeometry:
    """``lobes`` foils of radius ``share * r`` touching the circle ``r`` from inside, the first at angle ``start``."""
    rf = share * r
    centres = [(cx + (r - rf) * math.cos(start + 2 * math.pi * k / lobes), cy + (r - rf) * math.sin(start + 2 * math.pi * k / lobes)) for k in range(lobes)]
    return shapely.union_all([ShapelyPolygon(centres), *(_disc(x, y, rf) for x, y in centres)])


def _foiled_circle(d: Drawing, cx: float, cy: float, r: float, lobes: int, start: float) -> None:
    d.line(_circle(cx, cy, r))
    share = {3: TREFOIL, 4: QUATREFOIL}.get(lobes, OCTOFOIL)
    d.cusped(_disc(cx, cy, r), _foils(cx, cy, r, lobes, share, start))


def _cusped_lancet(d: Drawing, x0: float, x1: float, ys: float, ybot: float, r: float, share: float) -> None:
    """Trefoil-headed light: the outline is drawn by its neighbours, only the head cusps are added here."""
    span = x1 - x0
    rho = share * span
    mid = (x0 + x1) / 2
    yt = ys - math.sqrt((r - rho) ** 2 - (r - span / 2) ** 2)
    light = ShapelyPolygon([(x0, ybot), *_arch(x0, x1, ys, r), (x1, ybot)])
    foils = shapely.union_all([
        shapely.box(x0, ys, x1, ybot),
        ShapelyPolygon([(x0 + rho, ys), (mid, yt), (x1 - rho, ys)]),
        _disc(x0 + rho, ys, rho),
        _disc(x1 - rho, ys, rho),
        _disc(mid, yt, rho),
    ])
    d.cusped(light, foils)


def _geometric(d: Drawing, x: float, y: float, w: float, h: float) -> None:
    """One bay: equilateral arch over two trefoiled lancets, quatrefoiled circle in the head, trefoiled circle in the left spandrel."""
    ys, yb, mid = y + SPRINGING * w, y + h, x + w / 2
    d.line([(x, ys), (x, yb)])
    d.line([(mid, ys), (mid, yb)])
    d.line(_arch(x, x + w, ys, w))
    for x0 in (x, mid):
        d.line(_arch(x0, x0 + w / 2, ys, w / 2))
        _cusped_lancet(d, x0, x0 + w / 2, ys, yb, w / 2, LANCET_FOIL)
    # Head circle tangent to the bay arch and both lancet arches: r = w / 4, centre sqrt(5) w / 4 above the springing.
    _foiled_circle(d, mid, ys - math.sqrt(5) * w / 4, w / 4, 4, 0.0)
    # Spandrel circle tangent to the row's top transom and the arches on either side of x.
    rc = (ys - y) ** 2 / (2 * (ys - y + w))
    _foiled_circle(d, x, y + rc, rc, 3, -math.pi / 2)


def _flowing(d: Drawing, x: float, y: float, w: float, h: float) -> None:
    """One bay: arch over two ogee lights whose points flow on to the apex; mouchettes, daggers and flames."""
    ys, yb, mid = y + SPRINGING * w, y + h, x + w / 2
    apex = (mid, ys - _arch_rise(w, w))
    d.line([(x, ys), (x, yb)])
    d.line([(mid, ys), (mid, yb)])
    main = _arch(x, x + w, ys, w)
    d.line(main)
    left_point, right_point = (x + w / 4, ys - OGEE_RISE * w), (x + 3 * w / 4, ys - OGEE_RISE * w)
    for point, sign in ((left_point, 1.0), (right_point, -1.0)):
        foot = point[0] - sign * w / 4
        d.line(_ogee((foot, ys), point))
        d.line(_ogee((mid, ys), point))
        rising = _ogee(point, apex)
        d.line(rising)
        # A bar from the rising curve's inflection out to the arch splits the side into a mouchette and a dagger.
        inflection = rising[len(rising) // 2]
        side = main[: len(main) // 2 + 1] if sign > 0 else main[len(main) // 2 :][::-1]
        target = side[round(DIVIDER_AT * (len(side) - 1))]
        d.line(_bowed(inflection, target, DIVIDER_SAG))
    # Flames between neighbouring arches: two reversed curves from the shared springing up to the transom.
    for sign in (1.0, -1.0):
        d.line(_ogee((x, ys), (x + sign * FLAME_SPREAD * w, y)))


def _bowed(p: tuple[float, float], q: tuple[float, float], sag: float) -> Pts:
    """Circular arc from ``p`` to ``q`` bowing down (larger y) by ``sag`` of the chord."""
    (px, py), (qx, qy) = p, q
    chord = math.hypot(qx - px, qy - py)
    s = sag * chord
    r = (chord * chord / 4 + s * s) / (2 * s)
    mx, my = (px + qx) / 2, (py + qy) / 2
    nx, ny = -(qy - py) / chord, (qx - px) / chord
    if ny > 0:
        nx, ny = -nx, -ny
    cx, cy = mx + nx * (r - s), my + ny * (r - s)
    t0 = math.atan2(py - cy, px - cx)
    return _arc(cx, cy, r, t0, _turn(t0, math.atan2(qy - cy, qx - cx)))


def _panel(d: Drawing, x0: float, x1: float, top: float, bottom: float) -> None:
    """Trefoil-headed panel light between mullions ``x0``, ``x1`` and transoms ``top``, ``bottom``; solid head spandrels."""
    span = x1 - x0
    r = PANEL_ARCH * span
    ys = top + _arch_rise(span, r) + PANEL_HEAD_GAP * span
    head = _arch(x0, x1, ys, r)
    d.line(head)
    d.solids.append(shapely.box(x0, top, x1, ys).difference(ShapelyPolygon([*head, (x1, bottom), (x0, bottom)])))
    _cusped_lancet(d, x0, x1, ys, bottom, r, PANEL_FOIL)


def _perpendicular(d: Drawing, x: float, y: float, w: float, h: float) -> None:
    """One bay: three tall trefoil-headed lights under six short headed panels, over a band of quatrefoiled squares."""
    pw = w / 3
    frieze = y + h - pw
    transom = y + PANEL_UPPER * pw
    d.line([(x, y), (x, y + h)], SUPERMULLION_SHARE)
    d.line([(x, transom), (x + w, transom)])
    d.line([(x, frieze), (x + w, frieze)])
    for k in range(3):
        x0 = x + k * pw
        if k:
            d.line([(x0, y), (x0, y + h)])
        d.line([(x0 + pw / 2, y), (x0 + pw / 2, transom)])
        _panel(d, x0, x0 + pw / 2, y, transom)
        _panel(d, x0 + pw / 2, x0 + pw, y, transom)
        _panel(d, x0, x0 + pw, transom, frieze)
        cx, cy, half = x0 + pw / 2, frieze + pw / 2, pw / 2
        d.cusped(shapely.box(x0, frieze, x0 + pw, y + h), _foils(cx, cy, half, 4, QUATREFOIL, 0.0))
        d.line(_circle(cx, cy, half))


def _reticulated(d: Drawing, x0: float, y0: float, bays: int, rows: int, w: float, h: float) -> None:
    """Net of cusped ogee units ``w`` wide and ``h`` tall, top nodes on a centred rectangular lattice from ``(x0, y0)``."""
    a, b = w / 2, h / 2
    for j in range(-1, 2 * rows):
        for i in range(-1, 2 * bays + 1):
            if (i + j) % 2:
                continue
            tx, ty = x0 + i * a, y0 + j * b
            top, left, right, bottom = (tx, ty), (tx - a, ty + b), (tx + a, ty + b), (tx, ty + h)
            down_left, down_right = _ogee(top, left), _ogee(top, right)
            d.line(down_left)
            d.line(down_right)
            outline = down_left + _ogee(left, bottom)[1:] + _ogee(right, bottom)[::-1][1:] + down_right[::-1][1:]
            light = ShapelyPolygon(outline)
            # Lobes: one through each ogee point reaching the waist, one tangent to each side at the node.
            c, rs = RETICULATION_POINT * b, RETICULATION_SIDE * a
            foils = shapely.union_all([
                ShapelyPolygon([(tx, ty + c), (tx - a + rs, ty + b), (tx, ty + h - c), (tx + a - rs, ty + b)]),
                _disc(tx, ty + c, c),
                _disc(tx, ty + h - c, c),
                _disc(tx - a + rs, ty + b, rs),
                _disc(tx + a - rs, ty + b, rs),
            ])
            d.cusped(light, foils)


def _rose(d: Drawing, cx: float, cy: float, r: float) -> None:
    """Rose of radius ``r``: a solid moulded rim around an octofoiled hub ringed by ``ROSE_RING`` circles.

    The ring circles are tangent to the hub, to the rim and to each other.
    """
    inner = ROSE_RIM * r
    d.line(_circle(cx, cy, r))
    d.line(_circle(cx, cy, inner))
    d.solids.append(_disc(cx, cy, r).difference(_disc(cx, cy, inner)))
    s = math.sin(math.pi / ROSE_RING)
    hub = inner * (1 - s) / (1 + s)
    ring, at = (inner - hub) / 2, (inner + hub) / 2
    _foiled_circle(d, cx, cy, hub, 8, 0.0)
    for k in range(ROSE_RING):
        t = 2 * math.pi * k / ROSE_RING
        d.line(_circle(cx + at * math.cos(t), cy + at * math.sin(t), ring))


def _layout(p: TraceryParams) -> tuple[int, int, float, float]:
    """``(bays, rows, unit width, row height)`` fitting whole units across and whole rows down the inner area.

    The unit is a bay, except for ``rose_grid`` where it is one rose, ``ROSE_BAYS`` bays wide.
    """
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    unit = p.bay_mm * (ROSE_BAYS if p.style == "rose_grid" else 1.0)
    bays = max(1, round((x1 - x0) / unit))
    w = (x1 - x0) / bays
    nominal = {
        "geometric": SPRINGING * w + SHAFT * w,
        "flowing": SPRINGING * w + SHAFT * w,
        "perpendicular": (PANEL_TIER + 1) * w / 3,
        "reticulated": RETICULATION * w,
        "rose_grid": w,
    }[p.style]
    rows = max(1, round((y1 - y0) / nominal))
    h = (y1 - y0) / rows
    if p.style in ("geometric", "flowing"):
        h = max(h, (SPRINGING + MIN_SHAFT) * w)
    elif p.style == "perpendicular":
        # Room for the upper panels, the frieze and a tall light's head with a little shaft.
        pw = w / 3
        h = max(h, (PANEL_UPPER + 1) * pw + _arch_rise(pw, PANEL_ARCH * pw) + (PANEL_HEAD_GAP + 0.2) * pw)
    return bays, rows, w, h


def drawing(p: TraceryParams) -> Drawing:
    """Bar centrelines and cusp solids of the whole inner area (bars may run past it; they are clipped)."""
    x0, y0, x1, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    bays, rows, w, h = _layout(p)
    d = Drawing([], [])
    if p.style == "reticulated":
        _reticulated(d, x0, y0, bays, rows, w, h)
    elif p.style == "rose_grid":
        r = min(w, h) / 2
        filler = math.hypot(w, h) / 2 - r
        for j in range(rows + 1):
            for i in range(bays + 1):
                _foiled_circle(d, x0 + i * w, y0 + j * h, filler, 4, 0.0)
                if i < bays and j < rows:
                    _rose(d, x0 + (i + 0.5) * w, y0 + (j + 0.5) * h, r)
    else:
        bay = {"geometric": _geometric, "flowing": _flowing, "perpendicular": _perpendicular}[p.style]
        for j in range(rows + 1):
            d.line([(x0, y0 + j * h), (x1, y0 + j * h)])
            # One bay past the right edge closes the last bay with its mullion and spandrel ornament.
            for i in range(bays + 1):
                if j < rows:
                    bay(d, x0 + i * w, y0 + j * h, w, h)
    return d


def bars(p: TraceryParams) -> BaseGeometry:
    """The black stone: every bar stroked to its width and every cusp solid grown by half a bar, clipped to the inner area."""
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    d = drawing(p)
    reach = inner.buffer(p.bar_mm * SUPERMULLION_SHARE)
    strokes = []
    for factor in sorted({f for _, f in d.lines}):
        lines = [LineString(pts) for pts, f in d.lines if f == factor]
        strokes.append(shapely.multilinestrings(lines).intersection(reach).buffer(factor * p.bar_mm / 2, quad_segs=BAR_QUAD_SEGS))
    solids = shapely.union_all([s for s in d.solids if not s.is_empty]).intersection(reach)
    strokes.append(solids.buffer(p.bar_mm / 2, quad_segs=BAR_QUAD_SEGS))
    return shapely.union_all(strokes).intersection(inner)


def _validate(p: TraceryParams) -> None:
    if p.bar_mm < p.min_feature_mm:
        raise ValueError(f"bar_mm {p.bar_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use bar_mm >= {p.min_feature_mm:g}")
    if p.bay_mm < MIN_BAY_BARS * p.bar_mm:
        raise ValueError(
            f"bay_mm {p.bay_mm:g} leaves no room for foils between {p.bar_mm:g} mm bars;"
            f" use bay_mm >= {MIN_BAY_BARS * p.bar_mm:g} or a thinner bar_mm"
        )


def generate(params: TraceryParams) -> Pattern:
    """Build the tracery of ``params.style``; raises ``ValueError`` if the rules cannot be met."""
    p = params
    _validate(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    found = strokes_to_holes(bars(p), inner, radius_mm=fillet_radius(p.min_gap_mm / 2, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    # Specks of glass (light tips cut off by the opening, slivers between tangent bars) stay stone.
    least = MIN_LIGHT_GAPS * p.min_gap_mm**2
    kept = [(h, area) for h in found if (area := ShapelyPolygon(h).area) >= least]
    holes = [h for h, _ in kept]
    material = 1 - sum(area for _, area in kept) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"style {p.style!r} with bay_mm {p.bay_mm:g} and bar_mm {p.bar_mm:g} leaves {material:.0%} material"
            f" (allowed {low:.0%}-{high:.0%}); use a larger bay_mm or a thinner bar_mm"
        )
    bays, rows, w, _ = _layout(p)
    meta: dict[str, object] = {
        "style": p.style,
        "bay_mm": round(w / ROSE_BAYS if p.style == "rose_grid" else w, 4),
        "bar_mm": round(p.bar_mm, 4),
        "bays": bays,
        "rows": rows,
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "tracery", meta)
