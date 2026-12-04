"""Farmland: an aerial view of cultivated land as a stencil, fields cut out between black roads.

Seen from a plane, farmland is a patchwork of fields, each ploughed or sown in its own direction,
separated by roads, hedges and field margins.  The idea comes from the generative sketches
"texas-fields" and "clustered-farmlands" of the shimmers sketch-book
(https://dgtized.github.io/shimmers/); the landscapes follow the agricultural forms described in
https://en.wikipedia.org/wiki/Field_(agriculture), https://en.wikipedia.org/wiki/Center-pivot_irrigation,
https://en.wikipedia.org/wiki/Strip_farming, https://en.wikipedia.org/wiki/Terrace_(earthworks) and
https://en.wikipedia.org/wiki/Vineyard, and the aerial "patchwork quilt" landscape photographs in
Wikimedia Commons, Category:Geometric patterns
(https://commons.wikimedia.org/wiki/Category:Geometric_patterns).  Everything below is implemented
from these descriptions; no code was copied.

Crop rows are white slots (``min_gap + ROW_WHITE_MARGIN_MM`` wide) separated by black rows
(``min_feature + ROW_BLACK_MARGIN_MM``); roads between fields are ``road_mm`` of black.

Landscapes:

* ``patchwork``: a jittered grid of irregular quadrilateral fields, about half of them split in
  two, each sown with crop rows in the direction of one of its edges (narrow, medium or wide
  rows), or left fallow (one white field), planted as an orchard (a lattice of round holes) or
  kept as pasture (solid black);
* ``center_pivot``: circular fields ``field_mm`` apart in a square grid, irrigated by a pivot arm
  (black radial line) over concentric crop rings, split into two or four pie slices with their own
  rows, harvested (white disk with the arm) or holding four small circles; the corner patches
  between the circles are hatched diagonally or left fallow;
* ``strip_farming``: contour strips ``field_mm`` wide following a smooth meandering field (level
  bands of a tilted plane plus low-frequency waves whose slope is bounded, so the strips never
  close into loops and their width varies at most by ``(1 + WAVE_SLOPE) / (1 - WAVE_SLOPE)``),
  alternately sown with contour rows (narrow, dashed or wide) and ploughed across the slope, left
  fallow or under grass (black);
* ``terraces``: stepped hillside terraces: elliptic hill cones (slope <= 1, blended by a smooth
  maximum, so every terrace is at least one step wide) cut into level bands, each band a white
  platform behind a black riser ``road_mm`` wide; closed rings around hilltops are opened by a black
  stairway running downhill from the ring to the next riser;
* ``vineyard``: rectangular blocks from a random binary subdivision, each densely planted with
  narrow vine rows along or across the block or at a diagonal, young blocks with rows broken into
  staked dashes.

Why the contest rules hold.  Every candidate white shape lies in a field inset by half a road from
its cell, so shapes of different fields are at least ``road_mm`` apart, and rows within a field are
one black row apart.  Each shape is opened with a disk of radius >= min_gap / 2 (narrow slivers at
field corners vanish, pieces one opening splits apart are kept min_feature apart) and its interior
rings are filled, so holes are simply connected and wide enough; finally holes closer than
min_feature to a larger hole are dropped.  Disjoint, simply connected holes in the solid inner
rectangle leave the material one region with the frame.  The material fraction is checked against
the coverage range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from contourpy import FillType, contour_generator
from shapely import box
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import FILLET_MARGIN_MM, QUAD_SEGS, fillet_radius, hole_pattern, inner_bounds, inner_box, open_holes, separated
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)
from decor_plate.validate import COVERAGE_RANGE

Landscape = Literal["patchwork", "center_pivot", "strip_farming", "terraces", "vineyard"]

ROW_WHITE_MARGIN_MM = 0.6
"""A crop-row slot is this much wider than the minimum gap."""

ROW_BLACK_MARGIN_MM = 0.3
"""A black row between slots is this much wider than the minimum feature."""

VINE_WHITE_MARGIN_MM = 0.4
"""A vine-row slot is this much wider than the minimum gap (vineyards are planted densely)."""

CORNER_MM = 0.4
"""Fillet radius of hole corners (raised to min_gap / 2 by ``fillet_radius``)."""

MIN_FIELD_ROWS = 3.0
"""``field_mm`` must hold at least this many crop-row pitches plus a road."""

MAX_FIELD_FRACTION = 0.5
"""``field_mm`` may be at most this fraction of the shorter inner side, so fields repeat across the sheet."""

JITTER = 0.22
"""Random shift of the patchwork grid nodes in fields; below 0.25 the quadrilaterals stay simple."""

SPLIT_CHANCE = 0.5
"""Chance that a patchwork field is split in two."""

PATCH_FILLS = (("rows", 0.6), ("fallow", 0.15), ("orchard", 0.15), ("pasture", 0.1))
"""Fills of a patchwork field and their chances."""

ROW_SCALES = (1.0, 1.5, 2.2)
"""Slot widths of the patchwork crops relative to the basic slot."""

PIVOT_FILLS = (("rings", 0.4), ("pie", 0.3), ("harvested", 0.15), ("quad", 0.15))
"""Fills of a center-pivot cell and their chances."""

WAVES = 2
"""Sinusoids in the strip-farming field; they travel roughly along the strips so the strips meander."""

WAVE_SLOPE = 0.5
"""Bound on the slope of the strip-farming waves (sum of amplitude times wavenumber)."""

WAVE_LENGTHS = (1.5, 5.0)
"""Range of wavelengths of the strip-farming waves in ``field_mm``."""

STRIP_FILLS = ("rows", "dashed", "wide", "cross", "fallow", "grass")
"""Fills of the strips: even strips are sown with contour rows (narrow, dashed or wide), odd strips
between them are ploughed across the slope, fallow or under grass (black)."""

GRID_MM = 0.5
"""Sampling step of the strip-farming and terrace fields for contouring."""

HILL_SPACING = 2.0
"""Hill lattice spacing in ``field_mm``."""

HILL_SQUASH = (0.55, 1.0)
"""Range of the shorter-axis scale of the elliptic hill cones (the longer axis has slope 1)."""

HILL_BLEND = 0.125
"""Temperature of the smooth maximum blending the hill cones, in ``field_mm``."""

TERRACE_WOBBLE = 0.15
"""Slope bound of the sinusoid that makes the terrace contours meander."""

TERRACE_FIELDS = 5.0
"""The terrace step (platform plus riser, where the ground has slope 1) is ``field_mm / TERRACE_FIELDS`` ..."""

TERRACE_SLOTS = 2.0
"""... but at least ``road_mm`` plus this many basic slots."""

VINE_SPLIT = 1.6
"""A vineyard block longer than this many ``field_mm`` is always split; shorter ones of at least one
``field_mm`` are split by chance."""

VINE_ANGLES = (0.0, 90.0, 0.0, 90.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0)
"""Row directions of the vineyard blocks relative to the x axis (degrees)."""

YOUNG_CHANCE = 0.25
"""Chance that a vineyard block holds young vines (rows broken into dashes)."""


@dataclass(frozen=True)
class FarmlandParams:
    landscape: Landscape = "patchwork"  # patchwork (quadrilateral fields of crop rows), center_pivot (circle grid), strip_farming (contour strips), terraces (stepped hill terraces), vineyard (blocks of vine rows)
    field_mm: float = 30.0  # typical field size: quad / circle / strip / block size, terrace hills are twice as far apart
    road_mm: float = 2.0  # black road or hedge between fields
    seed: int = 0  # random layout
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Rows:
    slot: float  # white crop-row width
    black: float  # black row width

    @property
    def pitch(self) -> float:
        return self.slot + self.black


def _parts(geom: BaseGeometry) -> list[ShapelyPolygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, ShapelyPolygon):
        return [geom]
    return [g for g in getattr(geom, "geoms", ()) if isinstance(g, ShapelyPolygon) and not g.is_empty]


def _validate(p: FarmlandParams) -> tuple[float, float, float, float]:
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if p.min_feature_mm <= 0 or p.min_gap_mm <= 0:
        raise ValueError("min_feature_mm and min_gap_mm must be positive")
    if p.road_mm < p.min_feature_mm:
        raise ValueError(
            f"road_mm {p.road_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use road_mm >= {p.min_feature_mm:g}"
        )
    rows = _basic_rows(p)
    need = MIN_FIELD_ROWS * rows.pitch + p.road_mm
    if p.field_mm < need:
        raise ValueError(
            f"field_mm {p.field_mm:g} holds fewer than {MIN_FIELD_ROWS:g} crop rows of {rows.pitch:g} mm and a"
            f" {p.road_mm:g} mm road; use field_mm >= {math.ceil(need * 10) / 10:g}"
        )
    if p.road_mm > p.field_mm / 4:
        raise ValueError(f"road_mm {p.road_mm:g} is more than a quarter of field_mm; use road_mm <= {p.field_mm / 4:g}")
    x0, y0, x1, y1 = bounds
    most = MAX_FIELD_FRACTION * min(x1 - x0, y1 - y0)
    if p.field_mm > most:
        raise ValueError(
            f"field_mm {p.field_mm:g} leaves fewer than two fields across the {x1 - x0:g} x {y1 - y0:g} mm inner area;"
            f" use field_mm <= {math.floor(most * 10) / 10:g}"
        )
    return bounds


def _basic_rows(p: FarmlandParams) -> _Rows:
    return _Rows(p.min_gap_mm + ROW_WHITE_MARGIN_MM, p.min_feature_mm + ROW_BLACK_MARGIN_MM)


def _stripes(
    region: BaseGeometry,
    angle: float,
    rows: _Rows,
    *,
    phase: float = 0.0,
    dash: float | None = None,
    round_dots: bool = False,
) -> list[BaseGeometry]:
    """White crop rows of ``rows.slot`` every ``rows.pitch`` running at ``angle`` (radians), clipped to ``region``.

    With ``dash`` the rows are broken into dashes ``dash`` long, one black row apart, staggered by
    half a dash on every other row; ``round_dots`` turns each dash into a disk ``rows.slot`` wide.
    """
    if region.is_empty:
        return []
    c, s = math.cos(angle), math.sin(angle)
    cx, cy = region.centroid.x, region.centroid.y
    pts = shapely.get_coordinates(region) - (cx, cy)
    u = pts @ (c, s)  # along the rows
    v = pts @ (-s, c)  # across the rows
    v_start = math.floor((v.min() - phase) / rows.pitch) * rows.pitch + phase
    vs = np.arange(v_start, v.max(), rows.pitch)
    u0, u1 = u.min() - 1.0, u.max() + 1.0
    if dash is None:
        spans = [(np.full(vs.size, u0), np.full(vs.size, u1), vs)]
    else:
        step = dash + rows.black
        k = np.arange(math.floor(u0 / step) - 1, math.ceil(u1 / step) + 1)
        uu = k[None, :] * step + np.where(np.arange(vs.size) % 2, step / 2, 0.0)[:, None]
        vv = np.broadcast_to(vs[:, None], uu.shape)
        spans = [(uu.ravel(), uu.ravel() + dash, vv.ravel())]
    shapes: list[BaseGeometry] = []
    for a, b, v0 in spans:
        if round_dots:
            mu, mv = (a + b) / 2, v0 + rows.slot / 2
            centres = shapely.points(cx + mu * c - mv * s, cy + mu * s + mv * c)
            cells = shapely.buffer(centres, rows.slot / 2, quad_segs=QUAD_SEGS)
        else:
            corner_u = np.stack([a, b, b, a], axis=1)
            corner_v = np.stack([v0, v0, v0 + rows.slot, v0 + rows.slot], axis=1)
            xs = cx + corner_u * c - corner_v * s
            ys = cy + corner_u * s + corner_v * c
            cells = shapely.polygons(np.stack([xs, ys], axis=2))
        hit = shapely.intersects(cells, region)
        clipped = shapely.intersection(cells[hit], region)
        shapes.extend(g for g in clipped if not g.is_empty)
    return shapes


def _choose(rng: np.random.Generator, options: tuple[tuple[str, float], ...]) -> str:
    names, weights = zip(*options, strict=True)
    return str(rng.choice(names, p=np.array(weights) / sum(weights)))


def _edge_angle(poly: ShapelyPolygon, rng: np.random.Generator) -> float:
    """Direction of a random exterior edge of ``poly``, possibly turned by a right angle."""
    ring = np.asarray(poly.exterior.coords)
    edges = np.diff(ring, axis=0)
    long = edges[np.hypot(edges[:, 0], edges[:, 1]) > 1e-6]
    dx, dy = long[rng.integers(len(long))]
    return math.atan2(dy, dx) + (math.pi / 2 if rng.random() < 0.5 else 0.0)


# --- patchwork -------------------------------------------------------------------------------


def _patchwork(p: FarmlandParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> list[BaseGeometry]:
    x0, y0, x1, y1 = bounds
    f = p.field_mm
    nx, ny = math.ceil((x1 - x0) / f) + 2, math.ceil((y1 - y0) / f) + 2
    gx = x0 - f + np.arange(nx + 1)[None, :] * f + rng.uniform(-JITTER, JITTER, (ny + 1, nx + 1)) * f
    gy = y0 - f + np.arange(ny + 1)[:, None] * f + rng.uniform(-JITTER, JITTER, (ny + 1, nx + 1)) * f
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    base = _basic_rows(p)
    shapes: list[BaseGeometry] = []
    for j in range(ny):
        for i in range(nx):
            quad = [(gx[j, i], gy[j, i]), (gx[j, i + 1], gy[j, i + 1]), (gx[j + 1, i + 1], gy[j + 1, i + 1]), (gx[j + 1, i], gy[j + 1, i])]
            cells = [quad]
            if rng.random() < SPLIT_CHANCE:
                t, u = rng.uniform(0.35, 0.65, 2)
                a, b, c, d = (np.array(q) for q in quad)
                if rng.random() < 0.5:  # split the top and bottom edges
                    m, n = a + t * (b - a), d + u * (c - d)
                    cells = [[a, m, n, d], [m, b, c, n]]
                else:  # split the left and right edges
                    m, n = a + t * (d - a), b + u * (c - b)
                    cells = [[a, b, n, m], [m, n, c, d]]
            for cell in cells:
                field = ShapelyPolygon(cell)
                room = field.intersection(inner).buffer(-p.road_mm / 2, join_style="mitre")
                fill = _choose(rng, PATCH_FILLS)
                angle = _edge_angle(field, rng)
                if room.is_empty or fill == "pasture":
                    continue
                if fill == "fallow":
                    shapes.append(room)
                elif fill == "orchard":
                    dots = _Rows(base.slot * 1.3, base.black * 1.4)
                    shapes += _stripes(room, angle, dots, dash=dots.slot, round_dots=True, phase=rng.uniform(0, dots.pitch))
                else:
                    rows = _Rows(base.slot * float(rng.choice(ROW_SCALES)), base.black)
                    shapes += _stripes(room, angle, rows, phase=rng.uniform(0, rows.pitch))
    return shapes


# --- center pivot ----------------------------------------------------------------------------


def _pivot(
    centre: tuple[float, float], radius: float, fill: str, p: FarmlandParams, inner: ShapelyPolygon, rng: np.random.Generator
) -> list[BaseGeometry]:
    """White shapes of one irrigated circle of ``radius`` around ``centre``."""
    base = _basic_rows(p)
    cx, cy = centre
    disk = Point(cx, cy).buffer(radius, quad_segs=4 * QUAD_SEGS).intersection(inner)
    if disk.is_empty:
        return []
    theta = rng.uniform(0, 2 * math.pi)
    reach = radius + p.road_mm
    arm = LineString([(cx, cy), (cx + reach * math.cos(theta), cy + reach * math.sin(theta))]).buffer(
        base.black / 2, quad_segs=QUAD_SEGS
    )
    if fill == "harvested":
        return [disk.difference(arm)]
    if fill == "pie":
        n = int(rng.choice((2, 4)))
        spokes = shapely.union_all(
            [
                LineString([(cx, cy), (cx + reach * math.cos(theta + k * 2 * math.pi / n), cy + reach * math.sin(theta + k * 2 * math.pi / n))]).buffer(
                    p.road_mm / 2, quad_segs=QUAD_SEGS
                )
                for k in range(n)
            ]
        )
        shapes: list[BaseGeometry] = []
        for k, slice_ in enumerate(_parts(disk.difference(spokes))):
            rows = _Rows(base.slot * float(rng.choice(ROW_SCALES[:2])), base.black)
            angle = theta + (k + 0.5) * 2 * math.pi / n + (math.pi / 2 if k % 2 else 0.0)
            shapes += _stripes(slice_, angle, rows, phase=rng.uniform(0, rows.pitch))
        return shapes
    # rings: concentric crop rings around a black pivot hub, opened by the arm
    hub = base.black * 1.5
    rings = []
    r = hub
    while r + base.slot <= radius + 1e-9:
        ring = Point(cx, cy).buffer(r + base.slot, quad_segs=4 * QUAD_SEGS).difference(Point(cx, cy).buffer(r, quad_segs=4 * QUAD_SEGS))
        rings.append(ring.intersection(disk).difference(arm))
        r += base.pitch
    if radius - (r - base.black) >= p.min_gap_mm + CORNER_MM:  # outermost partial ring up to the edge
        rings.append(disk.difference(Point(cx, cy).buffer(r, quad_segs=4 * QUAD_SEGS)).difference(arm))
    return rings


def _center_pivot(p: FarmlandParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> list[BaseGeometry]:
    x0, y0, x1, y1 = bounds
    f = p.field_mm
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    nx, ny = math.ceil((x1 - x0) / f) + 1, math.ceil((y1 - y0) / f) + 1
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    xs = mx + (np.arange(nx) - (nx - 1) / 2) * f
    ys = my + (np.arange(ny) - (ny - 1) / 2) * f
    radius = (f - p.road_mm) / 2
    shapes: list[BaseGeometry] = []
    disks = []
    for cy in ys:
        for cx in xs:
            disks.append(Point(cx, cy).buffer(radius + p.road_mm, quad_segs=4 * QUAD_SEGS))
            fill = _choose(rng, PIVOT_FILLS)
            if fill == "quad":
                small = (f / 2 - p.road_mm) / 2
                for ox in (-f / 4, f / 4):
                    for oy in (-f / 4, f / 4):
                        sub = str(rng.choice(("rings", "harvested")))
                        shapes += _pivot((cx + ox, cy + oy), small, sub, p, inner, rng)
            else:
                shapes += _pivot((cx, cy), radius, fill, p, inner, rng)
    base = _basic_rows(p)
    corners = inner.difference(shapely.union_all(disks))
    for patch in _parts(corners):
        if rng.random() < 0.3:
            shapes.append(patch)
        else:
            shapes += _stripes(patch, rng.choice((1, -1)) * math.pi / 4, base, phase=rng.uniform(0, base.pitch))
    return shapes


# --- contoured fields ------------------------------------------------------------------------


def _grid(bounds: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = bounds
    x = np.linspace(x0, x1, max(2, math.ceil((x1 - x0) / GRID_MM) + 1))
    y = np.linspace(y0, y1, max(2, math.ceil((y1 - y0) / GRID_MM) + 1))
    return x, y


def _bands(generator, lo: float, hi: float) -> list[ShapelyPolygon]:  # noqa: ANN001 - contourpy generator
    """Polygons (with holes) where ``lo <= z < hi``."""
    points, offsets = generator.filled(lo, hi)
    out: list[ShapelyPolygon] = []
    for pts, offs in zip(points, offsets, strict=True):
        rings = [pts[offs[k] : offs[k + 1]] for k in range(len(offs) - 1)]
        rings = [r for r in rings if len(r) >= 4]
        if not rings:
            continue
        poly = shapely.make_valid(ShapelyPolygon(rings[0], rings[1:]))
        out += _parts(poly)
    return out


def _open_rings(poly: ShapelyPolygon, width: float, far: float, radius: float) -> list[ShapelyPolygon]:
    """Cut every interior ring of ``poly`` open with a black stairway running down (+y) to the next boundary.

    The black islands inside the rings are first opened with ``radius`` (``min_feature / 2``), so a
    hilltop too small or too pointed for the minimum feature turns white instead of leaving a thin spike.
    """
    islands = [ShapelyPolygon(r).buffer(-radius).buffer(radius, quad_segs=QUAD_SEGS) for r in poly.interiors]
    solid = shapely.union_all([g for g in islands if not g.is_empty])
    todo, done = _parts(ShapelyPolygon(poly.exterior).difference(solid)), []
    while todo:
        shape = todo.pop()
        if not shape.interiors:
            done.append(shape)
            continue
        ring = np.asarray(shape.interiors[0].coords)
        x, y = ring[np.argmax(ring[:, 1])]
        start = Point(x, y)
        ray = LineString([(x, y - width), (x, y + far)])
        pieces = [g for g in getattr(ray.intersection(shape), "geoms", [ray.intersection(shape)]) if isinstance(g, LineString) and not g.is_empty]
        if not pieces:
            done.append(ShapelyPolygon(shape.exterior))  # degenerate ring: fill it
            continue
        piece = min(pieces, key=lambda g: g.distance(start))
        y_end = max(c[1] for c in piece.coords)
        stair = LineString([(x, y - width), (x, y_end + width)]).buffer(width / 2, quad_segs=QUAD_SEGS)
        before = len(shape.interiors)
        cut = _parts(shape.difference(stair))
        if sum(len(c.interiors) for c in cut) >= before:  # no progress (numerical edge case): fill the rings
            done += [ShapelyPolygon(c.exterior) for c in cut]
            continue
        todo += cut
    return done


def _strip_farming(p: FarmlandParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> list[BaseGeometry]:
    x, y = _grid(bounds)
    xx, yy = np.meshgrid(x, y)
    tilt = rng.uniform(0, math.pi)
    u = xx * math.cos(tilt) + yy * math.sin(tilt)
    lengths = rng.uniform(*WAVE_LENGTHS, WAVES) * p.field_mm
    weights = rng.uniform(0.3, 1.0, WAVES)
    amps = weights / weights.sum() * WAVE_SLOPE * lengths / (2 * math.pi)  # sum(amp * wavenumber) = WAVE_SLOPE
    for amp, length in zip(amps, lengths, strict=True):
        direction = tilt + math.pi / 2 + rng.uniform(-0.5, 0.5)
        k = 2 * math.pi / length
        u += amp * np.sin(k * (xx * math.cos(direction) + yy * math.sin(direction)) + rng.uniform(0, 2 * math.pi))
    generator = contour_generator(x, y, u, fill_type=FillType.OuterOffset)
    base = _basic_rows(p)
    stretch = 1 + WAVE_SLOPE  # |grad u| <= stretch, so a u-width of w * stretch is >= w mm everywhere
    strip_u = p.field_mm
    lo = math.floor(u.min() / strip_u - rng.uniform(0, 1)) * strip_u
    shapes: list[BaseGeometry] = []
    for k, start in enumerate(np.arange(lo, u.max(), strip_u)):
        fill = str(rng.choice(STRIP_FILLS[:3])) if k % 2 == 0 else str(rng.choice(STRIP_FILLS[3:]))
        strips = [s.buffer(-p.road_mm / 2, join_style="mitre") for s in _bands(generator, start, start + strip_u)]
        if fill == "grass":
            continue
        if fill == "fallow":
            shapes += strips
            continue
        room = shapely.union_all(strips)
        if fill == "cross":
            shapes += _stripes(room, tilt, base, phase=rng.uniform(0, base.pitch))
            continue
        rows = _Rows(base.slot * (ROW_SCALES[2] if fill == "wide" else 1.0), base.black)
        cuts = None
        if fill == "dashed":
            ladder = _stripes(room, tilt, _Rows(p.field_mm / 2, base.black), phase=rng.uniform(0, p.field_mm))
            cuts = shapely.union_all(ladder) if ladder else None
        a = start + p.road_mm / 2 * stretch
        while a < start + strip_u:
            for band in _bands(generator, a, a + rows.slot * stretch):
                piece = band.intersection(room)
                shapes.append(piece.intersection(cuts) if cuts is not None else piece)
            a += rows.pitch * stretch
    return shapes


def _terraces(p: FarmlandParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> list[BaseGeometry]:
    """Level bands of hills shaped as elliptic cones (slope <= 1) blended by a smooth maximum.

    The smooth maximum of 1-Lipschitz cones is 1-Lipschitz and the wobble adds at most
    ``TERRACE_WOBBLE``, so a level step of ``step`` is at least ``step / (1 + TERRACE_WOBBLE)`` mm wide.
    """
    x0, y0, x1, y1 = bounds
    x, y = _grid(bounds)
    xx, yy = np.meshgrid(x, y)
    spacing = HILL_SPACING * p.field_mm
    blend = HILL_BLEND * p.field_mm
    cones = []
    for j in range(-1, math.ceil((y1 - y0) / (spacing * math.sqrt(3) / 2)) + 2):
        for i in range(-1, math.ceil((x1 - x0) / spacing) + 2):
            hx = x0 + (i + 0.5 * (j % 2) + rng.uniform(-0.3, 0.3)) * spacing
            hy = y0 + (j + rng.uniform(-0.3, 0.3)) * spacing * math.sqrt(3) / 2
            turn = rng.uniform(0, math.pi)
            squash = rng.uniform(*HILL_SQUASH)
            qa = (xx - hx) * math.cos(turn) + (yy - hy) * math.sin(turn)
            qb = (yy - hy) * math.cos(turn) - (xx - hx) * math.sin(turn)
            cones.append(rng.uniform(0, p.field_mm) - np.hypot(qa, squash * qb))
    stack = np.stack(cones)
    top = stack.max(axis=0)
    h = top + blend * np.log(np.exp((stack - top) / blend).sum(axis=0))
    wave = p.field_mm * rng.uniform(*WAVE_LENGTHS)
    direction = rng.uniform(0, 2 * math.pi)
    h += TERRACE_WOBBLE * wave / (2 * math.pi) * np.sin(
        2 * math.pi / wave * (xx * math.cos(direction) + yy * math.sin(direction)) + rng.uniform(0, 2 * math.pi)
    )
    step = max(p.field_mm / TERRACE_FIELDS, p.road_mm + TERRACE_SLOTS * _basic_rows(p).slot)
    generator = contour_generator(x, y, h, fill_type=FillType.OuterOffset)
    far = y1 - y0 + 2 * p.road_mm
    shapes: list[BaseGeometry] = []
    level = h.min() - rng.uniform(0, step)
    while level < h.max():
        for band in _bands(generator, level, level + step):
            platform = band.buffer(-p.road_mm / 2, join_style="mitre")
            for part in _parts(platform):
                shapes += _open_rings(part, p.road_mm, far, p.min_feature_mm / 2 + FILLET_MARGIN_MM)
        level += step
    return shapes


# --- vineyard --------------------------------------------------------------------------------


def _blocks(rect: tuple[float, float, float, float], f: float, rng: np.random.Generator) -> list[tuple[float, float, float, float]]:
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    side = max(w, h)
    if side <= f or (side <= VINE_SPLIT * f and rng.random() < 0.5):
        return [rect]
    t = rng.uniform(0.35, 0.65)
    if w >= h:
        xm = x0 + t * w
        return _blocks((x0, y0, xm, y1), f, rng) + _blocks((xm, y0, x1, y1), f, rng)
    ym = y0 + t * h
    return _blocks((x0, y0, x1, ym), f, rng) + _blocks((x0, ym, x1, y1), f, rng)


def _vineyard(p: FarmlandParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> list[BaseGeometry]:
    vines = _Rows(p.min_gap_mm + VINE_WHITE_MARGIN_MM, p.min_feature_mm + ROW_BLACK_MARGIN_MM)
    shapes: list[BaseGeometry] = []
    for rect in _blocks(bounds, p.field_mm, rng):
        room = box(*rect).buffer(-p.road_mm / 2, join_style="mitre")
        angle = math.radians(float(rng.choice(VINE_ANGLES)))
        dash = p.field_mm / 3 if rng.random() < YOUNG_CHANCE else None
        shapes += _stripes(room, angle, vines, phase=rng.uniform(0, vines.pitch), dash=dash)
    return shapes


LANDSCAPES = {
    "patchwork": _patchwork,
    "center_pivot": _center_pivot,
    "strip_farming": _strip_farming,
    "terraces": _terraces,
    "vineyard": _vineyard,
}


def generate(params: FarmlandParams) -> Pattern:
    """Build the farmland pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    if p.landscape not in LANDSCAPES:
        raise ValueError(f"unknown landscape {p.landscape!r}; use {', '.join(LANDSCAPES)}")
    bounds = _validate(p)
    rng = np.random.default_rng(p.seed)
    shapes = [g for s in LANDSCAPES[p.landscape](p, bounds, rng) for g in _parts(s)]
    cut = open_holes(
        shapes, inset_mm=0.0, radius_mm=fillet_radius(CORNER_MM, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    polys = [ShapelyPolygon(c) for c in cut]
    holes: list[Polygon] = [cut[i] for i in separated(polys, p.min_feature_mm)]

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    material = 1 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not low <= material <= high:
        raise ValueError(
            f"landscape {p.landscape} with field_mm {p.field_mm:g} and road_mm {p.road_mm:g} leaves {material:.1%}"
            f" material inside the frame (allowed {low:.0%}-{high:.0%}); try another seed or a different field_mm"
        )
    meta: dict[str, object] = {
        "landscape": p.landscape,
        "field_mm": round(p.field_mm, 4),
        "road_mm": round(p.road_mm, 4),
        "seed": p.seed,
        "material": round(material, 4),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "farmland", meta)
