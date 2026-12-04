"""Paisley: repeating boteh (buta) teardrops with curled tips, cut as white shapes from black.

Sources: the boteh / buta, an almond- or cone-shaped floral motif from Iran that became the "paisley"
of Kashmir shawls and of their 19th-century Scottish imitations, as described by the IIAS newsletter
https://www.iias.asia/the-newsletter/article/buteh-paisley-story-global-motif, the Impart encyclopedia
https://imp-art.org/articles/buta, Cooper Hewitt https://www.cooperhewitt.org/2016/07/29/kashmir-to-paisley/
and National Museums Scotland
https://www.nms.ac.uk/discover-catalogue/stories-about-the-south-asian-origins-paisley-pattern; the
textile repeats (interlocking head-to-tail pairs, mirrored rows in a half-drop, dotted borders, nested
outlines) follow the shawl and printed-cotton examples shown there and in the TRC Leiden exhibition
https://trc-leiden.nl/trc-digital-exhibition/index.php/from-buteh-to-paisley/item/267-5-kashmir-and-paisley-shawls.
The motif here is a generic geometric construction, not a copy of any particular shawl.

The boteh: a cubic Bezier spine rises from the centre of a round bulb, leans back and hooks over to
the right; disks centred on the spine, shrinking from the bulb radius to a small tip radius, are
united into a smooth teardrop with a curled tip, which is then closed (dilate, erode) so the notch
under the curl is never a too-thin black wedge. ``s = size_mm`` is the length of the spine's span;
``b = max(BAND_RATIO * s, min_gap + BAND_MARGIN_MM)`` is a white band width and ``line_mm`` the black
line between bands, at bridges and (times ``MOTIF_GAP_LINES``) between motifs.

Styles:

* ``outline``: one white band along the outline, broken by a black bridge, with a white eye dot in the
  bulb; head-to-tail pairs on a half-drop lattice;
* ``filled``: a solid white boteh ringed by a dotted border of small white dots; head-to-tail pairs on
  a half-drop lattice;
* ``nested``: concentric bands (each inset by ``b + line_mm``) as long as the black core left inside
  still holds a few white dots, with bridges alternating between the two sides; head-to-tail pairs;
* ``scattered``: nested, outlined and filled boteh of random size, rotation and handedness thrown at
  random (dart throwing with shrinking size levels) so they never come closer than the motif gap;
* ``rows``: a band around a solid white inner teardrop, in rows that alternate in handedness
  (mirrored) and are shifted by half a repeat (half drop).

The lattice styles find their repeat numerically: the second motif of a pair is turned by 180 degrees
and slid towards the first at several heights until they are ``MOTIF_GAP_LINES * line_mm`` apart, and
the lattice vectors are the smallest shifts that keep copies of the unit as far apart; the most
compact candidate wins. ``seed`` shifts the lattice phase (and drives the scatter).

Why the contest rules hold:

* gap width: every hole is opened with a disk of radius > ``min_gap / 2`` (bands and dots are wider
  than ``min_gap``, so the opening only rounds corners and drops slivers where the sheet edge clips a
  motif);
* feature width: bands of one motif are ``line_mm >= min_feature`` apart, a bridge is ``line_mm`` wide,
  the black core is opened by ``min_feature / 2`` before a band is cut around it, motifs are at least
  ``line_mm`` apart and dots keep ``line_mm`` from every other white; a final ``separated`` /
  ``notch_free`` pass drops anything that would still violate the rule;
* connectivity: every band is cut by a bridge from each black region it encloses, so each hole is
  simply connected (interior rings would be filled as cut anyway); disjoint simply connected holes
  inside the solid inner rectangle leave the material as one region with the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    QUAD_SEGS,
    coords,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    notch_free,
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
from decor_plate.validate import COVERAGE_RANGE

SPINE = ((0.0, 0.2), (-0.15, -0.45), (0.35, -0.9), (0.45, -0.45))
"""Cubic Bezier control points of the boteh spine in units of ``size_mm`` (y down, tip curls right)."""

BULB_RATIO = 0.34
"""Bulb radius as a fraction of ``size_mm``."""

TIP_RATIO = 0.035
"""Tip radius as a fraction of ``size_mm`` (clamped so the opening keeps the tip)."""

TAPER = 1.9
"""Exponent of the disk radius falling from bulb to tip along the spine."""

SPINE_SAMPLES = 90
"""Disks along the spine."""

BAND_RATIO = 0.065
"""White band width as a fraction of ``size_mm``."""

BAND_MARGIN_MM = 0.3
"""Extra width of the narrowest bands over ``min_gap``."""

DOT_RATIO = 0.045
"""White dot radius as a fraction of ``size_mm``."""

DOT_MARGIN_MM = 0.15
"""Extra radius of the smallest dots over ``min_gap / 2``."""

MOTIF_GAP_LINES = 1.5
"""Distance between motifs in ``line_mm``."""

MAX_BANDS = 6
"""Most concentric bands of a nested boteh."""

CORE_DOTS = 3
"""Most white dots in the black core of a nested boteh."""

BRIDGE_ANGLE = math.radians(200.0)
"""Direction of the first band's bridge from the bulb (pointing left, slightly down)."""

SIMPLIFY_MM = 0.01
"""Outline simplification tolerance."""

FOOTPRINT_SIMPLIFY_MM = 0.05
"""Simplification of motif footprints used to find the repeat (added to the required distance)."""

SHIFT_STEP_MM = 1.0
"""Coarse step of the repeat search before bisection."""

SHIFT_BISECT = 8
"""Bisection steps refining a repeat shift."""

PAIR_HEIGHTS = 13
"""Vertical offsets tried for the second motif of a head-to-tail pair."""

MIN_SIZE_LINES = 10.0
"""``size_mm`` must be at least this many ``max(line_mm, min_gap)``."""

FILLED_MIN_LINES = 6.0
"""Smallest scattered (filled) boteh in ``max(line_mm, min_gap)``."""

SCATTER_LEVEL_RATIO = 0.85
"""Ratio between successive scatter size levels."""

SCATTER_SMALLEST = 0.3
"""Smallest scatter level as a fraction of ``size_mm``."""

SCATTER_POOL = 4
"""Prototype motifs per scatter level."""

SCATTER_PATIENCE = 300
"""A scatter level ends after this many rejected throws in a row."""

NESTED_MIN_BANDS = 2
"""A scattered motif is drawn nested only if at least this many bands fit, else outlined or filled."""

COVERAGE_MARGIN = 0.01
"""White fraction kept above the coverage rule's minimum, against rasterization rounding."""


@dataclass(frozen=True)
class PaisleyParams:
    style: Literal["outline", "filled", "nested", "scattered", "rows"] = "nested"  # boteh drawing and repeat
    size_mm: float = 40.0  # boteh size (spine span); scattered motifs shrink down to 40 % of it
    line_mm: float = 1.8  # black line between bands and at bridges (motifs keep 1.5x apart)
    seed: int = 0  # lattice phase / random scatter
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Kit:
    line: float  # black line width
    gap: float  # distance between motifs
    open_r: float  # opening radius of every hole
    close_r: float  # closing radius of the boteh outline
    core_r: float  # opening radius of black cores
    band_min: float  # narrowest band
    dot_min: float  # smallest dot radius
    feature: float  # min black width


@dataclass(frozen=True)
class _Motif:
    holes: list[ShapelyPolygon]  # finished white shapes, local frame (bulb centre at the origin)
    footprint: ShapelyPolygon | BaseGeometry  # simplified union of the holes, for spacing


def _kit(p: PaisleyParams) -> _Kit:
    return _Kit(
        line=p.line_mm,
        gap=MOTIF_GAP_LINES * p.line_mm,
        open_r=fillet_radius(0.0, p.min_gap_mm),
        close_r=p.line_mm / 2 + FILLET_MARGIN_MM,
        core_r=p.min_feature_mm / 2 + FILLET_MARGIN_MM,
        band_min=p.min_gap_mm + BAND_MARGIN_MM,
        dot_min=p.min_gap_mm / 2 + DOT_MARGIN_MM,
        feature=p.min_feature_mm,
    )


def _validate(p: PaisleyParams, kit: _Kit) -> None:
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if p.min_feature_mm <= 0 or p.min_gap_mm <= 0:
        raise ValueError("min_feature_mm and min_gap_mm must be positive")
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is below min_feature_mm {p.min_feature_mm:g}; use line_mm >= {p.min_feature_mm:g}")
    smallest = MIN_SIZE_LINES * max(p.line_mm, p.min_gap_mm)
    if p.size_mm < smallest:
        raise ValueError(f"size_mm {p.size_mm:g} is too small for line_mm {p.line_mm:g}; use size_mm >= {smallest:g}")
    largest = min(x1 - x0, y1 - y0)
    if p.size_mm > largest:
        raise ValueError(
            f"size_mm {p.size_mm:g} does not fit the {x1 - x0:g} x {y1 - y0:g} mm inner area; use size_mm <= {largest:g}"
        )


def _bezier(points: tuple[tuple[float, float], ...], n: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n)[:, None]
    p = np.asarray(points, dtype=float)
    xy = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3]
    return xy, t[:, 0]


def _boteh(s: float, kit: _Kit) -> ShapelyPolygon:
    """Smooth teardrop with a curled tip, bulb centre at the origin."""
    xy, t = _bezier(SPINE, SPINE_SAMPLES)
    tip = max(TIP_RATIO * s, kit.open_r + BAND_MARGIN_MM / 2)
    radii = BULB_RATIO * s * (1 - t) ** TAPER + tip * t
    disks = shapely.buffer(shapely.points(xy * s), np.maximum(radii, tip), quad_segs=QUAD_SEGS)
    body = shapely.union_all(disks)
    closed = body.buffer(kit.close_r, quad_segs=QUAD_SEGS).buffer(-kit.close_r, quad_segs=QUAD_SEGS)
    return ShapelyPolygon(closed.exterior).simplify(SIMPLIFY_MM)


def _parts(geom: BaseGeometry) -> list[ShapelyPolygon]:
    return [g for g in getattr(geom, "geoms", [geom]) if isinstance(g, ShapelyPolygon) and not g.is_empty]


def _centre(region: BaseGeometry) -> np.ndarray:
    """Centre of the largest disk inside ``region``."""
    return np.asarray(shapely.maximum_inscribed_circle(region, 0.05).coords[0])


def _band(outer: BaseGeometry, b: float, angle: float, kit: _Kit) -> tuple[BaseGeometry, BaseGeometry]:
    """``(band, core)``: white band of width ``b`` inside ``outer`` cut by a bridge from each core part."""
    core = outer.buffer(-b, quad_segs=QUAD_SEGS).buffer(-kit.core_r).buffer(kit.core_r, quad_segs=QUAD_SEGS)
    band = outer.difference(core)
    reach = 4 * math.sqrt(outer.envelope.area) + 1.0
    direction = np.array([math.cos(angle), math.sin(angle)])
    rim = outer.exterior if isinstance(outer, ShapelyPolygon) else outer.boundary
    for k, part in enumerate(sorted(_parts(core), key=lambda g: -g.area)):
        c = _centre(part)
        if k:  # side pockets (e.g. under the curl) open the short way out
            near = np.asarray(shapely.shortest_line(Point(*c), rim).coords[1])
            end = near + (near - c) / max(float(np.linalg.norm(near - c)), 1e-9) * b
        else:
            end = c + reach * direction
        bridge = LineString([c, end]).buffer(kit.line / 2, cap_style="flat")
        band = band.difference(bridge)
    return band, core


def _pick_dots(region: BaseGeometry, r: float, count: int, kit: _Kit) -> list[ShapelyPolygon]:
    """Up to ``count`` dots of radius ``r`` centred in ``region``, ``line`` apart, spread out greedily."""
    if region.is_empty or count <= 0:
        return []
    centres = [_centre(region)]
    x0, y0, x1, y1 = region.bounds
    step = max(r / 2, 0.5)
    gx, gy = np.meshgrid(np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    grid = grid[shapely.contains_xy(region, grid[:, 0], grid[:, 1])]
    while len(centres) < count and grid.size:
        far = np.min(np.linalg.norm(grid[:, None, :] - np.asarray(centres)[None], axis=2), axis=1)
        best = int(np.argmax(far))
        if far[best] < 2 * r + kit.line:
            break
        centres.append(grid[best])
    return [Point(*c).buffer(r, quad_segs=QUAD_SEGS) for c in centres]


def _dot_radius(s: float, kit: _Kit) -> float:
    return max(DOT_RATIO * s, kit.dot_min)


def _band_width(s: float, kit: _Kit) -> float:
    return max(BAND_RATIO * s, kit.band_min)


def _nested_shapes(
    body: ShapelyPolygon, s: float, kit: _Kit, bands: int, eye: float = 0.0
) -> tuple[list[BaseGeometry], BaseGeometry]:
    """Up to ``bands`` concentric bridged bands and the remaining black core; with ``eye > 0``, bands after
    the first stop while the core still holds a dot of radius ``eye``."""
    b = _band_width(s, kit)
    shapes: list[BaseGeometry] = []
    outer: BaseGeometry = body
    core: BaseGeometry = body
    for k in range(bands):
        band, next_core = _band(outer, b, BRIDGE_ANGLE + k * math.pi, kit)
        if next_core.is_empty or (k and eye and next_core.buffer(-(kit.line + eye)).is_empty):
            break
        shapes.append(band)
        core = next_core
        outer = core.buffer(-kit.line)
        if outer.buffer(-b).is_empty:
            break
    return shapes, core


def _band_count(body: ShapelyPolygon, s: float, kit: _Kit) -> int:
    return len(_nested_shapes(body, s, kit, MAX_BANDS, _dot_radius(s, kit))[0])


def _motif_shapes(kind: str, s: float, kit: _Kit) -> list[BaseGeometry]:
    body = _boteh(s, kit)
    r = _dot_radius(s, kit)
    match kind:
        case "filled":
            path = body.buffer(kit.gap + r, quad_segs=QUAD_SEGS).exterior
            pitch = 2 * r + kit.gap
            n = max(int(path.length // pitch), 1)
            halo = [path.interpolate(d).buffer(r, quad_segs=QUAD_SEGS) for d in np.arange(n) * path.length / n]
            return [body, *halo]
        case "outline":
            bands, core = _nested_shapes(body, s, kit, 1)
            return [*bands, *_pick_dots(core.buffer(-(kit.line + r)), r, 1, kit)]
        case "nested":
            bands, core = _nested_shapes(body, s, kit, MAX_BANDS, r)
            return [*bands, *_pick_dots(core.buffer(-(kit.line + r)), r, CORE_DOTS, kit)]
        case "rows":
            bands, core = _nested_shapes(body, s, kit, 1)
            inner = core.buffer(-kit.line).buffer(-kit.open_r).buffer(kit.open_r, quad_segs=QUAD_SEGS)
            return [*bands, *_parts(inner)]
    raise ValueError(f"unknown boteh kind {kind!r}")


def _opened(shape: BaseGeometry, kit: _Kit) -> list[ShapelyPolygon]:
    """``open_holes`` of one shape as polygons; rounding the output may pinch a near-touching outline
    into a bow tie, which is repaired by keeping the main part."""
    holes = []
    for h in open_holes([shape.simplify(SIMPLIFY_MM)], inset_mm=0.0, radius_mm=kit.open_r, min_feature_mm=kit.feature):
        hole = ShapelyPolygon(h)
        if not hole.is_valid:
            hole = max(_parts(hole.buffer(0)), key=lambda g: g.area)
        holes.append(hole)
    return holes


def _finish(shapes: list[BaseGeometry], kit: _Kit) -> list[ShapelyPolygon]:
    """Open every shape, then drop holes too close to a larger one or wrapping a thin black notch."""
    holes = [hole for shape in shapes for hole in _opened(shape, kit)]
    holes = [holes[i] for i in separated(holes, kit.feature)]
    return [holes[i] for i in notch_free(holes, kit.feature)]


def _motif(kind: str, s: float, kit: _Kit) -> _Motif:
    holes = _finish(_motif_shapes(kind, s, kit), kit)
    footprint = shapely.union_all(holes).simplify(FOOTPRINT_SIMPLIFY_MM)
    return _Motif(holes, footprint)


def _clear_shift(fixed: BaseGeometry, moving: BaseGeometry, direction: tuple[float, float], offset: tuple[float, float], gap: float) -> float:
    """Smallest ``t >= 0`` (scanning in from far away) with ``moving + offset + t * direction`` >= ``gap`` from ``fixed``."""
    d = np.asarray(direction, dtype=float)
    o = np.asarray(offset, dtype=float)
    fx0, fy0, fx1, fy1 = fixed.bounds
    mx0, my0, mx1, my1 = moving.bounds
    far = max(fx1 - fx0 + mx1 - mx0, fy1 - fy0 + my1 - my0) + abs(o).sum() + gap + 1.0
    far = math.ceil(far / SHIFT_STEP_MM) * SHIFT_STEP_MM

    def clear(t: float) -> bool:
        x, y = o + t * d
        return fixed.distance(affinity.translate(moving, x, y)) >= gap

    t = far
    while t > 0 and clear(t - SHIFT_STEP_MM):
        t -= SHIFT_STEP_MM
    if t <= 0:
        return 0.0
    lo, hi = t - SHIFT_STEP_MM, t
    for _ in range(SHIFT_BISECT):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if clear(mid) else (mid, hi)
    return hi


def _half_drop(unit: BaseGeometry, gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Lattice vectors ``(a, b)``: columns ``b = (0, py)`` apart, neighbouring columns dropped by ``py / 2``."""
    py = _clear_shift(unit, unit, (0.0, 1.0), (0.0, 0.0), gap)
    px = max(_clear_shift(unit, unit, (1.0, 0.0), (0.0, dy), gap) for dy in (py / 2, -py / 2))
    return np.array([px, py / 2]), np.array([0.0, py])


def _pair_layout(motif: _Motif, kit: _Kit) -> tuple[list[tuple[_Motif, float, bool, np.ndarray]], np.ndarray, np.ndarray]:
    """Head-to-tail pair (second motif turned 180 degrees) on its most compact half-drop lattice."""
    gap = kit.gap + FOOTPRINT_SIMPLIFY_MM
    f = motif.footprint
    turned = affinity.rotate(f, 180.0, origin=(0.0, 0.0))
    x0, y0, x1, y1 = f.bounds
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
    for dy in np.linspace(-(y1 - y0) / 2, (y1 - y0) / 2, PAIR_HEIGHTS):
        dx = _clear_shift(f, turned, (1.0, 0.0), (0.0, float(dy)), gap)
        unit = shapely.union_all([f, affinity.translate(turned, dx, float(dy))])
        a, b = _half_drop(unit, gap)
        area = abs(a[0] * b[1] - a[1] * b[0])
        if best is None or area < best[0]:
            best = (area, np.array([dx, dy]), a, b)
    assert best is not None
    _, shift, a, b = best
    return [(motif, 0.0, False, np.zeros(2)), (motif, 180.0, False, shift)], a, b


def _rows_layout(motif: _Motif, kit: _Kit) -> tuple[list[tuple[_Motif, float, bool, np.ndarray]], np.ndarray, np.ndarray]:
    """Rows of one handedness alternating with mirrored rows shifted by half the repeat."""
    gap = kit.gap + FOOTPRINT_SIMPLIFY_MM
    f = motif.footprint
    m = affinity.scale(f, -1.0, 1.0, origin=(0.0, 0.0))
    px = _clear_shift(f, f, (1.0, 0.0), (0.0, 0.0), gap)
    down = (0.0, 1.0)
    py = max(
        *(_clear_shift(f, m, down, (px / 2 + k * px, 0.0), gap) for k in (-1, 0)),
        *(_clear_shift(m, f, down, (k * px - px / 2, 0.0), gap) for k in (0, 1)),
    )
    py = max(py, _clear_shift(f, f, down, (0.0, 0.0), gap) / 2)
    return [(motif, 0.0, False, np.zeros(2)), (motif, 0.0, True, np.array([px / 2, py]))], np.array([px, 0.0]), np.array([0.0, 2 * py])


def _place(holes: list[ShapelyPolygon], angle: float, mirror: bool, at: np.ndarray) -> list[ShapelyPolygon]:
    out = []
    for h in holes:
        g = affinity.scale(h, -1.0, 1.0, origin=(0.0, 0.0)) if mirror else h
        g = affinity.rotate(g, angle, origin=(0.0, 0.0)) if angle else g
        out.append(affinity.translate(g, float(at[0]), float(at[1])))
    return out


def _tile(
    unit: list[tuple[_Motif, float, bool, np.ndarray]],
    a: np.ndarray,
    b: np.ndarray,
    inner: ShapelyPolygon,
    rng: np.random.Generator,
) -> list[ShapelyPolygon]:
    """Copies of the unit at every lattice point whose motifs reach the inner rectangle."""
    x0, y0, x1, y1 = inner.bounds
    phase = rng.random() * a + rng.random() * b
    basis = np.column_stack([a, b])
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) - phase
    ij = np.linalg.solve(basis, corners.T)
    reach = max(max(abs(c) for c in m.footprint.bounds) + float(np.abs(s).max()) for m, _, _, s in unit)
    pad = reach / min(np.linalg.norm(a), np.linalg.norm(b)) + 2
    i0, j0 = np.floor(ij.min(axis=1) - pad).astype(int)
    i1, j1 = np.ceil(ij.max(axis=1) + pad).astype(int)
    placed: list[ShapelyPolygon] = []
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            origin = phase + i * a + j * b
            for motif, angle, mirror, shift in unit:
                at = origin + shift
                if at[0] + reach < x0 or at[0] - reach > x1 or at[1] + reach < y0 or at[1] - reach > y1:
                    continue
                placed.extend(_place(motif.holes, angle, mirror, at))
    return placed


def _clip(holes: list[ShapelyPolygon], inner: ShapelyPolygon, kit: _Kit) -> list[ShapelyPolygon]:
    """Keep holes inside ``inner``; clip and re-open those crossing its edge."""
    geoms = np.array(holes, dtype=object)
    inside = shapely.contains(inner, geoms)
    touching = ~inside & shapely.intersects(inner, geoms)
    kept = list(geoms[inside])
    clipped = shapely.intersection(geoms[touching], inner)
    for piece in clipped:
        kept.extend(_opened(piece, kit))
    return kept


def _scatter(p: PaisleyParams, kit: _Kit, inner: ShapelyPolygon, rng: np.random.Generator) -> list[ShapelyPolygon]:
    """Dart-throw motifs of shrinking size levels, rotated and mirrored at random, ``gap`` apart."""
    x0, y0, x1, y1 = inner.bounds
    gap = kit.gap
    placed: list[ShapelyPolygon] = []
    boxes = np.empty((0, 4))
    feet: list[BaseGeometry] = []
    s = p.size_mm
    smallest = max(SCATTER_SMALLEST * p.size_mm, FILLED_MIN_LINES * max(kit.line, kit.band_min - BAND_MARGIN_MM))
    while s >= smallest - 1e-9:
        bands = _band_count(_boteh(s, kit), s, kit)
        kinds = ["nested", "outline", "filled"] if bands >= NESTED_MIN_BANDS else ["outline", "filled"] if bands else ["filled"]
        pool = [_motif(kinds[int(rng.integers(len(kinds)))], s, kit) for _ in range(SCATTER_POOL)]
        misses = 0
        while misses < SCATTER_PATIENCE:
            motif = pool[int(rng.integers(len(pool)))]
            angle = float(rng.uniform(0.0, 360.0))
            mirror = bool(rng.integers(2))
            at = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
            foot = _place([motif.footprint], angle, mirror, at)[0]
            fx0, fy0, fx1, fy1 = foot.bounds
            ok = inner.contains(foot)
            if ok and len(feet):
                near = np.flatnonzero(
                    (boxes[:, 0] <= fx1 + gap) & (boxes[:, 2] >= fx0 - gap) & (boxes[:, 1] <= fy1 + gap) & (boxes[:, 3] >= fy0 - gap)
                )
                ok = not any(feet[k].distance(foot) < gap for k in near)
            if not ok:
                misses += 1
                continue
            misses = 0
            feet.append(foot)
            boxes = np.vstack([boxes, foot.bounds])
            placed.extend(_place(motif.holes, angle, mirror, at))
        s *= SCATTER_LEVEL_RATIO
    return placed


def generate(params: PaisleyParams) -> Pattern:
    """Build the paisley pattern; raises ``ValueError`` if the rules or the coverage rule cannot be met."""
    p = params
    kit = _kit(p)
    _validate(p, kit)
    inner = shapely.box(*inner_bounds(p.width_mm, p.height_mm, p.frame_mm))
    rng = np.random.default_rng(p.seed)
    if p.style == "scattered":
        holes = _scatter(p, kit, inner, rng)
    else:
        kind = p.style
        motif = _motif(kind, p.size_mm, kit)
        unit, a, b = _rows_layout(motif, kit) if p.style == "rows" else _pair_layout(motif, kit)
        holes = _clip(_tile(unit, a, b, inner, rng), inner, kit)
    holes = [holes[i] for i in separated(holes, kit.feature)]
    holes = [holes[i] for i in notch_free(holes, kit.feature)]
    white = float(shapely.area(np.array(holes, dtype=object)).sum()) / inner.area if holes else 0.0
    if white < 1 - COVERAGE_RANGE[1] + COVERAGE_MARGIN:
        raise ValueError(
            f"{p.style} paisley of size_mm {p.size_mm:g} covers only {white:.1%} of the"
            f" {p.width_mm:g} x {p.height_mm:g} mm sheet; use a smaller size_mm or line_mm"
        )
    meta: dict[str, object] = {
        "style": p.style,
        "size_mm": round(p.size_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "white_fraction": round(white, 4),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, [coords(h) for h in holes], "paisley", meta)
