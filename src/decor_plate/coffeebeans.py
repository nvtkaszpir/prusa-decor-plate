"""Coffee beans: oval beans with an S-shaped crease, scattered at random or set on a lattice.

Sources: the coffee bean, an oval seed whose flat face is split lengthwise by a curved crease
(https://en.wikipedia.org/wiki/Coffee_bean); random sequential adsorption for the scatter
(https://en.wikipedia.org/wiki/Random_sequential_adsorption); the herringbone
(https://en.wikipedia.org/wiki/Herringbone_pattern) and basketweave
(https://en.wikipedia.org/wiki/Basketweave) repeats. The bean is a generic geometric construction
(an ellipse and a sine curve), not a copy of any logo or illustration.

The bean: an ellipse ``size_mm`` long and ``ASPECT * size_mm`` wide; its crease follows one period of
a sine along the long axis with an amplitude of ``SWAY`` times the half width.

* ``filled``: the ellipse is cut white except for a black crease ``line_mm`` wide that runs from tip
  to tip, which leaves two white lobes;
* ``outline``: a white band ``line_mm`` wide along the outline, broken by a black bridge ``line_mm``
  wide at both tips (two arcs), plus the crease as a white slot ``line_mm`` wide, shortened until it
  stays ``line_mm`` away from the arcs.

Layouts (beans keep at least ``gap_mm`` of material between their outlines):

* ``scatter``: dart throwing (random sequential adsorption) of randomly turned beans, first at
  ``size_mm``, then at the smaller ``SCATTER_LEVELS`` that still fit a bean, filling the leftover room;
* ``rows``: beans end to end in rows, every other row shifted by half a bean (running bond);
* ``herringbone``: columns of beans leaning +45 and -45 degrees in turn, odd columns shifted by half a step;
* ``basket``: a square grid of beans turned 0 and 90 degrees in a checkerboard.

The lattice pitches are found by bisection as the smallest ones that keep neighbouring ellipses
``gap_mm`` apart. ``angle_deg`` turns a lattice about the sheet centre (the scatter ignores it) and
``seed`` shifts the lattice phase or drives the scatter. Beans crossing the frame are clipped by it.

Why the contest rules hold:

* gap width: every hole is opened with a disk of radius > ``min_gap / 2`` (``open_holes``); lobes,
  arcs and slots are wider than that (``line_mm >= max(min_feature, min_gap) + LINE_MARGIN_MM`` and
  ``size_mm`` is checked against the smallest bean that keeps its parts), so the opening only rounds
  corners and drops slivers where the frame clips a bean;
* feature width: the crease, the tip bridges and the material around the crease slot are ``line_mm``
  wide, beans are ``gap_mm >= min_feature`` apart, and the opening only shrinks holes;
* connectivity: every hole is simply connected (a lobe, an arc or a slot) and the holes are disjoint,
  so the material stays one region together with the frame;
* coverage: the material fraction of the inner rectangle is checked against ``COVERAGE_RANGE``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from shapely import affinity, box
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import QUAD_SEGS, fillet_radius, hole_pattern, inner_bounds, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

ASPECT = 0.72
"""Bean width as a fraction of its length."""

SWAY = 0.18
"""Amplitude of the crease's sine as a fraction of the bean's half width."""

ELLIPSE_QUAD_SEGS = 24
"""Segments per quarter of the bean outline."""

CREASE_SAMPLES = 33
"""Points along the crease centreline."""

LINE_MARGIN_MM = 0.2
"""``line_mm`` must exceed the larger of min_feature and min_gap by this, so white lines survive the opening."""

LOBE_MARGIN_MM = 0.3
"""Extra width, over the opening disk, a filled bean's lobe must keep along half the bean's length."""

MIN_SLOT_LINES = 3.0
"""Shortest crease slot of an outline bean, in ``line_mm`` (round ends included)."""

SCATTER_LEVELS = (1.0, 0.85, 0.7)
"""Bean sizes of the scatter passes as fractions of ``size_mm``; levels too small for a bean are skipped."""

SCATTER_TRIES = 60
"""Darts thrown per scatter level for every bean-sized (bounding box) piece of the area."""

NEIGHBOUR_CELLS = 3
"""Lattice sites checked on each side of a bean when measuring the clearance of a pitch."""

BISECT_STEPS = 40
"""Bisection steps for pitches, the crease slot and the suggested ``size_mm``."""

DISTANCE_TOLERANCE_MM = 1e-9
"""Float slack when comparing a clearance with ``gap_mm``."""

COVERAGE_MARGIN = 0.01
"""Distance kept from the ``COVERAGE_RANGE`` limits, absorbing rasterization of the outlines."""

Layout = Literal["scatter", "rows", "herringbone", "basket"]
Bean = Literal["filled", "outline"]

Site = tuple[float, float, float, float]
"""A bean: centre ``x``, ``y`` (mm), rotation (degrees) and length (mm)."""


@dataclass(frozen=True)
class CoffeebeansParams:
    layout: Layout = "scatter"  # random scatter, running-bond rows, +-45 degree herringbone, 0/90 degree basket weave
    bean: Bean = "filled"  # two white lobes split by a black crease / white outline arcs with a white crease slot
    size_mm: float = 18.0  # bean length; the width is 0.72 of it
    line_mm: float = 1.8  # crease width; outline band, crease slot and tip bridge width of outline beans
    gap_mm: float = 2.4  # least material between two beans
    angle_deg: float = 0.0  # rotation of the rows / herringbone / basket lattice (ignored by scatter)
    seed: int = 0  # scatter / lattice phase
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _parts(geom: BaseGeometry) -> list[ShapelyPolygon]:
    if geom.is_empty:
        return []
    return [g for g in getattr(geom, "geoms", [geom]) if isinstance(g, ShapelyPolygon) and not g.is_empty]


def _bisect(ok: Callable[[float], bool], good: float, bad: float) -> float:
    """Boundary between ``ok(good)`` and ``not ok(bad)``, returned on the ``ok`` side."""
    for _ in range(BISECT_STEPS):
        mid = (good + bad) / 2
        if ok(mid):
            good = mid
        else:
            bad = mid
    return good


def _placed(shape: BaseGeometry, x: float, y: float, angle_deg: float) -> BaseGeometry:
    return affinity.translate(affinity.rotate(shape, angle_deg, origin=(0.0, 0.0)), x, y)


def bean_footprint(size_mm: float) -> ShapelyPolygon:
    """Outline of a bean ``size_mm`` long, centred on the origin with its long axis along x."""
    disk = Point(0.0, 0.0).buffer(1.0, quad_segs=ELLIPSE_QUAD_SEGS)
    return affinity.scale(disk, size_mm / 2, ASPECT * size_mm / 2)


def _crease(size_mm: float, reach: float) -> LineString:
    """Crease centreline for ``|x| <= reach``: one sine period over the bean's length."""
    a, b = size_mm / 2, ASPECT * size_mm / 2
    x = np.linspace(-reach, reach, CREASE_SAMPLES)
    return LineString(np.column_stack([x, -SWAY * b * np.sin(np.pi * x / a)]))


def _lobes(size_mm: float, line_mm: float) -> list[ShapelyPolygon]:
    band = _crease(size_mm, size_mm / 2).buffer(line_mm / 2, cap_style="square")
    return _parts(bean_footprint(size_mm).difference(band))


def _arcs(size_mm: float, line_mm: float) -> list[ShapelyPolygon]:
    outer = bean_footprint(size_mm)
    ring = outer.difference(outer.buffer(-line_mm, quad_segs=ELLIPSE_QUAD_SEGS))
    return _parts(ring.difference(box(-size_mm, -line_mm / 2, size_mm, line_mm / 2)))


def _slot(size_mm: float, line_mm: float, reach: float) -> ShapelyPolygon:
    return _crease(size_mm, reach).buffer(line_mm / 2, quad_segs=QUAD_SEGS)


def _slot_reach(size_mm: float, line_mm: float, arcs: list[ShapelyPolygon]) -> float:
    """Largest crease half length whose slot stays ``line_mm`` from both arcs; negative if none does."""

    def ok(reach: float) -> bool:
        slot = _slot(size_mm, line_mm, reach)
        return all(slot.distance(arc) >= line_mm for arc in arcs)

    return _bisect(ok, 0.0, size_mm / 2) if ok(0.0) else -1.0


def _bean_fits(size_mm: float, p: CoffeebeansParams) -> bool:
    """Whether a bean ``size_mm`` long keeps all its parts at ``p.line_mm`` and the minimum widths."""
    if size_mm <= 0:
        return False
    if p.bean == "filled":
        radius = fillet_radius(0.0, p.min_gap_mm) + LOBE_MARGIN_MM / 2
        cores = [_parts(lobe.buffer(-radius)) for lobe in _lobes(size_mm, p.line_mm)]
        return len(cores) == 2 and all(len(c) == 1 and c[0].bounds[2] - c[0].bounds[0] >= size_mm / 2 for c in cores)
    arcs = _arcs(size_mm, p.line_mm)
    return len(arcs) == 2 and 2 * _slot_reach(size_mm, p.line_mm, arcs) + p.line_mm >= MIN_SLOT_LINES * p.line_mm


def _min_size(p: CoffeebeansParams) -> float:
    """Smallest ``size_mm`` (rounded up to 0.1) that fits a bean."""
    hi = max(p.size_mm, p.line_mm, 1.0)
    while not _bean_fits(hi, p):
        hi *= 2
    return math.ceil(round(_bisect(lambda s: _bean_fits(s, p), hi, 0.0) * 10, 4)) / 10


def bean_holes(size_mm: float, line_mm: float, bean: str) -> list[ShapelyPolygon]:
    """White parts of one bean centred on the origin, long axis along x.

    ``filled``: the two lobes; ``outline``: the two arcs and the crease slot. Raises ``ValueError`` when an
    outline bean has no room for its crease slot.
    """
    if bean == "filled":
        return _lobes(size_mm, line_mm)
    arcs = _arcs(size_mm, line_mm)
    reach = _slot_reach(size_mm, line_mm, arcs)
    if reach < 0:
        raise ValueError(f"size_mm {size_mm:g} leaves no room for the crease of an outline bean with line_mm {line_mm:g}")
    return [*arcs, _slot(size_mm, line_mm, reach)]


def _site(layout: str, i: int, j: int, px: float, py: float) -> tuple[float, float, float]:
    """``(x, y, angle_deg)`` of lattice site ``(i, j)`` for column pitch ``px`` and row pitch ``py``."""
    if layout == "rows":
        return (i + 0.5 * (j % 2)) * px, j * py, 0.0
    if layout == "herringbone":
        return i * px, (j + 0.5 * (i % 2)) * py, 45.0 if i % 2 == 0 else -45.0
    return i * px, j * py, 0.0 if (i + j) % 2 == 0 else 90.0


def _clearance(layout: str, foot: ShapelyPolygon, px: float, py: float) -> float:
    """Smallest distance between a bean and its lattice neighbours (both site parities as the bean)."""
    k = NEIGHBOUR_CELLS
    best = math.inf
    for bi in (0, 1):
        base = _placed(foot, *_site(layout, bi, 0, px, py))
        for i in range(bi - k, bi + k + 1):
            for j in range(-k, k + 1):
                if (i, j) != (bi, 0):
                    best = min(best, base.distance(_placed(foot, *_site(layout, i, j, px, py))))
    return best


def _pitch(layout: str, size_mm: float, gap_mm: float) -> tuple[float, float]:
    """Smallest ``(px, py)`` of ``layout`` keeping neighbouring beans ``gap_mm`` apart."""
    foot = bean_footprint(size_mm)
    far = 4 * size_mm + gap_mm
    need = gap_mm - DISTANCE_TOLERANCE_MM
    if layout == "rows":
        px = size_mm + gap_mm
        return px, _bisect(lambda py: _clearance(layout, foot, px, py) >= need, far, 0.0)
    if layout == "herringbone":
        py = _bisect(lambda py: _clearance(layout, foot, far, py) >= need, far, 0.0)
        return _bisect(lambda px: _clearance(layout, foot, px, py) >= need, far, 0.0), py
    pitch = _bisect(lambda q: _clearance(layout, foot, q, q) >= need, far, 0.0)
    return pitch, pitch


def _lattice(p: CoffeebeansParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> list[Site]:
    x0, y0, x1, y1 = bounds
    px, py = _pitch(p.layout, p.size_mm, p.gap_mm)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ox, oy = (rng.uniform(0.0, 1.0, 2) * (2 * px, 2 * py)).tolist()  # phase within the 2 x 2 site repeat
    reach = math.hypot(x1 - x0, y1 - y0) / 2 + p.size_mm
    ni, nj = math.ceil(reach / px) + 2, math.ceil(reach / py) + 2
    cos, sin = math.cos(math.radians(p.angle_deg)), math.sin(math.radians(p.angle_deg))
    sites: list[Site] = []
    for j in range(-nj, nj + 1):
        for i in range(-ni, ni + 1):
            x, y, angle = _site(p.layout, i, j, px, py)
            x, y = x + ox, y + oy
            sites.append((cx + x * cos - y * sin, cy + x * sin + y * cos, angle + p.angle_deg, p.size_mm))
    return sites


def _scatter(p: CoffeebeansParams, bounds: tuple[float, float, float, float], rng: np.random.Generator) -> list[Site]:
    x0, y0, x1, y1 = bounds
    cell = p.size_mm + p.gap_mm
    grid: dict[tuple[int, int], list[tuple[float, float, float, BaseGeometry]]] = {}
    sites: list[Site] = []
    for level in SCATTER_LEVELS:
        size = level * p.size_mm
        if not _bean_fits(size, p):
            continue
        a, b = size / 2, ASPECT * size / 2
        foot = bean_footprint(size)
        tries = int(SCATTER_TRIES * (x1 - x0 + 2 * a) * (y1 - y0 + 2 * a) / (4 * a * b))
        xs = rng.uniform(x0 - a, x1 + a, tries).tolist()
        ys = rng.uniform(y0 - a, y1 + a, tries).tolist()
        angles = rng.uniform(0.0, 180.0, tries).tolist()
        for x, y, angle in zip(xs, ys, angles, strict=True):
            gi, gj = int(x // cell), int(y // cell)
            near = [q for di in (-1, 0, 1) for dj in (-1, 0, 1) for q in grid.get((gi + di, gj + dj), ())]
            dist = [math.hypot(x - qx, y - qy) for qx, qy, _, _ in near]
            # Each bean holds a disk of its half width: centres closer than both half widths plus the gap always clash.
            if any(d < b + ASPECT * qa + p.gap_mm for d, (_, _, qa, _) in zip(dist, near, strict=True)):
                continue
            shape = _placed(foot, x, y, angle)
            # Centres farther apart than both half lengths plus the gap never clash; measure only the rest.
            if any(
                d < a + qa + p.gap_mm and shape.distance(other) < p.gap_mm
                for d, (_, _, qa, other) in zip(dist, near, strict=True)
            ):
                continue
            grid.setdefault((gi, gj), []).append((x, y, a, shape))
            sites.append((x, y, angle, size))
    return sites


def bean_sites(params: CoffeebeansParams) -> list[Site]:
    """``(x, y, angle_deg, size_mm)`` of every bean whose outline reaches into the inner rectangle."""
    p = params
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    rng = np.random.default_rng(p.seed)
    sites = _scatter(p, bounds, rng) if p.layout == "scatter" else _lattice(p, bounds, rng)
    inner = box(*bounds)
    feet: dict[float, ShapelyPolygon] = {}
    kept: list[Site] = []
    for x, y, angle, size in sites:
        foot = feet.setdefault(size, bean_footprint(size))
        if _placed(foot, x, y, angle).intersects(inner):
            kept.append((x, y, angle, size))
    return kept


def _validate(p: CoffeebeansParams) -> None:
    if p.layout not in get_args(Layout):
        raise ValueError(f"unknown layout {p.layout!r}; use {', '.join(get_args(Layout))}")
    if p.bean not in get_args(Bean):
        raise ValueError(f"unknown bean {p.bean!r}; use {' or '.join(get_args(Bean))}")
    floor = max(p.min_feature_mm, p.min_gap_mm) + LINE_MARGIN_MM
    if p.line_mm < floor - DISTANCE_TOLERANCE_MM:
        raise ValueError(
            f"line_mm {p.line_mm:g} is within {LINE_MARGIN_MM:g} mm of min_feature {p.min_feature_mm:g} / min_gap"
            f" {p.min_gap_mm:g} mm, so bean lines would not survive rounding; use line_mm >= {floor:g}"
        )
    if p.gap_mm < p.min_feature_mm:
        raise ValueError(
            f"gap_mm {p.gap_mm:g} leaves bridges between beans thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use gap_mm >= {p.min_feature_mm:g}"
        )
    if not _bean_fits(p.size_mm, p):
        raise ValueError(
            f"size_mm {p.size_mm:g} is too small for the {p.bean} bean with line_mm {p.line_mm:g}: its parts would be"
            f" narrower than min_gap {p.min_gap_mm:g} mm or min_feature {p.min_feature_mm:g} mm; use size_mm >= {_min_size(p):g}"
        )


def generate(params: CoffeebeansParams) -> Pattern:
    """Build the coffee-bean pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    _validate(p)
    sites = bean_sites(p)
    inner = box(x0, y0, x1, y1)
    parts: dict[float, list[ShapelyPolygon]] = {}
    shapes: list[ShapelyPolygon] = []
    for x, y, angle, size in sites:
        if size not in parts:
            parts[size] = bean_holes(size, p.line_mm, p.bean)
        for part in parts[size]:
            shapes.extend(_parts(_placed(part, x, y, angle).intersection(inner)))
    holes = open_holes(
        shapes,
        inset_mm=0.0,
        radius_mm=fillet_radius(0.0, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
        min_gap_mm=p.min_gap_mm,
    )
    material = 1 - sum(ShapelyPolygon(h).area for h in holes) / ((x1 - x0) * (y1 - y0))
    low, high = COVERAGE_RANGE
    if not low + COVERAGE_MARGIN <= material <= high - COVERAGE_MARGIN:
        raise ValueError(
            f"beans leave {material:.1%} material, outside {low:.0%}-{high:.0%};"
            f" use a smaller gap_mm or size_mm, or a larger sheet"
        )
    meta: dict[str, object] = {
        "layout": p.layout,
        "bean": p.bean,
        "size_mm": round(p.size_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "gap_mm": round(p.gap_mm, 4),
        "angle_deg": round(p.angle_deg, 4),
        "seed": p.seed,
        "beans": len(sites),
        "material": round(material, 4),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "coffeebeans", meta)
