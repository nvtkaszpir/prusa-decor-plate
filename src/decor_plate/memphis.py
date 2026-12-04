"""Memphis: 1980s Memphis-Milano confetti scatter, separate white shapes thrown at random onto black.

Sources: the Memphis Group's visual vocabulary of squiggles (Sottsass' "Bacterio" laminate), confetti,
tilted geometric shapes and printed terrazzo, as described in
https://www.curbed.com/2017/05/the-memphis-design-movement-is-having-a-moment.html,
https://mymodernmet.com/what-is-memphis-design and https://designbycurio.com/learn/memphis-sottsass-1981;
terrazzo chips after https://en.wikipedia.org/wiki/Terrazzo; placement is random sequential
adsorption / dart throwing (Bridson 2007, https://www.cs.ubc.ca/~rbridson/docs/bridson-siggraph07-poissondisk.pdf)
with shrinking size levels so small shapes fill the gaps between big ones.

Styles (``s`` is the size of the current level, ``w`` a stroke width clamped to >= ``min_gap + STROKE_MARGIN_MM``):

* ``confetti``: small discs, equilateral triangles and rectangular bars;
* ``squiggles``: short wavy bands, chains of alternating semicircular arcs (round caps);
* ``shapes``: a mix of triangles, half discs, zig-zag bands, C-shaped open rings and dotted grids;
* ``terrazzo``: irregular convex polygon chips over a wide range of sizes;
* ``sprinkles``: short rods with round caps.

Placement: size levels shrink geometrically by ``LEVEL_RATIO`` from the style's largest to its
smallest size; each level draws ``POOL`` prototype shapes. A raster of placed white (``GRID_MM``
cells) and its distance transform give every cell's clearance. Each batch picks up to ``BATCH``
prototypes, centres them in random cells whose clearance holds the prototype's core (the part of
the shape around its centre, plus ``min_feature``) and rotates them at random; candidates with a
vertex certainly too close to placed white are dropped on the raster, and the rest are kept when
they lie inside the inner rectangle and every part is >= ``min_feature`` from every placed part
and from the parts of earlier kept candidates of the batch (exact ``STRtree`` queries). A level
ends after ``PATIENCE`` batches in a row keep fewer than ``MIN_KEPT`` candidates. Placement stops
as soon as the white area reaches ``density`` of the inner area, or when the smallest level is
saturated: stroke-like styles (squiggles, sprinkles) saturate near 30 % white because every band
needs ``min_feature`` of black on both sides.

Why the contest rules hold:

* feature width: parts of different shapes are >= ``min_feature`` apart; within a shape, each part
  is closed with a disk of radius > ``min_feature / 2`` (black wedges inside zig-zag bends and arcs are
  rounded off), C-rings keep their mouth and inner disc >= ``min_feature + STROKE_MARGIN_MM`` and the
  dots of a grid are >= ``min_feature`` apart;
* gap width: every part is opened with a disk of radius > ``min_gap / 2`` (strokes and discs are at
  least ``min_gap + STROKE_MARGIN_MM`` wide, so the opening only rounds polygon corners);
* connectivity: parts are disjoint, simply connected (interior rings are filled) and inside the
  solid inner rectangle, so the material stays one region together with the frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import FILLET_MARGIN_MM, QUAD_SEGS, coords, fillet_radius, hole_pattern, inner_bounds
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

STROKE_MARGIN_MM = 0.2
"""Extra width of the narrowest strokes and discs over ``min_gap``, and of C-ring mouths over ``min_feature``."""

LEVEL_RATIO = 0.85
"""Ratio between successive size levels."""

BATCH = 300
"""Candidates thrown per placement batch."""

MIN_KEPT = 4
"""A batch keeping fewer candidates than this is a miss."""

PATIENCE = 3
"""A size level ends after this many consecutive misses."""

SIMPLIFY_MM = 0.01
"""Tolerance for simplifying shape outlines; far below the margins of the opening and closing radii."""

POOL = 48
"""Prototype shapes generated per size level (instances differ by rotation and position)."""

GRID_MM = 0.5
"""Cell size of the raster used to sample centres away from placed shapes."""

OVERSAMPLE = 4
"""Free cells drawn per wanted candidate before keeping those with enough clearance for their prototype."""

DENSITY_RANGE = (0.1, 0.6)
"""Allowed target white fractions."""

COVERAGE_MARGIN = 0.01
"""White fraction kept above the coverage rule's minimum, against rasterization rounding."""

MIN_SCALE_STROKES = 4.0
"""``scale_mm`` must be at least this many minimum stroke widths."""

SIZE_FACTORS: dict[str, tuple[float, float]] = {
    "confetti": (0.45, 0.2),
    "squiggles": (1.0, 0.4),
    "shapes": (1.0, 0.35),
    "terrazzo": (1.1, 0.12),
    "sprinkles": (0.6, 0.3),
}
"""Largest and smallest level size of each style as fractions of ``scale_mm``."""


@dataclass(frozen=True)
class MemphisParams:
    style: Literal["confetti", "squiggles", "shapes", "terrazzo", "sprinkles"] = "shapes"  # family of scattered shapes
    scale_mm: float = 14.0  # size of the largest shapes
    density: float = 0.4  # target white fraction of the inner area (sparser if the shapes saturate first)
    seed: int = 0  # random layout
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True)
class _Kit:
    """Widths every shape factory respects."""

    stroke: float  # narrowest stroke or disc width
    feature: float  # min black width
    open_r: float  # opening radius (white min width)
    close_r: float  # closing radius (black min width)


Factory = Callable[[np.random.Generator, float, _Kit], list[ShapelyPolygon]]


def _finish(shape: ShapelyPolygon, kit: _Kit) -> list[ShapelyPolygon]:
    """Open (round corners, drop slivers), close (round black wedges), fill interior rings and simplify."""
    opened = shape.buffer(-kit.open_r).buffer(kit.open_r, quad_segs=QUAD_SEGS)
    closed = opened.buffer(kit.close_r, quad_segs=QUAD_SEGS).buffer(-kit.close_r, quad_segs=QUAD_SEGS)
    return [ShapelyPolygon(p.exterior).simplify(SIMPLIFY_MM) for p in getattr(closed, "geoms", [closed]) if not p.is_empty]


def _disk(d: float, x: float = 0.0, y: float = 0.0) -> ShapelyPolygon:
    return Point(x, y).buffer(d / 2, quad_segs=QUAD_SEGS)


def _stroke(path: np.ndarray, w: float, kit: _Kit) -> list[ShapelyPolygon]:
    """Round-capped band of width ``w`` along ``path``, centred on the origin."""
    centre = (path.min(axis=0) + path.max(axis=0)) / 2
    return _finish(LineString(path - centre).buffer(w / 2, quad_segs=QUAD_SEGS), kit)


def _width(s: float, ratio: float, kit: _Kit) -> float:
    return max(s * ratio, kit.stroke)


def _triangle(side: float, kit: _Kit) -> list[ShapelyPolygon]:
    """Equilateral triangle centred on its incentre; side clamped so the opening keeps its body."""
    side = max(side, math.sqrt(3) * 1.5 * kit.stroke)
    r = side / math.sqrt(3)
    angles = math.pi / 2 + np.arange(3) * 2 * math.pi / 3
    return _finish(ShapelyPolygon(np.column_stack([r * np.cos(angles), r * np.sin(angles)])), kit)


def _bar(length: float, width: float, kit: _Kit) -> list[ShapelyPolygon]:
    length = max(length, width)
    return _finish(shapely.box(-length / 2, -width / 2, length / 2, width / 2), kit)


def _confetti(rng: np.random.Generator, s: float, kit: _Kit) -> list[ShapelyPolygon]:
    match rng.integers(3):
        case 0:
            return [_disk(max(s * rng.uniform(0.6, 1.0), kit.stroke))]
        case 1:
            return _triangle(s * rng.uniform(0.9, 1.3), kit)
        case _:
            return _bar(s * rng.uniform(1.0, 1.6), _width(s, 0.3, kit), kit)


def _squiggle(rng: np.random.Generator, s: float, kit: _Kit) -> list[ShapelyPolygon]:
    """Chain of 3-5 alternating semicircles (two would read as an "S").

    The arc radius keeps the black inside each bend >= min feature wide.
    """
    w = _width(s, 0.2, kit)
    r = max(s * 0.16, w / 2 + kit.feature / 2 + STROKE_MARGIN_MM)
    t = np.linspace(math.pi, 0.0, 2 * QUAD_SEGS + 1)
    arcs = [
        np.column_stack([(2 * k + 1) * r + r * np.cos(t), (-1) ** k * r * np.sin(t)])[(1 if k else 0) :]
        for k in range(int(rng.integers(3, 6)))
    ]
    return _stroke(np.concatenate(arcs), w, kit)


def _half_disk(r: float, kit: _Kit) -> list[ShapelyPolygon]:
    t = np.linspace(0.0, math.pi, 4 * QUAD_SEGS + 1)
    centroid = 4 * r / (3 * math.pi)
    return _finish(ShapelyPolygon(np.column_stack([r * np.cos(t), r * np.sin(t) - centroid])), kit)


def _zigzag(rng: np.random.Generator, s: float, kit: _Kit) -> list[ShapelyPolygon]:
    w = _width(s, 0.16, kit)
    step = max(s * 0.22, w + kit.feature)
    n = int(rng.integers(3, 6))
    path = np.column_stack([np.arange(n + 1) * step, (np.arange(n + 1) % 2) * step])
    return _stroke(path, w, kit)


def _c_ring(rng: np.random.Generator, s: float, kit: _Kit) -> list[ShapelyPolygon]:
    """Open ring: radius >= w + feature + margin keeps the mouth (>= 60 degrees) and inner disc wide enough."""
    w = _width(s, 0.18, kit)
    r = max(s * rng.uniform(0.3, 0.45), w + kit.feature + STROKE_MARGIN_MM)
    mouth = rng.uniform(math.pi / 3, math.radians(110))
    t = np.linspace(mouth / 2, 2 * math.pi - mouth / 2, 8 * QUAD_SEGS + 1)
    return _finish(LineString(np.column_stack([r * np.cos(t), r * np.sin(t)])).buffer(w / 2, quad_segs=QUAD_SEGS), kit)


def _dot_grid(rng: np.random.Generator, s: float, kit: _Kit) -> list[ShapelyPolygon]:
    d = _width(s, 0.13, kit)
    pitch = max(d * rng.uniform(1.8, 2.2), d + kit.feature)
    rows, cols = int(rng.integers(2, 5)), int(rng.integers(2, 5))
    return [_disk(d, (i - (cols - 1) / 2) * pitch, (j - (rows - 1) / 2) * pitch) for i in range(cols) for j in range(rows)]


def _shape(rng: np.random.Generator, s: float, kit: _Kit) -> list[ShapelyPolygon]:
    match rng.integers(5):
        case 0:
            return _triangle(s * rng.uniform(0.7, 1.1), kit)
        case 1:
            return _half_disk(max(s * rng.uniform(0.35, 0.55), kit.stroke), kit)
        case 2:
            return _zigzag(rng, s, kit)
        case 3:
            return _c_ring(rng, s, kit)
        case _:
            return _dot_grid(rng, s, kit)


def _chip(rng: np.random.Generator, s: float, kit: _Kit) -> list[ShapelyPolygon]:
    """Irregular convex chip: hull of 4-8 jittered points on a stretched circle."""
    n = int(rng.integers(4, 9))
    angles = np.sort(rng.uniform(0.0, 2 * math.pi, n))
    radii = max(s / 2, kit.stroke) * rng.uniform(0.55, 1.0, n)
    stretch = rng.uniform(1.0, 1.8)
    points = shapely.multipoints(np.column_stack([stretch * radii * np.cos(angles), radii * np.sin(angles)]))
    hull = shapely.convex_hull(points)
    return _finish(hull, kit) if isinstance(hull, ShapelyPolygon) else []


def _sprinkle(rng: np.random.Generator, s: float, kit: _Kit) -> list[ShapelyPolygon]:
    w = _width(s, 0.25, kit)
    half = max(s * rng.uniform(0.8, 1.0), 2.5 * w) / 2 - w / 2
    return [LineString([(-half, 0.0), (half, 0.0)]).buffer(w / 2, quad_segs=QUAD_SEGS)]


FACTORIES: dict[str, Factory] = {
    "confetti": _confetti,
    "squiggles": _squiggle,
    "shapes": _shape,
    "terrazzo": _chip,
    "sprinkles": _sprinkle,
}


def _validate(p: MemphisParams, kit: _Kit) -> None:
    if p.style not in FACTORIES:
        raise ValueError(f"unknown style {p.style!r}; use one of {', '.join(FACTORIES)}")
    low, high = DENSITY_RANGE
    if not low <= p.density <= high:
        raise ValueError(f"density {p.density:g} is outside {low:g}-{high:g}; use a density in that range")
    if p.scale_mm < MIN_SCALE_STROKES * kit.stroke:
        raise ValueError(
            f"scale_mm {p.scale_mm:g} is too small for {kit.stroke:g} mm strokes; use scale_mm >= {MIN_SCALE_STROKES * kit.stroke:g}"
        )


def _sizes(style: str, scale: float) -> list[float]:
    big, small = (f * scale for f in SIZE_FACTORS[style])
    return [big * LEVEL_RATIO**k for k in range(math.floor(math.log(small / big, LEVEL_RATIO)) + 1)]


def _pool(factory: Factory, rng: np.random.Generator, s: float, kit: _Kit) -> tuple[list[np.ndarray], np.ndarray]:
    """``POOL`` prototype shapes of size ``s`` at the origin and the clearance each needs around its centre."""
    origin = Point(0.0, 0.0)
    shapes = [np.array(parts, dtype=object) for _ in range(POOL) if (parts := factory(rng, s, kit))]
    core = np.array([
        kit.feature + max((part.exterior.distance(origin) for part in shape if part.contains(origin)), default=0.0)
        for shape in shapes
    ])
    return shapes, core


class _Grid:
    """Raster of white cells over the inner rectangle, for sampling centres away from placed shapes."""

    def __init__(self, bounds: tuple[float, float, float, float]) -> None:
        x0, y0, x1, y1 = bounds
        self.origin = np.array([x0, y0])
        self.xs = x0 + (np.arange(math.ceil((x1 - x0) / GRID_MM)) + 0.5) * GRID_MM
        self.ys = y0 + (np.arange(math.ceil((y1 - y0) / GRID_MM)) + 0.5) * GRID_MM
        self.white = np.zeros((self.ys.size, self.xs.size), dtype=bool)
        self.clearance = np.full(self.white.size, np.inf)

    def update(self) -> None:
        """Refresh ``clearance``: flat distance from every cell centre to the nearest white cell centre."""
        self.clearance = (ndimage.distance_transform_edt(~self.white) * GRID_MM).ravel()

    def centres(self, cells: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        nx = self.xs.size
        jitter = rng.uniform(-GRID_MM / 2, GRID_MM / 2, (cells.size, 2))
        return np.column_stack([self.xs[cells % nx], self.ys[cells // nx]]) + jitter

    def open_points(self, xy: np.ndarray, reach: float) -> np.ndarray:
        """False for points outside the grid or certainly closer than ``reach`` to a white cell centre."""
        ij = np.floor((xy - self.origin) / GRID_MM).astype(np.int64)
        inside = (ij[:, 0] >= 0) & (ij[:, 0] < self.xs.size) & (ij[:, 1] >= 0) & (ij[:, 1] < self.ys.size)
        cell = np.where(inside, ij[:, 1] * self.xs.size + ij[:, 0], 0)
        return inside & (self.clearance[cell] + GRID_MM * math.sqrt(0.5) >= reach)

    def paint(self, parts: np.ndarray) -> None:
        x0, y0 = self.origin
        for part, (bx0, by0, bx1, by1) in zip(parts, shapely.bounds(parts), strict=True):
            i0, i1 = max(math.ceil((bx0 - x0) / GRID_MM - 0.5), 0), math.floor((bx1 - x0) / GRID_MM - 0.5) + 1
            j0, j1 = max(math.ceil((by0 - y0) / GRID_MM - 0.5), 0), math.floor((by1 - y0) / GRID_MM - 0.5) + 1
            gx, gy = np.meshgrid(self.xs[i0:i1], self.ys[j0:j1])
            self.white[j0:j1, i0:i1] |= shapely.contains_xy(part, gx, gy)


def _instances(
    shapes: list[np.ndarray], pick: np.ndarray, centre: np.ndarray, angle: np.ndarray, grid: _Grid, gap: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Prototypes ``pick`` rotated by ``angle`` and moved to ``centre``, keeping those whose vertices are all open.

    Returns (parts, owner per part, number of candidates kept).
    """
    parts = np.concatenate([shapes[k] for k in pick.tolist()])
    owner = np.repeat(np.arange(pick.size), [shapes[k].size for k in pick.tolist()])
    xy, index = shapely.get_coordinates(parts, return_index=True)
    who = owner[index]
    c, sn = np.cos(angle[who]), np.sin(angle[who])
    moved = np.column_stack([c * xy[:, 0] - sn * xy[:, 1], sn * xy[:, 0] + c * xy[:, 1]]) + centre[who]
    good = np.ones(pick.size, dtype=bool)
    good[who[~grid.open_points(moved, gap)]] = False
    kept = good[owner]
    renumber = np.cumsum(good) - 1
    return shapely.set_coordinates(parts[kept], moved[good[who]]), renumber[owner[kept]], int(good.sum())


def _accept(
    parts: np.ndarray, owner: np.ndarray, n: int, inner: ShapelyPolygon, placed: list[ShapelyPolygon], gap: float
) -> np.ndarray:
    """Candidates kept greedily in order: inside ``inner`` and >= ``gap`` from placed parts and earlier kept ones."""
    ok = np.ones(n, dtype=bool)
    ok[owner[~shapely.covers(inner, parts)]] = False
    if placed:
        hits, _ = shapely.STRtree(placed).query(parts, predicate="dwithin", distance=gap)
        ok[owner[hits]] = False
    live = np.flatnonzero(ok[owner])
    left, right = shapely.STRtree(parts[live]).query(parts[live], predicate="dwithin", distance=gap)
    rivals: list[list[int]] = [[] for _ in range(n)]
    for a, b in zip(owner[live[left]].tolist(), owner[live[right]].tolist(), strict=True):
        if a != b:
            rivals[a].append(b)
    accepted = np.zeros(n, dtype=bool)
    for i in np.flatnonzero(ok).tolist():
        accepted[i] = not any(accepted[j] for j in rivals[i])
    return accepted


def _place(p: MemphisParams, kit: _Kit, inner: ShapelyPolygon) -> list[ShapelyPolygon]:
    """Random sequential placement over the size levels until the white area reaches the target."""
    rng = np.random.default_rng(p.seed)
    factory = FACTORIES[p.style]
    grid = _Grid(inner.bounds)
    remaining = p.density * inner.area
    placed: list[ShapelyPolygon] = []
    for s in _sizes(p.style, p.scale_mm):
        shapes, core = _pool(factory, rng, s, kit)
        misses = 0
        while misses < PATIENCE:
            free = np.flatnonzero(grid.clearance >= core.min())
            cells = rng.choice(free, OVERSAMPLE * BATCH) if free.size else free
            pick = rng.integers(len(shapes), size=cells.size)
            fits = grid.clearance[cells] >= core[pick]
            cells, pick = cells[fits][:BATCH], pick[fits][:BATCH]
            if not pick.size:
                break
            angle = rng.uniform(0.0, 2 * math.pi, pick.size)
            parts, owner, n = _instances(shapes, pick, grid.centres(cells, rng), angle, grid, kit.feature)
            accepted = _accept(parts, owner, n, inner, placed, kit.feature)
            area = np.bincount(owner, weights=shapely.area(parts), minlength=n)
            order = np.flatnonzero(accepted)
            done = np.cumsum(area[order]) >= remaining
            if done.any():
                accepted[order[np.argmax(done) + 1 :]] = False
            new = parts[accepted[owner]]
            placed.extend(new.tolist())
            remaining -= area[accepted].sum()
            if remaining <= 0:
                return placed
            grid.paint(new)
            grid.update()
            misses = misses + 1 if accepted.sum() < MIN_KEPT else 0
    return placed


def generate(params: MemphisParams) -> Pattern:
    """Build the Memphis scatter; raises ``ValueError`` if the rules or the coverage rule cannot be met."""
    p = params
    kit = _Kit(
        stroke=p.min_gap_mm + STROKE_MARGIN_MM,
        feature=p.min_feature_mm,
        open_r=fillet_radius(0.0, p.min_gap_mm),
        close_r=p.min_feature_mm / 2 + FILLET_MARGIN_MM,
    )
    _validate(p, kit)
    inner = shapely.box(*inner_bounds(p.width_mm, p.height_mm, p.frame_mm))
    holes = _place(p, kit, inner)
    white = float(shapely.area(np.array(holes, dtype=object)).sum()) / inner.area if holes else 0.0
    if white < 1 - COVERAGE_RANGE[1] + COVERAGE_MARGIN:
        raise ValueError(
            f"{p.style} shapes of scale_mm {p.scale_mm:g} cover only {white:.1%} of the"
            f" {p.width_mm:g} x {p.height_mm:g} mm sheet; use a smaller scale_mm"
        )
    meta: dict[str, object] = {
        "style": p.style,
        "scale_mm": round(p.scale_mm, 4),
        "density": round(p.density, 4),
        "seed": p.seed,
        "white_fraction": round(white, 4),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, [coords(h) for h in holes], "memphis", meta)
