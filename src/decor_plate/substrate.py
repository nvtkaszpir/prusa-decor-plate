"""Substrate-style crack growth: lines grow from existing lines until they run into another one.

Generic "substrate" / crack-propagation algorithm as described by the Generative Art Index
(https://generative-art-index.vercel.app/algorithm/substrate/; popularised by Jared Tarbell's
2003 sketch "Substrate" - only the published algorithm description is used here, no code or
artwork is reproduced). The algorithm:

1. pick a random point on an existing line (initially only the inner edge of the frame);
2. start a new line there, heading perpendicular to the line it branches from (with a style
   dependent jitter, curvature or lattice angle);
3. advance it in small steps until it collides with another line or the frame, where it stops.

Every line starts on an existing line and the first ones start on the frame, so the black
network is one connected region together with the frame by construction. Lines are grown one
after another (the sequential form of the algorithm): the early ones are long and cross the
sheet, later ones subdivide the cells. After ``cracks`` random lines, every remaining void
(a point farther than ``FILL_RADIUS_SPACINGS * spacing_mm`` from all lines) gets a line grown
from its nearest network point straight into it, so the network fills the whole sheet (rule 4.4).

Spacing rule (keeps the stencil open and cuttable): while a line grows, its tip must stay at
least ``spacing_mm`` from every other line, except near its own junctions - within
``spacing_mm`` of its start point, and within ``spacing_mm`` of the point straight ahead where
it is about to hit a line steeply. A line that would come too close (e.g. runs parallel to a
neighbour, or approaches one at a glancing angle) stops growing there as a dead end, or is
dropped when it is still shorter than ``MIN_LENGTH_SPACINGS * spacing_mm``; ``city`` and
``crystal`` drop every such line, so all their cells are closed polygons.

Styles:

- ``cracks``: perpendicular starts with +-12 degree jitter and a slowly wandering heading
  (random walk), like drying mud or glaze crackle;
- ``city``: only 0 and 90 degree headings, a street-map-like partition into rectangles;
- ``curved``: each line is an arc of constant curvature (random radius and turning side);
- ``crystal``: headings on a 60 degree lattice (0, 60, 120 degrees ...), branching at 60 or
  120 degrees, like crystal growth or crazed ice.

The black lines are buffered to ``line_mm`` and the white cells between them become holes via
:func:`decor_plate.geometry.strokes_to_holes`, which opens every cell so all gaps and bridges
meet the minimum widths.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

Style = Literal["cracks", "city", "curved", "crystal"]

STEP_SPACINGS = 0.25
"""Growth step as a fraction of the spacing (curved lines need short steps to look round)."""
MIN_LENGTH_SPACINGS = 2.0
"""Lines shorter than this many spacings are dropped (stubs and slivers)."""
AUTO_AREA_SPACINGS = 14.0
"""Auto line count: one line per ``AUTO_AREA_SPACINGS * spacing^2`` of inner area."""
MAX_FAILURES = 200
"""Consecutive failed (dropped) lines after which the sheet counts as saturated."""
CRACK_JITTER_DEG = 12.0
"""Start-angle jitter of the cracks style."""
CRACK_WANDER_DEG = 1.5
"""Heading random walk of the cracks style: standard deviation after 1 mm of growth."""
CURVED_JITTER_DEG = 4.0
"""Start-angle jitter of the curved style."""
CURVED_RADIUS_SPACINGS = (6.0, 40.0)
"""Arc radius range of the curved style in spacings (log-uniform)."""
LOOKAHEAD_SPACINGS = 2.0
"""How far ahead a tip that is close to a line looks for the line it is about to hit."""
FILL_RADIUS_SPACINGS = 4.0
"""Voids farther than this many spacings from every line get a line aimed into them."""
MAX_LARGEST_CELL = 0.25
"""Widest allowed white cell as a fraction of the inner area's short side (rule 4.4)."""
DEAD_END_STYLES = ("cracks", "curved")
"""Styles that keep lines stopped by the spacing rule as dead ends; the others drop them."""

Segment = tuple[float, float, float, float, int, int]
"""``(ax, ay, bx, by, line id, step index)``; line id 0 is the frame."""


@dataclass(frozen=True)
class SubstrateParams:
    style: Style = "cracks"  # cracks | city | curved | crystal
    spacing_mm: float = 4.0  # minimum distance between neighbouring lines (centre to centre)
    line_mm: float = 1.6  # black line width
    cracks: int = 0  # random lines grown before voids are filled; 0 = auto (from area and spacing)
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


class _Network:
    """Line segments in a uniform grid hash (cell = spacing) for local collision queries."""

    def __init__(self, cell: float) -> None:
        self.cell = cell
        self.segs: list[Segment] = []
        self.grid: defaultdict[tuple[int, int], list[int]] = defaultdict(list)

    def _cells(self, x0: float, y0: float, x1: float, y1: float) -> list[tuple[int, int]]:
        c = self.cell
        return [
            (i, j)
            for i in range(math.floor(x0 / c), math.floor(x1 / c) + 1)
            for j in range(math.floor(y0 / c), math.floor(y1 / c) + 1)
        ]

    def add(self, seg: Segment) -> None:
        idx = len(self.segs)
        self.segs.append(seg)
        ax, ay, bx, by = seg[:4]
        for key in self._cells(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)):
            self.grid[key].append(idx)

    def truncate(self, size: int) -> None:
        """Remove every segment added after the first ``size`` (they sit at the end of their cell lists)."""
        while len(self.segs) > size:
            ax, ay, bx, by = self.segs.pop()[:4]
            for key in self._cells(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)):
                self.grid[key].pop()
                if not self.grid[key]:
                    del self.grid[key]

    def near(self, x0: float, y0: float, x1: float, y1: float) -> set[int]:
        """Indices of segments registered in the cells overlapping the box."""
        grid = self.grid
        return {i for key in self._cells(x0, y0, x1, y1) if key in grid for i in grid[key]}


def _intersect(ax: float, ay: float, bx: float, by: float, s: Segment) -> float | None:
    """Parameter ``t`` in (0, 1] along ``a -> b`` where it crosses segment ``s``, or None."""
    dx, dy = bx - ax, by - ay
    ex, ey = s[2] - s[0], s[3] - s[1]
    den = dx * ey - dy * ex
    if abs(den) < 1e-12:
        return None
    fx, fy = s[0] - ax, s[1] - ay
    t = (fx * ey - fy * ex) / den
    u = (fx * dy - fy * dx) / den
    if 1e-9 < t <= 1.0 and -1e-9 <= u <= 1.0 + 1e-9:
        return t
    return None


def _closest(x: float, y: float, s: Segment) -> tuple[float, float, float]:
    """``(distance, nx, ny)``: the point of segment ``s`` nearest to ``(x, y)``."""
    ax, ay, bx, by = s[:4]
    ex, ey = bx - ax, by - ay
    ll = ex * ex + ey * ey
    u = 0.0 if ll == 0 else min(1.0, max(0.0, ((x - ax) * ex + (y - ay) * ey) / ll))
    nx, ny = ax + u * ex, ay + u * ey
    return math.hypot(x - nx, y - ny), nx, ny


class _Grower:
    def __init__(self, p: SubstrateParams, rng: np.random.Generator) -> None:
        self.p = p
        self.rng = rng
        self.spacing = p.spacing_mm
        self.ds = STEP_SPACINGS * p.spacing_mm
        self.trail = math.ceil(3.0 / STEP_SPACINGS)
        self.bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
        self.net = _Network(p.spacing_mm)
        x0, y0, x1, y1 = self.bounds
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        seq = 0
        for (ax, ay), (bx, by) in zip(corners, corners[1:]):
            n = max(1, math.ceil(math.hypot(bx - ax, by - ay) / self.ds))
            for k in range(n):
                self.net.add((ax + (bx - ax) * k / n, ay + (by - ay) * k / n,
                              ax + (bx - ax) * (k + 1) / n, ay + (by - ay) * (k + 1) / n, 0, seq))
                seq += 1
        self.lines: list[list[tuple[float, float]]] = []

    # -- start direction per style -------------------------------------------------------
    def _start(self, s: Segment, px: float, py: float, toward: float | None) -> tuple[float, float, float]:
        """``(heading, curvature, wander)`` of a line branching from segment ``s`` at ``(px, py)``.

        The line leaves on the side of ``toward`` (a heading) when given, inwards from the frame,
        else on a random side.
        """
        rng, style = self.rng, self.p.style
        tangent = math.atan2(s[3] - s[1], s[2] - s[0])
        aimed = toward is not None
        if s[4] == 0 and not aimed:  # frame: grow inwards
            x0, y0, x1, y1 = self.bounds
            toward = math.atan2((y0 + y1) / 2 - py, (x0 + x1) / 2 - px)
        if toward is None:
            side = 1.0 if rng.random() < 0.5 else -1.0
        else:
            side = 1.0 if math.sin(toward - tangent) > 0 else -1.0
        normal = tangent + side * math.pi / 2
        if style == "city":
            return round(normal / (math.pi / 2)) * (math.pi / 2), 0.0, 0.0
        if style == "crystal":
            nx, ny = math.cos(normal), math.sin(normal)
            options = [
                h for h in (k * math.pi / 3 for k in range(6))
                if abs(math.sin(h - tangent)) > 0.4 and math.cos(h) * nx + math.sin(h) * ny > 0
            ]
            if aimed:
                return max(options, key=lambda h: math.cos(h - toward)), 0.0, 0.0
            return options[int(rng.integers(len(options)))], 0.0, 0.0
        if style == "curved":
            lo, hi = CURVED_RADIUS_SPACINGS
            radius = self.spacing * math.exp(rng.uniform(math.log(lo), math.log(hi)))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            return normal + math.radians(rng.uniform(-CURVED_JITTER_DEG, CURVED_JITTER_DEG)), sign / radius, 0.0
        wander = math.radians(CRACK_WANDER_DEG) * math.sqrt(self.ds)
        return normal + math.radians(rng.uniform(-CRACK_JITTER_DEG, CRACK_JITTER_DEG)), 0.0, wander

    # -- growth --------------------------------------------------------------------------
    def _lookahead(self, x: float, y: float, h: float) -> tuple[float, float] | None:
        """First line crossing straight ahead of ``(x, y)`` within ``LOOKAHEAD_SPACINGS`` spacings."""
        reach = LOOKAHEAD_SPACINGS * self.spacing
        ex, ey = x + reach * math.cos(h), y + reach * math.sin(h)
        segs = self.net.segs
        best = None
        for i in self.net.near(min(x, ex), min(y, ey), max(x, ex), max(y, ey)):
            t = _intersect(x, y, ex, ey, segs[i])
            if t is not None and (best is None or t < best):
                best = t
        return None if best is None else (x + best * (ex - x), y + best * (ey - y))

    def grow_random(self) -> bool:
        """Grow one line from a random point of the network; False if it was dropped."""
        s = self.net.segs[int(self.rng.integers(len(self.net.segs)))]
        t0 = self.rng.random()
        return self.grow(s, s[0] + t0 * (s[2] - s[0]), s[1] + t0 * (s[3] - s[1]), None)

    def fill(self, radius: float) -> None:
        """Grow lines into every void: sample points farther than ``radius`` from all lines.

        Each line starts at the network point nearest to the farthest void sample and heads into
        the void; samples whose line was dropped are not tried again.
        """
        x0, y0, x1, y1 = self.bounds
        step = min(self.spacing, radius / 2)
        gx, gy = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
        samples = shapely.points(gx.ravel(), gy.ravel())
        tried: set[int] = set()
        while True:
            ends = np.array([s[:4] for s in self.net.segs]).reshape(-1, 2, 2)
            (which, found), found_dist = shapely.STRtree(shapely.linestrings(ends)).query_nearest(
                samples, return_distance=True, all_matches=False
            )
            nearest = np.empty(len(samples), dtype=np.int64)
            dist = np.empty(len(samples))
            nearest[which], dist[which] = found, found_dist
            for i in np.argsort(-dist, kind="stable").tolist():
                if dist[i] <= radius:
                    return
                if i in tried:
                    continue
                tried.add(i)
                s = self.net.segs[int(nearest[i])]
                vx, vy = float(gx.flat[i]), float(gy.flat[i])
                _, nx, ny = _closest(vx, vy, s)
                if self.grow(s, nx, ny, math.atan2(vy - ny, vx - nx)):
                    break
            else:
                return

    def grow(self, s: Segment, px: float, py: float, toward: float | None) -> bool:
        """Grow one line from ``(px, py)`` on segment ``s``; False if it was dropped."""
        net, rng, spacing, ds = self.net, self.rng, self.spacing, self.ds
        h, curvature, wander = self._start(s, px, py, toward)
        lid = len(self.lines) + 1
        size = len(net.segs)
        pts = [(px, py)]
        x, y = px, py
        length = 0.0
        x0, y0, x1, y1 = self.bounds
        seq = 0
        hit = False
        while True:
            heading = h + curvature * ds / 2
            bx, by = x + ds * math.cos(heading), y + ds * math.sin(heading)
            cand = net.near(bx - spacing, by - spacing, bx + spacing, by + spacing)
            segs = net.segs
            own_from = seq - self.trail
            best = None
            for i in cand:
                c = segs[i]
                if c[4] == lid and c[5] >= own_from:
                    continue
                t = _intersect(x, y, bx, by, c)
                if t is not None and (best is None or t < best):
                    best = t
            if best is not None:
                qx, qy = x + best * (bx - x), y + best * (by - y)
                length += best * ds
                pts.append((qx, qy))
                hit = True
                break
            if not (x0 < bx < x1 and y0 < by < y1):
                break
            # distance from the tip to each nearby line (not to each of its short segments, whose own
            # nearest points would be their end points)
            nearest: dict[int, tuple[float, float, float]] = {}
            for i in cand:
                c = segs[i]
                if c[4] == lid and c[5] >= own_from:
                    continue
                found = _closest(bx, by, c)
                if found[0] < spacing and (c[4] not in nearest or found < nearest[c[4]]):
                    nearest[c[4]] = found
            close = [(nx, ny) for _, nx, ny in nearest.values() if math.hypot(nx - px, ny - py) >= spacing]
            if close:
                ahead = self._lookahead(bx, by, heading)
                if ahead is None or any(math.hypot(nx - ahead[0], ny - ahead[1]) >= spacing for nx, ny in close):
                    break
            net.add((x, y, bx, by, lid, seq))
            pts.append((bx, by))
            x, y = bx, by
            length += ds
            seq += 1
            h += curvature * ds
            if wander:
                h += rng.normal(0.0, wander)
        if length < MIN_LENGTH_SPACINGS * spacing or not (hit or self.p.style in DEAD_END_STYLES):
            net.truncate(size)
            return False
        if hit:
            net.add((pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], lid, seq))
        self.lines.append(pts)
        return True


def _validate(p: SubstrateParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(f"line_mm {p.line_mm:g} is below min feature {p.min_feature_mm:g} mm; use >= {p.min_feature_mm:g}")
    if p.spacing_mm - p.line_mm < p.min_gap_mm:
        raise ValueError(
            f"spacing_mm {p.spacing_mm:g} leaves a white gap below min gap {p.min_gap_mm:g} mm between lines; "
            f"use spacing_mm >= {p.line_mm + p.min_gap_mm:g}"
        )
    if p.cracks < 0:
        raise ValueError(f"cracks {p.cracks} must be >= 0 (0 = auto)")
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    if min(x1 - x0, y1 - y0) < 4 * p.spacing_mm:
        raise ValueError(
            f"inner area {x1 - x0:g} x {y1 - y0:g} mm is too small for spacing {p.spacing_mm:g} mm; "
            f"use spacing_mm <= {min(x1 - x0, y1 - y0) / 4:g}"
        )


def _target(p: SubstrateParams) -> int:
    if p.cracks:
        return p.cracks
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return max(4, round((x1 - x0) * (y1 - y0) / (AUTO_AREA_SPACINGS * p.spacing_mm**2)))


def _fill_radius(p: SubstrateParams) -> float:
    """Voids farther than this from every line get filled with extra lines."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return min(FILL_RADIUS_SPACINGS * p.spacing_mm, min(x1 - x0, y1 - y0) / 8)


def _largest_cell_limit(p: SubstrateParams) -> float:
    """Widest allowed white cell (rule 4.4: the lines must fill the sheet, no large empty area)."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return max(MAX_LARGEST_CELL * min(x1 - x0, y1 - y0), 2 * (_fill_radius(p) + p.spacing_mm))


def lines(p: SubstrateParams) -> list[list[tuple[float, float]]]:
    """Centre lines of the grown network (frame excluded), in growth order.

    First ``cracks`` lines branch from random points of the network, then voids wider than the
    fill radius get lines aimed into them.
    """
    _validate(p)
    grower = _Grower(p, np.random.default_rng(p.seed))
    target, failures = _target(p), 0
    while len(grower.lines) < target and failures < MAX_FAILURES:
        failures = 0 if grower.grow_random() else failures + 1
    grower.fill(_fill_radius(p))
    return grower.lines


def strokes(p: SubstrateParams, paths: list[list[tuple[float, float]]]) -> BaseGeometry:
    """The black lines buffered to ``line_mm`` and clipped to the inner area."""
    geoms = np.array([shapely.LineString(path) for path in paths], dtype=object)
    join = "mitre" if p.style in ("city", "crystal") else "round"
    black = shapely.union_all(shapely.buffer(geoms, p.line_mm / 2, cap_style="round", join_style=join))
    return black.intersection(inner_box(p.width_mm, p.height_mm, p.frame_mm))


def generate(params: SubstrateParams) -> Pattern:
    p = params
    paths = lines(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(
        strokes(p, paths), inner, radius_mm=fillet_radius(0, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    geoms = np.array([shapely.Polygon(h) for h in holes], dtype=object)
    # maximum_inscribed_circle returns the radius as a centre-to-boundary line
    widest = 2 * float(np.max(shapely.length(shapely.maximum_inscribed_circle(geoms, 0.5)), initial=0.0))
    if widest > _largest_cell_limit(p):
        raise ValueError(
            f"the lines leave an empty cell {widest:.1f} mm wide, the pattern does not fill the sheet; "
            f"lower spacing_mm or try another seed"
        )
    material = 1.0 - float(np.sum(shapely.area(geoms))) / inner.area
    lo, hi = COVERAGE_RANGE
    if not lo <= material <= hi:
        raise ValueError(
            f"material fraction {material:.3f} is outside {lo:g}..{hi:g}; "
            f"{'raise' if material > hi else 'lower'} spacing_mm or {'lower' if material > hi else 'raise'} line_mm"
        )
    meta: dict[str, object] = {
        "style": p.style,
        "spacing_mm": round(p.spacing_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "cracks": _target(p),
        "lines": len(paths),
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "substrate", meta)
