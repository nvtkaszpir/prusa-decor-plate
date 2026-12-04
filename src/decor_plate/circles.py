"""Circles: white disjoint circular holes, packed, scattered, nested or tiled as Apollonian gaskets.

Sources: Poisson-disk dart throwing (Bridson 2007, https://www.cs.ubc.ca/~rbridson/docs/bridson-siggraph07-poissondisk.pdf),
Shier's statistical geometry (https://paulbourke.net/papers/shier2013/paper.pdf) and equal circles
in a circle (https://www.packomania.com/cci/cci.html).

Styles:

* ``packing``: candidate centres on a jittered ``GRID_STEP_MM`` grid carry their clearance, the
  largest radius that keeps ``line`` of black to every placed circle and stays inside the inner
  rectangle. Radius levels shrink geometrically from ``max / 2`` to ``min / 2``; on each level the
  candidates are visited in random order and every one whose clearance still reaches the level
  gets a circle as large as its clearance allows (capped by the previous level).
* ``apollonian``: a centred grid of square cells covers the inner rectangle as far as squares
  allow. Each cell's inscribed circle holds a gasket grown by Descartes' theorem from two halves
  and the two circles tangent to both; the gaps between cells, along the border lines and in the
  corners are grown the same way (a line is a circle of curvature 0). All circles of this one
  packing shrink by ``line / 2``. Strips the square cells leave over are filled like ``packing``.
* ``poisson``: equal dots of diameter ``sqrt(min * max)`` thrown at random candidates until none is
  left with ``max(line, dot / 2)`` of black to every dot (maximal Poisson-disk sampling).
* ``bubbles``: Shier's power law, radius ``i``-th = ``max / 2 * (1 + i / N) ** (-BUBBLE_EXPONENT / 2)``
  down to ``min / 2`` with ``N`` chosen for ``BUBBLE_FILL`` of the area; each size goes to a random
  candidate whose clearance still holds it (sizes that no longer fit are skipped).
* ``concentric``: big circles (diameter ``max / 2`` to ``max``) packed like ``packing`` are not cut;
  each holds a rosette of equal dots (>= ``ROSETTE_DOT_RATIO * min``) on concentric rings (a centre
  dot, then rings ``d + line`` apart with as many dots as chords of ``d + line`` allow). The space
  around them, after a halo of one more ``line``, is packed with ``min`` dots.

Why the contest rules hold:

* feature width: the true circles are >= ``line`` apart (packing, poisson, bubbles: clearance;
  apollonian: circles with disjoint interiors, each shrunk by ``line / 2``; concentric: dots of a
  rosette are a radial or chord pitch of ``d + line`` apart and stay inside their big circle, which
  keeps ``line`` to every other circle); each hole is a polygon inscribed in its circle, so every
  black bridge is at least as wide;
* gap width: every diameter is >= ``min`` >= ``min_gap / cos(pi / 64)``, the narrowest width of the
  inscribed 64-gon;
* connectivity: holes are disjoint convex polygons inside the solid inner rectangle, so the
  material stays one region together with the frame.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely

from decor_plate.geometry import coords, hole_pattern, inner_bounds
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)

CIRCLE_SEGS = 16
"""Segments per quarter circle of a hole polygon."""

INSCRIBED_WIDTH = math.cos(math.pi / (4 * CIRCLE_SEGS))
"""Narrowest width of a hole polygon relative to its circle's diameter."""

GRID_STEP_MM = 0.25
"""Spacing of the candidate centres of the packing."""

LEVEL_RATIO = 0.8
"""Ratio between successive radius levels of the packing."""

SCAN_CHUNK = 4096
"""Candidates tested per vectorised step while looking for the next free centre."""

CORNER_RATIO = 3 - 2 * math.sqrt(2)
"""Radius ratio of successive circles tangent to both sides of a right-angled corner."""

BUBBLE_EXPONENT = 1.3
"""Shier's power-law exponent ``c`` of the bubble areas (``area_i ~ (1 + i / N) ** -c``)."""

BUBBLE_FILL = 0.5
"""Fraction of the inner area the bubble size sequence adds up to."""

ROSETTE_DOT_RATIO = 2.0
"""Smallest rosette dot of the ``concentric`` style relative to ``min``, setting it apart from the ``min`` filler."""

Circle = tuple[float, float, float]
"""``(x, y, radius)`` of a hole circle."""

Disc = tuple[float, complex]
"""``(curvature k, k * centre)``; a line is ``(0, unit normal pointing away from the gasket)``."""

Quad = tuple[Disc, Disc, Disc, Disc]
"""Three mutually tangent discs bounding a gap plus the fourth disc tangent to all of them, outside it."""


@dataclass(frozen=True)
class CirclesParams:
    style: Literal["packing", "apollonian", "poisson", "bubbles", "concentric"] = "packing"  # packing / gaskets / equal dots / power law / dot rosettes
    max_mm: float = 30.0  # largest circle diameter
    min_mm: float = 2.0  # smallest circle diameter (>= min_gap)
    line_mm: float = 1.6  # min black between circles
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: CirclesParams, inner_w: float, inner_h: float) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    narrowest = p.min_gap_mm / INSCRIBED_WIDTH
    if p.min_mm < narrowest:
        raise ValueError(
            f"min_mm {p.min_mm:g} cuts circles narrower than min_gap {p.min_gap_mm:g} mm;"
            f" use min_mm >= {math.ceil(narrowest * 100) / 100:g}"
        )
    if p.max_mm < p.min_mm:
        raise ValueError(f"max_mm {p.max_mm:g} is below min_mm {p.min_mm:g}; use max_mm >= {p.min_mm:g}")
    if min(inner_w, inner_h) < p.min_mm:
        raise ValueError(
            f"inner area {inner_w:g} x {inner_h:g} mm cannot hold a min_mm {p.min_mm:g} circle;"
            f" use min_mm <= {min(inner_w, inner_h):g}"
        )
    rosette = 2 * _rosette_min_radius(ROSETTE_DOT_RATIO * p.min_mm, p.line_mm)
    if p.style == "concentric" and min(p.max_mm, inner_w, inner_h) < rosette:
        raise ValueError(
            f"concentric rosettes need circles of {rosette:g} mm ({ROSETTE_DOT_RATIO:g} * min_mm dots, one ringed by six);"
            f" use max_mm >= {rosette:g} on an inner area at least that wide"
        )


def _rosette_min_radius(min_d: float, line: float) -> float:
    """Radius of the smallest rosette: a ``min_d`` centre dot ringed by six more."""
    return 1.5 * min_d + line


class _Clearance:
    """Jittered candidate centres and the largest circle radius each one can still take."""

    def __init__(
        self, bounds: tuple[float, float, float, float], line: float, cap: float, rng: np.random.Generator
    ) -> None:
        x0, y0, x1, y1 = bounds
        nx, ny = max(int((x1 - x0) / GRID_STEP_MM), 1), max(int((y1 - y0) / GRID_STEP_MM), 1)
        self.origin = (x0, y0)
        self.step = ((x1 - x0) / nx, (y1 - y0) / ny)
        self.line = line
        jitter = rng.uniform(-0.5, 0.5, (2, ny, nx))
        self.xs = x0 + (np.arange(nx)[None, :] + 0.5 + jitter[0]) * self.step[0]
        self.ys = y0 + (np.arange(ny)[:, None] + 0.5 + jitter[1]) * self.step[1]
        edges = np.minimum.reduce([self.xs - x0, x1 - self.xs, self.ys - y0, y1 - self.ys])
        self.clear = np.minimum(edges, cap)

    def carve(self, circle: Circle, reach: float) -> None:
        """Lower the clearance around ``circle``; values above ``reach`` stay exact only as ``min(clearance, reach)``."""
        x, y, r = circle
        span = r + self.line + reach
        (ox, oy), (sx, sy) = self.origin, self.step
        ny, nx = self.clear.shape
        i0, i1 = max(math.floor((x - span - ox) / sx), 0), min(math.floor((x + span - ox) / sx) + 1, nx)
        j0, j1 = max(math.floor((y - span - oy) / sy), 0), min(math.floor((y + span - oy) / sy) + 1, ny)
        if i0 >= i1 or j0 >= j1:
            return
        window = self.clear[j0:j1, i0:i1]
        gap = np.hypot(self.xs[j0:j1, i0:i1] - x, self.ys[j0:j1, i0:i1] - y) - r - self.line
        np.minimum(window, gap, out=window)

    def fill(self, r_min: float, r_max: float, rng: np.random.Generator) -> list[Circle]:
        """Greedy random packing on radius levels from ``r_max`` down to ``r_min``."""
        flat, xs, ys = self.clear.reshape(-1), self.xs.reshape(-1), self.ys.reshape(-1)
        placed: list[Circle] = []
        cap = r_max
        for level in _levels(r_min, r_max):
            np.minimum(flat, cap, out=flat)
            order = rng.permutation(np.flatnonzero(flat >= level))
            pos = 0
            while pos < order.size:
                chunk = order[pos : pos + SCAN_CHUNK]
                hits = np.flatnonzero(flat[chunk] >= level)
                if hits.size == 0:
                    pos += chunk.size
                    continue
                idx = chunk[hits[0]]
                circle = (float(xs[idx]), float(ys[idx]), float(flat[idx]))
                placed.append(circle)
                self.carve(circle, cap)
                pos += int(hits[0]) + 1
            cap = level
        return placed

    def scatter(self, radii: list[float], rng: np.random.Generator) -> list[Circle]:
        """Each of the non-increasing ``radii`` at a random candidate that still holds it; sizes that no longer fit are skipped."""
        flat, xs, ys = self.clear.reshape(-1), self.xs.reshape(-1), self.ys.reshape(-1)
        placed: list[Circle] = []
        order, pos, full = np.empty(0, dtype=np.intp), 0, math.inf
        for r in radii:
            if r >= full:
                continue
            while True:
                if pos >= order.size:
                    order, pos = rng.permutation(np.flatnonzero(flat >= r)), 0
                    if order.size == 0:
                        full = r
                        break
                chunk = order[pos : pos + SCAN_CHUNK]
                hits = np.flatnonzero(flat[chunk] >= r)
                if hits.size == 0:
                    pos += chunk.size
                    continue
                idx = chunk[hits[0]]
                circle = (float(xs[idx]), float(ys[idx]), r)
                placed.append(circle)
                self.carve(circle, r)
                pos += int(hits[0]) + 1
                break
        return placed


def _levels(r_min: float, r_max: float) -> list[float]:
    """Radius levels shrinking by ``LEVEL_RATIO`` from ``r_max``, ending exactly at ``r_min``."""
    levels: list[float] = []
    r = r_max
    while r > r_min:
        levels.append(r)
        r *= LEVEL_RATIO
    return [*levels, r_min]


def _bubble_radii(r_min: float, r_max: float, area: float) -> list[float]:
    """Shier's power-law radii from ``r_max`` down to ``r_min`` adding up to ``BUBBLE_FILL`` of ``area``."""
    if r_max == r_min:
        return [r_min] * max(math.floor(BUBBLE_FILL * area / (math.pi * r_min**2)), 1)
    c = BUBBLE_EXPONENT
    span = (r_max / r_min) ** (2 / c)  # 1 + i / N where the radius reaches r_min
    # sum_i pi r_max^2 (1 + i / N)^-c ~ pi r_max^2 N (1 - span^(1 - c)) / (c - 1)
    n = max(BUBBLE_FILL * area * (c - 1) / (math.pi * r_max**2 * (1 - span ** (1 - c))), 1.0)
    radii = r_max * (1 + np.arange(math.floor(n * (span - 1)) + 1) / n) ** (-c / 2)
    return np.maximum(radii, r_min).tolist()


def _rosette(x: float, y: float, big_r: float, min_d: float, line: float, rng: np.random.Generator) -> list[Circle]:
    """Equal dots on concentric rings filling the circle ``(x, y, big_r)``: a random ring count, dots as large as it allows."""
    rings_max = math.floor((big_r - min_d / 2) / (min_d + line) + 1e-9)
    rings = int(rng.integers(1, rings_max + 1))
    d = (big_r - rings * line) / (rings + 0.5)  # rings * (d + line) + d / 2 == big_r
    pitch = d + line
    dots: list[Circle] = [(x, y, d / 2)]
    for k in range(1, rings + 1):
        rho = k * pitch
        n = math.floor(math.pi / math.asin(pitch / (2 * rho)) + 1e-9)  # chord 2 rho sin(pi / n) >= pitch
        angles = rng.uniform(0, 2 * math.pi) + 2 * math.pi * np.arange(n) / n
        dots += [(x + rho * math.cos(a), y + rho * math.sin(a), d / 2) for a in angles.tolist()]
    return dots


def _disc(centre: complex, radius: float) -> Disc:
    return 1 / radius, centre / radius


def _reflect(a: Disc, b: Disc, c: Disc, d: Disc) -> Disc:
    """The other disc tangent to ``a``, ``b`` and ``c`` (Descartes quadruple reflection of ``d``)."""
    return 2 * (a[0] + b[0] + c[0]) - d[0], 2 * (a[1] + b[1] + c[1]) - d[1]


def _tangency_error(n: Disc, others: tuple[Disc, ...]) -> float:
    centre, radius = n[1] / n[0], 1 / n[0]
    return sum(abs(abs(centre - o[1] / o[0]) - radius - 1 / o[0]) for o in others if o[0] > 0)


def _gap(a: Disc, b: Disc, c: Disc) -> Quad:
    """Quadruple whose reflection is the disc inside the gap of three mutually tangent discs (complex Descartes)."""
    k = a[0] + b[0] + c[0] + 2 * math.sqrt(max(a[0] * b[0] + b[0] * c[0] + c[0] * a[0], 0.0))
    s = a[1] + b[1] + c[1]
    root = 2 * cmath.sqrt(a[1] * b[1] + b[1] * c[1] + c[1] * a[1])
    inside = min(((k, s + root), (k, s - root)), key=lambda n: _tangency_error(n, (a, b, c)))
    return a, b, c, _reflect(a, b, c, inside)


def _grow(quads: list[Quad], r_stop: float) -> list[Disc]:
    """All gasket discs of radius >= ``r_stop`` grown from the gaps of ``quads``."""
    out: list[Disc] = []
    stack = list(quads)
    while stack:
        a, b, c, d = stack.pop()
        n = _reflect(a, b, c, d)
        if 1 / n[0] < r_stop:
            continue
        out.append(n)
        stack += [(a, b, n, c), (a, c, n, b), (b, c, n, a)]
    return out


def _gaskets(
    bounds: tuple[float, float, float, float], max_d: float, line: float, r_stop: float, rng: np.random.Generator
) -> tuple[list[Disc], float]:
    """Discs (before shrinking) of a centred grid of gaskets in ``bounds`` and the cell radius ``R``."""
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    cell_max = 2 * (max_d + line)  # largest gasket circles have radius R / 2, drawn R - line wide
    nx, ny = math.ceil(w / cell_max), math.ceil(h / cell_max)
    big_r = min(w / nx, h / ny) / 2
    gx0, gy0 = (x0 + x1) / 2 - nx * big_r, (y0 + y1) / 2 - ny * big_r
    gx1, gy1 = gx0 + 2 * nx * big_r, gy0 + 2 * ny * big_r

    def centre(i: int, j: int) -> complex:
        return complex(gx0 + (2 * i + 1) * big_r, gy0 + (2 * j + 1) * big_r)

    cells = {(i, j): _disc(centre(i, j), big_r) for i in range(nx) for j in range(ny)}
    discs: list[Disc] = []
    quads: list[Quad] = []

    for (i, j), cell in cells.items():
        u = cmath.exp(1j * rng.uniform(0, 2 * math.pi))
        z = centre(i, j)
        outer = (-cell[0], -cell[1])
        a, b = _disc(z + u * big_r / 2, big_r / 2), _disc(z - u * big_r / 2, big_r / 2)
        c, c2 = _disc(z + 1j * u * 2 * big_r / 3, big_r / 3), _disc(z - 1j * u * 2 * big_r / 3, big_r / 3)
        discs += [a, b]
        quads += [(outer, a, b, c2), (outer, a, b, c)]

    for i in range(1, nx):
        for j in range(1, ny):
            d = _disc(complex(gx0 + 2 * i * big_r, gy0 + 2 * j * big_r), big_r * (math.sqrt(2) - 1))
            ring = [cells[i - 1, j - 1], cells[i, j - 1], cells[i, j], cells[i - 1, j]]
            discs.append(d)
            quads += [_gap(ring[m], ring[(m + 1) % 4], d) for m in range(4)]

    left, right, top, bottom = (0.0, -1 + 0j), (0.0, 1 + 0j), (0.0, -1j), (0.0, 1j)
    quads += [_gap(cells[i, 0], cells[i + 1, 0], top) for i in range(nx - 1)]
    quads += [_gap(cells[i, ny - 1], cells[i + 1, ny - 1], bottom) for i in range(nx - 1)]
    quads += [_gap(cells[0, j], cells[0, j + 1], left) for j in range(ny - 1)]
    quads += [_gap(cells[nx - 1, j], cells[nx - 1, j + 1], right) for j in range(ny - 1)]

    corners = [
        (cells[0, 0], complex(gx0, gy0), 1 + 1j, (left, top)),
        (cells[nx - 1, 0], complex(gx1, gy0), -1 + 1j, (right, top)),
        (cells[0, ny - 1], complex(gx0, gy1), 1 - 1j, (left, bottom)),
        (cells[nx - 1, ny - 1], complex(gx1, gy1), -1 - 1j, (right, bottom)),
    ]
    for prev, corner, inward, sides in corners:
        r = big_r * CORNER_RATIO
        while r >= r_stop:
            e = _disc(corner + inward * r, r)
            discs.append(e)
            quads += [_gap(side, prev, e) for side in sides]
            prev, r = e, r * CORNER_RATIO

    discs += _grow(quads, r_stop)
    return [d for d in discs if 1 / d[0] >= r_stop], big_r


def generate(params: CirclesParams) -> Pattern:
    """Build the circles pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    inner_w, inner_h = bounds[2] - bounds[0], bounds[3] - bounds[1]
    _validate(p, inner_w, inner_h)
    rng = np.random.default_rng(p.seed)
    max_d = min(p.max_mm, inner_w, inner_h)
    r_min = p.min_mm / 2
    meta: dict[str, object] = {"style": p.style}

    match p.style:
        case "packing":
            field = _Clearance(bounds, p.line_mm, max_d / 2, rng)
            circles = field.fill(r_min, max_d / 2, rng)
        case "apollonian":
            discs, big_r = _gaskets(bounds, max_d, p.line_mm, r_min + p.line_mm / 2, rng)
            circles = [(w.real / k, w.imag / k, 1 / k - p.line_mm / 2) for k, w in discs]
            cap = max((big_r - p.line_mm) / 2, r_min)
            field = _Clearance(bounds, p.line_mm, cap, rng)
            for circle in circles:
                field.carve(circle, cap)
            circles += field.fill(r_min, cap, rng)
            meta["cell_mm"] = round(2 * big_r, 4)
        case "poisson":
            dot = math.sqrt(p.min_mm * max_d)
            field = _Clearance(bounds, max(p.line_mm, dot / 2), dot / 2, rng)
            circles = field.fill(dot / 2, dot / 2, rng)
            meta["dot_mm"] = round(dot, 4)
        case "bubbles":
            field = _Clearance(bounds, p.line_mm, max_d / 2, rng)
            circles = field.scatter(_bubble_radii(r_min, max_d / 2, inner_w * inner_h), rng)
            meta["exponent"] = BUBBLE_EXPONENT
        case "concentric":
            dot_min = ROSETTE_DOT_RATIO * p.min_mm
            big_min = max(max_d / 4, _rosette_min_radius(dot_min, p.line_mm))
            field = _Clearance(bounds, p.line_mm, max_d / 2, rng)
            bigs = field.fill(big_min, max_d / 2, rng)
            circles = [dot for x, y, r in bigs for dot in _rosette(x, y, r, dot_min, p.line_mm, rng)]
            for x, y, r in bigs:
                field.carve((x, y, r + p.line_mm), big_min)
            circles += field.fill(r_min, r_min, rng)
            meta["rosettes"] = len(bigs)
        case _:
            raise ValueError(f"unknown style {p.style!r}; use packing, apollonian, poisson, bubbles or concentric")

    xyr = np.array(circles).reshape(-1, 3)
    polygons = shapely.buffer(shapely.points(xyr[:, :2]), xyr[:, 2], quad_segs=CIRCLE_SEGS)
    holes = [coords(poly) for poly in polygons]
    meta |= {
        "max_mm": round(max_d, 4),
        "min_mm": round(p.min_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "circles": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "circles", meta)
