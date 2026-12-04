"""Spaghetti: long smooth noodles tangled over the sheet, like a plate of pasta or a failed 3D print.

Every noodle is a correlated random walk (https://en.wikipedia.org/wiki/Random_walk): a heading
integrated every ``STEP_MM`` with a turning rate of gaussian-smoothed white noise scaled by
``curliness``, clamped so no noodle bends tighter than its style allows. Noodles are added until
their total length covers a style-specific share of the inner area (or ``noodles`` of them). The
styles:

* ``tangle``: black noodle strokes on white that cross freely, like a plate of spaghetti. Every
  noodle enters from a random point of the frame heading roughly at the middle, with a stub half a
  frame deep inside the frame, so each stroke is attached to it; it ends inside or where it runs
  into the frame again. The white regions between the strokes are opened
  (``geometry.strokes_to_holes``), which fills slivers between near-parallel noodles.
* ``woven`` (default): white bands on black with over/under at every crossing, like the bridges of
  ``decor_plate.celtic``. Noodles start at the emptiest of a few random points (Mitchell's best
  candidate) and are steered back towards the middle near the frame, like pasta in a dish.
  Crossings are assigned alternately over and under along each noodle where possible (as in an
  alternating knot diagram, https://en.wikipedia.org/wiki/Alternating_knot; crossings bunched
  closer than a few ``D`` take one turn together). Centreline points of two noodles (or of parts of
  one more than a short window apart along it) closer than ``D`` (noodle + min_feature + a margin)
  conflict, and one point of every conflicting pair turns black: near a crossing of the two
  noodles the under-noodle's; elsewhere the one standing lower (near a crossing it passes under,
  then near none, then near one it passes over), ties against the noodle of lower random rank. So
  an under-noodle is interrupted by a black bridge around the over-noodle, and a noodle that merely
  comes close to another (or to itself) is cut there as well.
* ``curly``: the "spaghetti monster" of a print that came loose from the bed
  (https://help.prusa3d.com/article/spaghetti-monster_1999): black noodles that coil in many
  small loops, a prolate trochoid (https://en.wikipedia.org/wiki/Trochoid) laid along the walk with
  jittered loop size and pitch. Noodles start in the frame; the loop interiors become small white
  holes, and those narrower than the minimum gap are filled by the opening.
* ``strands``: uncooked spaghetti spilled as a flowing bundle: non-crossing white noodles laid side
  by side along the streamlines of a smooth noise field (Tyler Hobbs, "Flow Fields",
  https://www.tylerxhobbs.com/words/flow-fields), evenly spaced with the Jobard-Lefer algorithm
  (B. Jobard, W. Lefer, "Creating Evenly-Spaced Streamlines of Arbitrary Density", 1997) and chopped
  into long rods with staggered round ends.

Why the contest rules hold:

* black width: strokes of ``tangle``/``curly`` are ``noodle >= min_feature`` wide and the opening only
  adds black; for the white styles every kept pair of centreline points of different noodle parts
  is >= ``D`` apart (woven: one point of every conflicting pair turns black, and a gap within one noodle is
  widened until its ends are ``D`` apart; strands: Jobard-Lefer spacing), so bands of width
  ``noodle`` keep >= min_feature of black between them; woven noodles turn with a radius of at
  least ``D / 2``, so a hairpin keeps a black notch >= min_feature;
* white width: every white region is opened with a disk of radius >= min_gap / 2;
* safety net: holes that wrap a too-thin black notch are dropped, and of two holes still closer
  than min_feature only the larger one is kept;
* connectivity: holes are disjoint, simply connected and inside the inner rectangle, so the
  material is one region together with the frame (for the stroke styles every stroke also
  touches the frame directly, so no black piece is left floating).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import (
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    notch_free,
    open_holes,
    separated,
    strokes_to_holes,
)
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Style = Literal["tangle", "woven", "curly", "strands"]
Bounds = tuple[float, float, float, float]

STEP_MM = 0.5
"""Arc length between centreline points of a walk or streamline."""

CURL_STEP_MM = 0.1
"""Walk step of ``curly`` noodles: the loops move several times faster than the walk."""

CLEARANCE_MARGIN_MM = 0.15
"""Extra black kept between white noodles on top of min_feature (polygonal arcs, rasterization)."""

TURN_RATE = 0.12
"""Standard deviation of the turning rate (rad/mm) at ``curliness`` 1."""

TURN_CORR_MM = 10.0
"""Gaussian smoothing length of the turning noise along a noodle."""

WALL_MARGIN_MM = 14.0
"""Steered noodles start turning back this far from the frame..."""

WALL_MARGIN_FRACTION = 0.2
"""...but at most this fraction of the shorter inner side away."""

WALL_STEER = 3.0
"""Steering gain towards the middle near the frame, per mm of margin."""

NOODLE_SPAN = {"tangle": 0.9, "woven": 0.9, "curly": 0.5}
"""Mean noodle length (along the walk) as a fraction of inner width + inner height."""

NOODLE_SPREAD = 0.4
"""Noodle lengths vary uniformly by this fraction around the mean."""

COVER = {"tangle": 0.5, "woven": 0.55, "curly": 0.16}
"""Auto noodle count: noodles are added until their total walk length times stroke (tangle, curly) or
band pitch (woven) reaches this fraction of the inner area."""

CANDIDATES = 8
"""Random candidates per noodle start (woven) or aim point (tangle, curly); the emptiest one wins."""

SPREAD_STRIDE = 8
"""Every this many centreline points of earlier noodles count for the emptiness of a candidate."""

CURL_RADIUS = 1.6
"""Loop radius of ``curly`` noodles in noodle widths."""

CURL_ADVANCE = (3.2, 1.2)
"""Walk length per loop (in loop radii) at curliness 0 and 1."""

CURL_JITTER = (0.4, 0.5)
"""Relative smoothed jitter of the loop radius and of the walk length per loop."""

CURL_CORR_MM = 6.0
"""Gaussian smoothing length of the loop jitter."""

CURL_BASE_TURN = 0.5
"""Turning of the walk under the loops of ``curly``, as a fraction of ``curliness``."""

WOVEN_RADIUS = 1.0
"""Smallest turning radius of ``woven`` noodles in ``D`` (>= 1/2, so a hairpin keeps min_feature of black)."""

CROSSING_GROUP = 3.0
"""Crossings closer than this many ``D`` along a noodle keep its over/under state instead of alternating."""

CROSSING_REACH = 4.0
"""Conflicts up to this many ``D`` (along both noodles) from a crossing of the two belong to it (crossings down to ~15°)."""

MIN_PIECE = 2.5
"""White ``woven`` pieces and ``strands`` rods shorter than this many noodle widths (centreline) are dropped."""

STRAND_BEND = 1.4
"""Swing of the ``strands`` flow direction (rad per standard deviation of the noise) at curliness 1."""

STRAND_SCALE = 0.12
"""Gaussian sigma of the ``strands`` noise as a fraction of the longer inner side."""

STRAND_GRID_MM = 2.0
"""Sampling step of the ``strands`` direction field."""

STRAND_LENGTH = (0.35, 0.9)
"""Rod lengths of ``strands`` as fractions of the longer inner side."""

STRAND_END_GAP = 2.0
"""Gap between consecutive rods on one streamline, in ``D``."""

SEED_FACTOR = 1.3
"""``strands`` seeds sit this many test distances beside an accepted streamline."""

SEED_STRIDE_MM = 2.0
"""Arc length between seed attempts along an accepted streamline."""

MIN_INNER = 4.0
"""The shorter inner side must hold this many noodle pitches."""


@dataclass(frozen=True)
class SpaghettiParams:
    style: Style = "woven"  # tangle (black crossing strokes) | woven (white over/under bands) | curly (looping print failure) | strands (spilled parallel rods)
    noodle_mm: float = 2.4  # noodle width
    noodles: int = 0  # 0 = auto from area
    curliness: float = 0.5  # 0..1 how much noodles turn
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise."""
    return math.ceil(round(value * 10, 9)) / 10


def _clearance(p: SpaghettiParams) -> float:
    """Centreline distance ``D`` that keeps >= min_feature of black between two white noodles."""
    return math.hypot(p.noodle_mm + p.min_feature_mm + CLEARANCE_MARGIN_MM, STEP_MM / 2)


def _validate(p: SpaghettiParams) -> None:
    if p.style not in get_args(Style):
        raise ValueError(f"unknown style {p.style!r}; use one of {', '.join(get_args(Style))}")
    least = max(p.min_feature_mm, 2 * fillet_radius(0.0, p.min_gap_mm))
    if p.noodle_mm < least:
        raise ValueError(
            f"noodle_mm {p.noodle_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm or min_gap"
            f" {p.min_gap_mm:g} mm plus arc margin; use noodle_mm >= {_round_up(least):g}"
        )
    if p.noodles < 0:
        raise ValueError(f"noodles must be >= 0 (0 = auto), got {p.noodles}")
    if not 0 <= p.curliness <= 1:
        raise ValueError(f"curliness {p.curliness:g} is out of range; use 0 <= curliness <= 1")
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    need = MIN_INNER * (p.noodle_mm + p.min_feature_mm)
    if min(x1 - x0, y1 - y0) < need:
        raise ValueError(
            f"inner area {x1 - x0:g} x {y1 - y0:g} mm is too small for {p.noodle_mm:g} mm noodles;"
            f" use width_mm and height_mm >= {_round_up(need + 2 * p.frame_mm):g}"
        )


def _margin(bounds: Bounds) -> float:
    x0, y0, x1, y1 = bounds
    return min(WALL_MARGIN_MM, WALL_MARGIN_FRACTION * min(x1 - x0, y1 - y0))


def _mean_length(p: SpaghettiParams, bounds: Bounds) -> float:
    x0, y0, x1, y1 = bounds
    return NOODLE_SPAN[p.style] * (x1 - x0 + y1 - y0)


def _smooth_noise(rng: np.random.Generator, n: int, corr_mm: float, step: float) -> np.ndarray:
    """Unit-variance gaussian noise smoothed over ``corr_mm`` of arc length."""
    sigma = corr_mm / step
    return gaussian_filter1d(rng.standard_normal(n), sigma, mode="reflect") * math.sqrt(2 * math.sqrt(math.pi) * sigma)


def walk(
    start: tuple[float, float],
    heading: float,
    length: float,
    bounds: Bounds,
    rng: np.random.Generator,
    *,
    curliness: float,
    max_turn: float,
    step: float = STEP_MM,
    steer: bool = True,
) -> np.ndarray:
    """Points of a correlated random walk from ``start``; it stops early when it leaves ``bounds``.

    Consecutive points are ``step`` apart and the heading turns by at most ``max_turn`` rad/mm; with
    ``steer`` the walk turns back towards the middle near the edges of ``bounds``.
    """
    x0, y0, x1, y1 = bounds
    margin = _margin(bounds) if steer else 0.0
    n = max(1, math.ceil(length / step))
    omega = (curliness * TURN_RATE * _smooth_noise(rng, n, TURN_CORR_MM, step)).tolist()
    x, y = start
    theta = heading
    points = [(x, y)]
    for om in omega:
        if margin:
            gx = max(0.0, 1 - (x - x0) / margin) - max(0.0, 1 - (x1 - x) / margin)
            gy = max(0.0, 1 - (y - y0) / margin) - max(0.0, 1 - (y1 - y) / margin)
            g = math.hypot(gx, gy)
            if g > 0:
                diff = (math.atan2(gy, gx) - theta + math.pi) % (2 * math.pi) - math.pi
                om += WALL_STEER * g * diff / margin
        theta += min(max(om, -max_turn), max_turn) * step
        x += step * math.cos(theta)
        y += step * math.sin(theta)
        points.append((x, y))
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            break
    return np.array(points)


def _fill(
    p: SpaghettiParams,
    bounds: Bounds,
    rng: np.random.Generator,
    width: float,
    step: float,
    make: Callable[[float, list[np.ndarray]], np.ndarray],
) -> list[np.ndarray]:
    """Walks ``make(length, earlier walks)`` of random length: ``noodles`` of them, or (auto) until their
    total length times ``width`` reaches ``COVER`` of the inner area."""
    x0, y0, x1, y1 = bounds
    target = COVER[p.style] * (x1 - x0) * (y1 - y0) / width
    lines: list[np.ndarray] = []
    total = 0.0
    while len(lines) < p.noodles if p.noodles else total < target:
        line = make(_mean_length(p, bounds) * rng.uniform(1 - NOODLE_SPREAD, 1 + NOODLE_SPREAD), lines)
        lines.append(line)
        total += (len(line) - 1) * step
    return lines


def _spread(box: Bounds, lines: list[np.ndarray], rng: np.random.Generator) -> tuple[float, float]:
    """Mitchell's best candidate: of ``CANDIDATES`` random points in ``box``, the one farthest from ``lines``."""
    x0, y0, x1, y1 = box
    candidates = np.column_stack([rng.uniform(x0, x1, CANDIDATES), rng.uniform(y0, y1, CANDIDATES)])
    if not lines:
        return float(candidates[0, 0]), float(candidates[0, 1])
    distance, _ = cKDTree(np.vstack([line[::SPREAD_STRIDE] for line in lines])).query(candidates)
    x, y = candidates[int(np.argmax(distance))]
    return float(x), float(y)


def _frame_start(bounds: Bounds, rng: np.random.Generator) -> tuple[tuple[float, float], tuple[float, float]]:
    """A random point on the inner rectangle's edge and the outward unit normal there."""
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    t = rng.uniform(0.0, 2 * (w + h))
    if t < w:
        return (x0 + t, y0), (0.0, -1.0)
    if t < 2 * w:
        return (x0 + t - w, y1), (0.0, 1.0)
    if t < 2 * w + h:
        return (x0, y0 + t - 2 * w), (-1.0, 0.0)
    return (x1, y0 + t - 2 * w - h), (1.0, 0.0)


def _anchored_walks(
    p: SpaghettiParams, bounds: Bounds, rng: np.random.Generator, *, step: float, max_turn: float, curliness: float
) -> list[np.ndarray]:
    """Unsteered walks from the inner edge until they leave the inner rectangle, each led in by a stub
    half a frame deep in the frame and heading at the emptiest of a few random points of the middle."""
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    middle = (x0 + w / 4, y0 + h / 4, x1 - w / 4, y1 - h / 4)

    def make(length: float, lines: list[np.ndarray]) -> np.ndarray:
        (sx, sy), (nx, ny) = _frame_start(bounds, rng)
        tx, ty = _spread(middle, lines, rng)
        line = walk((sx, sy), math.atan2(ty - sy, tx - sx), length, bounds, rng, curliness=curliness, max_turn=max_turn, step=step, steer=False)
        return np.vstack([(sx + nx * p.frame_mm / 2, sy + ny * p.frame_mm / 2), line])

    return _fill(p, bounds, rng, p.noodle_mm, step, make)


def _tangle_lines(p: SpaghettiParams, bounds: Bounds, rng: np.random.Generator) -> list[np.ndarray]:
    return _anchored_walks(p, bounds, rng, step=STEP_MM, max_turn=2 / p.noodle_mm, curliness=p.curliness)


def _curl(line: np.ndarray, radius: float, advance: float, rng: np.random.Generator) -> np.ndarray:
    """``line`` with a rotating offset of jittered ``radius`` turning once per jittered ``advance`` of arc.

    The offset grows from zero over the first loop, so the curl starts exactly at the line's start.
    """
    n = len(line)
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    r_jit, a_jit = CURL_JITTER
    r = radius * (1 + r_jit * np.tanh(_smooth_noise(rng, n, CURL_CORR_MM, CURL_STEP_MM)))
    r *= np.clip(s / advance, 0.0, 1.0)
    pitch = advance * (1 + a_jit * np.tanh(_smooth_noise(rng, n, CURL_CORR_MM, CURL_STEP_MM)))
    phase = rng.uniform(0, 2 * math.pi) + rng.choice([-1.0, 1.0]) * 2 * math.pi * np.concatenate([[0.0], np.cumsum(seg / pitch[1:])])
    return line + r[:, None] * np.column_stack([np.cos(phase), np.sin(phase)])


def _curly_lines(p: SpaghettiParams, bounds: Bounds, rng: np.random.Generator) -> list[np.ndarray]:
    radius = CURL_RADIUS * p.noodle_mm
    lo, hi = CURL_ADVANCE
    advance = radius * (lo + (hi - lo) * p.curliness)
    walks = _anchored_walks(p, bounds, rng, step=CURL_STEP_MM, max_turn=0.5 / radius, curliness=CURL_BASE_TURN * p.curliness)
    return [_curl(line, radius, advance, rng) for line in walks]


def _woven_lines(p: SpaghettiParams, bounds: Bounds, rng: np.random.Generator) -> list[np.ndarray]:
    """Steered walks from the emptiest of a few random points, in a random direction."""
    x0, y0, x1, y1 = bounds
    m = _margin(bounds)
    max_turn = 1 / (WOVEN_RADIUS * _clearance(p))

    def make(length: float, lines: list[np.ndarray]) -> np.ndarray:
        start = _spread((x0 + m, y0 + m, x1 - m, y1 - m), lines, rng)
        return walk(start, rng.uniform(0, 2 * math.pi), length, bounds, rng, curliness=p.curliness, max_turn=max_turn)

    return _fill(p, bounds, rng, p.noodle_mm + p.min_feature_mm, STEP_MM, make)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``(start, stop)`` index ranges of the True runs of ``mask``."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def _crossings(points: np.ndarray, nid: np.ndarray, k: np.ndarray, window: int) -> np.ndarray:
    """``(m, 2)`` start indices of centreline segments that cross (pairs closer than ``window`` on one noodle excluded)."""
    starts = np.flatnonzero(nid[:-1] == nid[1:])
    segs = shapely.linestrings(np.stack([points[starts], points[starts + 1]], axis=1))
    left, right = shapely.STRtree(segs).query(segs, predicate="intersects")
    a, b = starts[left], starts[right]
    keep = (a < b) & ~((nid[a] == nid[b]) & (np.abs(k[a] - k[b]) < window))
    return np.column_stack([a[keep], b[keep]])


def _alternate(cross: np.ndarray, nid: np.ndarray, k: np.ndarray, group: int, rng: np.random.Generator) -> np.ndarray:
    """Over side (0 or 1) of every crossing, alternating along each noodle where the crossings allow.

    A crossing within ``group`` points of the previous one along a noodle keeps that noodle's state
    instead: a noodle cannot pass over one noodle and right away under another (its white band must
    stop ``D`` short of the noodle above), so close crossings take turns as a bunch.
    """
    over = np.full(len(cross), -1)
    events = sorted((int(nid[i]), int(k[i]), c, side) for c, pair in enumerate(cross.tolist()) for side, i in enumerate(pair))
    noodle, last, last_k = -1, None, 0
    for n, at, c, side in events:
        if n != noodle:
            noodle, last = n, None
        if over[c] < 0:
            if last is None:
                on_top = bool(rng.random() < 0.5)
            else:
                on_top = last if at - last_k <= group else not last
            over[c] = side if on_top else 1 - side
        last, last_k = over[c] == side, at
    return over


def _standing(nid: np.ndarray, cross: np.ndarray, over: np.ndarray, reach: int) -> np.ndarray:
    """Per point: +1 if the nearest crossing along its noodle (within ``reach`` points) has it on top, -1 below, else 0."""
    sides = np.concatenate([cross[:, 0], cross[:, 1]])
    on_top = np.concatenate([over == 0, over == 1])
    order = np.argsort(sides, kind="stable")
    sides, on_top = sides[order], on_top[order]
    standing = np.zeros(len(nid), dtype=np.int8)
    if not len(sides):
        return standing
    i = np.arange(len(nid))
    j = np.searchsorted(sides, i)
    before, after = sides[np.maximum(j - 1, 0)], sides[np.minimum(j, len(sides) - 1)]
    d_before = np.where((j > 0) & (nid[before] == nid), i - before, reach + 1)
    d_after = np.where((j < len(sides)) & (nid[after] == nid), after - i, reach + 1)
    nearest = np.where(d_before <= d_after, np.maximum(j - 1, 0), np.minimum(j, len(sides) - 1))
    near = np.minimum(d_before, d_after) <= reach
    standing[near] = np.where(on_top[nearest[near]], 1, -1)
    return standing


def _yielders(
    a: np.ndarray, b: np.ndarray, nid: np.ndarray, k: np.ndarray, cross: np.ndarray, over: np.ndarray, rank: np.ndarray, reach: int
) -> np.ndarray:
    """The point of every conflicting pair ``(a, b)`` (``a < b``) that turns black.

    A pair within ``reach`` points (along both noodles) of a crossing of the same two noodles belongs
    to the nearest one, and its under-noodle point yields. Elsewhere a point near a crossing it
    passes under yields to one passing nothing, and that to one near a crossing it passes over (so a
    third noodle does not cut the over-noodle of a crossing); a tie goes against the noodle of lower
    ``rank`` (the later point when a noodle comes close to itself).
    """
    n = len(rank)
    ckey = nid[cross[:, 0]] * n + nid[cross[:, 1]]
    order = np.argsort(ckey, kind="stable")
    ckey, ka, kb, under = ckey[order], k[cross[order, 0]], k[cross[order, 1]], 1 - over[order]
    pkey = nid[a] * n + nid[b]
    lo, hi = np.searchsorted(ckey, pkey, "left"), np.searchsorted(ckey, pkey, "right")
    best = np.full(len(a), reach + 1)
    pick = np.full(len(a), -1)
    for j in range(int((hi - lo).max(initial=0))):
        c = np.minimum(lo + j, max(len(ckey) - 1, 0))
        d = np.maximum(np.abs(k[a] - ka[c]), np.abs(k[b] - kb[c]))
        better = (lo + j < hi) & (d < best)
        best[better], pick[better] = d[better], c[better]
    standing = _standing(nid, cross, over, reach)
    by_rank = np.where(nid[a] == nid[b], b, np.where(rank[nid[a]] < rank[nid[b]], a, b))
    by_standing = np.where(standing[a] == standing[b], by_rank, np.where(standing[a] < standing[b], a, b))
    return np.where(pick >= 0, np.where(under[pick] == 0, a, b), by_standing)


def weave(lines: list[np.ndarray], clearance: float, rng: np.random.Generator) -> tuple[list[np.ndarray], int]:
    """White pieces of ``lines`` (sampled every ``STEP_MM``) after over/under and close-approach cuts.

    Returns the kept centreline runs (any two points of different runs, or of one run more than
    ``window`` apart along it, are >= ``clearance`` apart) and the number of crossings.
    """
    points = np.vstack(lines)
    nid = np.repeat(np.arange(len(lines)), [len(line) for line in lines])
    k = np.concatenate([np.arange(len(line)) for line in lines])
    window = math.ceil(math.pi * clearance / 2 / STEP_MM)

    a, b = cKDTree(points).query_pairs(clearance, output_type="ndarray").T
    conflict = ~((nid[a] == nid[b]) & (np.abs(k[a] - k[b]) < window))
    a, b = a[conflict], b[conflict]
    cross = _crossings(points, nid, k, window)
    over = _alternate(cross, nid, k, math.ceil(CROSSING_GROUP * clearance / STEP_MM), rng)
    reach = math.ceil(CROSSING_REACH * clearance / STEP_MM)
    white = np.ones(len(points), dtype=bool)
    white[_yielders(a, b, nid, k, cross, over, rng.permutation(len(lines)), reach)] = False
    return [points[s:e] for s, e in _pieces(points, nid, white, clearance, window)], len(cross)


def _pieces(points: np.ndarray, nid: np.ndarray, white: np.ndarray, clearance: float, window: int) -> list[tuple[int, int]]:
    """``(start, stop)`` runs of white points per noodle, gaps widened until their ends are ``clearance`` apart.

    Points closer than ``window`` along a noodle are exempt from the conflict test; with turning radius
    >= ``clearance / 2`` their distance grows with their arc distance, so checking the two ends of a
    short gap covers every pair across it. The shorter side of a too-short gap loses a point at a time.
    """
    pieces: list[tuple[int, int]] = []
    breaks = (np.flatnonzero(np.diff(nid)) + 1).tolist()
    for lo, hi in zip([0, *breaks], [*breaks, len(nid)], strict=True):
        kept: list[list[int]] = []
        for s, e in _runs(white[lo:hi]):
            s, e = s + lo, e + lo
            while kept and s < e:
                ps, pe = kept[-1]
                if s - (pe - 1) >= window or math.dist(points[pe - 1], points[s]) >= clearance:
                    break
                if e - s >= pe - ps:
                    kept[-1][1] -= 1
                    if kept[-1][1] == ps:
                        kept.pop()
                else:
                    s += 1
            if s < e:
                kept.append([s, e])
        pieces.extend((s, e) for s, e in kept)
    return pieces


class _Strands:
    """Jobard-Lefer streamlines of a smooth direction field, kept ``test`` apart by a spatial hash."""

    def __init__(self, p: SpaghettiParams, bounds: Bounds, rng: np.random.Generator):
        x0, y0, x1, y1 = bounds
        g = STRAND_GRID_MM
        sigma = STRAND_SCALE * max(x1 - x0, y1 - y0) / g
        pad = math.ceil(3 * sigma)
        nx, ny = math.ceil((x1 - x0) / g) + 3, math.ceil((y1 - y0) / g) + 3
        noise = gaussian_filter(rng.standard_normal((ny + 2 * pad, nx + 2 * pad)), sigma)[pad:-pad, pad:-pad]
        angle = rng.uniform(0.0, math.pi) + p.curliness * STRAND_BEND * noise / noise.std()
        self.u: list[list[float]] = np.cos(angle).tolist()
        self.v: list[list[float]] = np.sin(angle).tolist()
        self.fx0, self.fy0 = x0 - g, y0 - g
        self.bounds = bounds
        self.test = _clearance(p)
        self.test2 = self.test**2
        self.window = math.ceil(math.pi * self.test / 2 / STEP_MM)
        self.grid: dict[tuple[int, int], list[tuple[float, float]]] = {}

    def direction(self, x: float, y: float) -> tuple[float, float]:
        fx, fy = (x - self.fx0) / STRAND_GRID_MM, (y - self.fy0) / STRAND_GRID_MM
        i, j = int(fx), int(fy)
        tx, ty = fx - i, fy - j
        u0, u1, v0, v1 = self.u[j], self.u[j + 1], self.v[j], self.v[j + 1]
        dx = (1 - ty) * ((1 - tx) * u0[i] + tx * u0[i + 1]) + ty * ((1 - tx) * u1[i] + tx * u1[i + 1])
        dy = (1 - ty) * ((1 - tx) * v0[i] + tx * v0[i + 1]) + ty * ((1 - tx) * v1[i] + tx * v1[i + 1])
        n = math.hypot(dx, dy)
        return dx / n, dy / n

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        return math.floor(x / self.test), math.floor(y / self.test)

    def _inside(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.bounds
        return x0 <= x <= x1 and y0 <= y <= y1

    def _blocked(self, x: float, y: float, own: dict[tuple[int, int], list[tuple[float, float, int]]], k: int) -> bool:
        cx, cy = self._cell(x, y)
        for c in ((cx + a, cy + b) for a in (-1, 0, 1) for b in (-1, 0, 1)):
            for px, py in self.grid.get(c, ()):
                if (px - x) ** 2 + (py - y) ** 2 < self.test2:
                    return True
            for px, py, i in own.get(c, ()):
                if abs(i - k) >= self.window and (px - x) ** 2 + (py - y) ** 2 < self.test2:
                    return True
        return False

    def _march(self, seed: tuple[float, float], sign: int, own: dict[tuple[int, int], list[tuple[float, float, int]]]) -> list[tuple[float, float]]:
        x, y = seed
        h = sign * STEP_MM
        px, py = self.direction(x, y)
        points: list[tuple[float, float]] = []
        k = 0
        while True:
            k += 1
            dx, dy = self.direction(x, y)
            mx, my = self.direction(x + h / 2 * dx, y + h / 2 * dy)
            nx, ny = x + h * mx, y + h * my
            if mx * px + my * py < 0 or not self._inside(nx, ny) or self._blocked(nx, ny, own, sign * k):
                return points
            own.setdefault(self._cell(nx, ny), []).append((nx, ny, sign * k))
            points.append((nx, ny))
            x, y, px, py = nx, ny, mx, my

    def trace(self, seed: tuple[float, float]) -> list[tuple[float, float]] | None:
        if not self._inside(*seed) or self._blocked(*seed, {}, 0):
            return None
        own = {self._cell(*seed): [(seed[0], seed[1], 0)]}
        forward = self._march(seed, 1, own)
        line = self._march(seed, -1, own)[::-1] + [seed] + forward
        if len(line) < 2:
            return None
        for x, y in line:
            self.grid.setdefault(self._cell(x, y), []).append((x, y))
        return line

    def side_seeds(self, line: list[tuple[float, float]]) -> list[tuple[float, float]]:
        offset = SEED_FACTOR * self.test
        stride = max(1, round(SEED_STRIDE_MM / STEP_MM))
        seeds: list[tuple[float, float]] = []
        for i in range(1, len(line) - 1, stride):
            (ax, ay), (x, y), (bx, by) = line[i - 1], line[i], line[i + 1]
            tx, ty = bx - ax, by - ay
            n = math.hypot(tx, ty)
            nx, ny = -ty / n * offset, tx / n * offset
            seeds += [(x + nx, y + ny), (x - nx, y - ny)]
        return seeds


def _streamlines(p: SpaghettiParams, bounds: Bounds, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """Evenly spaced streamlines, traced one at a time until they fill the inner rectangle."""
    strands = _Strands(p, bounds, rng)
    x0, y0, x1, y1 = bounds
    pitch = SEED_FACTOR * strands.test
    gx, gy = np.meshgrid(np.arange(x0 + pitch / 2, x1, pitch), np.arange(y0 + pitch / 2, y1, pitch))
    grid_seeds = np.column_stack([gx.ravel(), gy.ravel()])[rng.permutation(gx.size)].tolist()
    for gx_seed, gy_seed in grid_seeds:
        queue: deque[tuple[float, float]] = deque([(gx_seed, gy_seed)])
        while queue:
            line = strands.trace(queue.popleft())
            if line is not None:
                yield np.array(line)
                queue.extend(strands.side_seeds(line))


def _strand_lines(p: SpaghettiParams, bounds: Bounds, rng: np.random.Generator) -> list[np.ndarray]:
    """Streamlines chopped into rods of random length with staggered ends (the first ``noodles`` rods unless 0)."""
    x0, y0, x1, y1 = bounds
    span = max(x1 - x0, y1 - y0) / STEP_MM
    lo, hi = STRAND_LENGTH
    gap = math.ceil(STRAND_END_GAP * _clearance(p) / STEP_MM)
    shortest = math.ceil(MIN_PIECE * p.noodle_mm / STEP_MM) + 1
    rods: list[np.ndarray] = []
    for line in _streamlines(p, bounds, rng):
        start = -round(rng.uniform(0.0, hi * span))  # rods run on beyond the streamline's start
        while start < len(line):
            stop = start + round(rng.uniform(lo, hi) * span)
            rod = line[max(start, 0) : max(stop, 0)]
            if len(rod) >= shortest:
                rods.append(rod)
                if len(rods) == p.noodles:
                    return rods
            start = stop + gap
    return rods


LINES = {"tangle": _tangle_lines, "woven": _woven_lines, "curly": _curly_lines, "strands": _strand_lines}


def centerlines(params: SpaghettiParams) -> list[np.ndarray]:
    """Noodle centrelines before any cut: strokes (tangle, curly), whole noodles (woven) or rods (strands)."""
    p = params
    _validate(p)
    return LINES[p.style](p, inner_bounds(p.width_mm, p.height_mm, p.frame_mm), np.random.default_rng(p.seed))


def _band_holes(p: SpaghettiParams, runs: list[np.ndarray], inner: ShapelyPolygon) -> list[Polygon]:
    lines = np.array([LineString(run) for run in runs], dtype=object)
    bands = shapely.intersection(shapely.buffer(lines, p.noodle_mm / 2, quad_segs=8), inner)
    cut = open_holes(bands, inset_mm=0.0, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    shapes = [ShapelyPolygon(c) for c in cut]
    sound = notch_free(shapes, p.min_feature_mm)
    return [cut[sound[i]] for i in separated([shapes[i] for i in sound], p.min_feature_mm)]


def generate(params: SpaghettiParams) -> Pattern:
    """Build the spaghetti pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    rng = np.random.default_rng(p.seed)
    lines = LINES[p.style](p, bounds, rng)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    meta: dict[str, object] = {"style": p.style, "noodle_mm": round(p.noodle_mm, 4), "noodles": len(lines)}

    if p.style in ("tangle", "curly"):
        paths = np.array([LineString(line) for line in lines], dtype=object)
        strokes: BaseGeometry = shapely.union_all(shapely.buffer(paths, p.noodle_mm / 2, quad_segs=8))
        holes = strokes_to_holes(strokes, inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    elif p.style == "woven":
        clearance = _clearance(p)
        runs, meta["crossings"] = weave(lines, clearance, rng)
        shortest = MIN_PIECE * p.noodle_mm / STEP_MM
        holes = _band_holes(p, [r for r in runs if len(r) > shortest], inner)
    else:
        holes = _band_holes(p, lines, inner)

    meta |= {"holes": len(holes), "curliness": round(p.curliness, 4), "seed": p.seed}
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "spaghetti", meta)
