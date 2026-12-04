"""Sashiko: Japanese running-stitch embroidery cut as white stitches in black material.

Every stitch is a separate hole - a rounded rectangle (stadium) ``thread_mm`` wide - laid on a
stitch graph whose edges are straight lines or arcs. Two traditions are drawn:

- hitomezashi ("one-stitch sashiko"): on a square grid of ``stitch_mm`` every vertical and
  horizontal line is a running stitch, one stitch per grid unit, alternating front and back. A line
  is fully described by one bit - is its first stitch on the front? - so a design is two binary
  words, one for the vertical and one for the horizontal lines (K. A. Seaton & C. Hayes,
  "Mathematical specification of hitomezashi designs", Journal of Mathematics and the Arts 2023,
  https://doi.org/10.1080/17513472.2023.2187999):

  - ``hitomezashi``: seeded coin-flip words, the aleatoric pattern of emergent loops popularised by
    Ayliean MacDonald (Numberphile, "Hitomezashi Stitch Patterns",
    https://www.numberphile.com/videos/hitomezashi-stitch-patterns; MathWorld,
    https://mathworld.wolfram.com/HitomezashiPattern.html);
  - ``jujizashi`` (ten-cross stitch): offset crosses, ``v = 011``, ``w = 0110`` (Seaton & Hayes, 2.3.4);
  - ``kakinohana`` (persimmon flower stitch): offset four-lobed flowers, ``v = 010``,
    ``w = 10100101`` (Seaton & Hayes, 2.3.7).

- moyozashi (pattern sashiko): dashed running stitches tracing a pre-printed motif that never touch,
  leaving the line crossings open (Seaton & Hayes, section 1; B. S. Pickett, "Sashiko: the Stitched
  Geometry of Rural Japan", Bridges 2006, https://archive.bridgesmathart.org/2006/bridges2006-211.pdf):

  - ``asanoha_stitch``: hemp leaf - a triangular lattice of edge ``4 * stitch_mm`` with every triangle
    split into three by spokes from its centre to its corners (Sashi.Co, "How to draw AsanoHa Pattern",
    https://en-sashiko.sashico.com/asanoha_pattern_workshop);
  - ``shippo_stitch``: seven treasures - interlocking circles of radius ``pitch / sqrt(2)`` on a square
    lattice of pitch ``5 * stitch_mm``, each cut into four arcs by its neighbours (lens-shaped petals
    forming four-petalled flowers; SewGuide, "Shippo-tsunagi Sashiko",
    https://sewguide.com/shippo-tsunagi-sashiko-embroidery-pattern/); the radius is shrunk slightly so
    diagonal neighbours do not touch.

Stitch ends never meet: at every graph vertex all stitches stop short at the same trim distance,
found numerically as the smallest arc length at which the cap centres of every pair of incident
stitches are >= ``min_feature + thread`` apart (so the caps are >= ``min_feature`` apart). Between the
trimmed ends each edge carries ``n`` stitches of about ``stitch_mm`` with gaps of half that (one
hitomezashi stitch per grid unit). Stitches not inside the frame are dropped; ``separated`` is the
final guard against any remaining close pair.

Why the contest rules hold: each hole is a buffered line, so it is simply connected and at least
``thread_mm`` (>= min_gap) wide; trims, dash gaps and the grid spacing keep holes >= min_feature apart;
disjoint simply connected holes inside the solid inner rectangle keep the material one region.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import shapely
from shapely import LineString
from shapely.ops import substring

from decor_plate.geometry import QUAD_SEGS, coords, hole_pattern, inner_bounds, separated
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

Style = Literal["hitomezashi", "jujizashi", "kakinohana", "asanoha_stitch", "shippo_stitch"]

WORDS: dict[str, tuple[str, str]] = {
    "jujizashi": ("011", "0110"),
    "kakinohana": ("010", "10100101"),
}
"""Hitomezashi encodings (vertical-line word, horizontal-line word); 1 = the line's first stitch is on the front."""

ASANOHA_UNITS = 4
"""Asanoha triangle edge, in stitch lengths."""

SHIPPO_UNITS = 5
"""Shippo circle pitch, in stitch lengths."""

ARC_POINTS = 33
"""Points per quarter arc of the shippo circles."""

DASH_GAP_RATIO = 0.5
"""Nominal gap between consecutive stitches of one line, relative to the stitch length."""

MIN_ELONGATION = 1.5
"""Shortest stitch hole, relative to the thread width, so stitches read as dashes rather than dots."""

SEPARATION_MARGIN_MM = 0.05
"""Extra hole spacing absorbing chord-versus-arc dash gaps and polygonised arcs."""

TRIM_STEP_MM = 0.05
"""Arc-length sampling step of the vertex trim search (trims round up to the next sample)."""

INSCRIBED_WIDTH = math.cos(math.pi / (4 * QUAD_SEGS))
"""Narrowest width of a buffered stitch polygon relative to the thread width."""


@dataclass(frozen=True)
class SashikoParams:
    style: Style = "hitomezashi"  # stitch pattern: hitomezashi grid designs or asanoha / shippo motifs
    stitch_mm: float = 6.0  # stitch length / grid unit
    thread_mm: float = 1.8  # stitch (white) width
    seed: int = 0  # random line parities of the hitomezashi style
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


class Edge(NamedTuple):
    """One line of the stitch graph between two vertices identified by exact (integer) keys."""

    line: LineString
    start: Hashable
    end: Hashable


Bounds = tuple[float, float, float, float]


def _validate(p: SashikoParams) -> None:
    if p.thread_mm * INSCRIBED_WIDTH < p.min_gap_mm:
        raise ValueError(
            f"thread_mm {p.thread_mm:g} is narrower than min_gap {p.min_gap_mm:g} mm;"
            f" use thread_mm >= {p.min_gap_mm / INSCRIBED_WIDTH:.3f}"
        )
    if p.stitch_mm - p.thread_mm < p.min_feature_mm:
        raise ValueError(
            f"stitch_mm {p.stitch_mm:g} leaves less than min_feature {p.min_feature_mm:g} mm between parallel stitches;"
            f" use stitch_mm >= {p.thread_mm + p.min_feature_mm:g}"
        )


def _grid(lo: float, hi: float, unit: float) -> np.ndarray:
    """Grid line positions ``unit`` apart, centred on ``[lo, hi]`` and inside it."""
    n = math.floor((hi - lo) / unit)
    return (lo + hi) / 2 + (np.arange(n + 1) - n / 2) * unit


def _bits(word: str, n: int) -> np.ndarray:
    return np.resize(np.array([int(c) for c in word]), n)


def _hitomezashi_edges(xs: np.ndarray, ys: np.ndarray, v: np.ndarray, w: np.ndarray) -> list[Edge]:
    """Running stitches: vertical line ``k`` is stitched on unit ``j`` when ``j + v[k]`` is odd; likewise rows."""
    edges = [
        Edge(LineString([(x, ys[j]), (x, ys[j + 1])]), (k, j), (k, j + 1))
        for k, x in enumerate(xs)
        for j in range(len(ys) - 1)
        if (j + v[k]) % 2
    ]
    edges += [
        Edge(LineString([(xs[i], y), (xs[i + 1], y)]), (i, j), (i + 1, j))
        for j, y in enumerate(ys)
        for i in range(len(xs) - 1)
        if (i + w[j]) % 2
    ]
    return edges


def _lattice_range(lo: float, hi: float, step: float) -> range:
    """Indices ``n`` with ``n * step`` covering ``[lo, hi]`` plus one step on each side."""
    return range(math.floor(lo / step) - 1, math.ceil(hi / step) + 2)


def _asanoha_edges(bounds: Bounds, edge_mm: float) -> list[Edge]:
    """Triangular lattice (horizontal rows) plus spokes from every triangle centre to its three corners."""
    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    row = edge_mm * math.sqrt(3) / 2

    def point(q: tuple[int, int]) -> tuple[float, float]:
        return cx + (q[0] + q[1] / 2) * edge_mm, cy + q[1] * row

    edges: list[Edge] = []
    for j in _lattice_range(y0 - cy, y1 - cy, row):
        for i in _lattice_range(x0 - cx - j * edge_mm / 2, x1 - cx - j * edge_mm / 2, edge_mm):
            a, b, c, d = (i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)
            edges += [Edge(LineString([point(u), point(v)]), u, v) for u, v in ((a, b), (a, c), (b, c))]
            for kind, corners in (("up", (a, b, c)), ("down", (b, c, d))):
                centre = tuple(np.mean([point(q) for q in corners], axis=0))
                edges += [Edge(LineString([centre, point(q)]), (kind, i, j), q) for q in corners]
    return edges


def _shippo_edges(bounds: Bounds, pitch: float, clearance: float) -> list[Edge]:
    """Arcs of circles centred on a square lattice of ``pitch``, cut by their four axis neighbours.

    The traditional radius ``pitch / sqrt(2)`` makes diagonal neighbours touch at every lattice-cell
    corner, where tangent stitches would need very long trims. The radius is shrunk by
    ``clearance / 2`` so diagonal neighbours stay ``clearance`` apart; each corner then holds four
    nearby crossings. The tiny arcs between them are dropped and the crossings form one vertex,
    keyed by the cell corner in half-pitch units.
    """
    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    radius = pitch / math.sqrt(2) - clearance / 2
    half = math.acos(pitch / 2 / radius)  # half the angle of an arc between two neighbour crossings
    sweep = np.linspace(-half, half, ARC_POINTS)
    edges: list[Edge] = []
    for i in _lattice_range(x0 - cx, x1 - cx, pitch):
        for j in _lattice_range(y0 - cy, y1 - cy, pitch):
            for quarter in range(4):
                mid = quarter * math.pi / 2
                angle = mid + sweep
                centre = (cx + i * pitch, cy + j * pitch)
                arc = np.column_stack([centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)])
                start, end = (
                    (2 * i + round(math.sqrt(2) * math.cos(t)), 2 * j + round(math.sqrt(2) * math.sin(t)))
                    for t in (mid - math.pi / 4, mid + math.pi / 4)
                )
                edges.append(Edge(LineString(arc), start, end))
    return edges


def _edges(p: SashikoParams, bounds: Bounds, need: float) -> list[Edge]:
    x0, y0, x1, y1 = bounds
    match p.style:
        case "hitomezashi" | "jujizashi" | "kakinohana":
            xs, ys = _grid(x0, x1, p.stitch_mm), _grid(y0, y1, p.stitch_mm)
            if p.style == "hitomezashi":
                rng = np.random.default_rng(p.seed)
                v, w = rng.integers(0, 2, len(xs)), rng.integers(0, 2, len(ys))
            else:
                v, w = _bits(WORDS[p.style][0], len(xs)), _bits(WORDS[p.style][1], len(ys))
            return _hitomezashi_edges(xs, ys, v, w)
        case "asanoha_stitch":
            return _asanoha_edges(bounds, ASANOHA_UNITS * p.stitch_mm)
        case "shippo_stitch":
            return _shippo_edges(bounds, SHIPPO_UNITS * p.stitch_mm, need)
        case _:
            raise ValueError(
                f"unknown style {p.style!r}; use hitomezashi, jujizashi, kakinohana, asanoha_stitch or shippo_stitch"
            )


def _trims(edges: list[Edge], need: float) -> np.ndarray:
    """``(n, 2)`` arc lengths at which each edge's stitches stop short of its start and end vertex.

    A vertex's trim is the smallest sampled arc length from which the points on every pair of its
    edges are >= ``need`` apart (at least ``need / 2``, which spaces collinear stitches). A pair still
    too close at half the shorter edge cannot be separated: its vertex trim is infinite.
    """
    lines = np.array([e.line for e in edges], dtype=object)
    lengths = shapely.length(lines)
    ends = np.concatenate([lines, shapely.reverse(lines)])  # every edge oriented away from its start, then its end
    end_lengths = np.concatenate([lengths, lengths])
    groups: dict[Hashable, list[int]] = defaultdict(list)
    for o, key in enumerate([e.start for e in edges] + [e.end for e in edges]):
        groups[key].append(o)
    vertex = np.empty(len(ends), dtype=int)
    for g, members in enumerate(groups.values()):
        vertex[members] = g
    pairs = np.array(
        [(a, b) for members in groups.values() for k, a in enumerate(members) for b in members[k + 1 :]], dtype=int
    ).reshape(-1, 2)
    trim = np.full(len(groups), need / 2)
    if len(pairs):
        limit = np.minimum(end_lengths[pairs[:, 0]], end_lengths[pairs[:, 1]]) / 2
        a = np.arange(need / 2, limit.max() + TRIM_STEP_MM, TRIM_STEP_MM)
        used, index = np.unique(pairs, return_inverse=True)
        points = shapely.line_interpolate_point(np.repeat(ends[used], len(a)), np.tile(a, len(used)))
        xy = shapely.get_coordinates(points).reshape(len(used), len(a), 2)
        index = index.reshape(-1, 2)
        close = (np.linalg.norm(xy[index[:, 0]] - xy[index[:, 1]], axis=2) < need) & (a <= limit[:, None])
        last = len(a) - 1 - np.argmax(close[:, ::-1], axis=1)
        pair_trim = np.where(close.any(axis=1), a[last] + TRIM_STEP_MM, need / 2)
        np.maximum.at(trim, vertex[pairs[:, 0]], np.where(pair_trim > limit, np.inf, pair_trim))
    return trim[vertex].reshape(2, -1).T


def _stitches(edges: list[Edge], trims: np.ndarray, p: SashikoParams) -> list[LineString]:
    """Stitch centrelines: ``n`` stitches of about ``stitch_mm`` (hole length) evenly filling each trimmed edge."""
    t = p.thread_mm
    shortest = MIN_ELONGATION * t
    gap = max(DASH_GAP_RATIO * p.stitch_mm, p.min_feature_mm + SEPARATION_MARGIN_MM)
    centrelines: list[LineString] = []
    for edge, (a0, a1) in zip(edges, trims, strict=True):
        span = edge.line.length - a0 - a1 + t  # hole extent left between the trims
        if span < shortest:
            raise ValueError(
                f"stitch_mm {p.stitch_mm:g} is too short for {p.style} with thread_mm {t:g} and min_feature"
                f" {p.min_feature_mm:g} mm: stitches would be shorter than {MIN_ELONGATION:g} x thread;"
                " increase stitch_mm or reduce thread_mm"
            )
        n = max(1, min(round((span + gap) / (p.stitch_mm + gap)), math.floor((span + gap) / (shortest + gap))))
        length = (span - (n - 1) * gap) / n
        for k in range(n):
            s0 = a0 + k * (length + gap)
            centrelines.append(substring(edge.line, s0, s0 + length - t))
    return centrelines


def generate(params: SashikoParams) -> Pattern:
    """Build the sashiko stitch pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    bounds = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    inner = shapely.box(*bounds)
    need = p.min_feature_mm + p.thread_mm + SEPARATION_MARGIN_MM  # centreline spacing of neighbouring stitches
    edges = _edges(p, bounds, need)
    edges = [e for e, hit in zip(edges, shapely.intersects(inner, [e.line for e in edges]), strict=True) if hit]
    centrelines = _stitches(edges, _trims(edges, need), p)
    holes = shapely.buffer(np.array(centrelines, dtype=object), p.thread_mm / 2, quad_segs=QUAD_SEGS)
    holes = holes[shapely.covers(inner, holes)].tolist()
    kept = [holes[i] for i in separated(holes, p.min_feature_mm)]
    meta: dict[str, object] = {
        "style": p.style,
        "stitch_mm": round(p.stitch_mm, 4),
        "thread_mm": round(p.thread_mm, 4),
        "seed": p.seed,
        "stitches": len(kept),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, [coords(h) for h in kept], "sashiko", meta)


