"""Venation: leaf veins and foliage - black vein networks and repeating leaves, fans and fern fronds.

Sources:

* space colonisation of auxin sources after Runions, Fuhrer, Lane, Federl, Rolland-Lagan and
  Prusinkiewicz, "Modeling and visualization of leaf venation patterns", ACM TOG 24(3), SIGGRAPH 2005
  (https://algorithmicbotany.org/papers/venation.sig2005.pdf, https://doi.org/10.1145/1073204.1073251),
  implemented here from the paper's description;
* leaf architecture (midrib, pinnate secondary veins curving along the margin, camptodromous
  venation): https://en.wikipedia.org/wiki/Leaf#Venation;
* ginkgo leaves (fan-shaped, notched into two lobes, veins forking dichotomously from the two vascular
  bundles of the petiole and running out to the margin):
  https://ucmp.berkeley.edu/seedplants/ginkgoales/ginkgomm.html, https://en.wikipedia.org/wiki/Ginkgo_biloba;
* fern fronds (pinnae set in pairs along a central rachis, the blade tapering to the tip):
  https://www.fs.usda.gov/wildflowers/beauty/ferns/structure.shtml,
  https://www.nzplants.auckland.ac.nz/en/about/ferns/structure/frond.html.

Styles (``size_mm`` is the scale of the motif):

* ``open`` - the paper's open (tree-like) venation filling the whole sheet. Vein trees start at roots
  spread along the frame. Every step throws ``DARTS_PER_STEP`` darts; a dart becomes an auxin source
  when it is farther than the birth distance ``b = size_mm * BIRTH_SHARE`` from every source and every
  vein node. Each source pulls the vein node closest to it; a pulled node grows a new node ``STEP_MM``
  along the normalised sum of unit vectors to its sources (equation 1). A source is removed once a vein
  node comes within the kill distance ``KILL_SHARE * b``. Once no darts land, the open spot farthest
  from the veins becomes a source until every point is within ``b`` of a vein. Veins thicken towards
  the roots with the tips they carry (the paper's pipe model, ``w ** 3`` summed at every branching),
  from ``vein_mm`` to ``MAX_WIDTH_FACTOR * vein_mm``.
* ``closed`` - the paper's closed venation: a source pulls every vein node in its relative neighbourhood
  (equation 2; no other node is closer both to the source and to that node), so several veins grow
  towards one source; it is removed only when all of them have reached the kill distance, and the
  veins that reached it are joined at the source, closing anastomosis loops (a reticulate network).
  A vein tip left less than min_gap from another vein is joined to it, so the two never meet in a waist.
* ``leaves`` - fallen leaves: repeating ovate pinnate leaves of length ``size_mm`` as white blades
  with a black midrib running from the petiole (the base, where the blade narrows into the black
  background) towards the tip and alternate secondary veins leaving it and curving towards the tip,
  ending clear of the margin (camptodromous).
* ``ginkgo`` - ginkgo fans of radius ``GINKGO_RADIUS_SHARE * size_mm``: two veins enter from the
  petiole and fork dichotomously wherever the two halves of a vein's wedge would be ``FORK_PITCH``
  vein widths apart, the forks turning smoothly apart; every vein runs out towards the wavy margin,
  which is notched between the two lobes. The fan is one white region combed by black veins that all
  hang from the petiole.
* ``fern_fronds`` - fern fronds of length ``2 * size_mm`` along a gently bent rachis: lanceolate
  pinnae in alternate pairs, longest about a third of the way up and shrinking to the tip; the black
  between left and right pinnae is the rachis.

Leaves, fans and fronds are packed over the sheet by dart throwing: candidates on a jittered lattice
with random turns (fronds keep a common upward lean) are placed largest scale first, each kept when all
its white parts stay >= ``vein_mm`` from every placed motif; the smaller scales fill the gaps. White
specks smaller than ``SPECK_GAPS * min_gap ** 2`` are dropped.

Why the contest rules hold:

* feature width: veins are strokes of width >= ``vein_mm`` >= min feature; motifs are kept
  ``vein_mm`` apart and white parts of one motif closer than min feature are resolved with
  ``geometry.separated``; the ginkgo notch is closed so its black is at least a vein wide;
* gap width: every white region is opened with a disk of radius >= min_gap / 2
  (``geometry.open_holes``/``strokes_to_holes``), parts clipped by the frame are opened again;
* connectivity: holes are simply connected and disjoint inside the solid inner rectangle, so the
  black is one region with the frame. In ``open``/``closed`` every vein node descends from a root on
  the frame and joining segments link existing nodes, so no vein is swallowed by a hole; in the motif
  styles the veins inside a motif reach the outline (midrib and ginkgo veins at the base) or hang from
  the midrib, so dropping interior rings never removes a vein;
* coverage: the material share inside the frame is checked against ``validate.COVERAGE_RANGE``;
* ``vein_mm`` below min feature, a ``size_mm`` too small to leave white of min gap between the veins
  (``min_size``), or one too large to cover the sheet, raises ``ValueError`` with a usable value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, MultiPolygon
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import coords, fillet_radius, hole_pattern, inner_box, open_holes, separated, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

Style = Literal["open", "closed", "leaves", "ginkgo", "fern_fronds"]

CORNER_MM = 0.5
"""Fillet radius of hole corners (at least half the minimum gap is used)."""

# --- space colonisation (open / closed) ---------------------------------------------------------

BIRTH_SHARE = 0.25
"""Birth distance of auxin sources (from sources and from veins) as a share of ``size_mm``."""

KILL_SHARE = 0.35
"""Kill distance as a share of the birth distance."""

STEP_MM = 1.2
"""Length of one vein segment (the paper's D)."""

DARTS_PER_STEP = 24
"""Darts thrown per growth step per 10 000 mm2 of inner area (the paper's rho)."""

ROOT_SPACING = 2.5
"""Spacing of the vein roots along the frame in ``size_mm``."""

SOURCE_MARGIN_SHARE = 0.5
"""Sources keep this share of the birth distance from the frame, so veins do not hug it."""

MAX_WIDTH_FACTOR = 2.5
"""Widest vein (at a root) in ``vein_mm``."""

PIPE_EXPONENT = 3.0
"""Pipe model exponent: a vein's width ** n is the sum over the tips it carries."""

RN_NEIGHBOURS = 12
"""Vein nodes nearest to a source tested for its relative neighbourhood."""

MAX_SOURCE_AGE = 60
"""Steps a closed-venation source may wait for its veins before it is dropped."""

MAX_STEPS = 4000
"""Safety cap on growth steps."""

MIN_BIRTH_FACTOR = 2.0
"""Least birth distance in ``vein_mm + min_gap`` (closer sources leave no white between veins)."""

OUTLINE_TOLERANCE_MM = 5e-4
"""Vein holes are shrunk by this much and simplified with it: drops the 1e-4 mm rounding zigzags of
their many-vertex outlines, which made buffers of the outline (the min-feature check) sprout spurious
sub-micron pockets. The hole only shrinks, so veins never get thinner."""

# --- motifs -------------------------------------------------------------------------------------

SCALES: dict[str, tuple[float, ...]] = {
    "leaves": (1.0, 0.8, 0.64),
    "ginkgo": (1.0, 0.8, 0.64, 0.5),
    "fern_fronds": (1.0, 0.75, 0.55, 0.4),
}
"""Motif scales placed in turn, largest first."""

LATTICE_SHARE = {"leaves": 0.45, "ginkgo": 0.5, "fern_fronds": 0.3}
"""Candidate lattice spacing as a share of the motif length at the current scale."""

PASSES = 3
"""Candidate lattices (with fresh jitter) thrown per scale."""

CLIPPED_SHARE = 0.3
"""Least share of a motif's white that must lie inside the frame for it to be placed."""

SPECK_GAPS = 2.5
"""White parts smaller than this many ``min_gap ** 2`` are dropped as specks."""

COORD_GRID_MM = 1e-4
"""Grid the output hole coordinates are snapped to (they are written with 4 decimals)."""

SIZE_SEARCH_STEP = 1.1
"""Growth factor when searching a feasible ``size_mm`` to suggest."""

LEAF_WIDTH = 0.44
"""Leaf blade width as a share of its length."""

FORK_PITCH = 2.1
"""Ginkgo veins fork when the spacing of the forked veins would reach this many vein widths."""

FORK_BLEND = 3.0
"""Run, in fork pitches, over which forked ginkgo veins turn from the parent's direction to their own."""

GINKGO_RADIUS_SHARE = 0.8
"""Ginkgo fan radius as a share of ``size_mm``."""

GINKGO_SPAN_DEG = 52.0
"""Half opening angle of the ginkgo fan."""

GINKGO_NOTCH = 0.22
"""Depth of the central notch between the two lobes, as a share of the fan radius."""

GINKGO_NOTCH_RAD = 0.09
"""Half width of the notch in radians."""

NOTCH_ROUND_MARGIN_MM = 0.1
"""Extra closing radius beyond half a vein that keeps the black of the ginkgo notch at least a vein wide."""

GINKGO_VARIANTS = 3
"""Fans with different margins and fork jitter per scale."""

FROND_ANGLE_DEG = 58.0
"""Angle between a pinna and the rachis (towards the tip)."""

FROND_GAP_FACTOR = 1.25
"""Black between neighbouring pinnae of one side in ``vein_mm``."""

FROND_BENDS = (-0.12, 0.0, 0.12)
"""Sideways bend of the rachis tip as a share of the frond length, one frond variant each."""

FROND_LEAN_DEG = 25.0
"""Largest lean of a frond from vertical (fronds grow upwards, y down on the sheet)."""


@dataclass(frozen=True)
class VenationParams:
    # open | closed (Runions et al. space colonisation over the sheet) | leaves | ginkgo | fern_fronds (repeating foliage)
    style: Style = "leaves"
    # motif scale: leaf length, 1.25x the ginkgo fan radius, half the frond length; 4x the vein birth distance in open/closed
    size_mm: float = 40.0
    # width of the thinnest black veins (and of the black between motifs)
    vein_mm: float = 1.6
    # random seed for source darts, roots, placement and turns
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


# ================================================================================================
# Space colonisation
# ================================================================================================


@dataclass
class _Veins:
    """Vein graph: node positions, the parent of each node (-1 for roots) and extra joining edges."""

    xy: np.ndarray
    parent: np.ndarray
    links: list[tuple[int, int]]


def _roots(rng: np.random.Generator, bounds: tuple[float, float, float, float], size: float) -> np.ndarray:
    """Root nodes on the inner edge, stratified along the perimeter away from the corners."""
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    perimeter = 2 * (w + h)
    n = max(4, round(perimeter / (ROOT_SPACING * size)))
    roots = []
    for i in range(n):
        u = (i + rng.uniform(0.25, 0.75)) / n * perimeter
        if u < w:
            roots.append((x0 + u, y0))
        elif u < w + h:
            roots.append((x1, y0 + u - w))
        elif u < 2 * w + h:
            roots.append((x1 - (u - w - h), y1))
        else:
            roots.append((x0, y1 - (u - 2 * w - h)))
    pts = np.array(roots)
    # Keep roots off the corners, where a vein would squeeze between two frame sides.
    corner = min(size * BIRTH_SHARE, w / 4, h / 4)
    pts[:, 0] = np.clip(pts[:, 0], x0 + corner, x1 - corner, where=(pts[:, 1] == y0) | (pts[:, 1] == y1), out=pts[:, 0])
    pts[:, 1] = np.clip(pts[:, 1], y0 + corner, y1 - corner, where=(pts[:, 0] == x0) | (pts[:, 0] == x1), out=pts[:, 1])
    return pts


def _relative_neighbours(sources: np.ndarray, nodes: np.ndarray, tree: cKDTree) -> list[np.ndarray]:
    """Per source, the vein nodes in its relative neighbourhood among its nearest ``RN_NEIGHBOURS`` nodes."""
    k = min(RN_NEIGHBOURS, len(nodes))
    dist, idx = tree.query(sources, k=k)
    dist, idx = dist.reshape(len(sources), k), idx.reshape(len(sources), k)
    out = []
    for d, ids in zip(dist, idx, strict=True):
        pts = nodes[ids]
        pair = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        # v (column) is excluded by any u (row) closer to s than v and closer to v than v is to s.
        excluded = (d[:, None] < d[None, :]) & (pair < d[None, :])
        out.append(ids[~excluded.any(axis=0)])
    return out


def _colonise(p: VenationParams, rng: np.random.Generator) -> _Veins:
    """Grow the vein graph over the inner rectangle (Runions et al. 2005, open or closed)."""
    x0, y0, x1, y1 = inner_box(p.width_mm, p.height_mm, p.frame_mm).bounds
    birth = p.size_mm * BIRTH_SHARE
    kill = birth * KILL_SHARE
    closed = p.style == "closed"
    margin = min(birth * SOURCE_MARGIN_SHARE, (x1 - x0) / 4, (y1 - y0) / 4)
    lo, hi = np.array([x0 + margin, y0 + margin]), np.array([x1 - margin, y1 - margin])
    darts = max(4, round(DARTS_PER_STEP * (x1 - x0) * (y1 - y0) / 10_000))

    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, birth / 3), np.arange(lo[1], hi[1] + 1e-9, birth / 3))
    grid = np.column_stack([gx.ravel(), gy.ravel()])

    roots = _roots(rng, (x0, y0, x1, y1), p.size_mm)
    xy = [tuple(r) for r in roots]
    parent = [-1] * len(roots)
    links: list[tuple[int, int]] = []
    sources = np.empty((0, 2))
    ages = np.empty(0, dtype=int)
    for _ in range(MAX_STEPS):
        nodes = np.array(xy)
        tree = cKDTree(nodes)
        # Dart throwing: accept darts far enough from the veins and from every source.
        cand = rng.uniform(lo, hi, size=(darts, 2))
        cand = cand[tree.query(cand)[0] > birth]
        new = []
        for c in cand:
            if len(sources) and np.min(np.hypot(*(sources - c).T)) <= birth:
                continue
            if new and np.min(np.hypot(*(np.array(new) - c).T)) <= birth:
                continue
            new.append(c)
        if not new and not len(sources):
            gap = tree.query(grid)[0]
            if gap.max() <= birth:
                break
            new.append(grid[np.argmax(gap)])
        if new:
            sources = np.vstack([sources, new])
            ages = np.concatenate([ages, np.zeros(len(new), dtype=int)])

        # Influence: each source pulls its nearest node (open) or its relative neighbours (closed).
        if closed:
            pulled = _relative_neighbours(sources, nodes, tree)
        else:
            pulled = [np.array([i]) for i in tree.query(sources)[1]]
        pull = np.zeros_like(nodes)
        for s, ids in zip(sources, pulled, strict=True):
            vec = s - nodes[ids]
            pull[ids] += vec / np.maximum(np.hypot(*vec.T), 1e-9)[:, None]
        norm = np.hypot(*pull.T)
        grow = np.flatnonzero(norm > 1e-6)
        tips = nodes[grow] + STEP_MM * pull[grow] / norm[grow, None]
        tips = np.clip(tips, [x0, y0], [x1, y1])
        # Skip duplicates of existing nodes (a node pulled evenly both ways stays put).
        fresh = tree.query(tips)[0] > STEP_MM * 0.5
        for i, t in zip(grow[fresh], tips[fresh], strict=True):
            xy.append(tuple(t))
            parent.append(int(i))
        nodes = np.array(xy)
        tree = cKDTree(nodes)

        # Removal.
        ages += 1
        if closed:
            pulled = _relative_neighbours(sources, nodes, tree)
            keep = np.ones(len(sources), dtype=bool)
            for k, (s, ids) in enumerate(zip(sources, pulled, strict=True)):
                near = np.hypot(*(nodes[ids] - s).T) < kill
                if near.all() or (near.any() and ages[k] > MAX_SOURCE_AGE):
                    reached = ids[near]
                    if len(reached) > 1:
                        hub = len(xy)
                        xy.append(tuple(s))
                        parent.append(int(reached[0]))
                        links.extend((hub, int(j)) for j in reached[1:])
                    keep[k] = False
                elif ages[k] > 2 * MAX_SOURCE_AGE:
                    keep[k] = False
        else:
            keep = tree.query(sources)[0] >= kill
            keep &= ages <= 2 * MAX_SOURCE_AGE
        if not fresh.any():
            keep &= ages <= MAX_SOURCE_AGE // 4
        sources, ages = sources[keep], ages[keep]
    return _Veins(np.array(xy), np.array(parent), links)


def _vein_widths(veins: _Veins, vein_mm: float) -> np.ndarray:
    """Width of the segment from each node's parent to the node: pipe model over the tips it carries."""
    n = len(veins.xy)
    tips = np.zeros(n)
    has_child = np.zeros(n, dtype=bool)
    has_child[veins.parent[veins.parent >= 0]] = True
    tips[~has_child] = 1.0
    for i in range(n - 1, -1, -1):  # children are created after their parents
        if veins.parent[i] >= 0:
            tips[veins.parent[i]] += tips[i]
    return vein_mm * np.minimum(tips ** (1 / PIPE_EXPONENT), MAX_WIDTH_FACTOR)


def _bridges(veins: _Veins, widths: np.ndarray, min_gap: float) -> list[tuple[int, int]]:
    """Joins from a vein tip to the nearest node of another vein that leaves less than ``min_gap`` of white.

    A tip ending that close to a vein elsewhere in the graph is fused with it in the cut anyway (the
    white between them is opened away), but where their round ends only overlap or nearly touch the
    black between them is a waist narrower than a vein. A join of full tip width closes the waist.
    Nodes within ``2 * reach`` along the graph are the tip's own vein and its forks, never joined.
    """
    n = len(veins.xy)
    adjacent: list[list[int]] = [[] for _ in range(n)]
    for i in np.flatnonzero(veins.parent >= 0):
        adjacent[i].append(int(veins.parent[i]))
        adjacent[veins.parent[i]].append(int(i))
    for a, b in veins.links:
        adjacent[a].append(b)
        adjacent[b].append(a)
    tree = cKDTree(veins.xy)
    wide = float(widths.max())
    joins = []
    for i in range(n):
        if veins.parent[i] < 0 or len(adjacent[i]) != 1:
            continue
        reach = widths[i] / 2 + wide / 2 + min_gap
        near = np.array(tree.query_ball_point(veins.xy[i], reach), dtype=int)
        gap = np.hypot(*(veins.xy[near] - veins.xy[i]).T) - (widths[i] + widths[near]) / 2
        near, gap = near[gap < min_gap], gap[gap < min_gap]
        if not near.size:
            continue
        # Graph neighbourhood of the tip: nodes reachable along veins within 2 * reach.
        own, frontier = {i}, [i]
        for _ in range(math.ceil(2 * reach / STEP_MM)):
            frontier = [k for j in frontier for k in adjacent[j] if k not in own]
            own.update(frontier)
        other = np.array([k not in own for k in near.tolist()], dtype=bool)
        if other.any():
            joins.append((i, int(near[other][np.argmin(gap[other])])))
    return joins


def _vein_strokes(veins: _Veins, vein_mm: float, min_gap: float) -> BaseGeometry:
    """Buffered vein segments and tip joins (``_bridges``), grouped by width (quantised to 0.1 mm, rounded up)."""
    widths = np.ceil(_vein_widths(veins, vein_mm) * 10 - 1e-6) / 10
    child = np.flatnonzero(veins.parent >= 0)
    segments = [(veins.parent[i], i, widths[i]) for i in child]
    segments += [(a, b, vein_mm) for a, b in veins.links]
    segments += [(a, b, widths[a]) for a, b in _bridges(veins, widths, min_gap)]
    by_width: dict[float, list[tuple[int, int]]] = {}
    for a, b, w in segments:
        by_width.setdefault(float(w), []).append((int(a), int(b)))
    parts = []
    for w, pairs in by_width.items():
        lines = MultiLineString([veins.xy[[a, b]] for a, b in pairs])
        parts.append(lines.buffer(w / 2, quad_segs=4))
    # Roots continue straight into the frame so every tree is attached along a full vein width.
    for r in np.flatnonzero(veins.parent < 0):
        parts.append(shapely.Point(veins.xy[r]).buffer(widths[r] / 2 + vein_mm, quad_segs=4))
    return shapely.union_all(parts)


def _venation(p: VenationParams, radius: float) -> tuple[list[tuple[tuple[float, float], ...]], dict[str, object]]:
    rng = np.random.default_rng(p.seed)
    veins = _colonise(p, rng)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    strokes = _vein_strokes(veins, p.vein_mm, p.min_gap_mm).intersection(inner)
    holes = strokes_to_holes(strokes, inner, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    smooth = [
        coords(q)
        for h in holes
        for q in _parts(
            ShapelyPolygon(h).buffer(-OUTLINE_TOLERANCE_MM, join_style="mitre").simplify(OUTLINE_TOLERANCE_MM)
        )
    ]
    return smooth, {"nodes": len(veins.xy), "loops": len(veins.links)}


# ================================================================================================
# Motifs (local frame: base at the origin, the motif grows along +x)
# ================================================================================================


def _curve(points: list[tuple[float, float]], n: int = 24) -> np.ndarray:
    """Quadratic (3 points) or cubic (4 points) Bezier sampled at ``n + 1`` points."""
    t = np.linspace(0, 1, n + 1)[:, None]
    pts = np.array(points, dtype=float)
    if len(pts) == 3:
        return (1 - t) ** 2 * pts[0] + 2 * (1 - t) * t * pts[1] + t**2 * pts[2]
    return (1 - t) ** 3 * pts[0] + 3 * (1 - t) ** 2 * t * pts[1] + 3 * (1 - t) * t**2 * pts[2] + t**3 * pts[3]


def _leaf_half_width(t: np.ndarray, width: float) -> np.ndarray:
    """Ovate blade: widest at about 40 % of the length, pointed at the tip, narrowing into the petiole."""
    return width / 2 * np.sin(np.pi * np.clip(t, 0, 1) ** 0.8) ** 0.9


def _leaf(length: float, vein: float, gap: float) -> tuple[ShapelyPolygon, BaseGeometry] | None:
    """Leaf blade outline and its midrib plus alternate secondary veins; ``None`` if the blade is too narrow."""
    width = length * LEAF_WIDTH
    if width < 2 * vein + 4 * gap:
        return None
    t = np.linspace(0, 1, 81)
    half = _leaf_half_width(t, width)
    outline = ShapelyPolygon(
        np.concatenate([np.column_stack([t * length, half]), np.column_stack([t[::-1] * length, -half[::-1]])])
    )
    veins: list[np.ndarray] = [np.array([[-vein, 0.0], [0.88 * length, 0.0]])]
    # Secondary veins: leave the midrib at about 50 degrees and bend towards the tip, ending clear of
    # the margin (camptodromous), alternating between the two halves.
    spacing = max(length / 6.5, 2 * (vein + 1.6 * gap))
    clearance = vein / 2 + 1.8 * gap
    for k, x in enumerate(np.arange(0.12 * length, 0.7 * length, spacing / 2)):
        side = 1 if k % 2 == 0 else -1
        x_end = x + 0.2 * length
        y_end = float(_leaf_half_width(np.array([x_end / length]), width)[0]) - clearance
        if y_end < vein + gap:
            continue
        ctrl = (x + 0.45 * y_end, 0.75 * y_end)
        veins.append(_curve([(x, 0.0), (ctrl[0], side * ctrl[1]), (x_end, side * y_end)], 12))
    strokes = MultiLineString(veins).buffer(vein / 2, quad_segs=4)
    return outline, strokes


def _ginkgo(size: float, vein: float, gap: float, rng: np.random.Generator) -> tuple[ShapelyPolygon, BaseGeometry] | None:
    """Ginkgo fan outline and its dichotomous veins; ``None`` if the fan holds no forked pair."""
    radius = size * GINKGO_RADIUS_SHARE
    span = math.radians(GINKGO_SPAN_DEG)
    pitch = FORK_PITCH * vein
    clearance = vein / 2 + 1.6 * gap
    # The two bundles must fork at least once well inside the fan.
    if pitch / (span / 2) > 0.6 * radius - clearance:
        return None
    phase = rng.uniform(0, 2 * np.pi)
    th = np.linspace(-span, span, 121)
    notch = GINKGO_NOTCH * np.clip(1 - np.abs(th) / GINKGO_NOTCH_RAD, 0, 1) ** 1.5
    wave = 0.025 * np.sin(7 * th + phase) + 0.012 * np.sin(13 * th + 2 * phase)
    # Broad fan: the margin sweeps back towards the petiole at the sides.
    edge = radius * (1 - 0.22 * (np.abs(th) / span) ** 3 + wave - notch)
    margin = np.column_stack([edge * np.cos(th), edge * np.sin(th)])
    # Round the corners where the straight sides meet the margin, and the bottom of the notch so the
    # black wedge between the lobes is never thinner than a vein.
    corner = 0.12 * radius
    notch_round = vein / 2 + NOTCH_ROUND_MARGIN_MM
    outline = ShapelyPolygon([(0.0, 0.0), *margin]).buffer(-corner, quad_segs=6).buffer(corner, quad_segs=6)
    outline = outline.buffer(notch_round, quad_segs=8).buffer(-notch_round, quad_segs=8)
    lines: list[np.ndarray] = []

    def grow(theta: float, wedge: float, theta0: float, r0: float) -> None:
        """A vein covering ``wedge`` around ``theta`` leaving angle ``theta0`` at radius ``r0``; forks when its halves are wide enough."""
        end = float(np.interp(theta, th, edge)) - clearance
        r_fork = pitch / (wedge / 2) * rng.uniform(1.0, 1.25)
        forks = r_fork < end - 0.6 * pitch
        stop = max(r_fork, r0 + pitch) if forks else end
        if stop <= r0:
            return
        r = np.linspace(r0, stop, max(3, int((stop - r0) / 0.8) + 2))
        # Diverge smoothly from the parent's direction, then run straight out (polar coordinates).
        u = np.clip((r - r0) / min(FORK_BLEND * pitch, stop - r0), 0, 1)
        a = theta + (theta0 - theta) * (1 - u * u * (3 - 2 * u))
        lines.append(np.column_stack([r * np.cos(a), r * np.sin(a)]))
        if forks:
            for sign in (-1, 1):
                grow(theta + sign * wedge / 4, wedge / 2, theta, stop)

    # Two bundles enter from the petiole, each feeding one half of the fan.
    lines.append(np.array([[-vein, 0.0], [vein, 0.0]]))
    for sign in (-1, 1):
        grow(sign * span / 2, span, 0.0, vein)
    strokes = MultiLineString(lines).buffer(vein / 2, quad_segs=4)
    return outline, strokes


def _frond(length: float, vein: float, gap: float, bend: float) -> list[ShapelyPolygon] | None:
    """Pinnae of a fern frond along a bent rachis (white parts only); ``None`` if no pinna fits."""
    angle = math.radians(FROND_ANGLE_DEG)
    pinna_w = max(gap * 2.2, length / 22)
    pitch = (pinna_w + FROND_GAP_FACTOR * vein) / math.sin(angle)
    half_rachis = vein * 0.75
    s_axis = np.linspace(-0.05, 1.0, 64)
    rachis = LineString(np.column_stack([s_axis * length, bend * length * np.clip(s_axis, 0, 1) ** 2]))
    band = rachis.buffer(half_rachis, quad_segs=4)
    pinnae: list[ShapelyPolygon] = []
    for k, s in enumerate(np.arange(0.06 * length, 0.97 * length, pitch / 2)):
        u = s / length
        # Lanceolate frond: pinna length peaks about a third of the way up and fades to the tip.
        reach = 0.33 * length * math.sin(math.pi * u**0.6) ** 0.8 * (1 - 0.15 * (1 - u))
        w = min(pinna_w, reach * 0.45)
        if reach < 3 * gap or w < gap * 1.4:
            continue
        side = 1 if k % 2 == 0 else -1
        # Arc-like bend: the rachis drifts sideways quadratically along the frond.
        base = np.array([s, bend * length * u**2])
        h = math.atan(2 * bend * u) + side * angle
        d = np.array([math.cos(h), math.sin(h)])
        n = np.array([-d[1], d[0]])
        # Pinna: a narrow leaf curving slightly towards the frond tip, rounded at the rachis.
        t = np.linspace(0, 1, 25)
        half = w / 2 * np.sin(np.pi * (0.15 + 0.85 * t)) ** 0.6
        axis = base + (half_rachis + t * reach)[:, None] * d - (side * 0.08 * reach * t**2)[:, None] * n
        pinna = ShapelyPolygon(np.concatenate([axis + half[:, None] * n, (axis - half[:, None] * n)[::-1]]))
        pinnae.extend(_parts(pinna.difference(band)))
    return pinnae or None


@dataclass(frozen=True)
class _Motif:
    """One motif in local coordinates: its opened white parts and its base-to-tip length."""

    shape: BaseGeometry
    length: float


def _parts(geom: BaseGeometry) -> list[ShapelyPolygon]:
    return [g for g in shapely.get_parts(geom) if isinstance(g, ShapelyPolygon) and not g.is_empty]


def _opened(shapes: list[ShapelyPolygon], radius: float, min_feature: float, min_area: float) -> BaseGeometry:
    """Opened white parts as one multipolygon without specks below ``min_area``; pairs closer than ``min_feature`` keep the larger."""
    holes = [ShapelyPolygon(h) for h in open_holes(shapes, inset_mm=0.0, radius_mm=radius, min_feature_mm=min_feature)]
    holes = [h for h in holes if h.area >= min_area]
    return MultiPolygon([holes[i] for i in separated(holes, min_feature)])


def _motifs(p: VenationParams, scale: float, rng: np.random.Generator, radius: float) -> list[_Motif]:
    """A small pool of motif variants at ``scale``."""
    size = p.size_mm * scale
    vein, gap = p.vein_mm, p.min_gap_mm
    speck = SPECK_GAPS * gap**2
    pool: list[_Motif] = []
    if p.style == "leaves":
        built = _leaf(size, vein, gap)
        if built is not None:
            outline, strokes = built
            pool.append(_Motif(_opened(_parts(outline.difference(strokes)), radius, p.min_feature_mm, speck), size))
    elif p.style == "ginkgo":
        for _ in range(GINKGO_VARIANTS):
            built = _ginkgo(size, vein, gap, rng)
            if built is None:
                break
            outline, strokes = built
            shape = _opened(_parts(outline.difference(strokes)), radius, p.min_feature_mm, speck)
            pool.append(_Motif(shape, size * GINKGO_RADIUS_SHARE))
    else:
        for bend in FROND_BENDS:
            pinnae = _frond(2 * size, vein, gap, bend)
            if pinnae is None:
                break
            pool.append(_Motif(_opened(pinnae, radius, p.min_feature_mm, speck), 2 * size))
    return [m for m in pool if not m.shape.is_empty]


def _turn(rng: np.random.Generator, style: str) -> float:
    """Direction of a motif's base-to-tip axis in degrees (y down: -90 points up the sheet)."""
    if style == "fern_fronds":
        return -90.0 + rng.uniform(-FROND_LEAN_DEG, FROND_LEAN_DEG)
    return rng.uniform(0.0, 360.0)


def _place(p: VenationParams, radius: float) -> list[ShapelyPolygon]:
    """Pack motifs over the inner rectangle, largest scale first; returns the white holes."""
    rng = np.random.default_rng(p.seed)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    kept: list[BaseGeometry] = []
    tree: shapely.STRtree | None = None
    for scale in SCALES[p.style]:
        pool = _motifs(p, scale, rng, radius)
        if not pool:
            if scale == SCALES[p.style][0]:
                raise ValueError(
                    f"size_mm {p.size_mm:g} is too small for {p.style} with {p.vein_mm:g} mm veins and min_gap"
                    f" {p.min_gap_mm:g} mm; use size_mm >= {min_size(p):g}"
                )
            break
        spacing = LATTICE_SHARE[p.style] * pool[0].length
        cols = np.arange(x0, x1 + spacing / 2, spacing)
        rows = np.arange(y0, y1 + spacing / 2, spacing * math.sqrt(3) / 2)
        lattice = np.array([(x + (spacing / 2 if r % 2 else 0.0), y) for r, y in enumerate(rows) for x in cols])
        for _ in range(PASSES):
            for cx, cy in lattice[rng.permutation(len(lattice))] + rng.uniform(-0.4, 0.4, (len(lattice), 2)) * spacing:
                motif = pool[rng.integers(len(pool))]
                rad = math.radians(_turn(rng, p.style))
                c, s = math.cos(rad), math.sin(rad)
                # The candidate point is the middle of the motif's axis.
                ox, oy = cx - motif.length / 2 * c, cy - motif.length / 2 * s
                shape = affinity.affine_transform(motif.shape, (c, -s, s, c, ox, oy))
                if tree is not None and len(tree.query(shape, predicate="dwithin", distance=p.vein_mm)):
                    continue
                if not inner.contains(shape):
                    # Parts cut by the frame are opened again; motifs mostly outside the sheet are skipped.
                    clipped = shape.intersection(inner)
                    if clipped.area < CLIPPED_SHARE * shape.area:
                        continue
                    shape = _opened(_parts(clipped), radius, p.min_feature_mm, SPECK_GAPS * p.min_gap_mm**2)
                    if shape.is_empty:
                        continue
                kept.append(shape)
                tree = shapely.STRtree(kept)
    # Snap to the 0.1 um output grid; set_precision keeps the rings valid (rotation noise cannot pinch them).
    snapped = shapely.set_precision(np.array([g for shape in kept for g in _parts(shape)], dtype=object), COORD_GRID_MM)
    return [g for shape in snapped for g in _parts(shape) if g.area >= SPECK_GAPS * p.min_gap_mm**2]


# ================================================================================================


def min_size(p: VenationParams) -> float:
    """Smallest ``size_mm`` (rounded up to 0.5 mm) whose largest motif or vein spacing fits the veins and the minimum gap."""
    if p.style in ("open", "closed"):
        size = MIN_BIRTH_FACTOR * (p.vein_mm + p.min_gap_mm) / BIRTH_SHARE
    else:
        radius = fillet_radius(CORNER_MM, p.min_gap_mm)
        size = max(p.size_mm, p.vein_mm)
        while not _motifs(replace(p, size_mm=size), 1.0, np.random.default_rng(0), radius):
            size *= SIZE_SEARCH_STEP
    return math.ceil(size * 2) / 2


def _validate(p: VenationParams) -> None:
    if p.vein_mm < p.min_feature_mm:
        raise ValueError(
            f"vein_mm {p.vein_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use vein_mm >= {p.min_feature_mm:g}"
        )
    if p.size_mm <= 0:
        raise ValueError(f"size_mm must be > 0, got {p.size_mm:g}")
    inner_box(p.width_mm, p.height_mm, p.frame_mm)
    if p.style in ("open", "closed") and p.size_mm < min_size(p):
        raise ValueError(
            f"size_mm {p.size_mm:g} spaces {p.style} veins too tightly for {p.vein_mm:g} mm veins and min_gap"
            f" {p.min_gap_mm:g} mm; use size_mm >= {min_size(p):g}"
        )


def generate(params: VenationParams) -> Pattern:
    """Build the venation/foliage pattern of ``params.style``; raises ``ValueError`` if the rules cannot be met."""
    p = params
    _validate(p)
    radius = fillet_radius(CORNER_MM, p.min_gap_mm)
    extra: dict[str, object] = {}
    if p.style in ("open", "closed"):
        holes, extra = _venation(p, radius)
    else:
        holes = [tuple((round(x, 4), round(y, 4)) for x, y in g.exterior.coords[:-1]) for g in _place(p, radius)]
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    material = 1 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    lo, hi = COVERAGE_RANGE
    if not lo <= material <= hi:
        if material < lo:
            hint = "a smaller size_mm or a larger vein_mm"
        else:
            hint = "a larger size_mm" if p.style in ("open", "closed") else "a smaller size_mm"
        raise ValueError(
            f"{p.style} with size_mm {p.size_mm:g} leaves {material:.0%} material inside the frame, outside"
            f" {lo:.0%}..{hi:.0%}; use {hint}"
        )
    meta: dict[str, object] = {
        "style": p.style,
        "size_mm": round(p.size_mm, 4),
        "vein_mm": round(p.vein_mm, 4),
        "seed": p.seed,
        "holes": len(holes),
        **extra,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "venation", meta)
