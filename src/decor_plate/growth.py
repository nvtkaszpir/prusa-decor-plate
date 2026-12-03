"""Organic growth: a black stroke network grown out of the frame.

Two growth models, both drawn as round black strokes of width ``line_mm``:

* ``dla`` - diffusion-limited aggregation on a square lattice of pitch >= ``step_mm`` that covers
  the inner rectangle. The frame acts as a virtual lattice row/column just outside it (its edge is
  where a stroke on that virtual row would end), and seed cells on it are spaced along all four
  edges. Batches of random walkers start in the open space farthest from the aggregate and stick
  as soon as a lattice neighbour is part of it (or a seed); each stuck site links to ONE such
  neighbour, its parent, so the aggregate is a forest of trees hanging from the frame. Growth stops
  when ``fill`` of the lattice sites are occupied. Every parent -> child link is a stroke; links to
  a seed run into the frame.
* ``differential`` - differential growth of an open line anchored at two points of the frame. The
  line starts as a serpentine of horizontal passes (one per band of ``BAND_STEPS`` steps of height)
  and runs ``iterations`` steps of: springs pulling consecutive nodes to half a step apart, nodes
  pushing away every non-neighbour within ``REPULSION_FACTOR * step_mm``, light smoothing, and
  growth (edges split at random where the line is not yet crowded, and whenever they get too long).
  Nodes stay inside the inner rectangle, as far from the frame as from another strand. A final
  relaxation pushes apart segments of distant parts of the line closer than ``step_mm``.

Why the contest rules hold:

* feature width: every stroke is buffered by ``line_mm / 2`` (>= min feature);
* gap width and connectivity: the holes are the white regions between strokes opened with a disk of
  radius >= min_gap / 2 (``geometry.strokes_to_holes``), disjoint and simply connected inside the
  solid inner rectangle; different white regions are separated by whole strokes (>= min feature);
* nothing is lost: the stroke network is one piece with the frame (dla trees hang from seeds in the
  frame, the differential line is anchored in it), so no stroke ends up as a black island that a
  hole would swallow;
* white between strands: dla sites are lattice neighbours >= one pitch apart, and the
  differential line keeps distant parts about ``step_mm`` apart, so the white between strokes is
  about ``step_mm - line_mm`` >= min gap and stays open (any narrower sliver is closed to black by
  the opening, which keeps the rules intact).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern

EPS = 1e-9

MOVES = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)])
"""Square lattice neighbour offsets."""

WALKERS = 32
"""Random walkers moved together per vectorized step."""

LAUNCH_FRACTION = 0.5
"""Walkers start on free sites at least this share of the largest free-site distance from the aggregate."""

SEED_SPACING = 8
"""Lattice sites between seeds along each frame edge."""

REPULSION_FACTOR = 1.2
"""Repulsion radius per step: slack so the packed line keeps distant strands >= ``step_mm`` apart."""

CROWD_FACTOR = 1.3
"""Radius per repulsion radius within which other strands count as crowding."""

CROWD_COUNT = 4
"""Nodes of other strands within the crowding radius that stop growth at a node."""

GROWTH_RATE = 0.5
"""Probability per iteration that an uncrowded edge splits."""

SPLIT_FACTOR = 1.5
"""Edges longer than this many rest lengths always split."""

SMOOTHING = 0.1
"""Pull of each node towards the midpoint of its neighbours."""

MAX_MOVE_STEPS = 0.5
"""Largest node displacement per iteration, in steps."""

BAND_STEPS = 22
"""Height, in steps, of the band one serpentine pass fills within the default iterations."""

RELAX_ITERATIONS = 100
"""Most passes of the final separation of distant strands."""

CLEARANCE = 0.98
"""Distant segments closer than this many steps are pushed apart by the final relaxation."""


@dataclass(frozen=True)
class GrowthParams:
    style: Literal["dla", "differential"] = "dla"  # aggregation trees grown from the frame / growing meandering line
    step_mm: float = 3.6  # lattice step / node spacing; >= line_mm + min_gap_mm
    line_mm: float = 1.9  # width of the black strokes
    fill: float = 0.45  # dla: fraction of lattice sites to occupy, in (0, 1)
    iterations: int = 400  # differential: growth iterations
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _validate(p: GrowthParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is below min feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.step_mm - p.line_mm < p.min_gap_mm - EPS:
        raise ValueError(
            f"step_mm {p.step_mm:g} leaves a white gap of {p.step_mm - p.line_mm:g} mm between {p.line_mm:g} mm"
            f" strokes, below min gap {p.min_gap_mm:g} mm; use step_mm >= {p.line_mm + p.min_gap_mm:g}"
        )
    if not 0 < p.fill < 1:
        raise ValueError(f"fill must be between 0 and 1 (exclusive), got {p.fill:g}; use e.g. fill=0.45")
    if p.iterations < 0:
        raise ValueError(f"iterations must be >= 0, got {p.iterations}; use e.g. iterations=400")
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    least = 2 * p.step_mm - p.line_mm
    if min(x1 - x0, y1 - y0) < least - EPS:
        raise ValueError(
            f"inner area {x1 - x0:g} x {y1 - y0:g} mm cannot hold one {p.step_mm:g} mm growth step away from the frame;"
            f" use width_mm and height_mm >= {least + 2 * p.frame_mm:g}"
        )


def _fit(length: float, p: GrowthParams) -> tuple[int, float]:
    """Site count and pitch (>= step) with the virtual frame rows half a line outside both inner edges."""
    span = length + p.line_mm
    n = int(span / p.step_mm + EPS) - 1
    return n, span / (n + 1)


def _edge_seeds(n: int, rng: np.random.Generator) -> np.ndarray:
    """Padded indices of the seeds along one frame edge of ``n`` sites (at least one)."""
    return 1 + np.arange(rng.integers(min(SEED_SPACING, n)), n, SEED_SPACING)


def _launch(occupied: np.ndarray, sticky: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` random free sites among those farthest from the aggregate."""
    dist = ndimage.distance_transform_edt(~sticky)
    dist[occupied] = 0
    sites = np.argwhere(dist >= LAUNCH_FRACTION * dist.max())
    return sites[rng.integers(len(sites), size=count)]


def aggregate(nx: int, ny: int, target: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Diffusion-limited aggregation of ``target`` sites on an ``nx`` x ``ny`` lattice grown from frame seeds.

    Indices are padded: sites are ``1..nx`` x ``1..ny``, the frame is row/column 0 and ``nx + 1`` / ``ny + 1``.
    Returns ``(children, parents)``, two ``(target, 2)`` arrays: each stuck site and the neighbour it links to.
    """
    occupied = np.zeros((nx + 2, ny + 2), dtype=bool)
    occupied[[0, -1], :] = True
    occupied[:, [0, -1]] = True
    sticky = np.zeros_like(occupied)
    sticky[_edge_seeds(nx, rng), 0] = True
    sticky[_edge_seeds(nx, rng), -1] = True
    sticky[0, _edge_seeds(ny, rng)] = True
    sticky[-1, _edge_seeds(ny, rng)] = True
    children: list[np.ndarray] = []
    parents: list[np.ndarray] = []
    count = 0
    walkers = _launch(occupied, sticky, WALKERS, rng)
    while count < target:
        trial = walkers + MOVES[rng.integers(len(MOVES), size=len(walkers))]
        free = ~occupied[trial[:, 0], trial[:, 1]]
        walkers[free] = trial[free]
        around = walkers[:, None, :] + MOVES
        touch = sticky[around[..., 0], around[..., 1]]
        hit = np.flatnonzero(touch.any(axis=1))
        if len(hit) == 0:
            continue
        # A random touching neighbour becomes the parent; walkers on the same site stick once.
        choice = (touch[hit] + rng.random((len(hit), len(MOVES)))).argmax(axis=1)
        _, first = np.unique(walkers[hit, 0] * (ny + 2) + walkers[hit, 1], return_index=True)
        first = np.sort(first)[: target - count]
        sites = walkers[hit[first]]
        children.append(sites)
        parents.append(sites + MOVES[choice[first]])
        occupied[sites[:, 0], sites[:, 1]] = True
        sticky[sites[:, 0], sites[:, 1]] = True
        count += len(sites)
        walkers[hit] = _launch(occupied, sticky, len(hit), rng)
    return np.concatenate(children), np.concatenate(parents)


def _dla(p: GrowthParams) -> tuple[BaseGeometry, dict[str, object]]:
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    nx, pitch_x = _fit(x1 - x0, p)
    ny, pitch_y = _fit(y1 - y0, p)
    target = int(p.fill * nx * ny)
    if target == 0:
        least = math.ceil(1000 / (nx * ny)) / 1000
        hint = f"use fill >= {least:g}" if least < 1 else "use a larger sheet or a smaller step_mm"
        raise ValueError(f"fill {p.fill:g} occupies no site of the {nx} x {ny} lattice, leaving no pattern; {hint}")
    children, parents = aggregate(nx, ny, target, np.random.default_rng(p.seed))
    origin = np.array([x0, y0]) - p.line_mm / 2
    pitch = np.array([pitch_x, pitch_y])
    links = np.stack([origin + children * pitch, origin + parents * pitch], axis=1)
    lines = shapely.multilinestrings(shapely.linestrings(links))
    meta: dict[str, object] = {
        "sites_x": nx,
        "sites_y": ny,
        "pitch_x_mm": round(pitch_x, 4),
        "pitch_y_mm": round(pitch_y, 4),
        "fill": round(p.fill, 4),
        "occupied": target,
    }
    return lines.buffer(p.line_mm / 2), meta


def _serpentine(lo: np.ndarray, hi: np.ndarray, passes: int, spacing: float) -> np.ndarray:
    """Nodes ``spacing`` apart along ``passes`` horizontal passes between ``lo`` and ``hi``, joined at the sides."""
    ys = lo[1] + (hi[1] - lo[1]) * (np.arange(passes) + 0.5) / passes
    xs = np.array([[lo[0], hi[0]], [hi[0], lo[0]]])[np.arange(passes) % 2]
    path = shapely.LineString(np.column_stack([xs.ravel(), np.repeat(ys, 2)]))
    stations = np.linspace(0, path.length, math.ceil(path.length / spacing) + 1)
    return shapely.get_coordinates(shapely.line_interpolate_point(path, stations))


def _scatter(index: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """Per-node sums of ``values`` (k, 2) at node ``index`` (k,)."""
    return np.column_stack([np.bincount(index, weights=values[:, k], minlength=n) for k in range(2)])


def _grow(
    nodes: np.ndarray, rng: np.random.Generator, lo: np.ndarray, hi: np.ndarray, rest: float, radius: float
) -> np.ndarray:
    """One differential-growth iteration (moves ``nodes`` in place); the end nodes (frame anchors) stay fixed."""
    n = len(nodes)
    edge = nodes[1:] - nodes[:-1]
    length = np.hypot(edge[:, 0], edge[:, 1])
    spring = 0.5 * ((length - rest) / np.maximum(length, EPS))[:, None] * edge
    pairs = cKDTree(nodes).query_pairs(radius * CROWD_FACTOR, output_type="ndarray")
    apart = pairs[:, 1] - pairs[:, 0]
    crowded = np.bincount(pairs[apart >= 3].ravel(), minlength=n) >= CROWD_COUNT
    pairs = pairs[apart >= 2]
    delta = nodes[pairs[:, 0]] - nodes[pairs[:, 1]]
    dist = np.hypot(delta[:, 0], delta[:, 1])
    near = dist < radius
    pairs, delta, dist = pairs[near], delta[near], dist[near]
    push = 0.5 * ((radius - dist) / np.maximum(dist, EPS))[:, None] * delta
    # Jacobi averaging of the spring and repulsion corrections keeps the update stable.
    corr = _scatter(np.arange(n - 1), spring, n) - _scatter(np.arange(1, n), spring, n)
    corr += _scatter(pairs[:, 0], push, n) - _scatter(pairs[:, 1], push, n)
    count = np.bincount(np.concatenate([np.arange(n - 1), np.arange(1, n), pairs.ravel()]), minlength=n)
    move = corr / count[:, None]
    move[1:-1] += SMOOTHING * ((nodes[:-2] + nodes[2:]) / 2 - nodes[1:-1])
    size = np.hypot(move[:, 0], move[:, 1])
    move *= np.minimum(1.0, MAX_MOVE_STEPS * 2 * rest / np.maximum(size, EPS))[:, None]
    nodes[1:-1] = np.clip(nodes[1:-1] + move[1:-1], lo, hi)
    edge = nodes[1:] - nodes[:-1]
    split = (np.hypot(edge[:, 0], edge[:, 1]) > SPLIT_FACTOR * rest) | (
        ~(crowded[:-1] | crowded[1:]) & (rng.random(n - 1) < GROWTH_RATE)
    )
    split[[0, -1]] = False  # the anchor stubs into the frame
    at = np.flatnonzero(split)
    return np.insert(nodes, at + 1, (nodes[at] + nodes[at + 1]) / 2, axis=0)


def close_segments(nodes: np.ndarray, clearance: float, arc: float) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs ``(i, j)`` of segments closer than ``clearance`` that lie >= ``arc`` apart along the line."""
    segments = shapely.linestrings(np.stack([nodes[:-1], nodes[1:]], axis=1))
    i, j = shapely.STRtree(segments).query(segments, predicate="dwithin", distance=clearance)
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(nodes, axis=0).T))])
    distant = (j > i) & (along[j] - along[i + 1] >= arc)
    return i[distant], j[distant]


def _separate(nodes: np.ndarray, lo: np.ndarray, hi: np.ndarray, step: float) -> np.ndarray:
    """Push apart (in place) distant segments closer than ``CLEARANCE * step`` until none is left or passes run out."""
    n = len(nodes)
    for _ in range(RELAX_ITERATIONS):
        i, j = close_segments(nodes, CLEARANCE * step, math.pi * step / 2)
        if len(i) == 0:
            break
        segments = shapely.linestrings(np.stack([nodes[:-1], nodes[1:]], axis=1))
        ends = shapely.get_coordinates(shapely.shortest_line(segments[i], segments[j])).reshape(-1, 2, 2)
        delta = ends[:, 0] - ends[:, 1]
        dist = np.hypot(delta[:, 0], delta[:, 1])
        push = (0.5 * (step - dist) / np.maximum(dist, EPS))[:, None] * delta
        index = np.concatenate([i, i + 1, j, j + 1])
        corr = _scatter(index, np.concatenate([push, push, -push, -push]), n)
        move = corr / np.maximum(np.bincount(index, minlength=n), 1)[:, None]
        nodes[1:-1] = np.clip(nodes[1:-1] + move[1:-1], lo, hi)
    return nodes


def grow_line(p: GrowthParams) -> np.ndarray:
    """Node positions of the grown differential line; the first and last node lie on the frame edge."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    rest, radius = p.step_mm / 2, REPULSION_FACTOR * p.step_mm
    # Nodes keep ``step_mm`` from a virtual strand whose stroke would end at the frame edge.
    margin = p.step_mm - p.line_mm / 2
    lo, hi = np.array([x0 + margin, y0 + margin]), np.array([x1 - margin, y1 - margin])
    passes = max(1, round((y1 - y0) / (BAND_STEPS * p.step_mm)))
    rng = np.random.default_rng(p.seed)
    body = _serpentine(lo, hi, passes, rest)
    body[1:-1] = np.clip(body[1:-1] + rng.normal(0.0, 0.05 * rest, body[1:-1].shape), lo, hi)
    start = (x0, body[0, 1])
    end = (x1 if passes % 2 else x0, body[-1, 1])
    nodes = np.vstack([start, body, end])
    for _ in range(p.iterations):
        nodes = _grow(nodes, rng, lo, hi, rest, radius)
    return _separate(nodes, lo, hi, p.step_mm)


def _differential(p: GrowthParams) -> tuple[BaseGeometry, dict[str, object]]:
    nodes = grow_line(p)
    meta: dict[str, object] = {"iterations": p.iterations, "nodes": len(nodes)}
    return shapely.LineString(nodes).buffer(p.line_mm / 2), meta


def _network(p: GrowthParams) -> tuple[BaseGeometry, dict[str, object]]:
    """The buffered strokes (reaching into the frame) and the style-specific meta."""
    _validate(p)
    return _dla(p) if p.style == "dla" else _differential(p)


def strokes(p: GrowthParams) -> BaseGeometry:
    """The black stroke network clipped to the area inside the frame."""
    return _network(p)[0].intersection(inner_box(p.width_mm, p.height_mm, p.frame_mm))


def generate(params: GrowthParams) -> Pattern:
    """Grow the stroke network; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    network, style_meta = _network(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(
        network.intersection(inner), inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm
    )
    meta: dict[str, object] = {
        "style": p.style,
        "step_mm": round(p.step_mm, 4),
        "line_mm": round(p.line_mm, 4),
        **style_meta,
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "growth", meta)
