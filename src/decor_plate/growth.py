"""Organic growth: a black stroke network grown out of the frame.

Four growth models, all drawn as round black strokes of width ``line_mm`` (sources: DLA, Witten &
Sander, https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.47.1400 and seed/lattice variants,
https://paulbourke.net/fractals/dla; space colonization, Runions, Lane & Prusinkiewicz 2007,
https://www.algorithmicbotany.org/papers/colonization.egwnp2007.pdf):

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
* ``coral`` - the classic radial DLA picture: aggregation on a triangular lattice of pitch ``step_mm``
  (60 degree branching) around interior seeds, one near the middle of each quadrant, until ``fill``
  of the sites are occupied. Each seed sits on a bare straight stalk of sites running sideways to
  the frame side of its own half, so stalks never cross and every cluster hangs from the frame.
* ``tree`` - space colonization: trunks rise from the bottom frame edge towards random attractor
  points in the crown (the upper ``CROWN`` of the sheet). Each round every attractor pulls its
  nearest node; a node grows one ``step_mm`` segment along the mean pull (plus a little upward
  tropism and, for tips, their own course) if the segment keeps ``step_mm`` from all non-adjacent
  branches; attractors within ``KILL_DISTANCE`` of a node are consumed. One-segment twigs are
  pruned and strokes thicken towards the trunk with the leaves they carry (pipe model).

Why the contest rules hold:

* feature width: every stroke is buffered by ``line_mm / 2`` (>= min feature);
* gap width and connectivity: the holes are the white regions between strokes opened with a disk of
  radius >= min_gap / 2 (``geometry.strokes_to_holes``), disjoint and simply connected inside the
  solid inner rectangle; different white regions are separated by whole strokes (>= min feature);
* nothing is lost: the stroke network is one piece with the frame (dla trees hang from seeds in the
  frame, coral clusters from their stalks, trees from their trunks, the differential line is
  anchored in it), so no stroke ends up as a black island that a hole would swallow;
* white between strands: dla and coral sites are lattice neighbours >= one pitch apart, tree
  segments keep ``step_mm`` from all but the adjacent ones (thicker trunks may close a nearby sliver),
  and the differential line keeps distant parts about ``step_mm`` apart, so the white between
  strokes is about ``step_mm - line_mm`` >= min gap and stays open (any narrower sliver, such as
  a 60 degree coral fork, is closed to black by the opening, which keeps the rules intact).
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

TRI_MOVES = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)])
"""Triangular lattice neighbour offsets in axial coordinates (see ``triangular_lattice``)."""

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

CORE_MIN_STEPS = 24
"""Coral: steps of site span along an axis from which it holds two cores (one per half) instead of one."""

CLEARANCE_TOLERANCE = 1e-6
"""Tree: relative slack on the ``step_mm`` clearance, so a bud exactly one step from its parent passes."""

TREE_SPACING = 20
"""Tree: steps of inner width per tree."""

ATTRACTOR_SPACING = 2.0
"""Tree: steps between attractor points (one per square of this side)."""

CROWN = 0.85
"""Tree: share of the inner height, from the top, that holds the attractors (the trunks grow bare below)."""

KILL_DISTANCE = 2.5
"""Tree: steps from a node within which an attractor counts as reached and is removed."""

TROPISM = 0.2
"""Tree: upward pull added to each unit growth direction."""

INERTIA = 0.5
"""Tree: weight of a tip's own course (unit vector) against the unit pull of its attractors."""

TWIG = 2
"""Tree: twigs (leaf up to its fork) of fewer segments are pruned, so branches do not end in combs of stubs."""

TAPER_POWER = 0.25
"""Tree: stroke width grows as the number of leaves a segment carries to this power (pipe model)."""

TAPER_MAX = 2.0
"""Tree: widest stroke, in ``line_mm``."""


@dataclass(frozen=True)
class GrowthParams:
    style: Literal["dla", "differential", "coral", "tree"] = "dla"  # frame-grown aggregate / meandering line / radial aggregates on stalks / colonizing trees
    step_mm: float = 3.6  # lattice step / node spacing; >= line_mm + min_gap_mm
    line_mm: float = 1.9  # width of the black strokes
    fill: float = 0.45  # dla, coral: fraction of lattice sites to occupy, in (0, 1)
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
    return _accrete(occupied, sticky, target, rng, MOVES)


def _accrete(
    occupied: np.ndarray, sticky: np.ndarray, target: int, rng: np.random.Generator, moves: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Stick ``target`` random walkers stepping by ``moves`` to the ``sticky`` sites; see ``aggregate``.

    ``occupied`` (blocked to walkers, bordered by blocked entries) and ``sticky`` are updated in place.
    """
    ny = occupied.shape[1] - 2
    children: list[np.ndarray] = [np.empty((0, 2), dtype=int)]
    parents: list[np.ndarray] = [np.empty((0, 2), dtype=int)]
    count = 0
    walkers = _launch(occupied, sticky, WALKERS, rng)
    while count < target:
        trial = walkers + moves[rng.integers(len(moves), size=len(walkers))]
        free = ~occupied[trial[:, 0], trial[:, 1]]
        walkers[free] = trial[free]
        around = walkers[:, None, :] + moves
        touch = sticky[around[..., 0], around[..., 1]]
        hit = np.flatnonzero(touch.any(axis=1))
        if len(hit) == 0:
            continue
        # A random touching neighbour becomes the parent; walkers on the same site stick once.
        choice = (touch[hit] + rng.random((len(hit), len(moves)))).argmax(axis=1)
        _, first = np.unique(walkers[hit, 0] * (ny + 2) + walkers[hit, 1], return_index=True)
        first = np.sort(first)[: target - count]
        sites = walkers[hit[first]]
        children.append(sites)
        parents.append(sites + moves[choice[first]])
        occupied[sites[:, 0], sites[:, 1]] = True
        sticky[sites[:, 0], sites[:, 1]] = True
        count += len(sites)
        walkers[hit] = _launch(occupied, sticky, len(hit), rng)
    return np.concatenate(children), np.concatenate(parents)


def _target(p: GrowthParams, sites: int, lattice: str) -> int:
    """Sites to occupy: ``fill`` of the lattice's ``sites``; raises ``ValueError`` if that is none."""
    target = int(p.fill * sites)
    if target == 0:
        least = math.ceil(1000 / sites) / 1000
        hint = f"use fill >= {least:g}" if least < 1 else "use a larger sheet or a smaller step_mm"
        raise ValueError(f"fill {p.fill:g} occupies no site of the {lattice} lattice, leaving no pattern; {hint}")
    return target


def _dla(p: GrowthParams) -> tuple[BaseGeometry, dict[str, object]]:
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    nx, pitch_x = _fit(x1 - x0, p)
    ny, pitch_y = _fit(y1 - y0, p)
    target = _target(p, nx * ny, f"{nx} x {ny}")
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


def triangular_lattice(p: GrowthParams) -> tuple[np.ndarray, np.ndarray]:
    """Positions ``(A, B, 2)`` of a padded triangular lattice with rows ``step_mm`` apart and the mask of its sites.

    The pitch is ``2 / sqrt(3) * step_mm``, so a link (between neighbours) keeps ``step_mm`` from every lattice
    point and every link it does not share an end with. Entry ``(a, b)`` lies in row ``b`` at ``a + b / 2``
    pitches across (axial coordinates, see ``TRI_MOVES``). Sites are the entries in the inner rectangle shrunk
    by ``step_mm - line_mm / 2``, so their strokes keep ``step_mm - line_mm`` of white from the frame; the
    lattice is centred there and every border entry is outside.
    """
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    margin = p.step_mm - p.line_mm / 2
    lo, hi = np.array([x0 + margin, y0 + margin]), np.array([x1 - margin, y1 - margin])
    pitch = 2 * p.step_mm / math.sqrt(3)
    span = hi - lo
    nx, ny = int(span[0] / pitch + EPS) + 1, int(span[1] / p.step_mm + EPS) + 1
    origin = lo + (span - np.array([(nx - 1) * pitch, (ny - 1) * p.step_mm])) / 2
    a, b = np.meshgrid(np.arange(nx + ny // 2 + 3) - (ny + 1) // 2 - 1, np.arange(ny + 2) - 1, indexing="ij")
    xy = origin + np.stack([(a + b / 2) * pitch, b * p.step_mm], axis=-1)
    return xy, ((xy >= lo - EPS) & (xy <= hi + EPS)).all(axis=-1)


def _core_fractions(span: float, p: GrowthParams, rng: np.random.Generator) -> np.ndarray:
    """Core positions along one axis as fractions of ``span``: one per half (one if short), in its middle half."""
    halves = 2 if span >= CORE_MIN_STEPS * p.step_mm else 1
    return (np.arange(halves) + 0.25 + 0.5 * rng.random(halves)) / halves


def _stalk(core: tuple[int, int], inside: np.ndarray, move: int) -> np.ndarray:
    """Sites ``(k, 2)`` of the straight row from ``core`` (first) sideways by ``move`` to the last site."""
    a, b = core
    length = 1
    while inside[a + length * move, b]:
        length += 1
    return np.column_stack([a + move * np.arange(length), np.full(length, b)])


def coral(p: GrowthParams) -> tuple[np.ndarray, int]:
    """Coral links ``(k, 2, 2)`` (child position, position it hangs from) and the number of cores.

    Diffusion-limited aggregation on a triangular lattice around interior cores: one core near the middle of
    each quadrant (half, or the middle on a short sheet) on a bare straight stalk of sites running sideways
    to its own half's frame side, so stalks never cross. Only the cores are sticky, so every aggregate grows
    outwards from its core and hangs from the frame through its stalk. Stalk links come first, frame inwards.
    """
    x0, _, x1, _ = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    xy, inside = triangular_lattice(p)
    target = _target(p, int(np.count_nonzero(inside)), "triangular")
    rng = np.random.default_rng(p.seed)
    lo, hi = xy[inside].min(axis=0), xy[inside].max(axis=0)
    occupied = ~inside
    sticky = np.zeros_like(occupied)
    stalks: list[np.ndarray] = []
    distance = np.where(inside, 0.0, np.inf)  # plus the distance to each core spot
    cores = [
        np.unravel_index(np.argmin(distance + np.linalg.norm(xy - (lo + (hi - lo) * (fx, fy)), axis=-1)), inside.shape)
        for fx in _core_fractions(hi[0] - lo[0], p, rng)
        for fy in _core_fractions(hi[1] - lo[1], p, rng)
    ]
    for core in cores:
        left = xy[core][0] < (x0 + x1) / 2
        sites = _stalk(core, inside, -1 if left else 1)
        occupied[sites[:, 0], sites[:, 1]] = True
        sticky[core] = True
        points = np.vstack([xy[sites[:, 0], sites[:, 1]], [x0 if left else x1, xy[tuple(sites[-1])][1]]])[::-1]
        stalks.append(np.stack([points[1:], points[:-1]], axis=1))
    children, parents = _accrete(occupied, sticky, max(target - sum(map(len, stalks)), 0), rng, TRI_MOVES)
    grown = np.stack([xy[children[:, 0], children[:, 1]], xy[parents[:, 0], parents[:, 1]]], axis=1)
    return np.concatenate([*stalks, grown]), len(cores)


def _coral(p: GrowthParams) -> tuple[BaseGeometry, dict[str, object]]:
    links, cores = coral(p)
    lines = shapely.multilinestrings(shapely.linestrings(links))
    meta: dict[str, object] = {"fill": round(p.fill, 4), "cores": cores, "occupied": len(links)}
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


def _segments(nodes: np.ndarray, children: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """Line segments from each of ``children`` to the matching node of ``parents``."""
    return shapely.linestrings(np.stack([nodes[children], nodes[parents]], axis=1))


def _clear(nodes: np.ndarray, parents: np.ndarray, growing: np.ndarray, buds: np.ndarray, step: float) -> np.ndarray:
    """Mask of the ``buds`` (one per ``growing`` node) whose new segment keeps ``step`` from the grown branches.

    A bud must be ``step`` from every node but its parent, and its segment ``step`` from every segment except
    those at the growing node and at that node's parent (the fork wedges).
    """
    clearance = step * (1 - CLEARANCE_TOLERANCE)
    ok = cKDTree(nodes).query(buds)[0] >= clearance
    linked = np.flatnonzero(parents >= 0)
    stems = np.column_stack([linked, parents[linked]])
    new = shapely.linestrings(np.stack([nodes[growing], buds], axis=1))
    a, b = shapely.STRtree(_segments(nodes, stems[:, 0], stems[:, 1])).query(new, "dwithin", distance=clearance)
    local = np.column_stack([growing, parents[growing]])[a]
    touches = (stems[b] == local[:, :1]).any(axis=1) | (stems[b] == local[:, 1:]).any(axis=1)
    ok[a[~touches]] = False
    return ok


def _deferred(starts: np.ndarray, buds: np.ndarray, step: float) -> np.ndarray:
    """Mask of the new segments ``starts -> buds`` closer than ``step`` to an earlier one that is kept."""
    new = shapely.linestrings(np.stack([starts, buds], axis=1))
    a, b = shapely.STRtree(new).query(new, "dwithin", distance=step * (1 - CLEARANCE_TOLERANCE))
    later = a < b
    deferred = np.zeros(len(new), dtype=bool)
    for i, j in sorted(zip(a[later].tolist(), b[later].tolist(), strict=True)):
        deferred[j] |= not deferred[i]
    return deferred


def colonize(p: GrowthParams) -> tuple[np.ndarray, np.ndarray]:
    """Space-colonization trees grown from the bottom frame edge towards random attractor points.

    Returns ``(nodes, parents)``: node positions and each node's parent index, -1 for the frame anchors.
    """
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    step = p.step_mm
    margin = step - p.line_mm / 2
    lo, hi = np.array([x0 + margin, y0 + margin]), np.array([x1 - margin, y1 - margin])
    rng = np.random.default_rng(p.seed)
    count = max(1, round((x1 - x0) / (TREE_SPACING * step)))
    xs = lo[0] + (hi[0] - lo[0]) * (np.arange(count) + 0.25 + 0.5 * rng.random(count)) / count
    anchors = np.column_stack([xs, np.full(count, y1)])
    # Each trunk starts with one upright segment to a base node ``margin`` off the frame.
    nodes = np.vstack([anchors, anchors - (0.0, margin)])
    parents = np.concatenate([np.full(count, -1), np.arange(count)])
    alive = np.arange(2 * count) >= count  # the frame anchors never grow
    spacing = ATTRACTOR_SPACING * step
    crown = hi - lo
    crown[1] *= CROWN
    attractors = lo + crown * rng.random((max(1, round(np.prod(crown) / spacing**2)), 2))
    while len(attractors := attractors[cKDTree(nodes).query(attractors)[0] >= KILL_DISTANCE * step]):
        live = np.flatnonzero(alive)
        owner = live[cKDTree(nodes[live]).query(attractors)[1]]
        pull = attractors - nodes[owner]
        growing = np.unique(owner)
        tip = np.bincount(parents[parents >= 0], minlength=len(nodes))[growing] == 0
        # Tips go first, so a continuing branch wins over a side sprout of its parent.
        order = np.argsort(~tip, kind="stable")
        growing, tip = growing[order], tip[order]
        heading = _scatter(owner, pull / np.hypot(*pull.T)[:, None], len(nodes))[growing]
        heading = heading / np.maximum(np.hypot(*heading.T), EPS)[:, None] + (0.0, -TROPISM)
        # Tips keep some of their course; nodes that already have a child sprout side branches freely.
        heading[tip] += INERTIA * (nodes[growing[tip]] - nodes[parents[growing[tip]]]) / step
        buds = nodes[growing] + step * heading / np.maximum(np.hypot(*heading.T), EPS)[:, None]
        clear = ((buds >= lo - EPS) & (buds <= hi + EPS)).all(axis=1)
        clear[clear] = _clear(nodes, parents, growing[clear], buds[clear], step)
        grow = clear.copy()
        grow[clear] = ~_deferred(nodes[growing[clear]], buds[clear], step)
        # A blocked tip gives up the attractors that pulled it (so its parent does not take over with a kink);
        # a blocked fork stops sprouting and leaves them to its branches. Every round grows, drops or stops.
        attractors = attractors[~np.isin(owner, growing[~clear & tip])]
        alive[growing[~clear & ~tip]] = False
        nodes = np.vstack([nodes, buds[grow]])
        parents = np.concatenate([parents, growing[grow]])
        alive = np.concatenate([alive, np.ones(np.count_nonzero(grow), dtype=bool)])
    return nodes, parents


def prune(parents: np.ndarray, twig: int) -> np.ndarray:
    """Mask of the nodes kept once every twig (leaf up to its fork) of fewer than ``twig`` segments is cut."""
    children = np.bincount(parents[parents >= 0], minlength=len(parents))
    keep = np.ones(len(parents), dtype=bool)
    for leaf in np.flatnonzero(children == 0).tolist():
        chain = [leaf]
        while children[parents[chain[-1]]] == 1 and parents[parents[chain[-1]]] >= 0:
            chain.append(parents[chain[-1]])
        if len(chain) < twig and children[parents[chain[-1]]] > 1:
            keep[chain] = False
    return keep


def _leaves(parents: np.ndarray) -> np.ndarray:
    """Leaves below each node (itself if a leaf); parents precede their children."""
    leaves = (np.bincount(parents[parents >= 0], minlength=len(parents)) == 0).astype(float)
    for node in range(len(parents) - 1, -1, -1):
        if parents[node] >= 0:
            leaves[parents[node]] += leaves[node]
    return leaves


def _tree(p: GrowthParams) -> tuple[BaseGeometry, dict[str, object]]:
    nodes, parents = colonize(p)
    keep = prune(parents, TWIG)
    index = np.cumsum(keep) - 1
    nodes, parents = nodes[keep], np.where(parents[keep] >= 0, index[parents[keep]], -1)
    linked = np.flatnonzero(parents >= 0)
    width = p.line_mm * np.minimum(TAPER_MAX, _leaves(parents)[linked] ** TAPER_POWER)
    lines = shapely.buffer(_segments(nodes, linked, parents[linked]), width / 2)
    meta: dict[str, object] = {"trees": int(np.count_nonzero(parents < 0)), "nodes": len(nodes)}
    return shapely.union_all(lines), meta


BUILDERS = {"dla": _dla, "differential": _differential, "coral": _coral, "tree": _tree}
"""Stroke network builder per style."""


def _network(p: GrowthParams) -> tuple[BaseGeometry, dict[str, object]]:
    """The buffered strokes (reaching into the frame) and the style-specific meta."""
    _validate(p)
    return BUILDERS[p.style](p)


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
