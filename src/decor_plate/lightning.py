"""Lightning: branching discharge trees of black strokes, every tree rooted in the frame.

Three styles grow on a square lattice with the dielectric breakdown model (DBM, Niemeyer,
Pietronero and Wiesmann, Phys. Rev. Lett. 52, 1033, 1984). The lattice covers the inner rectangle
with pitch >= ``step_mm``; the frame is a virtual row/column of sites half a line outside each inner
edge (a stroke on it would end exactly at the frame). The trees are grounded (potential 0) and the
lattice edges insulate. Each step relaxes the potential with warm-started Jacobi sweeps, picks a
growing tree at random and one free site next to it with probability ``potential ** eta`` (relative
to its best site), and links that site to one tree neighbour (8-neighbour links; links into the
frame square to it). ``branching`` sets ``eta``: low values give straight streamers, high values
bushy trees.

* ``bolts`` - bolts start at seeds spread along the top frame and grow towards the bottom frame, an
  electrode at potential 1; a bolt that reaches it strikes, linking into the bottom frame, and stops.
* ``lichtenberg`` - one tree grows from the centre through a uniformly charged sheet (Poisson's
  equation, as when a charged acrylic block discharges) until ``LICHTENBERG_FILL`` of the sites
  are taken; branches that reach the frame link into it, and growth goes on until at least one has.
* ``storm`` - bolts from seeds on all four frame edges grow towards a central eye (the electrode)
  and stop once they reach it. Strokes taper like a river network: the width squared grows with the
  links a stroke carries (so it adds up at forks, Leonardo's rule), from ``TRUNK_FACTOR * line_mm``
  at the root to ``min_feature_mm`` at the tips, narrowed where needed so the white beside every
  other stroke stays >= ``min_gap_mm``.

``infill`` imitates the look of the "lightning" sparse infill of 3D-printing slicers, implemented
independently from its published description (trees grown from the walls to support the points
above them): support points on a jittered grid are connected one at a time, always the point
closest to the forest first, by a straight segment to the nearest valid tree node or square to the
nearest wall, so trees grow inward from the frame and merge branches at the nodes. Points that
cannot be joined without crowding another branch are left out (already supported), and wall stubs
that carry no branch are dropped (a point next to a wall rests on the wall). When the strokes would
cover less than the validator's minimum share of the sheet, the support points move closer.

Why the contest rules hold:

* feature width: every stroke is >= ``min_feature_mm`` wide (``line_mm`` or the tapered width);
* gap width and connectivity: the holes are the white regions between strokes opened with a disk of
  radius >= min_gap / 2 (``geometry.strokes_to_holes``), disjoint and simply connected inside the
  solid inner rectangle; different white regions are separated by whole strokes;
* nothing is lost: every link joins a node grown before it, and every tree hangs from the frame
  (a seed in it, a strike into it, or a wall foot), so no stroke is a black island;
* white between strokes: links that share no node are >= ``step_mm`` apart (centre lines), links
  that share a node meet at >= 90 degrees (infill: ``MIN_ANGLE_DEG``), so the white between
  ``line_mm`` strokes is about ``step_mm - line_mm`` >= min gap; tapered storm strokes are narrowed
  to keep it (any narrower sliver at a fork closes to black in the opening).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from decor_plate.geometry import coords, fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE

EPS = 1e-9
JOIN_TOLERANCE_MM = 1e-3
"""Simplification tolerance that removes the notches where the fillet arcs of a hole meet."""

DIRECTIONS = np.array([(1, 0), (0, 1), (1, 1), (1, -1)])
"""Canonical offsets of undirected lattice links (from the lower endpoint)."""

CONFLICT_REACH = 3
"""Lattice sites searched around a link for links that crowd it."""

ETA_RANGE = (1.0, 3.0)
"""DBM exponent at ``branching`` 1 (bushy) and 0 (straight)."""

INITIAL_SWEEPS = 2000
"""Jacobi sweeps for the first potential."""

SWEEPS = 20
"""Warm-started Jacobi sweeps after each grown site."""

BOLT_SPACING_MM = 40.0
"""Inner width per bolt of the ``bolts`` style."""

STORM_SPACING_MM = 80.0
"""Frame edge length per bolt of the ``storm`` style."""

EYE_FRACTION = 0.12
"""Radius of the storm's central goal disk per shorter inner side."""

MAX_FILL = 0.5
"""Share of the lattice sites after which DBM growth stops in any case."""

LICHTENBERG_FILL = (0.12, 0.2)
"""Share of the lattice sites the Lichtenberg tree takes at ``branching`` 0 and 1."""

TRUNK_FACTOR = 2.0
"""Storm root stroke width per ``line_mm``."""

SUPPORT_SPACING = (4.0, 2.5)
"""Infill support point spacing in steps at ``branching`` 0 and 1."""

DENSIFY = 0.9
"""Infill support spacing factor per retry while the strokes cover too little of the sheet."""

NEAREST_NODES = 8
"""Infill tree nodes tried (nearest first) for each support point."""

MIN_ANGLE_DEG = 60.0
"""Smallest angle between infill segments meeting at a node (lattice links meet at >= 90 degrees)."""

Style = Literal["bolts", "lichtenberg", "infill", "storm"]


@dataclass(frozen=True)
class LightningParams:
    style: Style = "bolts"  # bolts top-down / centre Lichtenberg figure / slicer lightning infill / tapered storm
    step_mm: float = 3.6  # lattice/branch spacing between stroke centre lines; >= line_mm + min_gap_mm
    line_mm: float = 1.8  # stroke width (storm: trunks TRUNK_FACTOR times it, tips taper to min_feature_mm)
    branching: float = 0.5  # 0..1 how bushy: DBM eta from 3 to 1, Lichtenberg fill, infill support density
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


@dataclass(frozen=True, eq=False)
class Forest:
    """Stroke centre lines: ``segments`` (n, 2, 2) as (child, parent) in growth order, and their ``widths`` (n,)."""

    segments: np.ndarray
    widths: np.ndarray
    meta: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Lattice:
    """Padded site indices ``0..nx + 1`` x ``0..ny + 1``; rows/columns 0 and ``n + 1`` are the virtual frame."""

    nx: int
    ny: int
    origin: np.ndarray
    pitch: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.nx + 2, self.ny + 2

    def position(self, sites: np.ndarray) -> np.ndarray:
        return self.origin + sites * self.pitch


def _validate(p: LightningParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is below min feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    if p.step_mm - p.line_mm < p.min_gap_mm - EPS:
        raise ValueError(
            f"step_mm {p.step_mm:g} leaves a white gap of {p.step_mm - p.line_mm:g} mm between {p.line_mm:g} mm"
            f" strokes, below min gap {p.min_gap_mm:g} mm; use step_mm >= {p.line_mm + p.min_gap_mm:g}"
        )
    if not 0 <= p.branching <= 1:
        raise ValueError(f"branching must be between 0 and 1, got {p.branching:g}; use e.g. branching=0.5")
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    least = 2 * p.step_mm - p.line_mm
    if min(x1 - x0, y1 - y0) < least - EPS:
        raise ValueError(
            f"inner area {x1 - x0:g} x {y1 - y0:g} mm cannot hold one {p.step_mm:g} mm step away from the frame;"
            f" use width_mm and height_mm >= {least + 2 * p.frame_mm:g}"
        )


def _lattice(p: LightningParams) -> Lattice:
    """Sites with pitch >= step and the virtual frame rows half a line outside both inner edges."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    span = np.array([x1 - x0, y1 - y0]) + p.line_mm
    n = (span / p.step_mm + EPS).astype(int) - 1
    return Lattice(int(n[0]), int(n[1]), np.array([x0, y0]) - p.line_mm / 2, span / (n + 1))


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _point_segment(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((q - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), EPS), 0.0, 1.0)
    return np.hypot(*np.moveaxis(a + t[..., None] * ab - q, -1, 0))


def segment_distance(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Distance between segments ``ab`` and ``cd`` (broadcast over leading axes; 0 where they cross)."""
    crossing = (_cross(b - a, c - a) * _cross(b - a, d - a) < 0) & (_cross(d - c, a - c) * _cross(d - c, b - c) < 0)
    ends = np.minimum.reduce(
        np.broadcast_arrays(_point_segment(a, c, d), _point_segment(b, c, d), _point_segment(c, a, b),
                            _point_segment(d, a, b))
    )
    return np.where(crossing, 0.0, ends)


def link_conflicts(pitch: np.ndarray, clearance: float) -> list[np.ndarray]:
    """Per canonical direction ``k``: rows ``(m, rx, ry)``, links ``(m, s + r)`` that cannot coexist with ``(k, s)``.

    Links sharing a node conflict when they meet at less than 90 degrees; other links conflict when
    their centre lines are closer than ``clearance``.
    """
    table: list[np.ndarray] = []
    span = range(-CONFLICT_REACH, CONFLICT_REACH + 1)
    for k, d in enumerate(DIRECTIONS):
        a = (np.zeros(2, dtype=int), d)
        rows: list[tuple[int, int, int]] = []
        for m, e in enumerate(DIRECTIONS):
            for rx in span:
                for ry in span:
                    r = np.array([rx, ry])
                    b = (r, r + e)
                    if m == k and rx == ry == 0:
                        continue
                    shared = [(i, j) for i in range(2) for j in range(2) if (a[i] == b[j]).all()]
                    if shared:
                        (i, j), = shared
                        u, v = (a[1 - i] - a[i]) * pitch, (b[1 - j] - b[j]) * pitch
                        crowded = float(u @ v) > EPS
                    else:
                        crowded = float(segment_distance(*(x * pitch for x in (*a, *b)))) < clearance - EPS
                    if crowded:
                        rows.append((m, rx, ry))
        table.append(np.array(rows))
    return table


def _shift(a: np.ndarray, d: np.ndarray) -> np.ndarray:
    """``out[s] = a[s + d]``, zero/False where ``s + d`` leaves the array."""
    out = np.zeros_like(a)
    w, h = a.shape
    dx, dy = int(d[0]), int(d[1])
    out[max(0, -dx) : w - max(0, dx), max(0, -dy) : h - max(0, dy)] = a[
        max(0, dx) : w - max(0, -dx), max(0, dy) : h - max(0, -dy)
    ]
    return out


def _allowed_links(shape: tuple[int, int]) -> np.ndarray:
    """``(4, w, h)`` links with an interior endpoint whose frame endpoint (if any) is square to the frame."""
    w, h = shape
    interior = np.zeros(shape, dtype=bool)
    interior[1:-1, 1:-1] = True
    side_x = np.zeros(shape, dtype=bool)
    side_x[[0, -1], 1:-1] = True
    side_y = np.zeros(shape, dtype=bool)
    side_y[1:-1, [0, -1]] = True
    allowed = np.zeros((len(DIRECTIONS), w, h), dtype=bool)
    for k, d in enumerate(DIRECTIONS):
        end = interior | (side_x if k == 0 else False) | (side_y if k == 1 else False)
        inside = _shift(np.ones(shape, dtype=bool), d)
        allowed[k] = end & _shift(end, d) & inside & (interior | _shift(interior, d))
    return allowed


def _relax(phi: np.ndarray, fixed: np.ndarray, value: np.ndarray, charge: float, sweeps: int) -> np.ndarray:
    """Jacobi sweeps of Poisson's equation with a uniform ``charge`` per site (0: Laplace).

    ``fixed`` sites hold ``value``; the lattice edges insulate.
    """
    for _ in range(sweeps):
        q = np.pad(phi, 1, mode="edge")
        phi = 0.25 * (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:] + charge)
        phi[fixed] = value[fixed]
    return phi


def discharge(
    trees: np.ndarray,
    goal: np.ndarray,
    conflicts: list[np.ndarray],
    *,
    eta: float,
    charged: bool,
    stop_on_strike: bool,
    target: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """DBM growth on a padded lattice from the sites where ``trees`` > 0 (tree ids) towards the ``goal`` sites.

    The trees are grounded. Without ``charged`` the free goal sites are an electrode at potential 1
    (Laplace); with ``charged`` the whole free volume holds a uniform charge (Poisson, as in a charged
    acrylic block) and the goal sites only receive strikes. Each step picks a growing tree at random,
    so every bolt advances at the same pace however much the others screen it, then one of its
    candidate sites with probability ``(potential / best candidate potential) ** eta``. Growth runs
    until ``target`` sites are taken and some tree struck a goal site, or until no tree can grow; with
    ``stop_on_strike`` a tree that strikes stops growing. Returns ``(children, parents)``, two
    ``(n, 2)`` index arrays in growth order; each parent is a start site or a child grown before.
    """
    trees = trees.copy()
    shape = trees.shape
    interior = np.zeros(shape, dtype=bool)
    interior[1:-1, 1:-1] = True
    occupied = trees > 0
    electrode = goal & (not charged)
    growing = np.ones(trees.max() + 1, dtype=bool)
    growing[0] = False
    blocked = ~_allowed_links(shape)
    charge = 1.0 if charged else 0.0
    phi = _relax(np.where(occupied, 0.0, 1.0 - charge), occupied | electrode, electrode, charge, INITIAL_SWEEPS)
    children: list[tuple[int, int]] = []
    parents: list[tuple[int, int]] = []
    struck = False
    while (len(children) < target or not struck) and growing.any():
        tree = rng.choice(np.flatnonzero(growing))
        grow = trees == tree
        free = ~occupied & (interior | goal)
        ahead = [~blocked[k] & grow & _shift(free, d) for k, d in enumerate(DIRECTIONS)]  # parent s, child s + d
        behind = [~blocked[k] & free & _shift(grow, d) for k, d in enumerate(DIRECTIONS)]  # child s, parent s + d
        candidates = np.zeros(shape, dtype=bool)
        for k, d in enumerate(DIRECTIONS):
            candidates |= _shift(ahead[k], -d) | behind[k]
        sites = np.argwhere(candidates)
        potential = phi[sites[:, 0], sites[:, 1]]
        # No candidate, or no field at any (a pocket walled off from the electrode by grounded trees and
        # insulating edges): blocked links, taken sites and grounded walls only accumulate, so the tree is done.
        if not potential.max(initial=0.0) > 0:
            growing[tree] = False
            continue
        weight = (potential / potential.max()) ** eta  # relative to the tree's best site: no underflow when screened
        c = sites[rng.choice(len(sites), p=weight / weight.sum())]
        links = [(k, c - d, c - d) for k, d in enumerate(DIRECTIONS) if _in(ahead[k], c - d)]
        links += [(k, c, c + d) for k, d in enumerate(DIRECTIONS) if _in(behind[k], c)]
        k, s, parent = links[rng.integers(len(links))]
        cx, cy = int(c[0]), int(c[1])
        occupied[cx, cy] = True
        trees[cx, cy] = tree
        rows = conflicts[k]
        at = s + rows[:, 1:]
        inside = ((at >= 0) & (at < shape)).all(axis=1)
        blocked[rows[inside, 0], at[inside, 0], at[inside, 1]] = True
        children.append((cx, cy))
        parents.append((int(parent[0]), int(parent[1])))
        if goal[cx, cy]:
            struck = True
            growing[tree] = not stop_on_strike
        phi = _relax(phi, occupied | electrode, electrode & ~occupied, charge, SWEEPS)
    return np.array(children, dtype=int).reshape(-1, 2), np.array(parents, dtype=int).reshape(-1, 2)


def _in(mask: np.ndarray, site: np.ndarray) -> bool:
    x, y = int(site[0]), int(site[1])
    return 0 <= x < mask.shape[0] and 0 <= y < mask.shape[1] and bool(mask[x, y])


def _spread(n: int, count: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` distinct padded site indices in ``1..n``, evenly spread with jitter."""
    slots = (np.arange(count) + 0.5 + rng.uniform(-0.3, 0.3, count)) * n / count
    return np.unique(np.clip(1 + slots.astype(int), 1, n))


def _eta(p: LightningParams) -> float:
    low, high = ETA_RANGE
    return high - (high - low) * p.branching


def _lattice_forest(p: LightningParams, rng: np.random.Generator) -> Forest:
    lat = _lattice(p)
    w, h = lat.shape
    trees = np.zeros(lat.shape, dtype=int)
    goal = np.zeros(lat.shape, dtype=bool)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    sites = lat.nx * lat.ny
    target = int(MAX_FILL * sites)
    if p.style == "bolts":
        xs = _spread(lat.nx, max(1, round((x1 - x0) / BOLT_SPACING_MM)), rng)
        trees[xs, 0] = np.arange(1, len(xs) + 1)
        goal[1:-1, -1] = True
    elif p.style == "lichtenberg":
        trees[(lat.nx + 1) // 2, (lat.ny + 1) // 2] = 1
        goal[1:-1, [0, -1]] = True
        goal[[0, -1], 1:-1] = True
        low, high = LICHTENBERG_FILL
        target = int((low + (high - low) * p.branching) * sites)
    else:  # storm
        nx_bolts = max(1, round((x1 - x0) / STORM_SPACING_MM))
        ny_bolts = max(1, round((y1 - y0) / STORM_SPACING_MM))
        roots = [(x, y) for y in (0, h - 1) for x in _spread(lat.nx, nx_bolts, rng)]
        roots += [(x, y) for x in (0, w - 1) for y in _spread(lat.ny, ny_bolts, rng)]
        for i, (x, y) in enumerate(roots, start=1):
            trees[x, y] = i
        grid = np.stack(np.meshgrid(np.arange(w), np.arange(h), indexing="ij"), axis=-1)
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        dist = np.hypot(*np.moveaxis(lat.position(grid) - centre, -1, 0))
        dist[[0, -1], :] = dist[:, [0, -1]] = np.inf
        goal = dist <= max(EYE_FRACTION * min(x1 - x0, y1 - y0), dist.min())
    children, parents = discharge(
        trees,
        goal,
        link_conflicts(lat.pitch, p.step_mm),
        eta=_eta(p),
        charged=p.style == "lichtenberg",
        stop_on_strike=p.style != "lichtenberg",
        target=target,
        rng=rng,
    )
    segments = np.stack([lat.position(children), lat.position(parents)], axis=1)
    widths = np.full(len(segments), p.line_mm)
    if p.style == "storm":
        widths = _tapered(children, parents, lat, segments, p)
    meta: dict[str, object] = {
        "eta": round(_eta(p), 4),
        "sites_x": lat.nx,
        "sites_y": lat.ny,
        "pitch_x_mm": round(float(lat.pitch[0]), 4),
        "pitch_y_mm": round(float(lat.pitch[1]), 4),
        "trees": int(trees.max()),
        "strikes": int(goal[children[:, 0], children[:, 1]].sum()),
        "links": len(segments),
    }
    return Forest(segments, widths, meta)


def _tapered(
    children: np.ndarray, parents: np.ndarray, lat: Lattice, segments: np.ndarray, p: LightningParams
) -> np.ndarray:
    """Storm stroke widths: from the trunk down to ``min_feature_mm`` at the tips, capped by the clearance."""
    h = lat.shape[1]
    child_key = (children[:, 0] * h + children[:, 1]).tolist()
    parent_key = (parents[:, 0] * h + parents[:, 1]).tolist()
    link_of = {key: i for i, key in enumerate(child_key)}
    up = [link_of.get(key, -1) for key in parent_key]
    root = np.array(parent_key)  # key of the start site each link hangs from
    for i, u in enumerate(up):
        if u >= 0:
            root[i] = root[u]
    carried = np.ones(len(children))  # links downstream of each link, itself included
    for i in range(len(children) - 1, -1, -1):  # children grow after their parent
        if up[i] >= 0:
            carried[up[i]] += carried[i]
    _, tree = np.unique(root, return_inverse=True)
    most = np.zeros(len(children))
    np.maximum.at(most, tree, carried)
    trunk = TRUNK_FACTOR * p.line_mm
    share = (carried - 1) / np.maximum(most[tree] - 1, 1)
    desired = p.min_feature_mm + (trunk - p.min_feature_mm) * np.sqrt(share)
    chained = _chained(child_key, parent_key)
    frame = set(range(len(children), len(children) + 4))  # _fit_widths' indices of the frame lines
    near_frame = set().union(*(chained[i] for i in np.flatnonzero(np.array(up) < 0)))  # root links run into it
    for k in near_frame:
        chained[k] |= frame
    widths = _fit_widths(segments, desired, chained, p)
    for i, u in enumerate(up):  # never wider than the link it hangs from: one smooth taper per tree
        if u >= 0:
            widths[i] = min(widths[i], widths[u])
    return widths


def _chained(child_key: list[int], parent_key: list[int]) -> list[set[int]]:
    """Per link: the links at most two links away along the tree (they fill the space between them)."""
    at: dict[int, list[int]] = {}
    for i, (c, q) in enumerate(zip(child_key, parent_key, strict=True)):
        at.setdefault(c, []).append(i)
        at.setdefault(q, []).append(i)
    touching = [set(at[c]) | set(at[q]) for c, q in zip(child_key, parent_key, strict=True)]
    return [set().union(*(touching[k] for k in near)) for near in touching]


def _frame_lines(p: LightningParams) -> np.ndarray:
    """The four virtual frame lines (centre lines of a stroke ending at the frame edge) as (4, 2, 2)."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    h = p.line_mm / 2
    a, b, c, d = (x0 - h, y0 - h), (x1 + h, y0 - h), (x1 + h, y1 + h), (x0 - h, y1 + h)
    return np.array([(a, b), (b, c), (c, d), (d, a)], dtype=float)


def _fit_widths(
    segments: np.ndarray, desired: np.ndarray, chained: list[set[int]], p: LightningParams
) -> np.ndarray:
    """Narrow strokes so white between unchained strokes (and beside the frame) stays >= min gap.

    Strokes ``chained`` to each other are skipped: the links between them fill the space in between.
    The frame counts as a ``line_mm`` stroke on its virtual line. Of a crowded pair the wider stroke
    gives way first, never below half the allowed sum (``distance - min_gap`` >= ``line_mm``, as
    unchained links are >= ``step_mm`` apart). Narrowing never crowds another pair, so one pass suffices.
    """
    n = len(segments)
    widths = np.concatenate([desired, np.full(4, p.line_mm)])
    geoms = shapely.linestrings(np.concatenate([segments, _frame_lines(p)]))
    reach = desired.max(initial=p.line_mm) + p.min_gap_mm
    i, j = shapely.STRtree(geoms).query(geoms[:n], predicate="dwithin", distance=reach)
    dist = shapely.distance(geoms[i], geoms[j])
    keep = (dist > EPS) & ((i < j) | (j >= n))
    for a, b, d in zip(i[keep].tolist(), j[keep].tolist(), dist[keep].tolist(), strict=True):
        room = 2 * (d - p.min_gap_mm)
        if widths[a] + widths[b] <= room + EPS or b in chained[a]:
            continue
        wide, narrow = (a, b) if b >= n or widths[a] >= widths[b] else (b, a)  # the frame (b >= n) never narrows
        widths[wide] = max(room - widths[narrow], room / 2)
        widths[narrow] = min(widths[narrow], room - widths[wide])
    return widths[:n]


def _support_spacing(p: LightningParams) -> float:
    return p.step_mm * (SUPPORT_SPACING[0] + (SUPPORT_SPACING[1] - SUPPORT_SPACING[0]) * p.branching)


def _infill(p: LightningParams, rng: np.random.Generator, spacing: float) -> Forest:
    frame = _frame_lines(p)
    lo, hi = frame[0, 0], frame[1, 1]
    low, high = lo + p.step_mm, hi - p.step_mm
    counts = np.maximum(1, np.round((high - low) / spacing)).astype(int)
    grid = np.stack(np.meshgrid(np.arange(counts[0]), np.arange(counts[1]), indexing="ij"), axis=-1).reshape(-1, 2)
    points = low + (grid + rng.random(grid.shape)) * (high - low) / counts
    n = len(points)
    walls = np.minimum(points - lo, hi - points)
    best = walls.min(axis=1)
    starts, ends = np.empty((n, 2)), np.empty((n, 2))  # segment i joins forest node i (start) to its parent
    ends_node = np.full(n, -1)  # parent node of each segment (-1: a wall foot)
    count = 0
    cos_min = math.cos(math.radians(MIN_ANGLE_DEG))
    for _ in range(n):
        i = int(np.argmin(best))
        if not np.isfinite(best[i]):
            break
        best[i] = np.inf
        q = points[i]
        axis = int(np.argmin(walls[i]))
        foot = q.copy()
        foot[axis] = lo[axis] if q[axis] - lo[axis] <= hi[axis] - q[axis] else hi[axis]
        options = [(float(walls[i, axis]), foot, -1)]
        dist = np.hypot(*(starts[:count] - q).T)
        options += [(float(dist[j]), starts[j], int(j)) for j in np.argsort(dist)[:NEAREST_NODES]]
        for _, target, j in sorted(options, key=lambda o: o[0]):
            if _joinable(q, target, j, starts[:count], ends[:count], ends_node[:count], p.step_mm, cos_min):
                break
        else:
            continue
        starts[count], ends[count], ends_node[count] = q, target, j
        count += 1
        reach = np.hypot(*(points - q).T)
        best = np.where(np.isfinite(best), np.minimum(best, reach), best)
    parent = ends_node[:count]
    # Points next to a wall are supported by the wall itself: drop wall stubs that carry no branch.
    kept = (parent >= 0) | np.isin(np.arange(count), parent)
    segments = np.stack([starts[:count], ends[:count]], axis=1)[kept]
    meta: dict[str, object] = {
        "support_spacing_mm": round(float(spacing), 4),
        "support_points": n,
        "branches": len(segments),
        "wall_roots": int((parent[kept] < 0).sum()),
    }
    return Forest(segments, np.full(len(segments), p.line_mm), meta)


def _joinable(
    q: np.ndarray, target: np.ndarray, j: int, starts: np.ndarray, ends: np.ndarray, ends_node: np.ndarray,
    clearance: float, cos_min: float,
) -> bool:
    """Whether segment ``q -> target`` (node ``j``, -1 for a wall foot) keeps clear of the forest."""
    touching = (np.arange(len(starts)) == j) | (ends_node == j) if j >= 0 else np.zeros(len(starts), dtype=bool)
    if (segment_distance(q, target, starts[~touching], ends[~touching]) < clearance - EPS).any():
        return False
    others = np.where((np.arange(len(starts)) == j)[:, None], ends, starts)[touching] - target
    u = q - target
    cos = others @ u / (np.hypot(*others.T) * np.hypot(*u) + EPS)
    return bool((cos <= cos_min + EPS).all())


def _clipped(f: Forest, p: LightningParams) -> BaseGeometry:
    """The buffered strokes clipped to the area inside the frame."""
    lines = shapely.buffer(shapely.linestrings(f.segments), f.widths / 2)
    return shapely.union_all(lines).intersection(inner_box(p.width_mm, p.height_mm, p.frame_mm))


def _network(p: LightningParams) -> tuple[Forest, BaseGeometry]:
    """The forest and its clipped strokes, covering at least the validator's least share of the inner area.

    The strokes alone set a lower bound on the black share (the hole opening only adds black). Infill
    support points move closer (by ``DENSIFY`` per try, down to one step apart) until it is met;
    other styles raise ``ValueError``.
    """
    _validate(p)
    inner_area = inner_box(p.width_mm, p.height_mm, p.frame_mm).area
    least = COVERAGE_RANGE[0]
    if p.style == "infill":
        spacing = _support_spacing(p)
        while True:
            f = _infill(p, np.random.default_rng(p.seed), spacing)
            black = _clipped(f, p)
            if black.area / inner_area >= least or spacing <= p.step_mm:
                break
            spacing = max(p.step_mm, spacing * DENSIFY)
    else:
        f = _lattice_forest(p, np.random.default_rng(p.seed))
        black = _clipped(f, p)
    if black.area / inner_area < least:
        raise ValueError(
            f"the {p.style} strokes cover only {black.area / inner_area:.1%} of the inner area (at least"
            f" {least:.0%} needed); use a higher branching, a smaller step_mm or a wider line_mm"
        )
    return f, black


def forest(p: LightningParams) -> Forest:
    """The stroke centre lines and widths (reaching into the frame) of the chosen style."""
    return _network(p)[0]


def strokes(p: LightningParams) -> BaseGeometry:
    """The black stroke network clipped to the area inside the frame."""
    return _network(p)[1]


def generate(params: LightningParams) -> Pattern:
    """Grow the discharge trees; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    f, black = _network(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    raw = strokes_to_holes(black, inner, radius_mm=fillet_radius(0.0, p.min_gap_mm), min_feature_mm=p.min_feature_mm)
    # Drop the micron zigzags where the holes' fillet arcs meet; the exact check reads them as necks.
    holes = [coords(shapely.Polygon(h).simplify(JOIN_TOLERANCE_MM)) for h in raw]
    meta: dict[str, object] = {
        "style": p.style,
        "step_mm": round(p.step_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "branching": round(p.branching, 4),
        **f.meta,
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "lightning", meta)
