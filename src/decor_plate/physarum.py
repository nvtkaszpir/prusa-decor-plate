"""Physarum transport networks: a slime-mould agent simulation whose trail veins are kept as material.

Jeff Jones' particle model of Physarum polycephalum ("Characteristics of pattern formation and
evolution in approximations of Physarum transport networks", Artificial Life 16(2), 2010,
https://doi.org/10.1162/artl.2010.16.2.16202; listed by the Generative Art Index,
https://generative-art-index.vercel.app/algorithm/physarum/, and popularised by Sage Jenson,
https://cargocollective.com/sagejenson/physarum).  Many agents live on a periodic grid over the
inner rectangle together with a scalar trail map.  Every step each agent

1. senses the trail at three sensors ``sensor`` cells ahead: straight on and ``sensor_angle`` to
   either side;
2. rotates by ``rotate_angle`` towards the strongest sensor (keeps its course when the front one is
   strongest, turns either way at random when the front one is the weakest);
3. moves one cell forward and deposits trail there;

then the trail map diffuses (3 x 3 mean) and decays.  The agents' positive feedback condenses the
trail into a self-organising network of veins.  Food sources (Jones 2010; Tero et al., "Rules for
biologically inspired adaptive network design", Science 327, 2010,
https://doi.org/10.1126/science.1177894) are spots that add attractant to the trail every step.

Styles (a sensor angle smaller than the rotation angle gives reticulated networks):

* ``network`` - a free network with large polygonal cells (rotation 67.5 degrees, sensor reach 7);
* ``foraging`` - few agents and food scattered over the sheet (dart throwing at a minimum spacing):
  the veins contract into a proximity graph linking the food, which is drawn as round nodes;
* ``ring_food`` - food in rings of eight on a hexagonal lattice of ring centres that tiles the
  periodic grid: a loop through every ring, linked to the neighbouring rings;
* ``dense_mesh`` - many agents, a short sensor reach and a fast-decaying trail: a fine mesh.

``vein_mm`` also sets the scale: one grid cell is ``vein_mm / 3``, and the grid spans the inner
rectangle of whatever sheet is asked for.

From trail to stencil: the trail is smoothed, upsampled ``UPSAMPLE`` times and thresholded at a
fraction of its upper percentile (food spots ignored); white pockets narrower than ``POCKET_VEINS``
veins are filled and specks dropped, and the mask is thinned to a one-pixel skeleton (Zhang & Suen,
"A fast parallel algorithm for thinning digital patterns", CACM 27(3), 1984,
https://doi.org/10.1145/357994.358023) with periodic padding, so veins cut by the frame keep their
skeleton up to it.  The skeleton is traced into chains between junctions and dead ends (with
m-adjacency, so staircase corners are not false junctions); dead-end spurs shorter than
``SPUR_VEINS`` vein widths are pruned unless they reach food, and the other dead ends are joined to a
chain less than ``GAP_VEINS`` vein widths away (closing breaks in faint veins).  Each chain is
smoothed and buffered round to ``vein_mm`` (wider where the trail is strongest, as the main tubes of
a real slime mould thicken), a chain ending on the grid's edge runs on into the frame at full width,
and the food nodes are added as disks.

The sheet is covered edge to edge by one continuous network (the periodic simulation has no centre),
as rule 4.4 asks; no motif is isolated.

Why the contest rules hold:

* feature width: the material is a union of round buffers at least ``vein_mm >= min_feature`` wide
  (bridges included) and the frame; the white opening below only turns white into black;
* connectivity: every black island (not part of the frame's region) larger than ``SPECK_VEINS``
  square vein widths, or holding a food node, is joined to the frame's region by a straight bridge
  along the shortest line between them; smaller specks lie inside a white region and are cut out
  with it, as only hole exteriors are kept;
* gap width and separation: the white regions inside the inner rectangle are opened with a disk of
  radius >= min_gap / 2 (``open_holes``); a hole closer than min_feature to a larger one (across a
  black junction) is trimmed back and re-opened;
* coverage: the material fraction is checked against ``COVERAGE_RANGE`` (``ValueError`` otherwise).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fieldholes import SEPARATION_MARGIN_MM
from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    QUAD_SEGS,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    inner_box,
    open_holes,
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
from decor_plate.validate import COVERAGE_RANGE

Style = Literal["network", "foraging", "ring_food", "dense_mesh"]
Food = Literal["none", "scatter", "rings"]


class _Preset(NamedTuple):
    sensor_angle: int  # sensor angle in ANGLE_STEP units
    rotate_angle: int  # rotation angle in ANGLE_STEP units
    sensor: int  # sensor offset in grid cells
    decay: float  # trail fraction lost per step
    population: float  # agents per grid cell when agents = 0
    food: Food
    threshold: float  # vein threshold as a fraction of the trail's THRESHOLD_PERCENTILE


PRESETS: dict[str, _Preset] = {
    "network": _Preset(1, 3, 7, 0.3, 0.25, "none", 0.06),
    "foraging": _Preset(1, 2, 9, 0.1, 0.05, "scatter", 0.08),
    "ring_food": _Preset(1, 2, 9, 0.1, 0.12, "rings", 0.08),
    "dense_mesh": _Preset(1, 3, 4, 0.55, 0.3, "none", 0.06),
}

ANGLE_STEP = 22.5
"""Degrees; an agent heads along its own random base angle plus a multiple of this step."""

DIRECTIONS = round(360 / ANGLE_STEP)

CELLS_PER_VEIN = 3
"""Simulation grid cells across one ``vein_mm``."""

UPSAMPLE = 2
"""Thinning grid pixels per simulation cell."""

MIN_CELLS = 40
"""Least simulation cells along the shorter side of the inner rectangle."""

MAX_POPULATION = 1.0
"""Most agents per grid cell (bounds a step's cost)."""

MIN_STEPS = 50
MAX_STEPS = 5000

DEPOSIT = 5.0
"""Trail an agent deposits per step."""

FOOD_DEPOSIT = 50.0
"""Attractant a food source adds to the trail per step (spread over a small Gaussian spot)."""

FOOD_SIGMA = 2.0
"""Spread of a food spot in grid cells."""

FOOD_SPACING = 45
"""Least distance between scattered food sources in grid cells."""

RING_SPACING = 75
"""Approximate distance between neighbouring food rings in grid cells."""

RING_FOODS = 8
"""Food sources per ring."""

RING_RADIUS = 0.3
"""Ring radius as a fraction of the ring spacing."""

FOOD_VEINS = 3.0
"""Diameter of a food node in vein widths."""

SMOOTH_CELLS = 1.0
"""Gaussian sigma (grid cells) applied to the trail before thresholding."""

THRESHOLD_PERCENTILE = 99.0
"""Upper trail percentile the vein threshold is a fraction of."""

POCKET_VEINS = 1.5
"""White pockets in the vein mask narrower (equivalent diameter) than this many vein widths are filled."""

SPECK_VEINS = 9.0
"""Vein-mask specks and black islands smaller than this many square vein widths are dropped."""

WRAP_VEINS = 4.0
"""Vein widths of periodic padding around the vein mask while thinning, so a vein crossing the inner
rectangle's edge keeps its skeleton up to the edge instead of shrinking back from it like a free end."""

SPUR_VEINS = 5.0
"""Dead-end skeleton spurs shorter than this many vein widths are pruned."""

GAP_VEINS = 4.0
"""Dead ends this many vein widths or closer to another chain are joined to it (less than ``SPUR_VEINS``)."""

SMOOTH_PX = 2
"""Half-width of the moving average that smooths a traced chain (thinning-grid pixels)."""

SIMPLIFY_PX = 0.25
"""Tolerance for simplifying a smoothed chain (thinning-grid pixels)."""

TAPER = ((0.0, 1.0), (1.6, 1.3), (2.4, 1.6))
"""(least trail relative to the skeleton's median, vein width factor): stronger tubes are drawn wider."""


@dataclass(frozen=True)
class PhysarumParams:
    style: Style = "network"  # free network, foraging between scattered food, food rings or dense mesh
    agents: int = 0  # number of simulated agents; 0 = auto (style population x grid cells)
    vein_mm: float = 1.8  # width of a black vein; also sets the scale (grid cell = vein_mm / 3)
    steps: int = 400  # simulation time steps
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _grid(p: PhysarumParams) -> tuple[int, int]:
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    cell_mm = p.vein_mm / CELLS_PER_VEIN
    return max(1, round((y1 - y0) / cell_mm)), max(1, round((x1 - x0) / cell_mm))


def _agent_count(p: PhysarumParams, grid: tuple[int, int]) -> int:
    return p.agents or round(PRESETS[p.style].population * grid[0] * grid[1])


def _validate(p: PhysarumParams) -> None:
    if p.vein_mm < p.min_feature_mm:
        raise ValueError(
            f"vein_mm {p.vein_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm;"
            f" use vein_mm >= {p.min_feature_mm:g}"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    grid = _grid(p)
    if min(grid) < MIN_CELLS:
        largest = math.floor(min(x1 - x0, y1 - y0) / MIN_CELLS * CELLS_PER_VEIN * 10) / 10
        raise ValueError(
            f"vein_mm {p.vein_mm:g} leaves only {min(grid)} simulation cells across the inner area"
            f" (need {MIN_CELLS}); use vein_mm <= {largest:g} or a larger sheet"
        )
    most = int(MAX_POPULATION * grid[0] * grid[1])
    if not 0 <= p.agents <= most:
        raise ValueError(f"agents {p.agents} is out of range for this sheet; use 0 (auto) or 1 to {most} agents")
    if not MIN_STEPS <= p.steps <= MAX_STEPS:
        raise ValueError(f"steps {p.steps} is out of range; use {MIN_STEPS} to {MAX_STEPS} steps")


def _scatter_food(grid: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Food positions (row, col) by dart throwing on the torus, at least ``FOOD_SPACING`` cells apart."""
    size = np.array(grid, float)
    candidates = rng.random((round(30 * size.prod() / FOOD_SPACING**2), 2)) * size
    kept = np.empty((0, 2))
    for c in candidates:
        d = np.abs(kept - c)
        d = np.minimum(d, size - d)
        if not ((d * d).sum(axis=1) < FOOD_SPACING**2).any():
            kept = np.vstack([kept, c])
    return kept


def _ring_food(grid: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Food positions (row, col): rings of ``RING_FOODS`` on a hexagonal lattice that tiles the torus."""
    ny, nx = grid
    cols = max(1, round(nx / RING_SPACING))
    rows = max(2, 2 * round(ny / (RING_SPACING * math.sqrt(3) / 2) / 2))
    dx, dy = nx / cols, ny / rows
    radius = RING_RADIUS * min(dx, 2 * dy / math.sqrt(3))
    angles = rng.random() * 2 * math.pi / RING_FOODS + np.arange(RING_FOODS) * 2 * math.pi / RING_FOODS
    offset = rng.random(2) * (dy, dx)
    centres = np.array(
        [(offset[0] + (r + 0.5) * dy, offset[1] + (c + 0.5 + 0.5 * (r % 2)) * dx)
         for r in range(rows) for c in range(cols)]
    )
    ring = radius * np.stack([np.sin(angles), np.cos(angles)], axis=1)
    return np.mod((centres[:, None, :] + ring[None, :, :]).reshape(-1, 2), (ny, nx))


def _food(p: PhysarumParams, grid: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    kind = PRESETS[p.style].food
    if kind == "scatter":
        return _scatter_food(grid, rng)
    if kind == "rings":
        return _ring_food(grid, rng)
    return np.empty((0, 2))


def _simulate(
    grid: tuple[int, int], preset: _Preset, agents: int, steps: int, food: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Trail map after ``steps`` steps of Jones' agent model on the periodic ``grid``.

    Agent ``i`` heads along its random base angle plus ``heading[i] * ANGLE_STEP``; its unit steps and
    (rounded) sensor offsets for every heading are tabulated once.  The sensors read a copy of the
    trail padded with a periodic border as deep as the sensor reach, so each sensor is a fixed flat
    offset from its agent's cell.
    """
    ny, nx = grid
    so, sa, ra = preset.sensor, preset.sensor_angle, preset.rotate_angle
    pad = so + 1
    row_px = nx + 2 * pad
    trail = np.zeros(grid, np.float32)
    flat = trail.ravel()
    scratch = np.empty_like(trail)
    padded = np.empty((ny + 2 * pad, row_px), np.float32)
    padded_flat = padded.ravel()
    feed = np.zeros(grid, np.float32)
    if food.size:
        feed[food[:, 0].astype(np.intp), food[:, 1].astype(np.intp)] = 1.0
        feed = ndimage.gaussian_filter(feed, FOOD_SIGMA, mode="wrap") * np.float32(
            FOOD_DEPOSIT * 2 * math.pi * FOOD_SIGMA**2
        )

    y = (rng.random(agents) * ny).astype(np.float32)
    x = (rng.random(agents) * nx).astype(np.float32)
    angles = rng.random(agents)[:, None] * 2 * math.pi + np.arange(DIRECTIONS) * math.radians(ANGLE_STEP)
    step_x, step_y = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
    sensor = (np.rint(so * step_y).astype(np.int32) * row_px + np.rint(so * step_x).astype(np.int32)).ravel()
    step_x, step_y = step_x.ravel(), step_y.ravel()
    heading = rng.integers(0, DIRECTIONS, agents).astype(np.int32)
    table_row = np.arange(agents, dtype=np.int32) * DIRECTIONS
    deposit, keep = np.float32(DEPOSIT), np.float32(1 - preset.decay)

    for _ in range(steps):
        padded[pad:-pad, pad:-pad] = trail
        padded[:pad, pad:-pad] = trail[-pad:]
        padded[-pad:, pad:-pad] = trail[:pad]
        padded[:, :pad] = padded[:, nx : nx + pad]
        padded[:, -pad:] = padded[:, pad : 2 * pad]
        centre = (y.astype(np.int32) + pad) * row_px + x.astype(np.int32) + pad
        front, left, right = (
            padded_flat[centre + sensor[table_row + (heading + side) % DIRECTIONS]] for side in (0, -sa, sa)
        )
        turn = np.where(left < right, ra, -ra).astype(np.int32)
        worst = (front < left) & (front < right)
        turn[worst] = np.where(rng.random(int(worst.sum())) < 0.5, ra, -ra)
        turn[(front >= left) & (front >= right)] = 0
        heading = (heading + turn) % DIRECTIONS
        k = table_row + heading
        x += step_x[k]
        x %= nx
        y += step_y[k]
        y %= ny
        cells = y.astype(np.int32) % ny * nx + x.astype(np.int32) % nx  # float32 x % nx can round up to nx
        flat += np.bincount(cells, minlength=nx * ny).astype(np.float32) * deposit
        trail += feed
        ndimage.uniform_filter(trail, 3, output=scratch, mode="wrap")
        np.multiply(scratch, keep, out=trail)
    return trail


_NEIGHBOURS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
"""Zhang-Suen neighbour order P2..P9: N, NE, E, SE, S, SW, W, NW (row, col offsets)."""


def _codes(mask: np.ndarray) -> np.ndarray:
    """8-bit neighbourhood code of every pixel: bit k set when neighbour P(k + 2) is set (outside = unset)."""
    padded = np.pad(mask, 1).astype(np.uint8)
    h, w = mask.shape
    code = np.zeros(mask.shape, np.uint8)
    for bit, (dy, dx) in enumerate(_NEIGHBOURS):
        code |= padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] << bit
    return code


def _tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lookup tables indexed by neighbourhood code.

    The deletable-pixel tests of the two Zhang-Suen sub-iterations, and the m-adjacent neighbours: all
    edge neighbours plus each corner neighbour whose two flanking edge neighbours are both unset.
    """
    first = np.zeros(256, bool)
    second = np.zeros(256, bool)
    links = np.zeros(256, np.uint8)
    for code in range(256):
        p = [(code >> k) & 1 for k in range(8)]  # P2..P9
        links[code] = sum(p[k] << k for k in range(8) if k % 2 == 0 or not (p[k - 1] or p[(k + 1) % 8]))
        count = sum(p)
        transitions = sum(1 for k in range(8) if p[k] == 0 and p[(k + 1) % 8] == 1)
        if not (2 <= count <= 6 and transitions == 1):
            continue
        p2, p4, p6, p8 = p[0], p[2], p[4], p[6]
        first[code] = not (p2 and p4 and p6) and not (p4 and p6 and p8)
        second[code] = not (p2 and p4 and p8) and not (p2 and p6 and p8)
    return first, second, links


_THIN_FIRST, _THIN_SECOND, _LINKS = _tables()
_POPCOUNT = np.array([bin(code).count("1") for code in range(256)], np.uint8)


def _thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning of ``mask`` to a one-pixel wide 8-connected skeleton."""
    skeleton = mask.copy()
    changed = True
    while changed:
        changed = False
        for table in (_THIN_FIRST, _THIN_SECOND):
            delete = skeleton & table[_codes(skeleton)]
            if delete.any():
                skeleton &= ~delete
                changed = True
    return skeleton


def _fill_small(mask: np.ndarray, area: float) -> np.ndarray:
    """``mask`` with its complement's components smaller than ``area`` pixels set."""
    labels, _ = ndimage.label(~mask)
    small = np.bincount(labels.ravel()) < area
    small[0] = False
    return mask | small[labels]


def _skeleton(trail: np.ndarray, threshold: float, near_food: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vein skeleton on the thinning grid and the smoothed, upsampled trail it was taken from.

    The threshold ignores the food spots, whose attractant far outweighs the agents' trail.  The mask
    is thinned with ``WRAP_VEINS`` of periodic padding (the simulation is periodic), so veins that
    cross the edge of the grid keep their skeleton all the way to it.
    """
    field = ndimage.gaussian_filter(trail, SMOOTH_CELLS, mode="wrap")
    field = ndimage.zoom(field, UPSAMPLE, order=1, grid_mode=True, mode="grid-wrap")
    px_per_vein = CELLS_PER_VEIN * UPSAMPLE
    veins = field > threshold * np.percentile(field[~near_food], THRESHOLD_PERCENTILE)
    veins = _fill_small(veins, math.pi / 4 * (POCKET_VEINS * px_per_vein) ** 2)
    veins = ~_fill_small(~veins, SPECK_VEINS * px_per_vein**2)
    pad = math.ceil(WRAP_VEINS * px_per_vein)
    h, w = veins.shape
    return _thin(np.pad(veins, pad, mode="wrap"))[pad : pad + h, pad : pad + w], field


def _trace(skeleton: np.ndarray, near_food: np.ndarray, spur_px: float, gap_px: float) -> list[np.ndarray]:
    """Chains of m-adjacent skeleton pixels (flat indices) between junctions and dead ends, and closed loops.

    A chain ending at a dead end that is shorter than ``spur_px`` pixels (and whose end is not near
    food) is a spur and is dropped.  Every remaining dead end within ``gap_px`` of another chain is
    joined to that chain's nearest pixel by a two-pixel chain, closing the breaks of faint veins.
    Ends on the grid's edge are where a vein runs on into the frame: they are neither spurs nor gaps.
    """
    h, w = skeleton.shape
    links = _LINKS[_codes(skeleton)].ravel()
    on = skeleton.ravel()
    links[~on] = 0
    degree = _POPCOUNT[links]
    offsets = [dy * w + dx for dy, dx in _NEIGHBOURS]
    food = near_food.ravel()
    edge = np.ones((h, w), bool)
    edge[1:-1, 1:-1] = False
    edge = edge.ravel()
    dead = (degree == 1) & ~edge

    def neighbours(i: int) -> list[int]:
        m = int(links[i])
        return [i + offsets[k] for k in range(8) if m >> k & 1]

    def walk(prev: int, cur: int, stop: int) -> list[int]:
        path = [prev, cur]
        visited[cur] = True
        while degree[cur] == 2:
            a, b = neighbours(cur)
            prev, cur = cur, b if a == prev else a
            path.append(cur)
            if cur == stop or visited[cur]:
                break
            visited[cur] = True
        return path

    visited = np.zeros(h * w, bool)
    chains: list[list[int]] = []
    for node in np.flatnonzero(on & (degree != 2)).tolist():
        for q in neighbours(node):
            if degree[q] != 2:
                if node < q:
                    chains.append([node, q])
            elif not visited[q]:
                chains.append(walk(node, q, -1))
    for start in np.flatnonzero(on & (degree == 2)).tolist():
        if not visited[start]:
            visited[start] = True
            chains.append(walk(start, neighbours(start)[0], start))

    def spur(path: list[int]) -> bool:
        ends = [i for i in (path[0], path[-1]) if dead[i] and not food[i]]
        return bool(ends) and len(path) < spur_px

    kept = [np.array(path) for path in chains if not spur(path)]
    if not kept:
        return kept
    pixels = np.concatenate(kept)
    owner = np.repeat(np.arange(len(kept)), [len(c) for c in kept])
    points = np.stack([pixels // w, pixels % w], axis=1)
    tree = cKDTree(points)
    gaps = []
    for i, chain in enumerate(kept):
        for end in (int(chain[0]), int(chain[-1])):
            if not dead[end]:
                continue
            here = np.array([end // w, end % w])
            near = [j for j in tree.query_ball_point(here, gap_px) if owner[j] != i]
            if near:
                j = min(near, key=lambda j: (((points[j] - here) ** 2).sum(), j))
                gaps.append(np.array([end, pixels[j]]))
    return kept + gaps


def _smooth(points: np.ndarray, closed: bool) -> np.ndarray:
    """Moving average of ``SMOOTH_PX`` pixels either side along a chain; open chains keep their ends."""
    n = len(points)
    if n < 3:
        return points
    window = np.ones(2 * SMOOTH_PX + 1) / (2 * SMOOTH_PX + 1)
    if closed:
        ring = points[:-1]
        wrapped = np.concatenate([ring[-SMOOTH_PX:], ring, ring[:SMOOTH_PX]])
        out = np.stack([np.convolve(wrapped[:, k], window, mode="valid") for k in range(2)], axis=1)
        return np.vstack([out, out[:1]])
    edged = np.concatenate([np.repeat(points[:1], SMOOTH_PX, 0), points, np.repeat(points[-1:], SMOOTH_PX, 0)])
    out = np.stack([np.convolve(edged[:, k], window, mode="valid") for k in range(2)], axis=1)
    out[0], out[-1] = points[0], points[-1]
    return out


def _veins(chains: list[np.ndarray], field: np.ndarray, p: PhysarumParams) -> np.ndarray:
    """Round-buffered vein polygons (mm) of the traced chains, wider where the trail is stronger.

    An open chain ending on the grid's edge is carried one buffer radius past the inner rectangle, so
    its full width runs into the frame instead of a round cap meeting it on a narrow neck.
    """
    if not chains:
        return np.empty(0, object)
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    h, w = field.shape
    scale = np.array([(x1 - x0) / w, (y1 - y0) / h])
    flat = field.ravel()
    strength = np.array([np.median(flat[c]) for c in chains])
    relative = strength / np.median(flat[np.concatenate(chains)])
    factor = np.ones(len(chains))
    for least, width in TAPER:
        factor[relative >= least] = width
    radius = p.vein_mm * factor / 2 + FILLET_MARGIN_MM
    box = (x0, y0, x1, y1)
    lines = []
    for c, r in zip(chains, radius):
        pixels = np.stack([c % w, c // w], axis=1).astype(float)  # (col, row)
        closed = c[0] == c[-1]
        line = np.array([x0, y0]) + (_smooth(pixels, closed) + 0.5) * scale
        if not closed:  # a repeated point (end off the edge) is harmless and dropped by simplify
            line = np.vstack([_beyond_edge(line[0], pixels[0], (w, h), box, r), line,
                              _beyond_edge(line[-1], pixels[-1], (w, h), box, r)])
        lines.append(shapely.LineString(line))
    lines = shapely.simplify(np.array(lines, object), SIMPLIFY_PX * scale.min())
    return shapely.buffer(lines, radius, quad_segs=QUAD_SEGS)


def _beyond_edge(
    point: np.ndarray, pixel: np.ndarray, size: tuple[int, int], box: tuple[float, float, float, float], reach: float
) -> np.ndarray:
    """``point`` (mm) moved ``reach`` past every edge of the inner ``box`` its ``pixel`` (col, row) lies on."""
    (col, row), (w, h) = pixel, size
    x0, y0, x1, y1 = box
    out = point.copy()
    if col == 0:
        out[0] = x0 - reach
    elif col == w - 1:
        out[0] = x1 + reach
    if row == 0:
        out[1] = y0 - reach
    elif row == h - 1:
        out[1] = y1 + reach
    return out


def _connect(black: shapely.Geometry, food: shapely.Geometry, radius_mm: float, speck_mm2: float) -> shapely.Geometry:
    """``black`` with every island (a part other than the one holding the frame) bridged to the frame's part.

    Islands smaller than ``speck_mm2`` without food are left alone (they end up inside a hole, whose
    interior is cut).  Each bridge follows the shortest line from the island to the frame's part,
    searched in a window around the island that doubles until it holds a nearer point.
    """
    parts = shapely.get_parts(black)
    corner = shapely.Point(0, 0)
    main = parts[int(np.argmin(shapely.distance(parts, corner)))]
    bridges = []
    for island in parts:
        if island is main or (island.area < speck_mm2 and not island.intersects(food)):
            continue
        bx0, by0, bx1, by1 = island.bounds
        reach = 4 * radius_mm
        while True:
            near = shapely.clip_by_rect(main, bx0 - reach, by0 - reach, bx1 + reach, by1 + reach)
            if not near.is_empty and island.distance(near) <= reach:
                break
            reach *= 2
        bridges.append(shapely.shortest_line(island, near).buffer(radius_mm, quad_segs=QUAD_SEGS))
    return shapely.union_all([black, *bridges]) if bridges else black


def _separate(holes: list[Polygon], radius_mm: float, min_feature_mm: float) -> list[Polygon]:
    """Trim holes, larger first, so that every pair ends up >= ``min_feature_mm`` apart.

    Three or more holes around a black junction can come closer than min_feature across it; a hole
    near larger kept holes loses everything within min_feature of them and is opened again.
    """
    shapes = [ShapelyPolygon(h) for h in holes]
    tree = shapely.STRtree(shapes)
    reach = min_feature_mm + SEPARATION_MARGIN_MM
    kept: dict[int, list[tuple[Polygon, ShapelyPolygon]]] = {}
    for i in sorted(range(len(shapes)), key=lambda i: (-shapes[i].area, i)):
        candidates = tree.query(shapes[i], predicate="dwithin", distance=min_feature_mm).tolist()
        near = [s for j in candidates if j in kept for _, s in kept[j] if s.distance(shapes[i]) < min_feature_mm]
        if not near:
            kept[i] = [(holes[i], shapes[i])]
            continue
        trimmed = shapes[i].difference(shapely.union_all(near).buffer(reach))
        pieces = open_holes([trimmed], inset_mm=0.0, radius_mm=radius_mm, min_feature_mm=min_feature_mm)
        kept[i] = [(piece, ShapelyPolygon(piece)) for piece in pieces]
    return [hole for i in sorted(kept) for hole, _ in kept[i]]


def generate(params: PhysarumParams) -> Pattern:
    """Build the physarum network pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    preset = PRESETS[p.style]
    grid = _grid(p)
    agents = _agent_count(p, grid)
    rng = np.random.default_rng(p.seed)
    food = _food(p, grid, rng)
    trail = _simulate(grid, preset, agents, p.steps, food, rng)

    px_per_vein = CELLS_PER_VEIN * UPSAMPLE
    fine = (grid[0] * UPSAMPLE, grid[1] * UPSAMPLE)
    near_food = np.zeros(fine, bool)
    if food.size:
        food_px = (np.floor(food) + 0.5) * UPSAMPLE
        near_food[food_px[:, 0].astype(np.intp), food_px[:, 1].astype(np.intp)] = True
        near_food = ndimage.distance_transform_edt(~near_food) <= FOOD_VEINS * px_per_vein
    skeleton, field = _skeleton(trail, preset.threshold, near_food)
    chains = _trace(skeleton, near_food, SPUR_VEINS * px_per_vein, GAP_VEINS * px_per_vein)

    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    frame = shapely.box(0, 0, p.width_mm, p.height_mm).difference(inner)
    cell = np.array([(x1 - x0) / grid[1], (y1 - y0) / grid[0]])
    food_points = shapely.points(np.array([x0, y0]) + (np.floor(food[:, ::-1]) + 0.5) * cell)
    nodes = shapely.buffer(food_points, p.vein_mm * FOOD_VEINS / 2, quad_segs=QUAD_SEGS)
    black = shapely.union_all(np.concatenate([_veins(chains, field, p), nodes, [frame]]))
    vein_radius = p.vein_mm / 2 + FILLET_MARGIN_MM
    black = _connect(black, shapely.multipoints(food_points), vein_radius, SPECK_VEINS * p.vein_mm**2)

    white = shapely.get_parts(inner.difference(black))
    radius = fillet_radius(0.0, p.min_gap_mm)
    cut = open_holes(white, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    holes = _separate(cut, radius, p.min_feature_mm)
    material = 1 - sum(ShapelyPolygon(h).area for h in holes) / inner.area
    low, high = COVERAGE_RANGE
    if not holes or not low <= material <= high:
        hint = "more agents or a wider vein_mm" if material < low else "fewer agents or a narrower vein_mm"
        raise ValueError(f"{p.style} veins leave {material:.0%} material, outside {low:.0%}-{high:.0%}; use {hint}")

    meta: dict[str, object] = {
        "style": p.style,
        "agents": agents,
        "vein_mm": round(p.vein_mm, 4),
        "steps": p.steps,
        "seed": p.seed,
        "cell_mm": round(float(cell[0]), 4),
        "sensor_angle": preset.sensor_angle * ANGLE_STEP,
        "rotate_angle": preset.rotate_angle * ANGLE_STEP,
        "sensor_cells": preset.sensor,
        "decay": preset.decay,
        "foods": len(food),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "physarum", meta)
