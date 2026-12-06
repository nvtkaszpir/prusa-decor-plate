"""Reaction-diffusion: a Gray-Scott simulation thresholded into white cut-outs.

Two chemicals U and V react (``U + 2V -> 3V``) and diffuse; U is fed in at rate ``feed`` and V
removed at rate ``feed + kill`` (https://www.4rknova.com/blog/2026/02/15/reaction-diffusion).
Each style is a (feed, kill) preset: isolated spots, fingerprint stripes, a branching coral
labyrinth, or short separate worms (the high-feed worms of Robert Munafo's xmorphia map of
Pearson's classes, http://mrob.com/pub/comp/xmorphia).  The simulation runs on a periodic grid
over the inner rectangle whose cell size follows ``feature_mm``; the concentration field is
upsampled to a fine raster, thresholded at its mid value and cleaned up there, then vectorised.
Each preset runs its own step count, just long enough for its pattern to fill the grid and settle.
The ``fingerprint`` style grows long parallel ridges from a few sparse, jittered seeds (like a
fingerprint or a Turing labyrinth); ``zebra`` aligns the stripes with y by letting V diffuse faster
vertically than horizontally (anisotropic diffusion).  Where the fingerprint's ridges close into a
loop around black, or pinch into a waist too narrow to cut, the ridge is broken there by a
ridge-wide gap with rounded ends, so it simply stops instead of being crossed by a thin black bar.

The phase that does not percolate becomes white: V spots, stripes and worms are cut out of a U
background, while the coral's V network is so branched that it is kept as material and the U
pockets between its branches are cut out instead.

Why the contest rules hold:

* feature width: the raster is morphologically opened (white with a disk of min_gap / 2, then
  black with a disk of min_feature / 2, both plus a margin covering the contour smoothing), so
  every black part is a union of disks wider than min_feature; the vector opening below only
  turns white into black;
* gap width: every white region is clipped to the inner rectangle and opened with a disk of
  radius >= min_gap / 2 (``open_holes``);
* separation: pieces one region splits into are kept >= min_feature apart by ``open_holes``;
  a hole closer than min_feature to a larger one (across a black junction) is trimmed back;
* connectivity: black islands left after the cleanup are joined to the surrounding black on the
  raster, by a thin bridge or (``fingerprint``) by breaking the enclosing ridge with a gap, after
  which the openings run again (any still enclosed after vectorising are cut with the hole, as only
  exteriors are kept), so the holes are disjoint, simply connected and inside the inner rectangle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.fieldholes import RASTER_MM, SEPARATION_MARGIN_MM, bridge, join_black, opening, radius_px, regions
from decor_plate.geometry import fillet_radius, hole_pattern, inner_bounds, inner_box, open_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
    Polygon,
)

Style = Literal["spots", "stripes", "coral", "worms", "fingerprint", "zebra"]


class _Preset(NamedTuple):
    feed: float
    kill: float
    white_v: bool  # True: high-V regions are cut out; False: the low-V pockets are
    diffusion: float  # fraction of Karl Sims' diffusion rates (SIMS_DIFFUSION_U, SIMS_DIFFUSION_V)
    cells: float  # simulation cells across one white spot or stripe
    steps: int  # default step count: enough for the pattern to fill the grid and settle
    seed_area: float  # grid cells per initial V seed (sparse, jittered seeds); 0 uses SEED_COVERAGE (dense seeds)
    stretch: float  # V diffusion along y relative to isotropic (1 = isotropic; > 1 aligns stripes with y); must be in (0, 2)
    breaks: bool  # True: join black islands by breaking the enclosing ridges with gaps; False: by thin bridges


PRESETS: dict[str, _Preset] = {
    "spots": _Preset(0.035, 0.065, True, 0.25, 4.6, 5000, 0.0, 1.0, False),
    "stripes": _Preset(0.035, 0.06, True, 0.25, 3.25, 4000, 0.0, 1.0, False),
    "coral": _Preset(0.0545, 0.062, False, 0.25, 3.75, 4000, 0.0, 1.0, False),
    "worms": _Preset(0.078, 0.061, True, 0.5, 4.6, 6000, 0.0, 1.0, False),
    "fingerprint": _Preset(0.029, 0.057, True, 0.25, 3.25, 25000, 12000.0, 1.0, True),
    "zebra": _Preset(0.035, 0.06, True, 0.25, 3.25, 8000, 0.0, 1.3, False),
}
"""Lower diffusion forms the same pattern about sqrt(diffusion) as wide in cells, so a coarser and much
cheaper grid; the worms' rounded ends turn blocky below half of Sims' rates.  Spots fill the grid by
splitting from the seeds after about 5000 steps, stripes and coral settle by 4000 (they only coarsen
slowly afterwards), and the worms keep growing until about 6000.  The fingerprint needs 25000 steps
for its ridges, grown from about three seeds on the contest sheet, to fill the grid; the zebra settles
by 8000."""

SIMS_DIFFUSION_U = 1.0
SIMS_DIFFUSION_V = 0.5
"""Karl Sims' diffusion rates per step with the 9-point Laplacian below and time step 1."""

LAPLACIAN_EDGE = 0.2
LAPLACIAN_CORNER = 0.05
"""Neighbour weights of the 9-point Laplacian (the centre weight is -1)."""

SEED_COVERAGE = 0.05
"""Fraction of the grid covered by the initial V seeds."""

SEED_CELLS = 3
"""Side of each square initial V seed in cells."""

V_FLOOR = 1e-6
"""Lower bound for V: keeps the decaying background out of float32 subnormals, which are very slow."""

BREAK_WIDTH = 1.0
"""Black gap cut into a ridge to open a loop, as a fraction of ``feature_mm`` (about one black band)."""

BREAK_ROUNDING = 0.4
"""Radius that rounds the ridge ends at a break, as a fraction of ``feature_mm`` (about half a ridge)."""

PINCH_WIDTH = 0.55
"""White narrower than this (fraction of ``feature_mm``) between two wider stretches is a pinched
ridge; it is cut like a loop instead of being left for the vector stage to split with a thin bar."""

BREAK_ROUNDS = 6
"""Most break-and-reopen rounds for a breaks preset; the re-opening can (rarely) close a new loop or
pinch, so the rounds repeat until one changes nothing."""


@dataclass(frozen=True)
class ReactionParams:
    style: Style = "coral"  # Gray-Scott preset: spots, stripes, coral labyrinth, worms, fingerprint ridges or zebra
    feature_mm: float = 4.0  # approximate width of a white spot or stripe; sets the simulation cell size
    steps: int = 0  # simulation time steps; 0 uses the style's own settling count (PRESETS)
    seed: int = 0
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def _round_up(value: float) -> float:
    """``value`` rounded up to 0.1 mm, ignoring float noise such as 1.8 + 1.5 = 3.3000000000000003."""
    return math.ceil(round(value * 10, 9)) / 10


def _validate(p: ReactionParams) -> None:
    min_size = p.min_feature_mm + p.min_gap_mm
    if p.feature_mm < min_size:
        raise ValueError(
            f"feature_mm {p.feature_mm:g} cannot fit both min_feature {p.min_feature_mm:g} mm of black and"
            f" min_gap {p.min_gap_mm:g} mm of white; use feature_mm >= {_round_up(min_size):g}"
        )


class _Field:
    """A periodic float32 field stored with a one-cell border, flat, plus one spare element at each end.

    Every stencil term is then a contiguous 1-D slice over whole padded rows (the shifts by +-1 wrap
    into the neighbouring row only at the border columns, whose values are refreshed before use).
    """

    def __init__(self, shape: tuple[int, int], value: float) -> None:
        ny, nx = shape
        self.width = nx + 2
        self.flat = np.full((ny + 2) * self.width + 2, value, np.float32)
        self.grid = self.flat[1:-1].reshape(ny + 2, self.width)
        self.rows = self.flat[1 + self.width : -1 - self.width]  # the padded rows 1..ny

    def wrap(self) -> None:
        """Copy the opposite edges into the border (periodic boundaries)."""
        g = self.grid
        g[0, 1:-1] = g[-2, 1:-1]
        g[-1, 1:-1] = g[1, 1:-1]
        g[:, 0] = g[:, -2]
        g[:, -1] = g[:, 1]


def _diffuse(
    src: _Field,
    rate: float,
    centre: float,
    out: np.ndarray,
    vertical: np.ndarray,
    edges: np.ndarray,
    stretch: float = 1.0,
) -> None:
    """``rate`` times the 9-point Laplacian's neighbour terms plus ``centre`` times ``src``, into ``out``.

    ``out`` covers ``src.rows``; ``vertical`` (two longer) and ``edges`` are work buffers.
    Writing into preallocated buffers avoids allocating (and page-faulting) fresh arrays every step.
    With ``stretch`` != 1 the vertical edge neighbours weigh ``stretch`` and the horizontal ones
    ``2 - stretch`` times their usual weight; the weights still sum to 1, so ``centre`` is unchanged.
    """
    src.wrap()
    f, w, n = src.flat, src.width, out.size
    np.add(f[: n + 2], f[2 * w : 2 * w + n + 2], out=vertical)
    np.add(vertical[:-2], vertical[2:], out=out)
    out *= np.float32(LAPLACIAN_CORNER * rate)
    if stretch == 1.0:
        np.add(vertical[1:-1], f[w : w + n], out=edges)
        edges += f[w + 2 : w + 2 + n]
        edges *= np.float32(LAPLACIAN_EDGE * rate)
        out += edges
    else:
        np.multiply(vertical[1:-1], np.float32(LAPLACIAN_EDGE * rate * stretch), out=edges)
        out += edges
        np.add(f[w : w + n], f[w + 2 : w + 2 + n], out=edges)
        edges *= np.float32(LAPLACIAN_EDGE * rate * (2 - stretch))
        out += edges
    np.multiply(src.rows, np.float32(centre), out=edges)
    out += edges


def _simulate(shape: tuple[int, int], preset: _Preset, steps: int, rng: np.random.Generator) -> np.ndarray:
    """V concentration after ``steps`` Gray-Scott steps from random square seeds in a U = 1 field.

    Each explicit Euler step writes the new U and V into the other buffer of a pair: the decay terms
    -feed * U and -(feed + kill) * V fold into the Laplacian's centre weight.
    """
    us, vs = [_Field(shape, 1.0) for _ in range(2)], [_Field(shape, 0.0) for _ in range(2)]
    if preset.seed_area:
        count = max(1, round(shape[0] * shape[1] / preset.seed_area))
        seeds = np.zeros(shape, bool)
        seeds[rng.integers(0, shape[0], count), rng.integers(0, shape[1], count)] = True
    else:
        seeds = rng.random(shape) < SEED_COVERAGE / SEED_CELLS**2
    seeded = ndimage.binary_dilation(seeds, np.ones((SEED_CELLS, SEED_CELLS), bool))
    us[0].grid[1:-1, 1:-1][seeded] = 0.5
    # Sparse square seeds would grow four-fold symmetric figures; jittered V breaks the symmetry.
    vs[0].grid[1:-1, 1:-1][seeded] = rng.uniform(0.25, 0.75, int(seeded.sum())) if preset.seed_area else 0.5

    feed, floor = np.float32(preset.feed), np.float32(V_FLOOR)
    rate_u, rate_v = preset.diffusion * SIMS_DIFFUSION_U, preset.diffusion * SIMS_DIFFUSION_V
    centre_u = 1 - rate_u - preset.feed
    centre_v = 1 - rate_v - preset.feed - preset.kill
    n = us[0].rows.size
    vertical = np.empty(n + 2, np.float32)
    edges, uvv = np.empty(n, np.float32), np.empty(n, np.float32)
    for step in range(steps):
        (u, u_next), (v, v_next) = (us[step % 2], us[1 - step % 2]), (vs[step % 2], vs[1 - step % 2])
        np.multiply(v.rows, v.rows, out=uvv)
        uvv *= u.rows
        _diffuse(u, rate_u, centre_u, u_next.rows, vertical, edges)
        u_next.rows -= uvv
        u_next.rows += feed
        _diffuse(v, rate_v, centre_v, v_next.rows, vertical, edges, preset.stretch)
        v_next.rows += uvv
        np.maximum(v_next.rows, floor, out=v_next.rows)
    return vs[steps % 2].grid[1:-1, 1:-1].copy()


def _bridge_islands(white: np.ndarray, radius_px: float) -> None:
    """Join every black island to the black around it with a straight bridge of ``radius_px`` (in place).

    Each bridge runs from the island's pixel closest to the main black region (the one holding the
    padded frame) to that region's nearest pixel, so it only crosses white and other islands.
    """
    labels, count = ndimage.label(~white)
    if count == 1:
        return
    main = labels[0, 0]
    nearest = ndimage.distance_transform_edt(labels != main, return_distances=False, return_indices=True)
    ys, xs = np.nonzero((labels != 0) & (labels != main))
    island = labels[ys, xs]
    to_y, to_x = nearest[0, ys, xs], nearest[1, ys, xs]
    # Lexsort is stable, so each island's first pixel is its closest one, ties going to raster order.
    order = np.lexsort(((to_y - ys) ** 2 + (to_x - xs) ** 2, island))
    _, first = np.unique(island[order], return_index=True)
    for k in order[first]:
        bridge(white, (int(ys[k]), int(xs[k])), (int(to_y[k]), int(to_x[k])), radius_px)


def _round_gaps(white: np.ndarray, gaps: np.ndarray, feature_mm: float) -> np.ndarray:
    """Round the ridge ends next to the freshly cut ``gaps`` with a local opening of ``BREAK_ROUNDING``."""
    rounding = BREAK_ROUNDING * feature_mm / RASTER_MM
    near = ndimage.distance_transform_edt(~gaps) <= 2 * rounding
    return np.where(near, opening(white, rounding), white)


def _break_ridges(white: np.ndarray, feature_mm: float) -> np.ndarray:
    """Open every white loop that encloses black by cutting its ridge where it is narrowest.

    ``join_black`` picks, as a minimum spanning tree, the shortest white necks joining all black
    components and paints a ``BREAK_WIDTH`` gap across each; an opening near the gaps then rounds
    the new ridge ends, so each broken ridge ends like any other.
    """
    before = white.copy()
    join_black(white, BREAK_WIDTH * feature_mm / 2 / RASTER_MM)
    gaps = before & ~white
    return _round_gaps(white, gaps, feature_mm) if gaps.any() else white


def _cut_pinches(white: np.ndarray, feature_mm: float) -> np.ndarray:
    """Cut every pinched ridge with a ``BREAK_WIDTH`` gap, so no thin black bar ends up splitting it.

    A pinch is a stretch of white that an opening of ``PINCH_WIDTH`` removes while it touches the
    surviving (wider) white in two separate places, i.e. a narrow waist between two wider parts.
    """
    core = opening(white, PINCH_WIDTH * feature_mm / 2 / RASTER_MM)
    thin, _ = ndimage.label(white & ~core)
    grown = ndimage.grey_dilation(thin, size=(5, 5))
    centres = np.zeros_like(white)
    for label, box in enumerate(ndimage.find_objects(grown), start=1):
        if box is not None and ndimage.label((grown[box] == label) & core[box])[1] >= 2:
            ys, xs = np.nonzero(thin[box] == label)
            centres[round(ys.mean()) + box[0].start, round(xs.mean()) + box[1].start] = True
    if not centres.any():
        return white
    gaps = ndimage.distance_transform_edt(~centres) <= BREAK_WIDTH * feature_mm / 2 / RASTER_MM
    return _round_gaps(white & ~gaps, gaps & white, feature_mm)


def _white_mask(field: np.ndarray, preset: _Preset, pad_px: int, p: ReactionParams) -> np.ndarray:
    """Cleaned white mask of the thresholded field, surrounded by ``pad_px`` of black (the frame).

    Openings drop white thinner than min_gap and then black thinner than min_feature; then every
    black island left is joined to the rest, so all black is one union of wide-enough disks. A
    breaks preset joins them by breaking the enclosing ridges and cutting pinched ridges, re-opening
    after each round until a round changes nothing; only if that has not happened after
    ``BREAK_ROUNDS`` rounds do thin bridges join what is left.
    """
    threshold = (field.min() + field.max()) / 2
    white = np.pad(field > threshold if preset.white_v else field < threshold, pad_px, constant_values=False)
    gap_px, feature_px = radius_px(p.min_gap_mm), radius_px(p.min_feature_mm)
    white = ~opening(~opening(white, gap_px), feature_px)
    if preset.breaks:
        for _ in range(BREAK_ROUNDS):
            cut = _cut_pinches(_break_ridges(white.copy(), p.feature_mm), p.feature_mm)
            if np.array_equal(cut, white):
                return white
            white = ~opening(~opening(cut, gap_px), feature_px)
    _bridge_islands(white, feature_px)
    return white


def _separate(cut: list[Polygon], radius_mm: float, min_feature_mm: float) -> list[Polygon]:
    """Trim holes, larger first, so that every pair ends up >= ``min_feature_mm`` apart.

    The raster black is a union of disks wider than min_feature, yet three or more holes around a
    black junction can come closer than that across it.  A hole near larger kept holes loses
    everything within min_feature of them (usually a small sliver) and is re-opened.
    """
    shapes = [ShapelyPolygon(c) for c in cut]
    tree = shapely.STRtree(shapes)
    kept: dict[int, list[tuple[Polygon, ShapelyPolygon]]] = {}
    for i in sorted(range(len(shapes)), key=lambda i: (-shapes[i].area, i)):
        candidates = tree.query(shapes[i], predicate="dwithin", distance=min_feature_mm).tolist()
        near = [
            shape
            for j in candidates
            if j in kept
            for _, shape in kept[j]
            if shape.distance(shapes[i]) < min_feature_mm
        ]
        if not near:
            kept[i] = [(cut[i], shapes[i])]
            continue
        trimmed = shapes[i].difference(shapely.union_all(near).buffer(min_feature_mm + SEPARATION_MARGIN_MM))
        pieces = open_holes([trimmed], inset_mm=0.0, radius_mm=radius_mm, min_feature_mm=min_feature_mm)
        kept[i] = [(piece, ShapelyPolygon(piece)) for piece in pieces]
    return [hole for i in sorted(kept) for hole, _ in kept[i]]


def generate(params: ReactionParams) -> Pattern:
    """Build the reaction-diffusion pattern; raises ``ValueError`` if the minimum feature/gap rules cannot be met."""
    p = params
    _validate(p)
    preset = PRESETS[p.style]
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    nx, ny = round((x1 - x0) / RASTER_MM), round((y1 - y0) / RASTER_MM)
    cell_mm = p.feature_mm / preset.cells
    grid = (max(1, round((y1 - y0) / cell_mm)), max(1, round((x1 - x0) / cell_mm)))
    steps = p.steps or preset.steps
    v = _simulate(grid, preset, steps, np.random.default_rng(p.seed))
    # The periodic grid spans the inner rectangle exactly, so its cells are cell_mm up to rounding.
    field = ndimage.zoom(v, (ny / grid[0], nx / grid[1]), order=3, grid_mode=True, mode="grid-wrap")

    pad_px = math.ceil(radius_px(p.min_feature_mm)) + 2  # deep enough for the frame to survive the black opening
    white = _white_mask(field, preset, pad_px, p)
    x = x0 + (np.arange(nx + 2 * pad_px) - pad_px + 0.5) * RASTER_MM
    y = y0 + (np.arange(ny + 2 * pad_px) - pad_px + 0.5) * RASTER_MM

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    clipped = [region.intersection(inner) for region in regions(white, x, y)]
    radius = fillet_radius(0.0, p.min_gap_mm)
    cut = open_holes(clipped, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    holes = _separate(cut, radius, p.min_feature_mm)

    meta: dict[str, object] = {
        "style": p.style,
        "feed": preset.feed,
        "kill": preset.kill,
        "feature_mm": p.feature_mm,
        "cell_mm": round((x1 - x0) / grid[1], 4),
        "steps": steps,
        "holes": len(holes),
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "reaction", meta)
