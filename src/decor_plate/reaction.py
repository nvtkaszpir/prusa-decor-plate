"""Reaction-diffusion: a Gray-Scott simulation thresholded into white cut-outs.

Two chemicals U and V react (``U + 2V -> 3V``) and diffuse; U is fed in at rate ``feed`` and V
removed at rate ``feed + kill`` (https://www.4rknova.com/blog/2026/02/15/reaction-diffusion).
Each style is a (feed, kill) preset: isolated spots, fingerprint stripes or a branching coral
labyrinth.  The simulation runs on a periodic grid over the inner rectangle whose cell size
follows ``feature_mm``; the concentration field is upsampled to a fine raster, thresholded at
its mid value and cleaned up there, then vectorised.

The phase that does not percolate becomes white: V spots and stripes are cut out of a U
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
* connectivity: black islands left after the cleanup are bridged to the surrounding black on the
  raster (any still enclosed after vectorising are cut with the hole, as only exteriors are kept),
  so the holes are disjoint, simply connected and inside the inner rectangle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import shapely
from contourpy import FillType, contour_generator
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon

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

Style = Literal["spots", "stripes", "coral"]


class _Preset(NamedTuple):
    feed: float
    kill: float
    white_v: bool  # True: high-V regions are cut out; False: the low-V pockets are
    cells: float  # simulation cells across one white spot or stripe


PRESETS: dict[str, _Preset] = {
    "spots": _Preset(0.035, 0.065, True, 6.5),
    "stripes": _Preset(0.035, 0.06, True, 4.6),
    "coral": _Preset(0.0545, 0.062, False, 5.3),
}

DIFFUSION_U = 0.5
DIFFUSION_V = 0.25
"""Diffusion rates per step with the 9-point Laplacian below and time step 1: half of Karl Sims' rates,
which forms the same patterns about 1/sqrt(2) as wide in cells, so the grid needs half the cells."""

LAPLACIAN_EDGE = 0.2
LAPLACIAN_CORNER = 0.05
"""Neighbour weights of the 9-point Laplacian (the centre weight is -1)."""

SEED_COVERAGE = 0.05
"""Fraction of the grid covered by the initial V seeds."""

SEED_CELLS = 3
"""Side of each square initial V seed in cells."""

V_FLOOR = 1e-6
"""Lower bound for V: keeps the decaying background out of float32 subnormals, which are very slow."""

RASTER_MM = 0.1
"""Pixel size of the cleanup raster."""

MARGIN_MM = 0.1
"""Extra raster opening radius covering the contour smoothing and simplification."""

SMOOTH_PX = 1.0
"""Gaussian sigma applied to the cleaned mask before contouring at 0.5."""

SIMPLIFY_MM = 0.02
"""Tolerance for simplifying the contoured hole outlines."""

CLEANUP_ROUNDS = 2
"""Alternating white/black opening rounds on the raster."""

SEPARATION_MARGIN_MM = 0.01
"""Extra trim distance between holes: buffer arcs are polygons slightly inside the true circle."""


@dataclass(frozen=True)
class ReactionParams:
    style: Style = "coral"  # Gray-Scott preset: spots, fingerprint stripes or coral labyrinth
    feature_mm: float = 4.0  # approximate width of a white spot or stripe; sets the simulation cell size
    steps: int = 6000  # simulation time steps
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


def _laplacian(
    padded: np.ndarray, rate: np.float32, out: np.ndarray, vertical: np.ndarray, scratch: np.ndarray
) -> None:
    """``rate`` times the 9-point Laplacian of ``padded``'s interior into ``out``, with periodic boundaries.

    ``padded`` has a one-cell border that is refreshed here; ``vertical`` and ``scratch`` are work buffers.
    Writing into preallocated buffers avoids allocating (and page-faulting) fresh arrays every step.
    """
    padded[0, 1:-1] = padded[-2, 1:-1]
    padded[-1, 1:-1] = padded[1, 1:-1]
    padded[:, 0] = padded[:, -2]
    padded[:, -1] = padded[:, 1]
    np.add(padded[:-2], padded[2:], out=vertical)
    np.add(vertical[:, :-2], vertical[:, 2:], out=out)
    out *= np.float32(LAPLACIAN_CORNER * rate)
    np.add(vertical[:, 1:-1], padded[1:-1, :-2], out=scratch)
    scratch += padded[1:-1, 2:]
    scratch *= np.float32(LAPLACIAN_EDGE * rate)
    out += scratch
    np.multiply(padded[1:-1, 1:-1], rate, out=scratch)
    out -= scratch


def _simulate(shape: tuple[int, int], preset: _Preset, steps: int, rng: np.random.Generator) -> np.ndarray:
    """V concentration after ``steps`` Gray-Scott steps from random square seeds in a U = 1 field."""
    ny, nx = shape
    u_padded = np.ones((ny + 2, nx + 2), np.float32)
    v_padded = np.zeros((ny + 2, nx + 2), np.float32)
    u, v = u_padded[1:-1, 1:-1], v_padded[1:-1, 1:-1]
    seeds = rng.random(shape) < SEED_COVERAGE / SEED_CELLS**2
    seeded = ndimage.binary_dilation(seeds, np.ones((SEED_CELLS, SEED_CELLS), bool))
    u[seeded] = 0.5
    v[seeded] = 0.5

    feed, removal, floor = np.float32(preset.feed), np.float32(preset.feed + preset.kill), np.float32(V_FLOOR)
    rate_u, rate_v = np.float32(DIFFUSION_U), np.float32(DIFFUSION_V)
    vertical = np.empty((ny, nx + 2), np.float32)
    scratch, uvv, du, dv = (np.empty(shape, np.float32) for _ in range(4))
    for _ in range(steps):
        np.multiply(v, v, out=uvv)
        uvv *= u
        _laplacian(u_padded, rate_u, du, vertical, scratch)
        du -= uvv
        np.subtract(1, u, out=scratch)
        scratch *= feed
        du += scratch
        _laplacian(v_padded, rate_v, dv, vertical, scratch)
        dv += uvv
        np.multiply(v, removal, out=scratch)
        dv -= scratch
        v += dv
        np.maximum(v, floor, out=v)
        u += du
    return v


def _opening(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """Morphological opening with a disk via Euclidean distance transforms."""
    eroded = ndimage.distance_transform_edt(mask) > radius_px
    return ndimage.distance_transform_edt(~eroded) <= radius_px


def _radius_px(width_mm: float) -> float:
    """Raster opening radius keeping parts at least ``width_mm`` wide, plus the smoothing margin."""
    return (width_mm / 2 + MARGIN_MM) / RASTER_MM


def _bridge(white: np.ndarray, p: tuple[int, int], q: tuple[int, int], radius_px: float) -> None:
    """Paint a black capsule of ``radius_px`` around the segment from pixel ``p`` to pixel ``q`` into ``white``."""
    (py, px), (qy, qx) = p, q
    reach = math.ceil(radius_px)
    y0, x0 = max(0, min(py, qy) - reach), max(0, min(px, qx) - reach)
    yy, xx = np.ogrid[y0 : max(py, qy) + reach + 1, x0 : max(px, qx) + reach + 1]
    dy, dx = qy - py, qx - px
    t = np.clip(((yy - py) * dy + (xx - px) * dx) / (dy * dy + dx * dx), 0.0, 1.0)
    inside = (yy - py - t * dy) ** 2 + (xx - px - t * dx) ** 2 <= radius_px**2
    white[y0 : y0 + inside.shape[0], x0 : x0 + inside.shape[1]] &= ~inside


def _bridge_islands(white: np.ndarray, radius_px: float) -> None:
    """Join every black island to the black around it with a straight bridge of ``radius_px`` (in place).

    Each bridge runs from the island's pixel closest to the main black region (the one holding the
    padded frame) to that region's nearest pixel, so it only crosses white and other islands.
    """
    labels, count = ndimage.label(~white)
    if count == 1:
        return
    main = labels[0, 0]
    distance, nearest = ndimage.distance_transform_edt(labels != main, return_indices=True)
    islands = [label for label in range(1, count + 1) if label != main]
    for py, px in ndimage.minimum_position(distance, labels, islands):
        _bridge(white, (py, px), (int(nearest[0, py, px]), int(nearest[1, py, px])), radius_px)


def _white_mask(field: np.ndarray, preset: _Preset, pad_px: int, p: ReactionParams) -> np.ndarray:
    """Cleaned white mask of the thresholded field, surrounded by ``pad_px`` of black (the frame).

    Alternating openings drop white thinner than min_gap and black thinner than min_feature; then
    every black island left is bridged to the rest, so all black is one union of wide-enough disks.
    """
    threshold = (field.min() + field.max()) / 2
    white = np.pad(field > threshold if preset.white_v else field < threshold, pad_px, constant_values=False)
    gap_px, feature_px = _radius_px(p.min_gap_mm), _radius_px(p.min_feature_mm)
    for _ in range(CLEANUP_ROUNDS):
        white = _opening(white, gap_px)
        white = ~_opening(~white, feature_px)
    _bridge_islands(white, feature_px)
    return white


def _regions(white: np.ndarray, x: np.ndarray, y: np.ndarray) -> list[ShapelyPolygon]:
    """Exteriors of the white regions of ``white`` sampled at pixel centres ``x``, ``y`` (mm)."""
    z = ndimage.gaussian_filter(white.astype(np.float32), SMOOTH_PX)
    generator = contour_generator(x, y, z, fill_type=FillType.OuterOffset)
    rings, offsets = generator.filled(0.5, 2.0)
    shells = [ShapelyPolygon(points[: offset[1]]) for points, offset in zip(rings, offsets, strict=True)]
    return [shell.simplify(SIMPLIFY_MM) for shell in shells]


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
    v = _simulate(grid, preset, p.steps, np.random.default_rng(p.seed))
    # The periodic grid spans the inner rectangle exactly, so its cells are cell_mm up to rounding.
    field = ndimage.zoom(v, (ny / grid[0], nx / grid[1]), order=3, grid_mode=True, mode="grid-wrap")

    pad_px = math.ceil(_radius_px(p.min_feature_mm)) + 2  # deep enough for the frame to survive the black opening
    white = _white_mask(field, preset, pad_px, p)
    x = x0 + (np.arange(nx + 2 * pad_px) - pad_px + 0.5) * RASTER_MM
    y = y0 + (np.arange(ny + 2 * pad_px) - pad_px + 0.5) * RASTER_MM

    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    regions = [region.intersection(inner) for region in _regions(white, x, y)]
    radius = fillet_radius(0.0, p.min_gap_mm)
    cut = open_holes(regions, inset_mm=0.0, radius_mm=radius, min_feature_mm=p.min_feature_mm)
    holes = _separate(cut, radius, p.min_feature_mm)

    meta: dict[str, object] = {
        "style": p.style,
        "feed": preset.feed,
        "kill": preset.kill,
        "feature_mm": p.feature_mm,
        "cell_mm": round((x1 - x0) / grid[1], 4),
        "steps": p.steps,
        "holes": len(holes),
        "seed": p.seed,
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "reaction", meta)
