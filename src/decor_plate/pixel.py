"""Pixel art: generative low-resolution images cut as rounded square pixels on a black grid.

The inner area is split into an exact-fit grid of ``pixel_mm`` cells (pitch stretched up so the
grid ends exactly at the frame). Each style assigns a *group* id to every cut cell (0 = black cell).
Black is every uncut cell plus the grid line of width ``line_mm`` between neighbouring cells; the line
between two 4-adjacent cut cells of the same group is removed, so a group's pixels merge into one hole
while different groups (and pixels that only touch diagonally) keep a black bridge between them.

Styles (references):

* ``sprites`` - a grid of random 5x5 / 7x7 left-right mirrored sprites, the "identicon" construction
  GitHub uses for default avatars: random bits for the left half plus the centre column, mirrored
  (https://github.blog/news-insights/company-news/identicons). Mirror symmetry also rules out chiral
  hooked-cross shapes.
* ``mosaic`` - a random pixel mosaic built from run-length encoded rows (alternating on/off runs of
  random length, https://en.wikipedia.org/wiki/Run-length_encoding); on-runs randomly merge with the
  on-runs they overlap in the row above into staircase clusters.
* ``glitch`` - glitch-art "displaced slices" (https://en.wikipedia.org/wiki/Glitch_art): a pixel
  image of concentric squares cut into horizontal bands that are shifted sideways, inverted or
  replaced by corrupted run-length noise; each band's pixels merge into its own slabs.
* ``dither_blocks`` - a seeded linear or radial gradient rendered with a 4x4 Bayer ordered dither
  (https://en.wikipedia.org/wiki/Ordered_dithering) on 2x2-pixel blocks.
* ``maze_blocks`` - the Commodore 64 one-liner ``10 PRINT CHR$(205.5+RND(1)); : GOTO 10``
  (Montfort et al., MIT Press 2012, https://mitpress.mit.edu/9780262018463/10-print-chr205-5rnd1-goto-10):
  every 4x4-pixel tile holds a random "\\" or "/" diagonal drawn as a 2-pixel staircase; strokes of
  neighbouring tiles keep a black bridge where they meet, so the maze walls are white dashed diagonals.

Why the contest rules hold: black lines are ``line_mm >= min_feature`` wide, white pixels are
``pitch - line_mm`` wide and opened with the fillet radius (``strokes_to_holes``). A merged group can wrap
around black (a sprite's eye, a ring of runs); every black component not reaching the frame is
reconnected by keeping the shortest chain of grid lines through the white (a breadth-first search on
the grid), which splits the enclosing hole, so the black is one region and every hole simply connected.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from scipy import ndimage
from shapely import box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import FILLET_MARGIN_MM, fillet_radius, hole_pattern, inner_bounds, inner_box, strokes_to_holes
from decor_plate.spec import (
    FRAME_MM,
    MIN_FEATURE_MM,
    MIN_GAP_MM,
    SHEET_HEIGHT_MM,
    SHEET_WIDTH_MM,
    Pattern,
)
from decor_plate.validate import COVERAGE_RANGE

Style = Literal["sprites", "mosaic", "glitch", "dither_blocks", "maze_blocks"]

COVERAGE_MARGIN = 0.01
"""Material fraction kept inside ``COVERAGE_RANGE`` to absorb rasterisation differences."""

SPRITE_SIZES = (5, 7)
"""Side lengths (pixels) of the random sprites; each sits centred in a 7-pixel slot."""

SPRITE_SLOT = max(SPRITE_SIZES) + 1
"""Slot pitch in pixels: the largest sprite plus one black pixel of spacing."""

SPRITE_FILL = 0.5
"""Probability of each free (left-half) sprite bit."""

SPRITE_MIN_FILL = 0.3
"""Smallest fraction of on-pixels a sprite is redrawn until it reaches, so no slot is (nearly) empty."""

MOSAIC_MAX_RUN = 6
"""Longest run (pixels) of a mosaic row."""

MOSAIC_ON = 0.55
"""Probability that a mosaic run is cut."""

MOSAIC_MERGE = 0.35
"""Probability that an on-run merges with an overlapping on-run of the row above."""

GLITCH_RING = 5
"""Ring width (pixels) of the concentric-squares image the glitch bands displace."""

GLITCH_MAX_BAND = 5
"""Tallest glitch band (pixels)."""

GLITCH_KINDS = ("still", "shift", "invert", "noise")
GLITCH_WEIGHTS = (0.3, 0.45, 0.1, 0.15)
"""What a band does to the image: nothing, shift sideways, invert, or replace by run-length noise."""

GLITCH_MAX_SHIFT = 3 * GLITCH_RING
"""Largest sideways displacement (pixels) of a shifted band."""

DITHER_BLOCK = 2
"""Side (pixels) of one dither block."""

BAYER_4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
"""The 4x4 Bayer index matrix of ordered dithering."""

MAZE_TILE = 4
"""Side (pixels) of one ``10 PRINT`` tile."""


@dataclass(frozen=True)
class PixelParams:
    style: Style = "sprites"  # sprites (identicons) | mosaic (run-length clusters) | glitch | dither_blocks | maze_blocks (10 PRINT)
    pixel_mm: float = 3.2  # smallest pixel pitch (stretched up so the grid fits the inner area exactly)
    line_mm: float = 1.6  # width of the black grid line between pixels of different clusters
    seed: int = 0  # random sprites, runs, bands, gradient and maze tiles
    width_mm: float = SHEET_WIDTH_MM
    height_mm: float = SHEET_HEIGHT_MM
    frame_mm: float = FRAME_MM
    min_feature_mm: float = MIN_FEATURE_MM
    min_gap_mm: float = MIN_GAP_MM


def grid_shape(p: PixelParams) -> tuple[int, int]:
    """``(rows, cols)`` of the exact-fit pixel grid."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    return max(1, int((y1 - y0) // p.pixel_mm)), max(1, int((x1 - x0) // p.pixel_mm))


def _validate(p: PixelParams) -> None:
    if p.line_mm < p.min_feature_mm:
        raise ValueError(
            f"line_mm {p.line_mm:g} is thinner than min_feature {p.min_feature_mm:g} mm; use line_mm >= {p.min_feature_mm:g}"
        )
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    rows, cols = grid_shape(p)
    pitch = min((x1 - x0) / cols, (y1 - y0) / rows)
    needed = p.line_mm + 2 * fillet_radius(0.0, p.min_gap_mm) + FILLET_MARGIN_MM
    if pitch < needed:
        raise ValueError(
            f"pixel pitch {pitch:.3g} mm leaves no hole of min_gap {p.min_gap_mm:g} mm inside the {p.line_mm:g} mm line;"
            f" use pixel_mm >= {needed:.2f}"
        )


def sprites(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Groups of a grid of mirrored identicon sprites, one group per sprite."""
    slot_rows, slot_cols = (rows + 1) // SPRITE_SLOT, (cols + 1) // SPRITE_SLOT
    if not slot_rows or not slot_cols:
        raise ValueError(
            f"a {rows} x {cols} pixel grid has no room for a {SPRITE_SLOT - 1}-pixel sprite;"
            " use a smaller pixel_mm or a larger sheet"
        )
    groups = np.zeros((rows, cols), dtype=np.int64)
    top = (rows - (slot_rows * SPRITE_SLOT - 1)) // 2
    left = (cols - (slot_cols * SPRITE_SLOT - 1)) // 2
    for k in range(slot_rows * slot_cols):
        n = int(rng.choice(SPRITE_SIZES))
        sprite = identicon(n, rng)
        r = top + (k // slot_cols) * SPRITE_SLOT + (SPRITE_SLOT - 1 - n) // 2
        c = left + (k % slot_cols) * SPRITE_SLOT + (SPRITE_SLOT - 1 - n) // 2
        groups[r : r + n, c : c + n][sprite] = k + 1
    return groups


def identicon(n: int, rng: np.random.Generator) -> np.ndarray:
    """A random ``n x n`` left-right mirrored bitmap with at least ``SPRITE_MIN_FILL`` of its pixels on."""
    while True:
        half = rng.random((n, (n + 1) // 2)) < SPRITE_FILL
        sprite = np.hstack([half, half[:, : n // 2][:, ::-1]])
        if sprite.mean() >= SPRITE_MIN_FILL:
            return sprite


def _row_runs(cols: int, rng: np.random.Generator) -> list[tuple[int, int, bool]]:
    """Random run-length encoding of one row: ``(start, stop, on)`` runs covering ``cols`` pixels."""
    runs, c = [], 0
    while c < cols:
        stop = min(cols, c + int(rng.integers(1, MOSAIC_MAX_RUN + 1)))
        runs.append((c, stop, bool(rng.random() < MOSAIC_ON)))
        c = stop
    return runs


def mosaic(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Groups of run-length rows whose on-runs randomly merge with the overlapping on-runs above."""
    run_id = np.zeros((rows, cols), dtype=np.int64)
    count = 0
    for r in range(rows):
        for start, stop, on in _row_runs(cols, rng):
            if on:
                count += 1
                run_id[r, start:stop] = count
    parent = np.arange(count + 1)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    above, below = run_id[:-1].ravel(), run_id[1:].ravel()
    touching = (above > 0) & (below > 0)
    for a, b in np.unique(np.stack([above[touching], below[touching]], axis=1), axis=0).tolist():
        if rng.random() < MOSAIC_MERGE:
            parent[find(b)] = find(a)
    roots = np.array([find(a) for a in range(count + 1)])
    return roots[run_id]


def concentric_squares(rows: int, cols: int) -> np.ndarray:
    """Cut mask of concentric square rings ``GLITCH_RING`` pixels wide around the grid centre."""
    r, c = np.mgrid[0:rows, 0:cols]
    ring = np.maximum(np.abs(2 * r - (rows - 1)), np.abs(2 * c - (cols - 1))) // (2 * GLITCH_RING)
    return ring % 2 == 1


def glitch(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Groups of horizontal bands of a concentric-squares image, displaced, inverted or corrupted; one group per band."""
    margin = GLITCH_MAX_SHIFT
    image = concentric_squares(rows, cols + 2 * margin)
    groups = np.zeros((rows, cols), dtype=np.int64)
    r, band = 0, 0
    while r < rows:
        stop = min(rows, r + int(rng.integers(1, GLITCH_MAX_BAND + 1)))
        band += 1
        kind = rng.choice(GLITCH_KINDS, p=GLITCH_WEIGHTS)
        shift = int(rng.integers(-GLITCH_MAX_SHIFT, GLITCH_MAX_SHIFT + 1)) if kind == "shift" else 0
        cut = image[r:stop, margin - shift : margin - shift + cols]
        if kind == "invert":
            cut = ~cut
        elif kind == "noise":
            cut = np.zeros_like(cut)
            for i in range(stop - r):
                for start, end, on in _row_runs(cols, rng):
                    cut[i, start:end] = on
        groups[r:stop][cut] = band
        r = stop
    return groups


def gradient(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """A seeded linear (random direction) or radial (random centre) tone in ``[0, 1]`` per grid cell."""
    r, c = np.mgrid[0:rows, 0:cols].astype(float)
    if rng.random() < 0.5:
        angle = rng.uniform(0, 2 * np.pi)
        tone = c * np.cos(angle) + r * np.sin(angle)
    else:
        cr, cc = rng.uniform(0, rows), rng.uniform(0, cols)
        tone = -np.hypot(r - cr, c - cc)
    span = np.ptp(tone)
    return (tone - tone.min()) / span if span else np.full_like(tone, 0.5)


def dither_blocks(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Groups of 2x2-pixel blocks lit by a 4x4 Bayer ordered dither of a seeded gradient, one group per block."""
    block_rows, block_cols = -(-rows // DITHER_BLOCK), -(-cols // DITHER_BLOCK)
    tone = gradient(block_rows, block_cols, rng)
    r, c = np.mgrid[0:block_rows, 0:block_cols]
    threshold = (BAYER_4[r % 4, c % 4] + 0.5) / BAYER_4.size
    ids = np.arange(1, block_rows * block_cols + 1).reshape(block_rows, block_cols) * (tone > threshold)
    return np.repeat(np.repeat(ids, DITHER_BLOCK, axis=0), DITHER_BLOCK, axis=1)[:rows, :cols]


def maze_stroke(backslash: bool) -> np.ndarray:
    """A ``MAZE_TILE``-square 2-pixel staircase diagonal: "\\" from top-left or "/" from top-right."""
    i = np.arange(MAZE_TILE)
    stroke = np.zeros((MAZE_TILE, MAZE_TILE), dtype=bool)
    stroke[i, i] = True
    stroke[i[:-1], i[:-1] + 1] = True
    return stroke if backslash else stroke[:, ::-1]


def maze_blocks(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Groups of a ``10 PRINT`` maze: one random diagonal stroke per tile (cropped at the grid edge), one group per tile."""
    tile_rows, tile_cols = -(-rows // MAZE_TILE), -(-cols // MAZE_TILE)
    strokes = (maze_stroke(True), maze_stroke(False))
    groups = np.zeros((tile_rows * MAZE_TILE, tile_cols * MAZE_TILE), dtype=np.int64)
    for k, backslash in enumerate(rng.random(tile_rows * tile_cols) < 0.5):
        r, c = (k // tile_cols) * MAZE_TILE, (k % tile_cols) * MAZE_TILE
        groups[r : r + MAZE_TILE, c : c + MAZE_TILE][strokes[int(not backslash)]] = k + 1
    return groups[:rows, :cols]


STYLES = {
    "sprites": sprites,
    "mosaic": mosaic,
    "glitch": glitch,
    "dither_blocks": dither_blocks,
    "maze_blocks": maze_blocks,
}


def cell_groups(p: PixelParams) -> np.ndarray:
    """``(rows, cols)`` group id of every pixel (0 = black)."""
    return STYLES[p.style](*grid_shape(p), np.random.default_rng(p.seed))


def black_grid(groups: np.ndarray) -> np.ndarray:
    """Black mask of the doubled ``(2 rows + 1, 2 cols + 1)`` grid: even indices are grid lines, odd are pixels.

    Position ``(2i + 1, 2j + 1)`` is pixel ``(i, j)``, ``(2i, 2j + 1)`` the horizontal line above it,
    ``(2i + 1, 2j)`` the vertical line left of it and ``(2i, 2j)`` a grid vertex. A line is white only
    between two pixels of the same group, a vertex only when all four of its lines are white. Black
    islands are then joined to the frame (see ``_connect``).
    """
    rows, cols = groups.shape
    black = np.ones((2 * rows + 1, 2 * cols + 1), dtype=bool)
    cut = groups > 0
    black[1::2, 1::2] = ~cut
    black[2:-1:2, 1::2] = ~(cut[:-1] & (groups[:-1] == groups[1:]))
    black[1::2, 2:-1:2] = ~(cut[:, :-1] & (groups[:, :-1] == groups[:, 1:]))
    lines = black[2:-1:2, 1:-2:2], black[2:-1:2, 3::2], black[1:-2:2, 2:-1:2], black[3::2, 2:-1:2]
    black[2:-1:2, 2:-1:2] = np.logical_or.reduce(lines)
    _connect(black)
    return black


def _connect(black: np.ndarray) -> None:
    """Make ``black`` one 4-connected region with its border, adding the shortest white line paths in place."""
    while True:
        labels, count = ndimage.label(black)
        if count == 1:
            return
        mainland = labels == labels[0, 0]
        island = labels == next(k for k in range(1, count + 1) if k != labels[0, 0])
        black[_shortest_path(island, mainland, black)] = True


def _shortest_path(island: np.ndarray, mainland: np.ndarray, black: np.ndarray) -> tuple[list[int], list[int]]:
    """Doubled-grid positions of a shortest path of white lines and vertices from ``island`` to ``mainland``."""
    n_rows, n_cols = black.shape
    sources = list(zip(*np.nonzero(island), strict=True))
    previous: dict[tuple[int, int], tuple[int, int] | None] = dict.fromkeys(sources)
    queue = deque(sources)
    while queue:
        a, b = queue.popleft()
        for na, nb in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
            if not (0 <= na < n_rows and 0 <= nb < n_cols) or (na, nb) in previous:
                continue
            if mainland[na, nb]:
                path: list[tuple[int, int]] = []
                step: tuple[int, int] | None = (a, b)
                while step is not None and not island[step]:
                    path.append(step)
                    step = previous[step]
                return [s[0] for s in path], [s[1] for s in path]
            if not black[na, nb] and (na % 2 == 0 or nb % 2 == 0):  # white lines and vertices only, never pixels
                previous[na, nb] = (a, b)
                queue.append((na, nb))
    raise AssertionError("the border is reachable from every position along the grid lines")


def _black_geometry(p: PixelParams, black: np.ndarray) -> shapely.Geometry:
    """Union of the black doubled-grid positions in mm, one box per horizontal run."""
    x0, y0, x1, y1 = inner_bounds(p.width_mm, p.height_mm, p.frame_mm)
    rows, cols = (black.shape[0] - 1) // 2, (black.shape[1] - 1) // 2
    half = p.line_mm / 2
    xs, ys = _edges(x0, (x1 - x0) / cols, cols, half), _edges(y0, (y1 - y0) / rows, rows, half)
    padded = np.pad(black, ((0, 0), (1, 1))).astype(np.int8)
    a, start = np.nonzero(np.diff(padded, axis=1) == 1)
    _, stop = np.nonzero(np.diff(padded, axis=1) == -1)
    return shapely.union_all(box(xs[start, 0], ys[a, 0], xs[stop - 1, 1], ys[a, 1]))


def _edges(origin: float, pitch: float, n: int, half: float) -> np.ndarray:
    """``(2n + 1, 2)`` spans of the doubled-grid positions along one axis: lines ``line_mm`` wide, pixels between."""
    k = np.arange(2 * n + 1)
    centre = origin + k // 2 * pitch
    return np.where(
        (k % 2 == 0)[:, None],
        np.stack([centre - half, centre + half], axis=1),
        np.stack([centre + half, centre + pitch - half], axis=1),
    )


def generate(params: PixelParams) -> Pattern:
    """Build the pixel-art pattern; raises ``ValueError`` if the contest rules cannot be met."""
    p = params
    _validate(p)
    groups = cell_groups(p)
    inner = inner_box(p.width_mm, p.height_mm, p.frame_mm)
    holes = strokes_to_holes(
        _black_geometry(p, black_grid(groups)),
        inner,
        radius_mm=fillet_radius(0.0, p.min_gap_mm),
        min_feature_mm=p.min_feature_mm,
    )
    material = 1 - shapely.area([ShapelyPolygon(h) for h in holes]).sum() / inner.area
    low, high = COVERAGE_RANGE[0] + COVERAGE_MARGIN, COVERAGE_RANGE[1] - COVERAGE_MARGIN
    if not low <= material <= high:
        raise ValueError(
            f"style {p.style!r} leaves {material:.1%} of the inner area as material (allowed {low:.0%}-{high:.0%});"
            " use a different seed or a larger sheet"
        )
    rows, cols = groups.shape
    meta: dict[str, object] = {
        "style": p.style,
        "pixel_mm": round(p.pixel_mm, 4),
        "line_mm": round(p.line_mm, 4),
        "seed": p.seed,
        "rows": rows,
        "cols": cols,
        "cut_pixels": int((groups > 0).sum()),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, "pixel", meta)
