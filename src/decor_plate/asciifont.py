"""ASCII font: a 5x7 dot-matrix bitmap font cut as white pixels, shared by the ``digits`` and ``letters`` families.

The glyphs of ``GLYPHS`` are original drawings of the standard Latin capital letters and Arabic
digits on a 5x7 pixel grid, in the classic terminal / dot-matrix ("ASCII") style; they are not
copied from any existing font file or library. The zero carries a diagonal slash, as on terminals,
and corners are cut diagonally, so curves read as round.

Board: the inner area is split into an exact-fit grid of pixels (``pixel_mm`` is the smallest pitch;
each axis is stretched up so whole pixels end exactly at the frame). Every glyph occupies 5x7 pixels
of a 6x8 character cell (one blank pixel of letter spacing and one of line spacing, as on a
character LCD). The cell lattice is centred on the board and repeated edge to edge, so glyphs cut by
the frame stay as partial glyphs and the characters cover the whole sheet (rule 4.4).

Layouts (a *reading line* is the sequence of glyphs the caller fills with characters):

* ``grid`` - aligned rows and columns; each row is a reading line, left to right.
* ``staggered`` - like ``grid``, but every second row is shifted by half a character cell (3 pixels).
* ``columns`` - vertical columns of glyphs with alternating seeded offsets (even columns 0-3 pixels
  down, odd columns 4-7 pixels down), like a column of falling characters; each column is a reading
  line, top to bottom.

Styles (``line`` = ``min_feature + FILLET_MARGIN_MM`` of black between neighbouring pixels, so the
white pixel is ``pitch - line`` wide):

* ``dotmatrix`` - every lit pixel is its own round white dot (an LED dot-matrix look).
* ``blocks`` - every lit pixel is its own white square with slightly rounded corners.
* ``stencil`` - 4-adjacent lit pixels of one glyph merge into continuous white strokes (the black
  line between them is removed, as in ``pixel``); pixels that touch only diagonally keep a black
  joint ``line * sqrt(2)`` wide. A counter whose white strokes close all the way round (no
  diagonal joint) gets a stencil bridge: the shortest chain of grid lines through the stroke is kept
  black (``pixel.black_grid``), so every black counter is tied to the outside like in a stencil
  font. The diagonal corner joints of this font already tie the counters of 0, 4, 6, 8, 9, A, B,
  D, O, P, Q and R to the outside.

Word safety (``safe_fill``): every *reading direction* of the layout (``directions``) is checked, not
just the reading lines: ``grid`` is read across and down, ``staggered`` across and along both
zig-zag diagonals to the half-shifted neighbours of the next row, ``columns`` down and across (to
every glyph of the next column that shares rows). Along every direction no character equals a glyph
within two places and no listed word appears, so the sheet never spells doubled-letter codes (SS, HH,
KKK, 88, 666) or the listed vulgar/hateful acronyms and number codes in any direction (rule 5.2).

Why the contest rules hold: lit pixels are ``pitch - line >= min_gap`` wide (checked), dots and
blocks are disjoint convex holes ``line >= min_feature`` apart inside the solid inner rectangle, and
stencil strokes are opened with the fillet radius (``open_holes``) after every enclosed black region
was bridged, so each hole is simply connected and the black is one region with the frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal, Protocol

import numpy as np
import shapely
from shapely import box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import (
    FILLET_MARGIN_MM,
    QUAD_SEGS,
    coords,
    fillet_radius,
    hole_pattern,
    inner_bounds,
    open_holes,
)
from decor_plate.pixel import black_grid
from decor_plate.spec import Pattern, Polygon
from decor_plate.validate import COVERAGE_RANGE

Style = Literal["dotmatrix", "blocks", "stencil"]
Layout = Literal["grid", "staggered", "columns"]

GLYPH_W, GLYPH_H = 5, 7
"""Glyph size in pixels."""

CELL_W, CELL_H = GLYPH_W + 1, GLYPH_H + 1
"""Character cell in pixels: the glyph plus one pixel of letter and line spacing."""

STAGGER = CELL_W // 2
"""Sideways shift (pixels) of every second row in the ``staggered`` layout."""

COLUMN_DROP = CELL_H // 2
"""Offset band (pixels) of the ``columns`` layout: even columns drop 0..3 pixels, odd columns 4..7."""

BLOCK_CORNER_MM = 0.3
"""Corner radius of the ``blocks`` squares."""

COVERAGE_MARGIN = 0.005
"""Material fraction kept inside ``COVERAGE_RANGE`` to absorb rasterisation differences."""

REPEAT_WINDOW = 2
"""A character may not equal any glyph within ``REPEAT_WINDOW`` places of it along any reading direction."""

FILL_STEPS = 200_000
"""Backtracking budget of ``safe_fill`` before it gives up."""

GLYPHS: dict[str, tuple[str, ...]] = {
    "0": (".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    "3": (".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": ("..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."),
    "A": ("..#..", ".#.#.", "#...#", "#...#", "#####", "#...#", "#...#"),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."),
    "D": ("###..", "#..#.", "#...#", "#...#", "#...#", "#..#.", "###.."),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "F": ("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    "G": (".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".####"),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": (".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "J": ("..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"),
    "N": ("#...#", "#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "Q": (".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#...#", "#.#.#", "#.#.#", "#.#.#", ".#.#."),
    "X": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "Z": ("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
}  # fmt: skip
"""5x7 bitmaps, top row first; ``#`` is a lit (cut) pixel."""

BITMAPS: dict[str, np.ndarray] = {
    char: np.array([[c == "#" for c in row] for row in rows], dtype=bool) for char, rows in GLYPHS.items()
}


class FontParams(Protocol):
    style: Style
    layout: Layout
    pixel_mm: float
    seed: int
    width_mm: float
    height_mm: float
    frame_mm: float
    min_feature_mm: float
    min_gap_mm: float


Origin = tuple[int, int]
"""``(row, col)`` of a glyph's top-left pixel on the board (may lie outside it for partial glyphs)."""

Draw = Callable[[np.random.Generator, list[list[Origin]], Layout], list[str]]
"""Fills the reading lines (glyph origins) with characters: ``draw(rng, lines, layout)``."""


@dataclass(frozen=True)
class Board:
    """Exact-fit pixel grid of the inner area: ``rows x cols`` pixels from ``(x0, y0)``."""

    x0: float
    y0: float
    rows: int
    cols: int
    pitch_x: float
    pitch_y: float


def line_width(min_feature_mm: float) -> float:
    """Black between neighbouring pixels."""
    return min_feature_mm + FILLET_MARGIN_MM


def min_pixel_mm(min_feature_mm: float, min_gap_mm: float) -> float:
    """Smallest pixel pitch whose white pixel survives the fillet opening next to a ``line_width`` of black."""
    return line_width(min_feature_mm) + 2 * fillet_radius(0.0, min_gap_mm) + FILLET_MARGIN_MM



def make_board(width_mm: float, height_mm: float, frame_mm: float, pixel_mm: float) -> Board:
    x0, y0, x1, y1 = inner_bounds(width_mm, height_mm, frame_mm)
    rows, cols = int((y1 - y0) // pixel_mm), int((x1 - x0) // pixel_mm)
    if rows < GLYPH_H or cols < GLYPH_W:
        fit = min((y1 - y0) / GLYPH_H, (x1 - x0) / GLYPH_W)
        raise ValueError(
            f"a {rows} x {cols} pixel board has no room for one {GLYPH_W}x{GLYPH_H} glyph;"
            f" use pixel_mm <= {math.floor(fit * 100) / 100:.2f} or a larger sheet"
        )
    return Board(x0, y0, rows, cols, (x1 - x0) / cols, (y1 - y0) / rows)


def check(p: FontParams) -> Board:
    """Validate the pixel pitch against the minimum widths and return the board."""
    needed = min_pixel_mm(p.min_feature_mm, p.min_gap_mm)
    if p.pixel_mm < needed:
        raise ValueError(
            f"pixel_mm {p.pixel_mm:g} leaves no white pixel of min_gap {p.min_gap_mm:g} mm beside"
            f" {line_width(p.min_feature_mm):.2f} mm of black; use pixel_mm >= {math.ceil(needed * 100) / 100:.2f}"
        )
    return make_board(p.width_mm, p.height_mm, p.frame_mm, p.pixel_mm)


def _positions(start: int, step: int, size: int, n: int) -> list[int]:
    """Positions ``start + k * step`` (any integer ``k``) whose span ``[pos, pos + size)`` meets ``[0, n)``."""
    first = start - (start + size - 1) // step * step
    return list(range(first, n, step))


def reading_lines(b: Board, layout: Layout, rng: np.random.Generator) -> list[list[Origin]]:
    """Glyph origins of every reading line, in reading order, covering the board edge to edge."""
    top = (b.rows + 1) % CELL_H // 2
    left = (b.cols + 1) % CELL_W // 2
    lines: list[list[Origin]] = []
    if layout == "columns":
        for j, c in enumerate(_positions(left, CELL_W, GLYPH_W, b.cols)):
            drop = (j % 2) * COLUMN_DROP + int(rng.integers(COLUMN_DROP))
            lines.append([(r, c) for r in _positions(top + drop, CELL_H, GLYPH_H, b.rows)])
        return lines
    for r in _positions(top, CELL_H, GLYPH_H, b.rows):
        shift = STAGGER * ((r - top) // CELL_H % 2) if layout == "staggered" else 0
        lines.append([(r, c) for c in _positions(left + shift, CELL_W, GLYPH_W, b.cols)])
    return lines


def stamp(b: Board, lines: Sequence[Sequence[Origin]], texts: Sequence[str]) -> np.ndarray:
    """``(rows, cols)`` glyph id of every pixel (0 = unlit); each placed glyph gets its own id."""
    groups = np.zeros((b.rows, b.cols), dtype=np.int64)
    gid = 0
    for origins, text in zip(lines, texts, strict=True):
        for (r, c), char in zip(origins, text, strict=True):
            gid += 1
            r0, c0 = max(r, 0), max(c, 0)
            r1, c1 = min(r + GLYPH_H, b.rows), min(c + GLYPH_W, b.cols)
            groups[r0:r1, c0:c1][BITMAPS[char][r0 - r : r1 - r, c0 - c : c1 - c]] = gid
    return groups


def _centres(b: Board, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, c = np.nonzero(mask)
    return b.x0 + (c + 0.5) * b.pitch_x, b.y0 + (r + 0.5) * b.pitch_y


def _edges(origin: float, pitch: float, n: int, half: float) -> np.ndarray:
    """``(2n + 1, 2)`` spans of the doubled-grid positions along one axis: lines ``2 * half`` wide, pixels between.

    Neighbouring spans share the very same float edge, so unions of adjacent boxes leave no hairline cracks
    (a crack would survive the union and be widened into a black spike by the opening).
    """
    grid = origin + np.arange(n + 1) * pitch
    spans = np.empty((2 * n + 1, 2))
    spans[0::2] = np.stack([grid - half, grid + half], axis=1)
    spans[1::2] = np.stack([grid[:-1] + half, grid[1:] - half], axis=1)
    return spans


def render(groups: np.ndarray, b: Board, style: Style, min_feature_mm: float, min_gap_mm: float) -> list[Polygon]:
    """White holes of the lit pixels of ``groups`` (glyph id per pixel, 0 = unlit) in ``style``."""
    line = line_width(min_feature_mm)
    size = min(b.pitch_x, b.pitch_y) - line
    if style == "dotmatrix":
        xs, ys = _centres(b, groups > 0)
        return [coords(g) for g in shapely.buffer(shapely.points(xs, ys), size / 2, quad_segs=QUAD_SEGS)]
    if style == "blocks":
        xs, ys = _centres(b, groups > 0)
        corner = min(BLOCK_CORNER_MM, size / 2)
        half = size / 2 - corner
        squares = shapely.buffer(box(xs - half, ys - half, xs + half, ys + half), corner, quad_segs=QUAD_SEGS)
        return [coords(g) for g in squares]
    white = ~black_grid(groups)
    xs = _edges(b.x0, b.pitch_x, b.cols, line / 2)
    ys = _edges(b.y0, b.pitch_y, b.rows, line / 2)
    padded = np.pad(white, ((0, 0), (1, 1))).astype(np.int8)
    a, start = np.nonzero(np.diff(padded, axis=1) == 1)
    _, stop = np.nonzero(np.diff(padded, axis=1) == -1)
    strokes = shapely.union_all(box(xs[start, 0], ys[a, 0], xs[stop - 1, 1], ys[a, 1]))
    return open_holes(
        shapely.get_parts(strokes),
        inset_mm=0.0,
        radius_mm=fillet_radius(0.0, min_gap_mm),
        min_feature_mm=min_feature_mm,
    )


def directions(lines: Sequence[Sequence[Origin]], layout: Layout) -> list[dict[Origin, list[Origin]]]:
    """Successors of every glyph along each reading direction of ``layout`` (read left to right, top to bottom)."""
    glyphs = {o for line in lines for o in line}
    along = {a: [b] for line in lines for a, b in pairwise(line)}
    if layout == "grid":
        steps = [(CELL_H, 0)]
    elif layout == "staggered":
        steps = [(CELL_H, -STAGGER), (CELL_H, STAGGER)]
    else:
        across = {(r, c): [(r2, c + CELL_W) for r2 in range(r - CELL_H + 1, r + CELL_H) if (r2, c + CELL_W) in glyphs]
                  for r, c in glyphs}  # fmt: skip
        return [along, across]
    return [along] + [{(r, c): [(r + dr, c + dc)] for r, c in glyphs if (r + dr, c + dc) in glyphs} for dr, dc in steps]


def _paths(step: dict[Origin, list[Origin]], start: Origin, n: int) -> list[list[Origin]]:
    """All chains of ``n`` further glyphs from ``start`` following ``step``."""
    if n == 0:
        return [[]]
    return [[nxt, *rest] for nxt in step.get(start, []) for rest in _paths(step, nxt, n - 1)]


def safe_fill(
    rng: np.random.Generator,
    lines: Sequence[Sequence[Origin]],
    layout: Layout,
    alphabet: str,
    banned: Sequence[str] = (),
) -> list[str]:
    """Random characters of ``alphabet`` for every reading line, safe along every reading direction.

    No glyph equals another within ``REPEAT_WINDOW`` places along any direction of ``directions`` and no
    ``banned`` word reads along any of them. Glyphs are filled top to bottom with seeded random choices,
    backtracking on a dead end; raises ``ValueError`` if no safe filling is found.
    """
    order = sorted({o for line in lines for o in line})
    succ = directions(lines, layout)
    pred: list[dict[Origin, list[Origin]]] = []
    for step in succ:
        back: dict[Origin, list[Origin]] = {}
        for a, nexts in step.items():
            for b in nexts:
                back.setdefault(b, []).append(a)
        pred.append(back)
    near = {
        g: {p[-1] for f, b in zip(succ, pred, strict=True) for k in range(1, REPEAT_WINDOW + 1)
            for p in _paths(f, g, k) + _paths(b, g, k)}
        for g in order
    }  # fmt: skip
    windows: dict[Origin, list[tuple[str, list[Origin]]]] = {g: [] for g in order}
    for w in banned:
        for f, b in zip(succ, pred, strict=True):
            for g in order:
                for k in range(len(w)):
                    for back in _paths(b, g, k):
                        for fwd in _paths(f, g, len(w) - 1 - k):
                            windows[g].append((w, [*back[::-1], g, *fwd]))
    chars: dict[Origin, str] = {}

    def options(g: Origin) -> list[str]:
        taken = {chars[n] for n in near[g] if n in chars}
        ok = []
        for ch in alphabet:
            if ch in taken:
                continue
            chars[g] = ch
            if not any(all(o in chars for o in span) and "".join(chars[o] for o in span) == w for w, span in windows[g]):
                ok.append(ch)
            del chars[g]
        return [ok[i] for i in rng.permutation(len(ok))]

    stack = [options(order[0])] if order else []
    for _ in range(FILL_STEPS):
        if len(stack) == len(order) and all(g in chars for g in order):
            break
        i = len(stack) - 1
        chars.pop(order[i], None)
        if not stack[i]:
            stack.pop()
            if not stack:
                break
            continue
        chars[order[i]] = stack[i].pop()
        if i + 1 < len(order):
            stack.append(options(order[i + 1]))
    if len(chars) != len(order):
        raise ValueError(f"no safe filling of {alphabet!r} in layout {layout!r}; use a different seed")
    return ["".join(chars[o] for o in line) for line in lines]


def layout_text(p: FontParams, draw: Draw) -> tuple[Board, list[list[Origin]], list[str]]:
    """The board, the glyph origins of every reading line and the characters ``draw`` puts on them."""
    b = check(p)
    rng = np.random.default_rng(p.seed)
    lines = reading_lines(b, p.layout, rng)
    return b, lines, draw(rng, lines, p.layout)


def pattern(p: FontParams, name: str, draw: Draw) -> Pattern:
    """Lay out random characters from ``draw`` in the font; raises ``ValueError`` if the rules cannot be met."""
    b, lines, texts = layout_text(p, draw)
    holes = render(stamp(b, lines, texts), b, p.style, p.min_feature_mm, p.min_gap_mm)
    inner_area = b.rows * b.pitch_y * b.cols * b.pitch_x
    material = 1 - shapely.area([ShapelyPolygon(h) for h in holes]).sum() / inner_area
    low, high = COVERAGE_RANGE[0] + COVERAGE_MARGIN, COVERAGE_RANGE[1] - COVERAGE_MARGIN
    if not low <= material <= high:
        raise ValueError(
            f"style {p.style!r} leaves {material:.1%} of the inner area as material (allowed {low:.1%}-{high:.1%});"
            " use a larger pixel_mm, style 'stencil' or a different seed"
        )
    meta: dict[str, object] = {
        "style": p.style,
        "layout": p.layout,
        "pixel_mm": round(p.pixel_mm, 4),
        "seed": p.seed,
        "rows": b.rows,
        "cols": b.cols,
        "glyphs": sum(len(t) for t in texts),
        "holes": len(holes),
    }
    return hole_pattern(p.width_mm, p.height_mm, p.frame_mm, holes, name, meta)
