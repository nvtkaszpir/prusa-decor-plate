import re
from itertools import product

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.asciifont import (
    CELL_H,
    CELL_W,
    COLUMN_DROP,
    GLYPH_H,
    GLYPH_W,
    REPEAT_WINDOW,
    STAGGER,
    layout_text,
    make_board,
    render,
    stamp,
)
from decor_plate.digits import BANNED, DIGITS, DigitsParams, draw, generate
from decor_plate.geometry import hole_pattern
from decor_plate.render import rasterize
from decor_plate.spec import MIN_FEATURE_MM, MIN_GAP_MM
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ("dotmatrix", "blocks", "stencil")
LAYOUTS = ("grid", "staggered", "columns")
GEOMETRY_CHECKS = {"frame", "connectivity", "min_feature", "min_gap"}


def check(params: DigitsParams) -> None:
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


PIXEL_MM = 3.2
FRAME_MM = 5.0


def sheet(rows: int, cols: int) -> tuple[float, float]:
    return 2 * FRAME_MM + cols * PIXEL_MM, 2 * FRAME_MM + rows * PIXEL_MM


def alone(groups: np.ndarray, style: str) -> list:
    """Cut ``groups`` (glyph ids on a small board) alone, check the geometry rules and return the holes."""
    width, height = sheet(*groups.shape)
    board = make_board(width, height, FRAME_MM, PIXEL_MM)
    holes = render(groups, board, style, MIN_FEATURE_MM, MIN_GAP_MM)
    pattern = hole_pattern(width, height, FRAME_MM, holes, "glyph", {})
    report = validate(rasterize(pattern, 300), 300, width_mm=width, height_mm=height)
    assert all(c.ok for c in report.checks if c.name in GEOMETRY_CHECKS), str(report)
    return holes


def successors(glyphs: dict, layout: str) -> list[dict]:
    """Next glyph(s) of every glyph along each reading direction, from the geometry alone."""
    steps = {"grid": [(0, CELL_W), (CELL_H, 0)], "staggered": [(0, CELL_W), (CELL_H, -STAGGER), (CELL_H, STAGGER)]}
    if layout == "columns":
        across = range(-CELL_H + 1, CELL_H)
        return [
            {(r, c): [(r + CELL_H, c)] for r, c in glyphs},
            {(r, c): [(r + dr, c + CELL_W) for dr in across] for r, c in glyphs},
        ]
    return [{(r, c): [(r + dr, c + dc)] for r, c in glyphs} for dr, dc in steps[layout]]


def assert_safe_in_every_direction(glyphs: dict, layout: str, banned: tuple[str, ...]) -> None:
    """No glyph equals one within ``REPEAT_WINDOW`` places and no banned word reads, in any direction."""
    longest = max(REPEAT_WINDOW + 1, *map(len, banned))
    for step in successors(glyphs, layout):
        chains = [[g] for g in glyphs]
        for _ in range(longest - 1):
            chains = [[*ch, n] for ch in chains for n in step[ch[-1]] if n in glyphs]
            for ch in chains:
                text = "".join(glyphs[g] for g in ch)
                if len(ch) <= REPEAT_WINDOW + 1:
                    assert text[0] not in text[1:], (layout, text)
                assert not any(text.endswith(w) for w in banned), (layout, text)


@pytest.mark.parametrize(("style", "layout"), list(product(STYLES, LAYOUTS)))
def test_small_sheet_is_valid(style: str, layout: str) -> None:
    check(DigitsParams(style=style, layout=layout, **SMALL))


def test_default_full_sheet_is_valid() -> None:
    check(DigitsParams())


@pytest.mark.parametrize(("style", "layout"), list(product(STYLES, LAYOUTS)))
def test_seed_sweep_is_valid(style: str, layout: str) -> None:
    for seed in (1, 2, 3):
        check(DigitsParams(style=style, layout=layout, seed=seed, **SMALL))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_deterministic_and_seed_dependent(layout: str) -> None:
    a = generate(DigitsParams(layout=layout, seed=3, **SMALL))
    assert a.holes == generate(DigitsParams(layout=layout, seed=3, **SMALL)).holes
    assert a.holes != generate(DigitsParams(layout=layout, seed=4, **SMALL)).holes


@pytest.mark.parametrize(("char", "style"), list(product(DIGITS, STYLES)))
def test_each_glyph_alone_is_one_material_region_with_min_widths(char: str, style: str) -> None:
    board = make_board(*sheet(GLYPH_H + 2, GLYPH_W + 2), FRAME_MM, PIXEL_MM)
    alone(stamp(board, [[(1, 1)]], [char]), style)


def test_closed_ring_gets_a_stencil_bridge() -> None:
    groups = np.zeros((7, 7), dtype=np.int64)
    groups[1:6, 1:6] = 1
    groups[2:5, 2:5] = 0  # a 4-connected square ring around a black counter
    holes = alone(groups, "stencil")
    lo, hi = FRAME_MM + 2 * PIXEL_MM, FRAME_MM + 5 * PIXEL_MM
    counter = shapely.box(lo, lo, hi, hi).buffer(-0.5)
    assert not any(ShapelyPolygon(h).intersects(counter) for h in holes)  # the counter stays black
    assert len(holes) == 1 and ShapelyPolygon(holes[0]).area > 10 * PIXEL_MM  # the ring stays one cut stroke


@pytest.mark.parametrize("style", STYLES)
def test_holes_draw_the_lit_pixels(style: str) -> None:
    params = DigitsParams(style=style, **SMALL)
    board, lines, texts = layout_text(params, draw)
    groups = stamp(board, lines, texts)
    holes = shapely.union_all([ShapelyPolygon(h) for h in generate(params).holes])
    r, c = np.mgrid[0 : board.rows, 0 : board.cols]
    centres = shapely.points(board.x0 + (c.ravel() + 0.5) * board.pitch_x, board.y0 + (r.ravel() + 0.5) * board.pitch_y)
    assert np.array_equal(shapely.intersects(holes, centres), groups.ravel() > 0)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_glyphs_cover_the_board_edge_to_edge(layout: str) -> None:
    board, lines, _ = layout_text(DigitsParams(layout=layout), draw)
    origins = np.array([o for line in lines for o in line])
    assert origins[:, 0].min() <= 0 and origins[:, 0].max() + GLYPH_H >= board.rows
    assert origins[:, 1].min() <= 0 and origins[:, 1].max() + GLYPH_W >= board.cols
    assert len({tuple(o) for o in origins}) == len(origins)


def test_staggered_rows_shift_by_half_a_cell() -> None:
    _, lines, _ = layout_text(DigitsParams(layout="staggered"), draw)
    for upper, lower in zip(lines, lines[1:], strict=False):
        assert lower[0][0] - upper[0][0] == CELL_H
        assert (lower[0][1] - upper[0][1]) % CELL_W == STAGGER


def test_columns_are_read_downwards_with_alternating_drops() -> None:
    board, lines, _ = layout_text(DigitsParams(layout="columns", seed=7), draw)
    drops = [line[0][0] % CELL_H for line in lines]
    for line in lines:
        assert len({c for _, c in line}) == 1
        assert all(b[0] - a[0] == CELL_H for a, b in zip(line, line[1:], strict=False))
    for left, right in zip(lines, lines[1:], strict=False):
        assert right[0][1] - left[0][1] == CELL_W
    assert len(set(drops)) > 1
    top = (board.rows + 1) % CELL_H // 2
    for j, drop in enumerate(drops):
        assert ((drop - top) % CELL_H) // COLUMN_DROP == j % 2


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_direction_avoids_repeats_and_banned_numbers(layout: str) -> None:
    for seed in range(10):
        _, lines, texts = layout_text(DigitsParams(layout=layout, seed=seed), draw)
        glyphs = {o: ch for origins, text in zip(lines, texts, strict=True) for o, ch in zip(origins, text, strict=True)}
        assert set(glyphs.values()) <= set(DIGITS)
        assert_safe_in_every_direction(glyphs, layout, BANNED)


def test_too_small_pixel_raises_with_a_working_suggestion() -> None:
    with pytest.raises(ValueError, match=r"pixel_mm >= ") as info:
        generate(DigitsParams(pixel_mm=2.6, **SMALL))
    suggested = float(re.search(r"pixel_mm >= ([\d.]+)", str(info.value)).group(1))
    for style in STYLES:
        check(DigitsParams(style=style, pixel_mm=suggested, **SMALL))


def test_sheet_without_room_for_a_glyph_raises() -> None:
    with pytest.raises(ValueError, match="no room"):
        generate(DigitsParams(width_mm=25.0, height_mm=25.0))
