import re
from itertools import product

import pytest

from decor_plate.asciifont import (
    CELL_H,
    CELL_W,
    GLYPH_H,
    GLYPH_W,
    REPEAT_WINDOW,
    STAGGER,
    layout_text,
    make_board,
    render,
    stamp,
)
from decor_plate.geometry import hole_pattern
from decor_plate.letters import BANNED, CONSONANTS, VOWEL_LAYOUTS, VOWELS, LettersParams, draw, generate
from decor_plate.render import rasterize
from decor_plate.spec import MIN_FEATURE_MM, MIN_GAP_MM
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ("dotmatrix", "blocks", "stencil")
LAYOUTS = ("grid", "staggered", "columns")
GEOMETRY_CHECKS = {"frame", "connectivity", "min_feature", "min_gap"}
PIXEL_MM = 3.2
FRAME_MM = 5.0


def check(params: LettersParams) -> None:
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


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
    check(LettersParams(style=style, layout=layout, **SMALL))


def test_default_full_sheet_is_valid() -> None:
    check(LettersParams())


@pytest.mark.parametrize(("style", "layout"), list(product(STYLES, LAYOUTS)))
def test_seed_sweep_is_valid(style: str, layout: str) -> None:
    for seed in (1, 2, 3):
        check(LettersParams(style=style, layout=layout, seed=seed, **SMALL))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_deterministic_and_seed_dependent(layout: str) -> None:
    a = generate(LettersParams(layout=layout, seed=3, **SMALL))
    assert a.holes == generate(LettersParams(layout=layout, seed=3, **SMALL)).holes
    assert a.holes != generate(LettersParams(layout=layout, seed=4, **SMALL)).holes


@pytest.mark.parametrize(("char", "style"), list(product(VOWELS + CONSONANTS, STYLES)))
def test_each_glyph_alone_is_one_material_region_with_min_widths(char: str, style: str) -> None:
    rows, cols = GLYPH_H + 2, GLYPH_W + 2
    width, height = 2 * FRAME_MM + cols * PIXEL_MM, 2 * FRAME_MM + rows * PIXEL_MM
    board = make_board(width, height, FRAME_MM, PIXEL_MM)
    holes = render(stamp(board, [[(1, 1)]], [char]), board, style, MIN_FEATURE_MM, MIN_GAP_MM)
    report = validate(
        rasterize(hole_pattern(width, height, FRAME_MM, holes, "glyph", {}), 300), 300, width_mm=width, height_mm=height
    )
    assert all(c.ok for c in report.checks if c.name in GEOMETRY_CHECKS), str(report)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_direction_shares_one_class_and_is_safe(layout: str) -> None:
    classes = set()
    for seed in range(10):
        _, lines, texts = layout_text(LettersParams(layout=layout, seed=seed), draw)
        glyphs = {o: ch for origins, text in zip(lines, texts, strict=True) for o, ch in zip(origins, text, strict=True)}
        letters = set(glyphs.values())
        assert letters <= set(VOWELS) or letters <= set(CONSONANTS), (seed, letters)
        assert_safe_in_every_direction(glyphs, layout, BANNED)
        classes.add(letters <= set(VOWELS))
    assert classes == ({True, False} if layout in VOWEL_LAYOUTS else {False})


def test_too_small_pixel_raises_with_a_working_suggestion() -> None:
    with pytest.raises(ValueError, match=r"pixel_mm >= ") as info:
        generate(LettersParams(pixel_mm=2.6, **SMALL))
    suggested = float(re.search(r"pixel_mm >= ([\d.]+)", str(info.value)).group(1))
    for style in STYLES:
        check(LettersParams(style=style, pixel_mm=suggested, **SMALL))
