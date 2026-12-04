import numpy as np
import pytest
import shapely
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds
from decor_plate.pixel import (
    GLITCH_MAX_BAND,
    MAZE_TILE,
    PixelParams,
    black_grid,
    cell_groups,
    generate,
    maze_stroke,
)
from decor_plate.render import rasterize
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ["sprites", "mosaic", "glitch", "dither_blocks", "maze_blocks"]


def cell_points(params: PixelParams, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Points at fractional grid coordinates (cell centres at ``i + 0.5``)."""
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    n_rows, n_cols = cell_groups(params).shape
    return shapely.points(x0 + cols * (x1 - x0) / n_cols, y0 + rows * (y1 - y0) / n_rows)


def group_bboxes(groups: np.ndarray) -> list[tuple[int, slice, slice]]:
    return [(k + 1, *s) for k, s in enumerate(ndimage.find_objects(groups)) if s is not None]


@pytest.mark.parametrize("style", STYLES)
def test_style_passes_validation(style: str) -> None:
    pattern = generate(PixelParams(style=style, **SMALL))
    assert pattern.meta["style"] == style
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(PixelParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_holes_cut_the_pixels_and_keep_lines_between_groups(style: str) -> None:
    params = PixelParams(style=style, **SMALL)
    groups = cell_groups(params)
    holes = shapely.union_all([ShapelyPolygon(h) for h in generate(params).holes])
    r, c = np.mgrid[0 : groups.shape[0], 0 : groups.shape[1]]
    covered = shapely.intersects(holes, cell_points(params, r.ravel() + 0.5, c.ravel() + 0.5))
    assert np.array_equal(covered, groups.ravel() > 0)
    # The line midpoint between horizontally adjacent cut pixels is white only if they share a group.
    left, right = groups[:, :-1], groups[:, 1:]
    i, j = np.nonzero((left > 0) & (right > 0) & (left != right))
    assert not shapely.intersects(holes, cell_points(params, i + 0.5, j + 1.0)).any()
    i, j = np.nonzero((left > 0) & (left == right))
    assert shapely.intersects(holes, cell_points(params, i + 0.5, j + 1.0)).mean() > 0.9


def test_enclosed_black_is_reconnected_by_a_grid_line() -> None:
    groups = np.zeros((5, 5), dtype=np.int64)
    groups[1:4, 1:4] = 1
    groups[2, 2] = 0  # a black eye inside a ring of one group
    black = black_grid(groups)
    labels, count = ndimage.label(black)
    assert count == 1
    ring_lines = black[2:-1:2, 1::2][groups[:-1] * groups[1:] > 0].sum() + black[1::2, 2:-1:2][groups[:, :-1] * groups[:, 1:] > 0].sum()
    assert ring_lines == 1  # exactly one line of the ring kept to bridge the eye


def test_sprites_are_mirror_symmetric() -> None:
    groups = cell_groups(PixelParams(style="sprites", seed=5))
    boxes = group_bboxes(groups)
    assert len(boxes) > 20
    for k, rows, cols in boxes:
        sprite = groups[rows, cols] == k
        assert np.array_equal(sprite, sprite[:, ::-1]), k
        assert max(sprite.shape) <= 7


def test_mosaic_runs_merge_across_rows() -> None:
    groups = cell_groups(PixelParams(style="mosaic", **SMALL))
    boxes = group_bboxes(groups)
    assert any(rows.stop - rows.start > 1 for _, rows, _ in boxes)
    for k, rows, cols in boxes:
        assert ndimage.label(groups[rows, cols] == k)[1] == 1, k


def test_glitch_groups_are_disjoint_row_bands() -> None:
    groups = cell_groups(PixelParams(style="glitch", **SMALL))
    seen_rows: set[int] = set()
    for _, rows, _ in group_bboxes(groups):
        band = set(range(rows.start, rows.stop))
        assert len(band) <= GLITCH_MAX_BAND
        assert not band & seen_rows
        seen_rows |= band


def test_dither_groups_are_aligned_2x2_blocks() -> None:
    groups = cell_groups(PixelParams(style="dither_blocks", **SMALL))
    n_rows, n_cols = groups.shape
    for k, rows, cols in group_bboxes(groups):
        assert rows.start % 2 == 0 and cols.start % 2 == 0
        assert rows.stop == min(rows.start + 2, n_rows) and cols.stop == min(cols.start + 2, n_cols)
        assert (groups[rows, cols] == k).all()


def test_maze_tiles_hold_one_diagonal_staircase() -> None:
    groups = cell_groups(PixelParams(style="maze_blocks", **SMALL))
    strokes = [maze_stroke(True), maze_stroke(False)]
    n_rows, n_cols = groups.shape
    kinds = set()
    for r in range(0, n_rows - MAZE_TILE + 1, MAZE_TILE):
        for c in range(0, n_cols - MAZE_TILE + 1, MAZE_TILE):
            tile = groups[r : r + MAZE_TILE, c : c + MAZE_TILE]
            match = [k for k, s in enumerate(strokes) if np.array_equal(tile > 0, s)]
            assert len(match) == 1 and len(np.unique(tile[tile > 0])) == 1
            kinds.add(match[0])
    assert kinds == {0, 1}
    assert ndimage.label(strokes[0])[1] == 1 and strokes[0][0, 0] and strokes[0][-1, -1]


@pytest.mark.parametrize("style", STYLES)
def test_every_seed_gives_a_valid_pattern_or_raises(style: str) -> None:
    for seed in range(1, 6):
        try:
            pattern = generate(PixelParams(style=style, seed=seed, **SMALL))
        except ValueError:
            continue
        report = validate(rasterize(pattern, 200), 200, **SMALL)
        assert report.ok, f"seed {seed}: {report}"


@pytest.mark.parametrize("style", STYLES)
def test_deterministic_and_seed_dependent(style: str) -> None:
    a = generate(PixelParams(style=style, seed=3, **SMALL))
    assert a.holes == generate(PixelParams(style=style, seed=3, **SMALL)).holes
    assert a.holes != generate(PixelParams(style=style, seed=4, **SMALL)).holes


@pytest.mark.parametrize(
    "overrides",
    [
        {"line_mm": 1.2},
        {"pixel_mm": 2.5},
        {"frame_mm": 40.0},
        {"style": "sprites", "width_mm": 30.0, "height_mm": 30.0},
    ],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        generate(PixelParams(**{**SMALL, **overrides}))
