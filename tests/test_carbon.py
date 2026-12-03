import re

import numpy as np
import pytest
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from decor_plate.carbon import CarbonParams, generate, is_horizontal
from decor_plate.render import rasterize
from decor_plate.spec import FRAME_MM, MIN_FEATURE_MM, MIN_GAP_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

EPS = 1e-9

VARIANTS = [
    CarbonParams(),
    CarbonParams(weave="twill"),
    CarbonParams(seam_mm=2.0),
    CarbonParams(weave="twill", seam_mm=1.5, tile_mm=20.0, stripes=5),
    CarbonParams(stripes=3, tile_mm=10.0),
    CarbonParams(weave="twill", width_mm=60.0, height_mm=50.0, tile_mm=20.0),
    CarbonParams(width_mm=40.0, height_mm=40.0, tile_mm=30.0),
    CarbonParams(weave="satin"),
    CarbonParams(weave="herringbone"),
    CarbonParams(weave="basket"),
    CarbonParams(weave="satin", seam_mm=1.5, tile_mm=20.0, stripes=5),
    CarbonParams(weave="herringbone", width_mm=80.0, height_mm=60.0, tile_mm=10.0, stripes=3),
    CarbonParams(weave="basket", width_mm=50.0, height_mm=70.0, tile_mm=15.0, stripes=3),
]

NEW_WEAVES = ["satin", "herringbone", "basket"]


def rects(pattern: Pattern) -> np.ndarray:
    """(N, 4) array of x0, y0, x1, y1; asserts every polygon is an axis-aligned rectangle."""
    pts = np.array(pattern.polygons, dtype=float)
    assert pts.shape[1:] == (4, 2)
    x0, y0 = pts.min(axis=1).T
    x1, y1 = pts.max(axis=1).T
    corners = np.stack([np.column_stack(c) for c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], axis=1)
    assert np.array_equal(pts, corners)
    return np.column_stack([x0, y0, x1, y1])


def covered(r: np.ndarray, pts: np.ndarray) -> np.ndarray:
    x, y = pts[:, [0]], pts[:, [1]]
    inside = (r[:, 0] - EPS <= x) & (x <= r[:, 2] + EPS) & (r[:, 1] - EPS <= y) & (y <= r[:, 3] + EPS)
    return inside.any(axis=1)


def tile_bars(r: np.ndarray, meta: dict, i: int, j: int) -> np.ndarray:
    """Rectangles lying inside tile (column i, row j); tolerance absorbs the rounding of meta tile sizes."""
    tx0, ty0 = FRAME_MM + i * meta["tile_w_mm"], FRAME_MM + j * meta["tile_h_mm"]
    tx1, ty1 = tx0 + meta["tile_w_mm"], ty0 + meta["tile_h_mm"]
    tol = 0.1
    keep = (r[:, 0] >= tx0 - tol) & (r[:, 2] <= tx1 + tol) & (r[:, 1] >= ty0 - tol) & (r[:, 3] <= ty1 + tol)
    return r[keep]


def orientation(bars: np.ndarray, meta: dict) -> str:
    assert len(bars) == meta["stripes"]
    w, h = bars[:, 2] - bars[:, 0], bars[:, 3] - bars[:, 1]
    if np.allclose(w, meta["tile_w_mm"] - meta["seam_mm"], atol=1e-3):
        return "h"
    assert np.allclose(h, meta["tile_h_mm"] - meta["seam_mm"], atol=1e-3)
    return "v"


def orient_at(pattern: Pattern, i: int, j: int) -> str:
    return orientation(tile_bars(rects(pattern), pattern.meta, i, j), pattern.meta)


@pytest.mark.parametrize("params", VARIANTS)
def test_polygons_inside_sheet_with_positive_area(params: CarbonParams) -> None:
    pattern = generate(params)
    r = rects(pattern)
    assert (pattern.width_mm, pattern.height_mm) == (params.width_mm, params.height_mm)
    assert r[:, [0, 2]].min() >= 0 and r[:, [0, 2]].max() <= params.width_mm
    assert r[:, [1, 3]].min() >= 0 and r[:, [1, 3]].max() <= params.height_mm
    assert np.all(r[:, 2] > r[:, 0]) and np.all(r[:, 3] > r[:, 1])


@pytest.mark.parametrize("params", [CarbonParams(), CarbonParams(weave="twill", seam_mm=2.0)])
def test_frame_band_fully_covered(params: CarbonParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    xs, ys = np.arange(0.0, w + EPS, 0.5), np.arange(0.0, h + EPS, 0.5)
    band = np.arange(0.0, f + EPS, 0.5)
    pts = np.concatenate(
        [
            np.stack(np.meshgrid(xs, band), -1).reshape(-1, 2),
            np.stack(np.meshgrid(xs, h - band), -1).reshape(-1, 2),
            np.stack(np.meshgrid(band, ys), -1).reshape(-1, 2),
            np.stack(np.meshgrid(w - band, ys), -1).reshape(-1, 2),
        ]
    )
    assert covered(rects(generate(params)), pts).all()


@pytest.mark.parametrize("params", VARIANTS)
def test_material_is_one_connected_region(params: CarbonParams) -> None:
    r = rects(generate(params))
    x_overlap = np.minimum(r[:, None, 2], r[None, :, 2]) - np.maximum(r[:, None, 0], r[None, :, 0])
    y_overlap = np.minimum(r[:, None, 3], r[None, :, 3]) - np.maximum(r[:, None, 1], r[None, :, 1])
    # Rectangles connect when they overlap or share an edge segment of positive length (not a mere corner).
    touch = (x_overlap >= -EPS) & (y_overlap >= -EPS) & ((x_overlap > 1e-6) | (y_overlap > 1e-6))
    n_components, _ = connected_components(coo_array(touch), directed=False)
    assert n_components == 1


@pytest.mark.parametrize("params", VARIANTS[:5])
def test_bars_and_gaps_respect_minimums_in_every_tile(params: CarbonParams) -> None:
    pattern = generate(params)
    r, m = rects(pattern), pattern.meta
    assert m["bar_mm"] >= MIN_FEATURE_MM and m["gap_mm"] >= MIN_GAP_MM
    for j in range(m["ny"]):
        for i in range(m["nx"]):
            bars = tile_bars(r, m, i, j)
            axis = 1 if orientation(bars, m) == "h" else 0
            bars = bars[np.argsort(bars[:, axis])]
            assert np.all(bars[:, axis + 2] - bars[:, axis] >= MIN_FEATURE_MM - EPS)
            assert np.all(bars[1:, axis] - bars[:-1, axis + 2] >= MIN_GAP_MM - EPS)


def test_default_tile_grid_fits_inner_area_exactly() -> None:
    m = generate(CarbonParams()).meta
    inner_w, inner_h = SHEET_WIDTH_MM - 2 * FRAME_MM, SHEET_HEIGHT_MM - 2 * FRAME_MM
    assert m["nx"] * m["tile_w_mm"] == pytest.approx(inner_w, abs=1e-2)
    assert m["ny"] * m["tile_h_mm"] == pytest.approx(inner_h, abs=1e-2)
    assert m["bar_mm"] > m["gap_mm"]


def test_outer_bars_lie_on_tile_edges() -> None:
    pattern = generate(CarbonParams())
    bars = tile_bars(rects(pattern), pattern.meta, 0, 0)
    assert orientation(bars, pattern.meta) == "h"
    assert bars[:, 1].min() == pytest.approx(FRAME_MM)
    assert bars[:, 3].max() == pytest.approx(FRAME_MM + pattern.meta["tile_h_mm"], abs=1e-3)


def test_plain_weave_alternates_like_checker() -> None:
    pattern = generate(CarbonParams())
    m = pattern.meta
    for j in range(2):
        row = [orient_at(pattern, i, j) for i in range(m["nx"])]
        assert all(a != b for a, b in zip(row, row[1:]))
    assert orient_at(pattern, 0, 0) != orient_at(pattern, 0, 1)


def test_twill_steps_diagonally_and_differs_from_plain() -> None:
    plain, twill = generate(CarbonParams()), generate(CarbonParams(weave="twill"))
    assert twill.name == "carbon-twill" and plain.name == "carbon-plain"
    row0 = [orient_at(twill, i, 0) for i in range(8)]
    row1 = [orient_at(twill, i, 1) for i in range(8)]
    assert row0 == ["h", "h", "v", "v", "h", "h", "v", "v"]
    assert row1 == row0[1:] + row0[:1]
    assert set(twill.polygons) != set(plain.polygons)


def test_seam_draws_solid_lines_between_tiles() -> None:
    params = CarbonParams(seam_mm=2.0)
    pattern = generate(params)
    m = pattern.meta
    x = FRAME_MM + m["tile_w_mm"]
    ys = np.linspace(FRAME_MM, params.height_mm - FRAME_MM, 1001)
    r = rects(pattern)
    for dx in (-0.99, 0.0, 0.99):
        assert covered(r, np.column_stack([np.full_like(ys, x + dx), ys])).all()


@pytest.mark.parametrize(
    "params",
    [
        CarbonParams(tile_mm=5.0, stripes=4),
        CarbonParams(tile_mm=12.0, stripes=4, seam_mm=3.0),
        CarbonParams(stripes=12),
    ],
)
def test_impossible_geometry_raises_with_working_suggestion(params: CarbonParams) -> None:
    with pytest.raises(ValueError, match="min_feature") as exc:
        generate(params)
    suggested = float(re.search(r"tile_mm >= ([\d.]+)", str(exc.value)).group(1))
    pattern = generate(CarbonParams(tile_mm=suggested, stripes=params.stripes, seam_mm=params.seam_mm))
    assert pattern.meta["bar_mm"] >= MIN_FEATURE_MM and pattern.meta["gap_mm"] >= MIN_GAP_MM


@pytest.mark.parametrize(
    "params",
    [
        CarbonParams(stripes=0),
        CarbonParams(tile_mm=0.0),
        CarbonParams(seam_mm=-1.0),
        CarbonParams(seam_mm=0.5),
        CarbonParams(weave="jacquard"),  # type: ignore[arg-type]
    ],
)
def test_invalid_params_raise(params: CarbonParams) -> None:
    with pytest.raises(ValueError):
        generate(params)


@pytest.mark.parametrize("weave", NEW_WEAVES)
def test_new_weave_orientation_matches_rule(weave: str) -> None:
    pattern = generate(CarbonParams(weave=weave))  # type: ignore[arg-type]
    assert pattern.name == f"carbon-{weave}" and pattern.meta["weave"] == weave
    for j in range(5):
        for i in range(10):
            assert orient_at(pattern, i, j) == ("h" if is_horizontal(weave, i, j) else "v")


def test_satin_has_one_scattered_vertical_tile_per_five() -> None:
    rows = [[is_horizontal("satin", i, j) for i in range(10)] for j in range(10)]
    assert [row[:5].count(False) for row in rows] == [1] * 10
    assert [col[:5].count(False) for col in zip(*rows)] == [1] * 10
    # Vertical tiles never touch along an edge: floats are long and the interlacing points scattered.
    for j in range(9):
        for i in range(9):
            if not rows[j][i]:
                assert rows[j][i + 1] and rows[j + 1][i]
    assert [i for i in range(10) if not rows[1][i]] == [2, 7]


def test_herringbone_diagonal_reverses_every_four_columns() -> None:
    def first_vertical_row(i: int) -> int:
        """Row where the column's pair of vertical tiles starts (vertical below a horizontal tile)."""
        return next(j for j in range(4) if not is_horizontal("herringbone", i, j) and is_horizontal("herringbone", i, j - 1))

    starts = [first_vertical_row(i) for i in range(16)]
    # Each column shifts the 2/2 twill by one row; the direction flips at columns 3 and 7 without repeating a column.
    steps = [(b - a) % 4 for a, b in zip(starts, starts[1:])]
    assert steps == [3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1]
    for j in range(8):
        assert [is_horizontal("herringbone", i, j) for i in range(4)] == [is_horizontal("twill", i, j) for i in range(4)]


def test_basket_uses_two_by_two_blocks() -> None:
    for j in range(8):
        for i in range(8):
            block = is_horizontal("basket", i - i % 2, j - j % 2)
            assert is_horizontal("basket", i, j) == block
            assert is_horizontal("basket", i + 2, j) != block and is_horizontal("basket", i, j + 2) != block


@pytest.mark.parametrize("weave", NEW_WEAVES)
def test_new_weave_passes_contest_validation(weave: str) -> None:
    params = CarbonParams(weave=weave, width_mm=80.0, height_mm=60.0)  # type: ignore[arg-type]
    report = validate(
        rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm
    )
    assert report.ok, str(report)
