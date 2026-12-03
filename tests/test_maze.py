import random

import numpy as np
import pytest
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from decor_plate.maze import MazeParams, _carve, _fit, generate
from decor_plate.spec import MIN_FEATURE_MM, MIN_GAP_MM, Pattern

EPS = 1e-9

SMALL = MazeParams(width_mm=60.0, height_mm=50.0, seed=3)


def rects(pattern: Pattern) -> np.ndarray:
    """(N, 4) array of x0, y0, x1, y1; asserts every polygon is an axis-aligned rectangle."""
    pts = np.array(pattern.polygons, dtype=float)
    assert pts.shape[1:] == (4, 2)
    x0, y0 = pts.min(axis=1).T
    x1, y1 = pts.max(axis=1).T
    corners = np.stack([np.column_stack(c) for c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], axis=1)
    assert np.array_equal(pts, corners)
    return np.column_stack([x0, y0, x1, y1])


def lattice(params: MazeParams) -> tuple[int, float, float, int, float, float]:
    f = params.frame_mm
    nx, cw, wx = _fit(params.width_mm - 2 * f, params.passage_mm, params.wall_mm)
    ny, ch, wy = _fit(params.height_mm - 2 * f, params.passage_mm, params.wall_mm)
    return nx, cw, wx, ny, ch, wy


@pytest.mark.parametrize("params", [MazeParams(), SMALL, MazeParams(passage_mm=2.0, wall_mm=1.6)])
def test_lattice_fits_inner_area_exactly(params: MazeParams) -> None:
    nx, cw, wx, ny, ch, wy = lattice(params)
    f = params.frame_mm
    assert nx * cw + (nx + 1) * wx == pytest.approx(params.width_mm - 2 * f, abs=EPS)
    assert ny * ch + (ny + 1) * wy == pytest.approx(params.height_mm - 2 * f, abs=EPS)
    m = generate(params).meta
    assert (m["nx"], m["ny"]) == (nx, ny)


def test_default_meta_respects_minimums() -> None:
    m = generate(MazeParams()).meta
    assert m["passage_mm"] >= MIN_FEATURE_MM and m["wall_mm"] >= MIN_GAP_MM
    assert m["passage_mm"] > m["wall_mm"]


@pytest.mark.parametrize(
    ("params", "match"),
    [
        (MazeParams(passage_mm=1.0), "min_feature.*passage_mm >="),
        (MazeParams(wall_mm=1.0), "min_gap.*wall_mm >="),
        (MazeParams(passage_mm=0.0), "passage_mm must be > 0"),
        (MazeParams(wall_mm=-1.0), "wall_mm must be > 0"),
        (MazeParams(width_mm=10.0), "leaves no inner area"),
    ],
)
def test_infeasible_params_raise(params: MazeParams, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(params)


def test_suggested_values_are_feasible() -> None:
    with pytest.raises(ValueError, match=r"passage_mm >= ([\d.]+)") as err:
        generate(MazeParams(passage_mm=1.0))
    suggested = float(err.value.args[0].rsplit(">= ", 1)[1])
    generate(MazeParams(passage_mm=suggested))


def test_seed_is_deterministic() -> None:
    assert generate(MazeParams(seed=7)).polygons == generate(MazeParams(seed=7)).polygons
    assert generate(MazeParams(seed=7)).polygons != generate(MazeParams(seed=8)).polygons


@pytest.mark.parametrize("params", [SMALL, MazeParams()])
def test_material_is_one_connected_region(params: MazeParams) -> None:
    r = rects(generate(params))
    rows, cols = [], []
    for start in range(0, len(r), 512):
        a = r[start : start + 512]
        x_overlap = np.minimum(a[:, None, 2], r[None, :, 2]) - np.maximum(a[:, None, 0], r[None, :, 0])
        y_overlap = np.minimum(a[:, None, 3], r[None, :, 3]) - np.maximum(a[:, None, 1], r[None, :, 1])
        # Rectangles connect when they overlap or share an edge segment of positive length (not a mere corner).
        touch = (x_overlap >= -EPS) & (y_overlap >= -EPS) & ((x_overlap > 1e-6) | (y_overlap > 1e-6))
        i, j = np.nonzero(touch)
        rows.append(i + start)
        cols.append(j)
    rows_a, cols_a = np.concatenate(rows), np.concatenate(cols)
    graph = coo_array((np.ones(len(rows_a)), (rows_a, cols_a)), shape=(len(r), len(r)))
    n_components, _ = connected_components(graph, directed=False)
    assert n_components == 1


@pytest.mark.parametrize("params", [SMALL, MazeParams()])
def test_carved_passages_form_spanning_tree(params: MazeParams) -> None:
    nx, _, _, ny, _, _ = lattice(params)
    edges = _carve(nx, ny, random.Random(params.seed))
    assert len(edges) == nx * ny - 1
    for (i, j), (a, b) in edges:
        assert abs(i - a) + abs(j - b) == 1
    index = {(i, j): i + j * nx for j in range(ny) for i in range(nx)}
    rows = [index[u] for u, _ in edges]
    cols = [index[v] for _, v in edges]
    graph = coo_array((np.ones(len(edges)), (rows, cols)), shape=(nx * ny, nx * ny))
    assert connected_components(graph, directed=False)[0] == 1
    # Frame (4) + cells + one bridge per tree edge + entrance and exit openings.
    assert len(generate(params).polygons) == 4 + nx * ny + (nx * ny - 1) + 2


@pytest.mark.parametrize("params", [SMALL, MazeParams()])
def test_wall_junction_posts_stay_white(params: MazeParams) -> None:
    nx, cw, wx, ny, ch, wy = lattice(params)
    f = params.frame_mm
    post_x = f + np.arange(nx + 1) * (cw + wx)
    post_y = f + np.arange(ny + 1) * (ch + wy)
    r = rects(generate(params))
    hits_x = (np.minimum(r[:, None, 2], post_x + wx) - np.maximum(r[:, None, 0], post_x) > 1e-6).any(axis=1)
    hits_y = (np.minimum(r[:, None, 3], post_y + wy) - np.maximum(r[:, None, 1], post_y) > 1e-6).any(axis=1)
    assert not (hits_x & hits_y).any()


def test_openings_join_maze_to_frame() -> None:
    params = SMALL
    nx, cw, wx, ny, ch, wy = lattice(params)
    f, h = params.frame_mm, params.height_mm
    r = rects(generate(params))
    assert np.allclose(r[-2], [f + wx, f, f + wx + cw, f + wy])
    assert np.allclose(r[-1], [f + wx + (nx - 1) * (cw + wx), h - f - wy, f + wx + (nx - 1) * (cw + wx) + cw, h - f])
