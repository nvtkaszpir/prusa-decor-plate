import math
import random

import numpy as np
import pytest
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from decor_plate.maze import MazeParams, _carve, _fit, _layout, _ring_counts, _spanning_tree, generate
from decor_plate.render import rasterize
from decor_plate.spec import MIN_FEATURE_MM, MIN_GAP_MM, Pattern
from decor_plate.validate import validate

EPS = 1e-9

SMALL = MazeParams(width_mm=60.0, height_mm=50.0, seed=3)

NEW_GRIDS = ["circular", "hex", "triangular"]


def small_grid(grid: str, **kwargs: float) -> MazeParams:
    return MazeParams(grid=grid, width_mm=80.0, height_mm=60.0, **kwargs)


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


@pytest.mark.parametrize("grid", NEW_GRIDS)
def test_grid_variant_passes_contest_rules(grid: str) -> None:
    report = validate(rasterize(generate(small_grid(grid)), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize("grid", NEW_GRIDS)
def test_grid_walls_form_exactly_two_regions(grid: str) -> None:
    # A perfect maze's walls form one tree with the outline; the entrance and exit split it in two.
    # A loop in the passages would enclose an extra wall piece, a missing bridge would merge walls.
    for seed in range(3):
        pattern = generate(small_grid(grid, seed=seed))
        assert len(pattern.holes) == 2
        assert pattern.meta["grid"] == grid


@pytest.mark.parametrize("grid", NEW_GRIDS)
def test_grid_carving_spans_every_cell(grid: str) -> None:
    params = small_grid(grid, seed=4)
    layout = _layout(params)
    edges = _spanning_tree(0, layout.neighbours().__getitem__, random.Random(params.seed))
    assert len(edges) == layout.cells - 1
    assert all((min(a, b), max(a, b)) in layout.walls for a, b in edges)
    rows, cols = zip(*edges, strict=True)
    graph = coo_array((np.ones(len(edges)), (rows, cols)), shape=(layout.cells, layout.cells))
    assert connected_components(graph, directed=False)[0] == 1


@pytest.mark.parametrize("grid", NEW_GRIDS)
def test_grid_maze_is_centred_inside_the_frame(grid: str) -> None:
    params = small_grid(grid)
    layout = _layout(params)
    f, d = params.frame_mm, params.wall_mm / 2
    x0, y0, x1, y1 = layout.region.bounds
    # The outer wall (half a wall beyond the outline) stays inside the frame.
    assert x0 - d >= f - EPS and y0 - d >= f - EPS
    assert x1 + d <= params.width_mm - f + EPS and y1 + d <= params.height_mm - f + EPS
    assert (x0 + x1) / 2 == pytest.approx(params.width_mm / 2, abs=1e-6)
    assert (y0 + y1) / 2 == pytest.approx(params.height_mm / 2, abs=1e-6)
    entrance, exit_ = layout.openings
    assert entrance.bounds[1] <= f and exit_.bounds[3] >= params.height_mm - f


def test_hex_cells_have_six_neighbours_inside() -> None:
    layout = _layout(small_grid("hex"))
    cols, rows = layout.meta["cols"], layout.meta["rows"]
    assert isinstance(cols, int) and isinstance(rows, int)
    # Staggered columns: rows - 1 links within each column, 2 * rows - 1 between neighbouring columns.
    assert len(layout.walls) == cols * (rows - 1) + (cols - 1) * (2 * rows - 1)
    degrees = [len(n) for n in layout.neighbours()]
    assert max(degrees) == 6 and min(degrees) >= 2


def test_triangles_link_only_opposite_orientations() -> None:
    layout = _layout(small_grid("triangular"))
    per_row, rows = layout.meta["per_row"], layout.meta["rows"]
    assert isinstance(per_row, int) and isinstance(rows, int)
    up = [(i + j) % 2 == 0 for j in range(rows) for i in range(per_row)]
    assert all(up[a] != up[b] for a, b in layout.walls)
    below = sum(up[j * per_row + i] for j in range(rows - 1) for i in range(per_row))
    assert len(layout.walls) == rows * (per_row - 1) + below
    assert max(len(n) for n in layout.neighbours()) == 3


def test_theta_rings_double_only_while_cells_stay_wide() -> None:
    pitch = 5.0
    counts = _ring_counts(22, pitch, pitch)
    assert counts[0] == 6
    for k in range(1, len(counts)):
        inner = pitch + k * pitch
        assert counts[k] in (counts[k - 1], 2 * counts[k - 1])
        assert 2 * math.pi * inner / counts[k] >= pitch
        # Doubling is skipped only when the halved cells would be narrower than the pitch.
        assert (counts[k] == 2 * counts[k - 1]) == (math.pi * inner / counts[k - 1] >= pitch)
    assert counts[-1] > 6


def test_theta_rings_link_inward_exactly_once() -> None:
    layout = _layout(small_grid("circular"))
    neighbours = layout.neighbours()
    assert len(neighbours[0]) == 6  # the central disc opens to every cell of the first ring
    rings = layout.meta["rings"]
    assert isinstance(rings, int)
    counts = _ring_counts(rings, 5.0, 5.0)
    first = 1
    for k, n in enumerate(counts):
        lower = first - (counts[k - 1] if k else 1)
        for node in range(first, first + n):
            inward = [m for m in neighbours[node] if m < first]
            assert len(inward) == 1 and lower <= inward[0] < first
        first += n
    assert first == layout.cells


@pytest.mark.parametrize(
    ("params", "match"),
    [
        (small_grid("hex", wall_mm=1.6), r"min_gap.*wall_mm >= 1\.8"),
        (small_grid("triangular", passage_mm=1.0), r"min_feature.*passage_mm >= 1\.5"),
        (small_grid("circular", wall_mm=1.0), r"min_gap.*wall_mm >= 1\.5"),
        (MazeParams(grid="circular", width_mm=25.0, height_mm=25.0), "fewer than two"),
    ],
)
def test_grid_infeasible_params_raise(params: MazeParams, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(params)
