import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.automata import (
    GUN_PERIOD,
    GUN_TILE,
    LIFE_LIKE,
    SOUP_DENSITY,
    STEPS,
    TURMITES,
    WORLD_MIN_CELLS,
    AutomataParams,
    ant_table,
    brain_step,
    cut_cells,
    elementary,
    evolve,
    generate,
    golly_table,
    grid_shape,
    gun_frames,
    life_step,
    run_turmites,
)
from decor_plate.geometry import inner_bounds
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
GRID_RULES = ["life_board", "life_zoo", "life_gun"]
RULES = [
    "rule30",
    "rule90",
    "rule110",
    "life",
    "brain",
    "maze_ca",
    "langton",
    "multi_ant",
    "turmite_spiral",
    "turmite_fibonacci",
    *GRID_RULES,
]
SEEDED = ["rule110", "life", "brain", "maze_ca", "langton", "multi_ant", "turmite_spiral", "turmite_fibonacci", *GRID_RULES]
LANGTON = ant_table("RL")
# OEIS A255938: black cells on the infinite grid after Langton's ant moves n times.
A255938 = [0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 6, 7, 8, 9, 10, 9, 8, 7, 6, 7, 6, 7, 8, 9, 10, 9, 10, 11, 12, 13, 12]


def single_cell_rows(rule: int, rows: int) -> list[str]:
    start = np.zeros(2 * rows + 1, dtype=bool)
    start[rows] = True
    return ["".join("1" if v else "." for v in row) for row in elementary(rule, start, rows)]


def test_rule90_rows_are_pascal_triangle_mod_2() -> None:
    params = AutomataParams(rule="rule90", **SMALL)
    live = evolve(params)
    _, cols = grid_shape(params)
    centre = cols // 2
    for r in range(centre):
        for k in range(-centre, cols - centre):
            expected = abs(k) <= r and (r + k) % 2 == 0 and math.comb(r, (r + k) // 2) % 2 == 1
            assert live[r, centre + k] == expected, (r, k)


def test_rule30_and_rule110_from_a_single_cell() -> None:
    assert single_cell_rows(30, 4) == [
        "....1....",
        "...111...",
        "..11..1..",
        ".11.1111.",
    ]
    assert single_cell_rows(110, 4) == [
        "....1....",
        "...11....",
        "..111....",
        ".11.1....",
    ]


def test_life_block_is_still_and_blinker_oscillates() -> None:
    block = np.zeros((6, 6), dtype=bool)
    block[2:4, 2:4] = True
    assert np.array_equal(life_step(block, *LIFE_LIKE["life"]), block)
    blinker = np.zeros((5, 5), dtype=bool)
    blinker[2, 1:4] = True
    turned = life_step(blinker, *LIFE_LIKE["life"])
    assert np.array_equal(turned, blinker.T)
    assert np.array_equal(life_step(turned, *LIFE_LIKE["life"]), blinker)


def test_brain_fires_on_two_neighbours_then_rests() -> None:
    firing = np.zeros((5, 5), dtype=bool)
    firing[2, 1] = firing[2, 3] = True
    refractory = np.zeros_like(firing)
    refractory[0, 0] = True
    born, resting = brain_step(firing, refractory)
    assert np.array_equal(resting, firing)
    expected = np.zeros_like(firing)
    expected[1, 2] = expected[2, 2] = expected[3, 2] = True  # exactly two firing neighbours
    assert np.array_equal(born, expected)


@pytest.mark.parametrize("rule", RULES)
def test_holes_cut_exactly_the_cut_cells(rule: str) -> None:
    params = AutomataParams(rule=rule, **SMALL)
    pattern = generate(params)
    cut = cut_cells(params, pattern.meta["attempt"])
    assert cut.any() and not cut.all()
    holes = np.array([ShapelyPolygon(h) for h in pattern.holes])
    assert shapely.is_valid(holes).all()
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    rows, cols = cut.shape
    r, c = np.mgrid[0:rows, 0:cols]
    centres = shapely.points(x0 + (c.ravel() + 0.5) * (x1 - x0) / cols, y0 + (r.ravel() + 0.5) * (y1 - y0) / rows)
    covered = shapely.intersects(shapely.union_all(holes), centres)
    assert np.array_equal(covered, cut.ravel())
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("rule", RULES)
def test_rule_passes_validation(rule: str) -> None:
    pattern = generate(AutomataParams(rule=rule, **SMALL))
    assert pattern.meta["rule"] == rule
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("rule", RULES)
def test_every_seed_gives_a_valid_pattern_or_raises(rule: str) -> None:
    for seed in range(6):
        try:
            pattern = generate(AutomataParams(rule=rule, seed=seed, **SMALL))
        except ValueError:
            continue
        report = validate(rasterize(pattern, 200), 200, **SMALL)
        assert report.ok, f"seed {seed}: {report}"


def test_langton_ant_is_golly_turmite_120080() -> None:
    assert LANGTON == golly_table("120080") == TURMITES["langton"].table


def test_langton_ant_first_moves() -> None:
    colours, ants = run_turmites(LANGTON, np.zeros((9, 9), dtype=np.uint8), [(4, 4, 0, 0)], 4)
    expected = np.zeros((9, 9), dtype=np.uint8)
    expected[4:6, 4:6] = 1  # four right turns paint a 2x2 block and bring the ant home facing north
    assert np.array_equal(colours, expected)
    assert ants == [(4, 4, 0, 0)]
    colours, ants = run_turmites(LANGTON, colours, ants, 1)
    assert colours[4, 4] == 0 and ants == [(4, 3, 3, 0)]  # black: turn left (west), flip back to white


def test_langton_ant_black_cell_counts_match_oeis() -> None:
    colours, ants = np.zeros((64, 64), dtype=np.uint8), [(32, 32, 0, 0)]
    counts = [0]
    for _ in range(len(A255938) - 1):
        colours, ants = run_turmites(LANGTON, colours, ants, 1)
        counts.append(int(colours.sum()))
    assert counts == A255938


def test_langton_ant_builds_its_highway_after_9977_steps() -> None:
    def walk(steps: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        colours, ants = run_turmites(LANGTON, np.zeros((240, 240), dtype=np.uint8), [(120, 120, 0, 0)], steps)
        return colours, ants[0]

    for start in (9977, 11000):
        (before, (r0, c0, h0, _)), (after, (r1, c1, h1, _)) = walk(start), walk(start + 104)
        assert h1 == h0 and abs(r1 - r0) == 2 and abs(c1 - c0) == 2  # 104-step period, two cells diagonally
        assert int(after.sum()) - int(before.sum()) == 12
    (_, (_, _, h0, _)), (_, (_, _, h1, _)) = walk(9976), walk(9976 + 104)
    assert h1 != h0  # one step earlier the walk is not yet periodic


def test_multi_colour_ant_and_turmite_tables() -> None:
    assert ant_table("RLLR") == (((1, 1, 0), (2, 3, 0), (3, 3, 0), (0, 1, 0)),)
    # Wikipedia's spiral-growth turmite: state 0 on white writes 1, goes straight into state 1.
    assert golly_table("111180121010") == (((1, 0, 1), (1, 3, 0)), ((1, 1, 1), (0, 0, 0)))


@pytest.mark.parametrize("rule", ["langton", "multi_ant", "turmite_spiral", "turmite_fibonacci"])
def test_turmites_reach_every_quarter_of_the_sheet(rule: str) -> None:
    params = AutomataParams(rule=rule)
    lit = evolve(params)
    assert lit.shape == grid_shape(params)
    rows, cols = lit.shape
    half = (slice(0, rows // 2), slice(rows // 2, rows)), (slice(0, cols // 2), slice(cols // 2, cols))
    for r in half[0]:
        for c in half[1]:
            assert 0.05 < lit[r, c].mean() < 0.95, (rule, r, c)  # every quarter of the sheet is reached


def test_dead_soup_is_redrawn_from_a_derived_seed() -> None:
    pattern = generate(AutomataParams(rule="life", seed=2, **SMALL))
    assert pattern.meta["attempt"] > 0


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(AutomataParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("rule", SEEDED)
def test_seeded_rules_are_deterministic_and_seed_dependent(rule: str) -> None:
    a = generate(AutomataParams(rule=rule, seed=3, **SMALL))
    assert a.holes == generate(AutomataParams(rule=rule, seed=3, **SMALL)).holes
    assert a.holes != generate(AutomataParams(rule=rule, seed=4, **SMALL)).holes


@pytest.mark.parametrize("overrides", [{"line_mm": 1.2}, {"cell_mm": 2.5}, {"frame_mm": 40.0}])
def test_impossible_params_raise(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate(AutomataParams(**SMALL, **overrides))


# Classic Life patterns as drawn on LifeWiki ("O" live), independent of the module's own tables.
ZOO = {
    "glider": [".O.", "..O", "OOO"],
    "blinker": ["OOO"],
    "block": ["OO", "OO"],
    "beehive": [".OO.", "O..O", ".OO."],
    "loaf": [".OO.", "O..O", ".O.O", "..O."],
    "boat": ["OO.", "O.O", ".O."],
    "toad": [".OOO", "OOO."],
    "beacon": ["OO..", "OO..", "..OO", "..OO"],
    "lwss": [".O..O", "O....", "O...O", "OOOO."],
    "pulsar": [
        "..OOO...OOO..",
        ".............",
        "O....O.O....O",
        "O....O.O....O",
        "O....O.O....O",
        "..OOO...OOO..",
        ".............",
        "..OOO...OOO..",
        "O....O.O....O",
        "O....O.O....O",
        "O....O.O....O",
        ".............",
        "..OOO...OOO..",
    ],
}
GOSPER_GUN = [
    "........................O...........",
    "......................O.O...........",
    "............OO......OO............OO",
    "...........O...O....OO............OO",
    "OO........O.....O...OO..............",
    "OO........O...O.OO....O.O...........",
    "..........O.....O.......O...........",
    "...........O...O....................",
    "............OO......................",
]
B3S23 = LIFE_LIKE["life"]


def cells(rows: list[str]) -> np.ndarray:
    return np.array([[ch == "O" for ch in row] for row in rows])


def plane_phases(pattern: np.ndarray) -> list[np.ndarray]:
    """Every phase of a pattern evolved on the unbounded plane, cropped to its live cells."""
    phases = [pattern]
    while True:
        grid = life_step(np.pad(phases[-1], 2), *B3S23)
        r, c = np.nonzero(grid)
        following = grid[r.min() : r.max() + 1, c.min() : c.max() + 1]
        if any(np.array_equal(following, q) for q in phases):
            return phases
        phases.append(following)


def orientations(pattern: np.ndarray) -> list[np.ndarray]:
    turned = [np.rot90(pattern, k) for k in range(4)]
    return turned + [t[:, ::-1] for t in turned]


def isolated_matches(grid: np.ndarray, pattern: np.ndarray) -> int:
    """Places where ``pattern`` lies in ``grid`` with a ring of dead cells around its bounding box."""
    template = np.pad(pattern, 1)
    windows = np.lib.stride_tricks.sliding_window_view(grid, template.shape)
    return int((windows == template).all(axis=(2, 3)).sum())


@pytest.mark.parametrize("size", [SMALL, {}])
def test_life_board_is_the_soup_evolved_exactly_n_generations(size: dict[str, float]) -> None:
    params = AutomataParams(rule="life_board", seed=1, **size)
    pattern = generate(params)
    attempt = pattern.meta["attempt"]
    rows, cols = grid_shape(params)
    rng = np.random.default_rng(params.seed if attempt == 0 else (params.seed, attempt))
    grid = rng.random((max(rows, WORLD_MIN_CELLS), max(cols, WORLD_MIN_CELLS))) < SOUP_DENSITY["life_board"]
    for _ in range(STEPS["life_board"]):
        grid = life_step(grid, *B3S23)
    assert np.array_equal(cut_cells(params, attempt), grid[:rows, :cols])
    assert not np.array_equal(life_step(grid, *B3S23), grid)  # a frame of a running board, not settled ash


@pytest.mark.parametrize("rule", GRID_RULES)
def test_life_boards_cut_every_cell_as_its_own_hole(rule: str) -> None:
    pattern = generate(AutomataParams(rule=rule, **SMALL))
    assert pattern.meta["holes"] == pattern.meta["cut_cells"]


@pytest.fixture(scope="module")
def zoo_grid() -> np.ndarray:
    params = AutomataParams(rule="life_zoo")
    return cut_cells(params, generate(params).meta["attempt"])


@pytest.mark.parametrize("name", list(ZOO))
def test_life_zoo_shows_every_classic_pattern(zoo_grid: np.ndarray, name: str) -> None:
    variants = [v for phase in plane_phases(cells(ZOO[name])) for v in orientations(phase)]
    assert sum(isolated_matches(zoo_grid, v) for v in variants) >= 2  # the tile repeats across the sheet


def test_gun_configuration_is_a_period_30_gosper_gun_stream_and_eater() -> None:
    frames = gun_frames()
    assert np.array_equal(frames[0][:9, :36], cells(GOSPER_GUN))
    assert len({f.tobytes() for f in frames}) == GUN_PERIOD == 30
    for k, frame in enumerate(frames):
        stepped = life_step(np.pad(frame, 2), *B3S23)
        assert stepped.sum() == stepped[2:-2, 2:-2].sum()  # nothing escapes: the eater absorbs the stream
        assert np.array_equal(stepped[2:-2, 2:-2], frames[(k + 1) % GUN_PERIOD])


def test_gun_copies_on_the_lattice_never_interact() -> None:
    frames = gun_frames()
    (th, tw), (fh, fw) = GUN_TILE, frames.shape[1:]
    shape = (3 * th, 2 * tw)

    def torus(phases: np.ndarray) -> np.ndarray:
        grid = np.zeros(shape, dtype=bool)
        for i in range(3):
            for j in range(2):
                box_rows, box_cols = np.ix_((i * th + np.arange(fh)) % shape[0], (j * tw + np.arange(fw)) % shape[1])
                grid[box_rows, box_cols] |= frames[phases[i, j]]
        return grid

    phases = np.random.default_rng(0).integers(GUN_PERIOD, size=(3, 2))
    grid = torus(phases)
    for k in range(1, GUN_PERIOD + 1):
        grid = life_step(grid, *B3S23)
        assert np.array_equal(grid, torus((phases + k) % GUN_PERIOD)), k


def test_life_gun_shows_whole_guns_and_cuts_the_dead_cells() -> None:
    params = AutomataParams(rule="life_gun")
    live = evolve(params)
    assert np.array_equal(cut_cells(params), ~live)
    heads = [f[:9, :36] for f in gun_frames()]  # the gun corner of every phase, either way round
    guns = {np.ascontiguousarray(g).tobytes() for h in heads for g in (h, h[:, ::-1])}
    windows = np.lib.stride_tricks.sliding_window_view(live, (9, 36)).reshape(-1, 9, 36)
    assert sum(np.ascontiguousarray(w).tobytes() in guns for w in windows) >= 2
