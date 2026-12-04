import math
import random

import numpy as np
import pytest
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.tatami import (
    LAYOUTS,
    TatamiParams,
    Tile,
    band_partner,
    bidimer_partner,
    bond_partner,
    course_tiles,
    fit,
    generate,
    layout_tiles,
    min_unit_mm,
    model_tiles,
)
from decor_plate.validate import validate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
UNIT_GRID_LAYOUTS = ["running_bond", "auspicious_random", "herringbone_tatami"]
SEEDS = range(12)


def owners(tiles: list[Tile], width: int, height: int) -> np.ndarray:
    """Tile index per half-unit cell; asserts the tiles stay inside and never overlap."""
    grid = np.full((height, width), -1)
    for i, (x0, y0, x1, y1) in enumerate(tiles):
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height, (x0, y0, x1, y1)
        assert (grid[y0:y1, x0:x1] == -1).all(), f"tile {(x0, y0, x1, y1)} overlaps another"
        grid[y0:y1, x0:x1] = i
    return grid


def four_corner_points(grid: np.ndarray) -> np.ndarray:
    """Inner grid points where the four surrounding cells belong to four different tiles."""
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    return np.argwhere((a != b) & (a != c) & (a != d) & (b != c) & (b != d) & (c != d))


def size(tile: Tile) -> tuple[int, int]:
    return tile[2] - tile[0], tile[3] - tile[1]


def on_border(tile: Tile, width: int, height: int) -> bool:
    return tile[0] == 0 or tile[1] == 0 or tile[2] == width or tile[3] == height


def vortices(tiles: list[Tile]) -> list[Tile]:
    """Half mats with four mats wheeling around them (clockwise or counter-clockwise)."""
    present = set(tiles)
    found = []
    for x0, y0, x1, y1 in tiles:
        if (x1 - x0, y1 - y0) != (2, 2):
            continue
        clockwise = {(x0 - 2, y0 - 2, x1, y0), (x1, y0 - 2, x1 + 2, y1), (x0, y1, x1 + 2, y1 + 2), (x0 - 2, y0, x0, y1 + 2)}
        counter = {(x0, y0 - 2, x1 + 2, y0), (x1, y0, x1 + 2, y1 + 2), (x0 - 2, y1, x1, y1 + 2), (x0 - 2, y0 - 2, x0, y1)}
        if clockwise <= present or counter <= present:
            found.append((x0, y0, x1, y1))
    return found


def bidimers(tiles: list[Tile]) -> int:
    """Pairs of mats lying side by side along their whole long edge."""
    mats = {t for t in tiles if sorted(size(t)) == [2, 4]}
    return sum(
        ((x0, y1, x1, y1 + 2) in mats) if x1 - x0 == 4 else ((x1, y0, x1 + 2, y1) in mats) for x0, y0, x1, y1 in mats
    )


def tiles_of(layout: str, seed: int = 0, **sheet: float) -> tuple[list[Tile], int, int]:
    params = TatamiParams(layout=layout, seed=seed, **sheet)
    nx, ny = fit(params)
    return layout_tiles(params)[0], 2 * nx, 2 * ny


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_tiles_cover_the_grid_exactly(layout: str, seed: int) -> None:
    tiles, width, height = tiles_of(layout, seed)
    assert (owners(tiles, width, height) >= 0).all()


@pytest.mark.parametrize("sheet", [{}, SMALL])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_no_four_mats_meet_at_a_point(layout: str, seed: int, sheet: dict[str, float]) -> None:
    tiles, width, height = tiles_of(layout, seed, **sheet)
    assert four_corner_points(owners(tiles, width, height)).size == 0


def test_four_corner_check_rejects_the_inauspicious_grid() -> None:
    stacked = [(x, y, x + 4, y + 2) for y in range(0, 8, 2) for x in range(0, 8, 4)]
    assert len(four_corner_points(owners(stacked, 8, 8))) == 3


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_no_vortex_pinwheels(layout: str, seed: int) -> None:
    assert vortices(tiles_of(layout, seed)[0]) == []


def test_vortex_detector_finds_the_four_and_a_half_mat_room() -> None:
    room = [(2, 2, 4, 4), (0, 0, 4, 2), (4, 0, 6, 4), (2, 4, 6, 6), (0, 2, 2, 6)]
    assert four_corner_points(owners(room, 6, 6)).size == 0
    assert vortices(room) == [(2, 2, 4, 4)]
    mirrored = [(6 - x1, y0, 6 - x0, y1) for x0, y0, x1, y1 in room]
    assert vortices(mirrored) == [(2, 2, 4, 4)]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("layout", UNIT_GRID_LAYOUTS)
def test_unit_grid_layouts_have_half_mats_only_on_the_border(layout: str, seed: int) -> None:
    """Without vortices a tatami tiling of a rectangle has no interior monomer (Erickson et al.)."""
    tiles, width, height = tiles_of(layout, seed)
    assert all(v % 2 == 0 for tile in tiles for v in tile)
    assert all(size(t) in {(4, 2), (2, 4), (2, 2)} for t in tiles)
    assert all(on_border(t, width, height) for t in tiles if size(t) == (2, 2))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_inner_pieces_are_mats_or_half_mats(layout: str) -> None:
    for seed in SEEDS:
        tiles, width, height = tiles_of(layout, seed)
        sizes = {size(t) for t in tiles if not on_border(t, width, height)}
        assert sizes <= {(4, 2), (2, 4), (2, 2)}
        assert all(1 <= min(size(t)) and max(size(t)) <= 4 for t in tiles)


def test_running_bond_rows_alternate_by_half_a_mat() -> None:
    tiles, width, height = tiles_of("running_bond")
    assert all(size(t)[1] == 2 for t in tiles)
    seams = [{t[0] for t in tiles if t[1] == y and t[0] > 0} for y in range(0, height, 2)]
    assert all(seams) and all(len({x % 4 for x in row}) == 1 for row in seams)
    assert all(a.isdisjoint(b) for a, b in zip(seams, seams[1:]))


@pytest.mark.parametrize("seed", range(4))
def test_herringbone_packs_rays_into_two_unit_bands(seed: int) -> None:
    tiles, width, height = tiles_of("herringbone_tatami", seed)
    horizontal = np.array([size(t)[0] > size(t)[1] for t in tiles])[owners(tiles, width, height)]
    units = horizontal[2:-2:2, 2:-2:2]  # one cell per unit, border half mats left out
    along_anti = bool((units[1:, :-1] == units[:-1, 1:]).all())
    along_main = bool((units[1:, 1:] == units[:-1, :-1]).all())
    assert along_anti != along_main
    assert (units[:, 2:] != units[:, :-2]).all()  # orientation flips every two diagonals
    assert bidimers(tiles) == 0


def test_auspicious_random_mixes_bidimer_and_band_diagrams() -> None:
    structures = set()
    for seed in SEEDS:
        tiles, structure = layout_tiles(TatamiParams(seed=seed))
        structures.add(structure)
        assert bidimers(tiles) == (1 if structure == "bidimer" else 0)
    assert structures == {"bidimer", "bands"}


def test_bidimer_rays_split_four_bond_regions() -> None:
    seed = next(s for s in SEEDS if layout_tiles(TatamiParams(seed=s))[1] == "bidimer")
    tiles, width, height = tiles_of("auspicious_random", seed)
    kinds = np.array([np.sign(size(t)[0] - size(t)[1]) for t in tiles])[owners(tiles, width, height)][::2, ::2]
    # each row or column crosses at most the two rays between vertical bond (west, east) and horizontal bond
    changes = []
    for line in (*kinds, *kinds.T):
        mats = line[line != 0]
        changes.append(np.count_nonzero(mats[1:] != mats[:-1]))
    assert max(changes) == 2


@pytest.mark.parametrize("seed", SEEDS)
def test_vertical_strips_alternate_bond_orientation(seed: int) -> None:
    tiles, width, _ = tiles_of("vertical_strips", seed)
    columns: list[set[bool]] = [set() for _ in range(width)]
    for t in tiles:
        if sorted(size(t)) == [2, 4]:
            for x in range(t[0], t[2]):
                columns[x].add(size(t)[0] == 4)
    assert all(len(c) == 1 for c in columns)
    orientation = [c.pop() for c in columns]
    borders = [0, *(x for x in range(1, width) if orientation[x] != orientation[x - 1]), width]
    assert len(borders) >= 3
    assert all(b % 2 == 0 and b - a >= 4 for a, b in zip(borders, borders[1:]))


@pytest.mark.parametrize("seed", SEEDS)
def test_mixed_halfmats_spreads_half_mats_inside(seed: int) -> None:
    tiles, width, height = tiles_of("mixed_halfmats", seed)
    inner_halves = [t for t in tiles if size(t) == (2, 2) and not on_border(t, width, height)]
    assert len(inner_halves) >= 5
    assert any(t[0] % 2 for t in tiles) and any(t[0] % 2 == 0 and t[0] > 0 for t in tiles)


@pytest.mark.parametrize("rows", [2, 3])
@pytest.mark.parametrize("columns", [1, 2, 5, 18])
def test_course_tilings_are_tatami_with_half_mats_on_their_edges(rows: int, columns: int) -> None:
    for seed in range(8):
        tiles = course_tiles(rows, columns, random.Random(seed))
        grid = owners(tiles, columns, rows)
        assert (grid >= 0).all()
        assert four_corner_points(grid).size == 0
        assert all(size(t) in {(1, 1), (2, 1), (1, 2)} for t in tiles)
        assert all(t[1] in (0, rows - 1) for t in tiles if size(t) == (1, 1))


def test_band_model_is_tatami_for_any_band_sequence() -> None:
    rng = random.Random(7)
    labels = [rng.random() < 0.5 for _ in range(80)]
    for partner in (band_partner(lambda k: labels[k + 40]), bidimer_partner, bond_partner):
        tiles = model_tiles(30, 30, partner, (1, 0, 0, 1), (15, 15))
        assert four_corner_points(owners(tiles, 60, 60)).size == 0


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layout_passes_validation(layout: str) -> None:
    pattern = generate(TatamiParams(layout=layout, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_smallest_mats_pass_validation(layout: str) -> None:
    low = min_unit_mm(TatamiParams(layout=layout))
    params = TatamiParams(layout=layout, mat_mm=math.ceil(low * 1.1 * 10) / 10, seed=3, **SMALL)
    pattern = generate(params)
    assert len(pattern.holes) == len(layout_tiles(params)[0])
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("seed", range(1, 9))
def test_seed_sweep_passes_validation(seed: int) -> None:
    layout = LAYOUTS[seed % len(LAYOUTS)]
    pattern = generate(TatamiParams(layout=layout, seed=seed, mat_mm=9.0, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_tile_becomes_one_plain_rectangular_hole(layout: str) -> None:
    params = TatamiParams(layout=layout)
    holes = [ShapelyPolygon(h) for h in generate(params).holes]
    assert len(holes) == len(layout_tiles(params)[0])
    assert all(h.is_valid for h in holes)
    # convex, i.e. a rounded rectangle and never an armed figure
    assert all(h.convex_hull.area - h.area < 1e-3 for h in holes)


def test_seed_is_deterministic_and_changes_layout() -> None:
    first = generate(TatamiParams(seed=5, **SMALL)).holes
    assert generate(TatamiParams(seed=5, **SMALL)).holes == first
    for layout in ["auspicious_random", "vertical_strips", "mixed_halfmats", "herringbone_tatami"]:
        assert len({generate(TatamiParams(layout=layout, seed=s, **SMALL)).holes for s in range(6)}) >= 3


def test_default_pattern_passes_validation() -> None:
    pattern = generate(TatamiParams())
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    "overrides",
    [
        {"seam_mm": 1.0},
        {"mat_mm": 20.0},
        {"mat_mm": 0.0},
        {"mat_mm": 3.0},
        {"mat_mm": 5.0, "layout": "vertical_strips"},
        {"mat_mm": 6.0, "layout": "mixed_halfmats"},
        {"seam_mm": 12.0},
        {"layout": "fushugi_grid"},
    ],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        generate(TatamiParams(**SMALL, **overrides))


def test_too_little_material_raises() -> None:
    with pytest.raises(ValueError, match="material fraction"):
        generate(TatamiParams(mat_mm=60.0))


def test_suggested_mat_size_works() -> None:
    params = TatamiParams(layout="mixed_halfmats", mat_mm=5.0, **SMALL)
    with pytest.raises(ValueError, match=r"use mat_mm >= ([\d.]+)") as error:
        generate(params)
    suggested = float(error.value.args[0].rsplit(" ", 1)[1])
    assert generate(TatamiParams(layout="mixed_halfmats", mat_mm=suggested, **SMALL)).holes


def test_meta_reports_effective_params() -> None:
    pattern = generate(TatamiParams(layout="vertical_strips", seed=2, **SMALL))
    assert pattern.name == "tatami"
    meta = pattern.meta
    assert meta["layout"] == "vertical_strips"
    assert str(meta["structure"]).startswith("strips ")
    assert (meta["mat_mm"], meta["seam_mm"], meta["seed"]) == (14.0, 1.8, 2)
    assert (meta["unit_x_mm"], meta["unit_y_mm"]) == (14.0, 12.5)
    assert meta["mats"] + meta["half_mats"] + meta["cut_mats"] == meta["holes"] == len(pattern.holes)
