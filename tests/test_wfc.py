from functools import cache

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.validate import validate
from decor_plate.wfc import STEPS, TILESETS, Solution, Tile, WfcParams, blemish, build_tiles, generate, solve

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}


@cache
def cached(params: WfcParams) -> Pattern:
    return generate(params)


@cache
def solved(params: WfcParams) -> Solution:
    return solve(params)


def holes(params: WfcParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in cached(params).holes])


def tile_index(tiles: tuple[Tile, ...], name: str, sides: set[int]) -> int:
    """Index of the first tile called ``name`` whose ports lie exactly on ``sides``."""
    return next(k for k, t in enumerate(tiles) if t.name == name and {s for p in t.ports for s, *_ in p} == sides)


@pytest.mark.parametrize("tileset", TILESETS)
def test_tileset_validates(tileset: str) -> None:
    pattern = cached(WfcParams(tileset=tileset, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    pattern = generate(WfcParams())
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
    assert pattern.name == "wfc"
    assert pattern.meta["tileset"] == "pipes"
    assert (pattern.meta["cols"], pattern.meta["rows"]) == (20, 20)


@pytest.mark.parametrize("tileset", TILESETS)
def test_solved_grid_satisfies_every_socket_constraint(tileset: str) -> None:
    params = WfcParams(tileset=tileset, seed=5)
    solution = solved(params)
    tiles, grid = solution.tiles, solution.grid
    rows, cols = grid.shape
    for y in range(rows):
        for x in range(cols):
            here = tiles[grid[y, x]]
            if x + 1 < cols:
                assert here.sockets[0] == tiles[grid[y, x + 1]].sockets[2]
            if y + 1 < rows:
                assert here.sockets[1] == tiles[grid[y + 1, x]].sockets[3]
    if tileset == "rooms":  # closed outer wall
        assert not any(tiles[t].sockets[0] for t in grid[:, -1])
        assert not any(tiles[t].sockets[2] for t in grid[:, 0])
        assert not any(tiles[t].sockets[1] for t in grid[-1])
        assert not any(tiles[t].sockets[3] for t in grid[0])
    assert blemish(tiles, grid) is None
    assert len({tiles[t].name for t in grid.ravel()}) >= 4


@pytest.mark.parametrize("tileset", TILESETS)
def test_tile_pieces_are_simple_and_every_socket_has_a_partner(tileset: str) -> None:
    tiles, _ = build_tiles(tileset, 12.0, 1.8)
    for tile in tiles:
        for piece in tile.pieces:
            assert isinstance(piece, ShapelyPolygon) and piece.is_valid and not piece.interiors
    for d in range(4):
        theirs = {t.sockets[(d + 2) % 4] for t in tiles}
        assert {t.sockets[d] for t in tiles} <= theirs


@pytest.mark.parametrize("tileset", TILESETS)
def test_holes_are_simple_disjoint_separated_and_inside(tileset: str) -> None:
    params = WfcParams(tileset=tileset, **SMALL)
    geoms = holes(params)
    assert geoms.size >= 2
    assert shapely.is_valid(geoms).all()
    assert all(len(h.interiors) == 0 for h in geoms)
    assert shapely.covers(inner_box(params.width_mm, params.height_mm, params.frame_mm), geoms).all()
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


def test_knot_crossings_alternate_over_and_under_along_every_strand() -> None:
    solution = solved(WfcParams(tileset="knots", seed=2))
    tiles, grid = solution.tiles, solution.grid
    rows, cols = grid.shape

    def piece(y: int, x: int, side: int) -> tuple[Tile, tuple]:
        tile = tiles[grid[y, x]]
        (lo, hi, _), = tile.sockets[side]
        return tile, tile.ports[tile.owner(side, lo, hi)]

    checked = 0
    for y0, x0 in np.argwhere([[tiles[t].name == "crossing" for t in row] for row in grid]).tolist():
        for d in range(4):
            over = len(piece(y0, x0, d)[1]) == 2
            y, x = y0, x0
            for _ in range(rows * cols):
                x, y = x + STEPS[d][0], y + STEPS[d][1]
                if not (0 <= x < cols and 0 <= y < rows):
                    break
                tile, ports = piece(y, x, (d + 2) % 4)
                if tile.name == "crossing":
                    assert (len(ports) == 2) != over, f"two {'over' if over else 'under'} crossings in a row"
                    checked += 1
                    break
                d = next(s for s, *_ in ports if s != (d + 2) % 4)
    assert checked >= 20


def test_rivers_carry_wide_rivers_and_narrow_creeks() -> None:
    solution = solved(WfcParams(tileset="rivers", seed=1))
    widths = {round(hi - lo, 2) for t in solution.grid.ravel() for s in solution.tiles[t].sockets for lo, hi, _ in s}
    assert widths == {round(0.34 * 12, 2), round(0.16 * 12, 2)}


def test_rooms_walls_are_line_wide_black_between_room_cells() -> None:
    params = WfcParams(tileset="rooms", **SMALL)
    geoms = holes(params)
    gaps = [a.distance(b) for i, a in enumerate(geoms) for b in geoms[i + 1 :] if a.distance(b) < 2 * params.line_mm]
    assert gaps and min(gaps) == pytest.approx(params.line_mm, abs=0.05)


def test_pipe_loops_are_broken_into_trees() -> None:
    params = WfcParams(tileset="pipes", width_mm=130.0, height_mm=130.0)
    solution = solved(params)
    x0, y0 = solution.origin
    uncut = shapely.union_all(
        [
            shapely.affinity.translate(piece, x0 + x * params.tile_mm, y0 + y * params.tile_mm).buffer(TOL)
            for (y, x), t in np.ndenumerate(solution.grid)
            for piece in solution.tiles[t].pieces
        ]
    )
    assert sum(len(part.interiors) for part in shapely.get_parts(uncut)) > 0
    pattern = cached(params)
    assert pattern.meta["bridges"] > 0
    assert all(len(ShapelyPolygon(h).interiors) == 0 for h in pattern.holes)


def test_blemish_spots_hooked_cross_and_elbow_ring() -> None:
    tiles, _ = build_tiles("pipes", 12.0, 1.8)
    blank = tile_index(tiles, "blank", set())
    cross = tile_index(tiles, "cross", {0, 1, 2, 3})
    # Sides 0..3 = E, S, W, N; every arm leaves the hub and turns clockwise.
    hooked = np.full((3, 3), blank)
    hooked[1, 1] = cross
    hooked[1, 2] = tile_index(tiles, "elbow", {2, 1})
    hooked[2, 1] = tile_index(tiles, "elbow", {3, 2})
    hooked[1, 0] = tile_index(tiles, "elbow", {0, 3})
    hooked[0, 1] = tile_index(tiles, "elbow", {1, 0})
    assert blemish(tiles, hooked) == (1, 1)
    hooked[0, 1] = tile_index(tiles, "elbow", {1, 2})  # one arm turns the other way
    assert blemish(tiles, hooked) is None
    ring = np.array(
        [
            [tile_index(tiles, "elbow", {0, 1}), tile_index(tiles, "elbow", {2, 1})],
            [tile_index(tiles, "elbow", {3, 0}), tile_index(tiles, "elbow", {3, 2})],
        ]
    )
    assert blemish(tiles, ring) == (0, 0)


def test_same_seed_is_deterministic_and_seeds_differ() -> None:
    a = generate(WfcParams(tileset="circuit", seed=3, **SMALL))
    b = generate(WfcParams(tileset="circuit", seed=3, **SMALL))
    c = generate(WfcParams(tileset="circuit", seed=4, **SMALL))
    assert a == b
    assert a.holes != c.holes


@pytest.mark.parametrize("tileset", TILESETS)
def test_seed_sweep_is_valid_or_raises(tileset: str) -> None:
    for seed in (-1, 7, 123):
        params = WfcParams(tileset=tileset, seed=seed, **SMALL)
        try:
            pattern = generate(params)
        except ValueError:
            continue
        report = validate(rasterize(pattern, 150), 150, **SMALL)
        assert report.ok, f"seed {seed}\n{report}"


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"line_mm": 1.2}, r"line_mm 1.2 is below min_feature.*line_mm >= 1.5"),
        ({"tile_mm": 0.0}, "tile_mm must be > 0"),
        ({"tile_mm": 40.0, **SMALL}, "use a smaller tile_mm"),
        ({"tileset": "knots", "tile_mm": 9.0}, r"double_arc .* apart.*use tile_mm >= "),
        ({"tileset": "circuit", "tile_mm": 8.0}, r"narrowest white band.*use tile_mm >= "),
        ({"frame_mm": 200.0}, "leaves no inner area"),
    ],
)
def test_infeasible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(WfcParams(**overrides))  # type: ignore[arg-type]


@pytest.mark.parametrize(("tileset", "tile_mm", "line_mm"), [("knots", 9.0, 1.8), ("pipes", 6.0, 1.8), ("rooms", 12.0, 8.0)])
def test_suggested_tile_size_is_feasible(tileset: str, tile_mm: float, line_mm: float) -> None:
    with pytest.raises(ValueError, match=r"use tile_mm >= ([\d.]+)") as err:
        generate(WfcParams(tileset=tileset, tile_mm=tile_mm, line_mm=line_mm, **SMALL))
    suggested = float(str(err.value).rsplit(">= ", 1)[1])
    params = WfcParams(tileset=tileset, tile_mm=suggested, line_mm=line_mm, **SMALL)
    report = validate(rasterize(generate(params), 200), 200, **SMALL)
    assert report.ok, str(report)
