from collections import Counter
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.mirrorcurve import (
    ACROSS,
    ALONG,
    CROSSING,
    Mirrors,
    MirrorcurveParams,
    crossing_visits,
    generate,
    mirror_layout,
    module_cells,
    trace_curves,
)
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
MIRRORS: tuple[Mirrors, ...] = get_args(Mirrors)
GRIDS = [(20, 20), (7, 5), (13, 9), (2, 2)]

VARIANTS = [MirrorcurveParams(**SMALL, mirrors=m) for m in MIRRORS] + [
    MirrorcurveParams(**SMALL, seed=1),
    MirrorcurveParams(**SMALL, seed=5, cell_mm=8.4),
    MirrorcurveParams(width_mm=110.0, height_mm=100.0, mirrors="ring", cell_mm=9.0),
    MirrorcurveParams(width_mm=110.0, height_mm=100.0, mirrors="checker", band_mm=1.6, bridge_mm=1.5, cell_mm=8.0),
]


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def layout(mirrors: Mirrors, grid: tuple[int, int], seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    return mirror_layout(mirrors, *grid, np.random.default_rng(seed))


def layouts() -> list[tuple[Mirrors, tuple[int, int], int]]:
    cases = [(m, grid, 0) for m in MIRRORS for grid in GRIDS]
    return cases + [("random", grid, seed) for grid in GRIDS for seed in range(1, 12)]


def interior_mirror_nodes(h_edge: np.ndarray, v_edge: np.ndarray) -> Counter[tuple[int, int]]:
    """Number of interior mirror edges meeting at each node."""
    nx, ny = h_edge.shape[0], v_edge.shape[1]
    counts: Counter[tuple[int, int]] = Counter()
    for i, j in zip(*np.nonzero(h_edge[:, 1:ny] != CROSSING), strict=True):
        counts.update([(int(i), int(j) + 1), (int(i) + 1, int(j) + 1)])
    for i, j in zip(*np.nonzero(v_edge[1:nx, :] != CROSSING), strict=True):
        counts.update([(int(i) + 1, int(j)), (int(i) + 1, int(j) + 1)])
    return counts


@pytest.mark.parametrize(("mirrors", "grid", "seed"), layouts())
def test_curves_visit_every_arc_once_and_every_crossing_twice_over_and_under(
    mirrors: Mirrors, grid: tuple[int, int], seed: int
) -> None:
    h_edge, v_edge = layout(mirrors, grid, seed)
    curves = trace_curves(h_edge, v_edge)
    arcs = [arc for curve in curves for arc, _ in curve]
    assert len(arcs) == len(set(arcs)) == 4 * grid[0] * grid[1]
    visits = [visit for curve in curves for visit in crossing_visits(h_edge, v_edge, curve)]
    crossings = int((h_edge == CROSSING).sum() + (v_edge == CROSSING).sum())
    assert len(visits) == 2 * crossings
    by_junction: dict[tuple[bool, int, int], list[bool]] = {}
    for junction, over in visits:
        by_junction.setdefault(junction, []).append(over)
    assert len(by_junction) == crossings
    assert all(sorted(overs) == [False, True] for overs in by_junction.values())


@pytest.mark.parametrize(("mirrors", "grid", "seed"), layouts())
def test_every_curve_crosses_and_alternates_over_and_under(mirrors: Mirrors, grid: tuple[int, int], seed: int) -> None:
    h_edge, v_edge = layout(mirrors, grid, seed)
    for curve in trace_curves(h_edge, v_edge):
        overs = [over for _, over in crossing_visits(h_edge, v_edge, curve)]
        assert overs, "a curve without crossings would be a white ring around a black island"
        assert all(a != b for a, b in zip(overs, overs[1:] + overs[:1], strict=True))


@pytest.mark.parametrize(("mirrors", "grid", "seed"), layouts())
def test_layout_mirrors_the_border_and_repeats_with_the_module(
    mirrors: Mirrors, grid: tuple[int, int], seed: int
) -> None:
    nx, ny = grid
    m = module_cells(mirrors)
    h_edge, v_edge = layout(mirrors, grid, seed)
    assert h_edge.shape == (nx, ny + 1) and v_edge.shape == (nx + 1, ny)
    assert (h_edge[:, [0, ny]] == ALONG).all() and (v_edge[[0, nx], :] == ALONG).all()
    h, v = h_edge[:, 1:ny], v_edge[1:nx, :]
    assert np.array_equal(h[m:], h[:-m]) and np.array_equal(h[:, m:], h[:, :-m])
    assert np.array_equal(v[m:], v[:-m]) and np.array_equal(v[:, m:], v[:, :-m])


def test_none_is_a_plain_plait() -> None:
    h_edge, v_edge = layout("none", (7, 5))
    assert (h_edge[:, 1:-1] == CROSSING).all() and (v_edge[1:-1, :] == CROSSING).all()
    pattern = generate(MirrorcurveParams(**SMALL, mirrors="none"))
    nx, ny = pattern.meta["cells_x"], pattern.meta["cells_y"]
    assert isinstance(nx, int) and isinstance(ny, int)
    assert pattern.meta["crossings"] == nx * (ny - 1) + (nx - 1) * ny == len(pattern.holes)


def test_border_mirrors_every_module_border_line() -> None:
    h_edge, v_edge = layout("border", (20, 20))
    lines = [4, 10, 16]  # 20 cells = 2 modules of 6 centred between two 4-cell margins
    assert (v_edge[lines, :] == ALONG).all() and (h_edge[:, lines] == ALONG).all()
    others = [k for k in range(1, 20) if k not in lines]
    assert (v_edge[others, :] == CROSSING).all() and (h_edge[:, others] == CROSSING).all()


def test_checker_puts_mirror_crosses_on_a_checkerboard_of_nodes() -> None:
    h_edge, v_edge = layout("checker", (20, 20))
    counts = interior_mirror_nodes(h_edge, v_edge)
    centres = {node for node, n in counts.items() if n == 4}
    assert len(centres) > 10
    # Mirrors only meet in crosses of four; the other end of a mirror is a cross arm's tip.
    assert set(counts.values()) == {1, 4}
    x0, y0 = min(centres)
    for x, y in centres:
        assert (x - x0) % 2 == 0 and (y - y0) % 2 == 0 and (x - x0 + y - y0) % 4 == 0
    assert not (h_edge == ACROSS).any() and not (v_edge == ACROSS).any()


def test_ring_draws_two_concentric_closed_squares_per_module() -> None:
    h_edge, v_edge = layout("ring", (20, 20))
    x, y = 4, 4  # a whole module: 20 cells leave a 4-cell margin before the first module
    module = np.zeros((2, 6, 7), dtype=int)  # kind, position along the line, line
    module[0] = h_edge[x : x + 6, y : y + 7]
    module[1] = v_edge[x : x + 7, y : y + 6].T
    expected = np.full((6, 7), CROSSING)
    expected[1:5, [1, 5]] = ALONG
    expected[2:4, [2, 4]] = ALONG
    assert np.array_equal(module[0], expected) and np.array_equal(module[1], expected)


def test_random_layouts_use_both_mirror_kinds_and_depend_on_the_seed() -> None:
    kinds = set()
    first = layout("random", (20, 20), 0)
    for seed in range(8):
        h_edge, v_edge = layout("random", (20, 20), seed)
        kinds |= set(np.unique(h_edge[:, 1:-1]).tolist()) | set(np.unique(v_edge[1:-1, :]).tolist())
        if seed:
            assert not (np.array_equal(h_edge, first[0]) and np.array_equal(v_edge, first[1]))
    assert kinds == {CROSSING, ALONG, ACROSS}


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_simply_connected_and_inside_the_frame(params: MirrorcurveParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f), holes).all()


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_separated_by_min_feature(params: MirrorcurveParams) -> None:
    holes = hole_geoms(generate(params))
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_bands_at_least_min_gap_wide(params: MirrorcurveParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    for hole in hole_geoms(generate(params)):
        assert hole.buffer(-radius).buffer(radius).area >= 0.99 * hole.area
        # Under-strands are cut at crossings, so no white blob is wider than the band.
        assert hole.buffer(-0.6 * params.band_mm).is_empty


@pytest.mark.parametrize("params", VARIANTS)
def test_every_crossing_cuts_the_under_strand_into_one_piece(params: MirrorcurveParams) -> None:
    meta = generate(params).meta
    assert meta["pieces"] == meta["crossings"]


def test_mirrors_change_the_curves() -> None:
    # 8 x 7 cells: big enough for a module line in both directions (80 x 60 fits less than a module).
    size = {"width_mm": 110.0, "height_mm": 100.0}
    patterns = {m: generate(MirrorcurveParams(**size, mirrors=m)) for m in MIRRORS}
    assert len({p.holes for p in patterns.values()}) == len(MIRRORS)
    plait = patterns["none"].meta
    assert plait["mirrors_along"] == plait["mirrors_across"] == 0
    for m in MIRRORS[1:]:
        assert patterns[m].meta["crossings"] < plait["crossings"]


def test_meta_reports_effective_parameters() -> None:
    pattern = generate(MirrorcurveParams(**SMALL))
    assert pattern.name == "mirrorcurve"
    keys = ("cells_x", "cells_y", "cell_w_mm", "cell_h_mm", "module_cells", "band_mm", "bridge_mm", "mirrors")
    assert {k: pattern.meta[k] for k in keys} == {
        "cells_x": 5,
        "cells_y": 4,
        "cell_w_mm": 14.0,
        "cell_h_mm": 12.5,
        "module_cells": 6,
        "band_mm": 2.6,
        "bridge_mm": 1.6,
        "mirrors": "random",
    }


def test_same_seed_is_deterministic_and_seed_changes_layout() -> None:
    a = generate(MirrorcurveParams(seed=5, width_mm=120.0, height_mm=110.0))
    assert a.holes == generate(MirrorcurveParams(seed=5, width_mm=120.0, height_mm=110.0)).holes
    assert a.holes != generate(MirrorcurveParams(seed=6, width_mm=120.0, height_mm=110.0)).holes


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"band_mm": 1.0}, "min_gap"),
        ({"bridge_mm": 1.0}, "min_feature"),
        ({"cell_mm": 8.0}, "cell_mm >= 8.2"),
        ({"bridge_mm": 2.0, "cell_mm": 9.0}, "bridge_mm <= 1.9"),
        ({"cell_mm": 40.0}, "cell_mm <= 25"),
        ({"width_mm": 10.0}, "inner area"),
        ({"mirrors": "z"}, "mirrors"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(MirrorcurveParams(**{**SMALL, **override}))  # type: ignore[arg-type]


def test_default_sheet_passes_validation() -> None:
    pattern = generate(MirrorcurveParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("mirrors", MIRRORS)
def test_small_sheet_passes_validation(mirrors: Mirrors) -> None:
    report = validate(rasterize(generate(MirrorcurveParams(**SMALL, mirrors=mirrors)), 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("seed", range(1, 9))
def test_random_seeds_pass_validation(seed: int) -> None:
    params = MirrorcurveParams(width_mm=110.0, height_mm=100.0, seed=seed)
    report = validate(rasterize(generate(params), 200), 200, width_mm=110.0, height_mm=100.0)
    assert report.ok, str(report)
