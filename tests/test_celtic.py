from typing import get_args

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.celtic import CelticParams, Symmetry, break_lines, generate
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}

VARIANTS = [
    CelticParams(**SMALL),
    CelticParams(**SMALL, breaks=0.0),
    CelticParams(**SMALL, breaks=1.0, seed=3),
    CelticParams(**SMALL, cell_mm=8.4, breaks=0.4, seed=2),
    CelticParams(**SMALL, breaks=0.4, symmetry="x"),
    CelticParams(**SMALL, breaks=0.4, symmetry="y", seed=1),
    CelticParams(**SMALL, breaks=0.4, symmetry="none"),
]

MIRROR_X = (-1.0, 1.0)
MIRROR_Y = (1.0, -1.0)


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def hole_union(params: CelticParams) -> shapely.Geometry:
    return shapely.union_all(hole_geoms(generate(params)))


def mirror_mismatch(params: CelticParams, scale: tuple[float, float]) -> float:
    """Relative area that differs from the mirror image once a closing fills the bridges at crossings.

    A mirror swaps over and under, so the bridge moves to the other strand of each crossing.
    """
    r = params.ribbon_mm / 2 + params.bridge_mm
    closed = hole_union(params).buffer(r).buffer(-r)
    mirrored = affinity.scale(closed, *scale, origin=(params.width_mm / 2, params.height_mm / 2))
    return closed.symmetric_difference(mirrored).area / closed.area


def is_mirrored(edges: np.ndarray, axis: int) -> bool:
    return bool(np.array_equal(edges, np.flip(edges, axis)))


@pytest.mark.parametrize("cells", [(17, 17), (5, 3), (8, 5), (6, 4), (1, 2)])
@pytest.mark.parametrize("seed", range(5))
def test_xy_break_lines_are_invariant_under_both_mirrors(cells: tuple[int, int], seed: int) -> None:
    nx, ny = cells
    h_break, v_break = break_lines(nx, ny, 0.5, "xy", np.random.default_rng(seed))
    assert h_break.shape == (nx, ny + 1) and v_break.shape == (nx + 1, ny)
    assert all(is_mirrored(edges, axis) for edges in (h_break, v_break) for axis in (0, 1))
    assert h_break[:, [0, ny]].all() and v_break[[0, nx], :].all()
    assert not (h_break[:, :-1] & h_break[:, 1:] & v_break[:-1] & v_break[1:]).any()


@pytest.mark.parametrize(("symmetry", "mirrored_axes"), [("x", {0}), ("y", {1}), ("none", set())])
def test_partial_symmetry_mirrors_only_its_axis(symmetry: Symmetry, mirrored_axes: set[int]) -> None:
    h_break, v_break = break_lines(8, 6, 0.5, symmetry, np.random.default_rng(0))
    for axis in (0, 1):
        assert all(is_mirrored(edges, axis) for edges in (h_break, v_break)) == (axis in mirrored_axes)


@pytest.mark.parametrize("params", [p for p in VARIANTS if p.symmetry == "xy"])
def test_xy_holes_are_point_symmetric_and_mirror_symmetric_up_to_bridges(params: CelticParams) -> None:
    holes = hole_union(params)
    rotated = affinity.rotate(holes, 180, origin=(params.width_mm / 2, params.height_mm / 2))
    assert holes.symmetric_difference(rotated).area < 1e-4 * holes.area
    assert mirror_mismatch(params, MIRROR_X) < 0.01
    assert mirror_mismatch(params, MIRROR_Y) < 0.01


def test_x_symmetry_mirrors_the_holes_across_the_vertical_centre_line_only() -> None:
    params = CelticParams(**SMALL, breaks=0.4, symmetry="x")
    assert mirror_mismatch(params, MIRROR_X) < 0.01
    assert mirror_mismatch(params, MIRROR_Y) > 0.1


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_simply_connected_and_inside_the_frame(params: CelticParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f), holes).all()


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_separated_by_min_feature(params: CelticParams) -> None:
    holes = hole_geoms(generate(params))
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_ribbons_at_least_min_gap_wide(params: CelticParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    for hole in hole_geoms(generate(params)):
        assert hole.buffer(-radius).buffer(radius).area >= 0.99 * hole.area
        # Under-strands are cut at crossings, so no white blob is wider than the ribbon.
        assert hole.buffer(-0.6 * params.ribbon_mm).is_empty


@pytest.mark.parametrize("params", VARIANTS)
def test_every_crossing_cuts_the_under_strand_into_one_piece(params: CelticParams) -> None:
    meta = generate(params).meta
    assert meta["pieces"] == meta["crossings"]


def test_pure_plait_crosses_at_every_interior_edge() -> None:
    pattern = generate(CelticParams(**SMALL, breaks=0.0))
    meta = pattern.meta
    nx, ny = meta["cells_x"], meta["cells_y"]
    assert isinstance(nx, int) and isinstance(ny, int)
    assert meta["break_lines"] == 0
    assert meta["crossings"] == nx * (ny - 1) + (nx - 1) * ny == len(pattern.holes)


def test_break_lines_change_the_knot() -> None:
    plait = generate(CelticParams(**SMALL, breaks=0.0))
    broken = generate(CelticParams(**SMALL, breaks=0.4))
    assert broken.meta["break_lines"] > 0
    assert broken.meta["crossings"] < plait.meta["crossings"]
    assert broken.holes != plait.holes


def test_meta_reports_effective_parameters() -> None:
    pattern = generate(CelticParams(**SMALL))
    assert pattern.name == "celtic"
    keys = ("cells_x", "cells_y", "cell_w_mm", "cell_h_mm", "ribbon_mm", "bridge_mm", "symmetry")
    assert {k: pattern.meta[k] for k in keys} == {
        "cells_x": 5,
        "cells_y": 3,
        "cell_w_mm": 14.0,
        "cell_h_mm": 16.6667,
        "ribbon_mm": 2.6,
        "bridge_mm": 1.6,
        "symmetry": "xy",
    }


def test_same_seed_is_deterministic_and_seed_changes_layout() -> None:
    a = generate(CelticParams(**SMALL, breaks=0.4, seed=5))
    assert a.holes == generate(CelticParams(**SMALL, breaks=0.4, seed=5)).holes
    assert a.holes != generate(CelticParams(**SMALL, breaks=0.4, seed=6)).holes


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"ribbon_mm": 1.0}, "min_gap"),
        ({"bridge_mm": 1.0}, "min_feature"),
        ({"breaks": 1.5}, "probability"),
        ({"cell_mm": 8.0}, "cell_mm >= 8.2"),
        ({"bridge_mm": 2.0, "cell_mm": 9.0}, "bridge_mm <= 1.9"),
        ({"cell_mm": 40.0}, "cell_mm <= 35"),
        ({"width_mm": 10.0}, "inner area"),
        ({"symmetry": "z"}, "symmetry"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(CelticParams(**{**SMALL, **override}))


def test_default_sheet_passes_validation() -> None:
    pattern = generate(CelticParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("symmetry", ["x", "y", "none"])
def test_small_sheet_passes_validation(symmetry: Symmetry) -> None:
    params = CelticParams(**SMALL, breaks=0.4, symmetry=symmetry)
    report = validate(rasterize(generate(params), 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("symmetry", get_args(Symmetry))
@pytest.mark.parametrize("size", [SMALL, {}], ids=["80x60", "full"])
def test_vector_validation_passes(symmetry: Symmetry, size: dict[str, float]) -> None:
    report = validate_vector(generate(CelticParams(**size, symmetry=symmetry)))
    assert report.ok, str(report)
