from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.pondice import Ice, PondiceParams, generate
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
ICES: tuple[Ice, ...] = get_args(Ice)
STROKED: tuple[Ice, ...] = ("cracked", "impact", "frost")


@cache
def cached(params: PondiceParams) -> Pattern:
    return generate(params)


def hole_geoms(params: PondiceParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in cached(params).holes])


def close_pairs(holes: np.ndarray, distance: float) -> int:
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=distance)
    return int((left != right).sum())


@pytest.mark.parametrize("ice", ICES)
@pytest.mark.parametrize("seed", range(4))
def test_small_sheet_passes_contest_validation(ice: Ice, seed: int) -> None:
    pattern = cached(PondiceParams(ice=ice, seed=seed, **SMALL))
    assert pattern.meta["ice"] == ice
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_sheet_passes_contest_validation() -> None:
    pattern = cached(PondiceParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "pondice")
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("ice", ICES)
def test_same_seed_is_deterministic_and_seed_changes_layout(ice: Ice) -> None:
    a = generate(PondiceParams(ice=ice, seed=5, **SMALL))
    assert a.holes == generate(PondiceParams(ice=ice, seed=5, **SMALL)).holes
    assert a.holes != generate(PondiceParams(ice=ice, seed=6, **SMALL)).holes


@pytest.mark.parametrize("ice", STROKED)
def test_crack_holes_are_valid_and_kept_apart(ice: Ice) -> None:
    params = PondiceParams(ice=ice)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    assert close_pairs(holes, params.min_feature_mm - TOL) == 0


def test_cracked_is_a_hierarchy_of_primary_and_branching_cracks() -> None:
    params = PondiceParams(ice="cracked")
    meta = cached(params).meta
    assert meta["primary_cracks"] >= 3
    assert meta["secondary_cracks"] > 10 * meta["primary_cracks"]
    holes = hole_geoms(params)
    # plates about scale_mm across tile the sheet: many of them, none spanning the sheet
    assert len(holes) > 80
    assert shapely.area(holes).max() < (2 * params.scale_mm) ** 2


def test_impact_scatters_many_stars_over_the_sheet() -> None:
    params = PondiceParams(ice="impact")
    pattern = cached(params)
    assert pattern.meta["stars"] >= 8
    # star centres become small black hubs ringed by many small wedge-shaped plates: lots of small holes
    areas = shapely.area(hole_geoms(params))
    assert (areas < (params.scale_mm / 3) ** 2).sum() > 4 * pattern.meta["stars"]
    centres = shapely.get_coordinates(shapely.centroid(hole_geoms(params)))
    quadrants = {(x < SHEET_WIDTH_MM / 2, y < SHEET_HEIGHT_MM / 2) for x, y in centres}
    assert len(quadrants) == 4


def test_frost_feathers_outnumber_their_cracks() -> None:
    meta = cached(PondiceParams(ice="frost")).meta
    assert meta["branches"] > 10 * meta["base_cracks"]


def test_bubbles_are_round_holes_in_columns_kept_apart() -> None:
    params = PondiceParams(ice="bubbles")
    meta = cached(params).meta
    holes = hole_geoms(params)
    assert meta["columns"] > meta["sheets"] > 0
    assert 1 <= meta["cracks"] < 10
    radius = np.sqrt(shapely.area(holes) / np.pi)
    rings = shapely.get_coordinates(shapely.boundary(holes), return_index=True)
    centres = shapely.get_coordinates(shapely.centroid(holes))
    spread = np.hypot(*(rings[0] - centres[rings[1]]).T)
    round_ = np.array([np.ptp(spread[rings[1] == i]) < 0.1 * radius[i] for i in range(len(holes))])
    assert round_.sum() == meta["bubbles"] == len(holes) - meta["cracks"]
    assert close_pairs(holes, params.min_feature_mm - TOL) == 0


def test_pancake_plates_show_broken_rim_grooves() -> None:
    params = PondiceParams(ice="pancake")
    meta = cached(params).meta
    holes = hole_geoms(params)
    thin = shapely.area(holes) / shapely.length(holes) < 0.6 * params.crack_mm
    # every whole plate carries a groove broken into several arcs
    assert thin.sum() > 2 * meta["plates"]
    assert meta["contacts"] >= meta["plates"]
    assert close_pairs(holes, params.min_feature_mm - TOL) == 0


@pytest.mark.parametrize(("ice", "seed"), [("impact", 1)])
def test_full_sheet_seeds_pass_vector_validation(ice: Ice, seed: int) -> None:
    # impact seed 1 drew a star whose rays met no other crack: a floating island whose wedge holes lay
    # inside the filled-in hole around it
    report = validate_vector(cached(PondiceParams(ice=ice, seed=seed)))
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"crack_mm": 1.0}, "crack_mm >= 1.5"),
        ({"scale_mm": 8.0}, "scale_mm >= 12.4"),
        ({"width_mm": 20.0}, "inner area"),
        ({"ice": "cracked", "scale_mm": 150.0, "width_mm": 254.0, "height_mm": 251.0}, "smaller scale_mm"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(PondiceParams(**{**SMALL, **override}))
