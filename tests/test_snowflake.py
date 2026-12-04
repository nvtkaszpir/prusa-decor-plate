from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.snowflake import Crystal, SnowflakeParams, generate
from decor_plate.spec import Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
LARGE_FLAKES = {"width_mm": 120.0, "height_mm": 120.0, "size_mm": 50.0}
CENTRED: tuple[Crystal, ...] = ("centric", "centric_plate")
CRYSTALS: tuple[Crystal, ...] = tuple(c for c in get_args(Crystal) if c not in CENTRED)


@cache
def cached(params: SnowflakeParams) -> Pattern:
    return generate(params)


def holes(params: SnowflakeParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in cached(params).holes]


def radius(hole: ShapelyPolygon) -> float:
    """Distance from the flake centre (its centroid, by symmetry) to its farthest point."""
    c = hole.centroid
    xy = np.asarray(hole.exterior.coords)
    return float(np.hypot(xy[:, 0] - c.x, xy[:, 1] - c.y).max())


def largest(params: SnowflakeParams) -> ShapelyPolygon:
    return max(holes(params), key=lambda h: h.area)


def bare_star(hole: ShapelyPolygon, arm_mm: float) -> shapely.Geometry:
    """Six plain arms of ``hole``'s centre and radius: the outline of a flake without branches."""
    c, reach = hole.centroid, radius(hole) - arm_mm / 2
    angles = np.arange(6) * np.pi / 3
    arms = [shapely.LineString([(c.x, c.y), (c.x + reach * np.cos(a), c.y + reach * np.sin(a))]) for a in angles]
    return shapely.union_all(shapely.buffer(arms, arm_mm / 2))


def centre_clearance(hole: ShapelyPolygon) -> float:
    """Radius of the largest disc around the flake centre that stays white (0.1 mm steps)."""
    c = hole.centroid
    return max(r for r in np.arange(0.1, radius(hole), 0.1) if hole.contains(c.buffer(r)))


@pytest.mark.parametrize("crystal", CRYSTALS)
def test_pattern_validates(crystal: Crystal) -> None:
    pattern = cached(SnowflakeParams(crystal=crystal, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    pattern = generate(SnowflakeParams())
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("seed", [0, 1, 3])
def test_full_sheet_fern_passes_exact_checks(seed: int) -> None:
    # These seeds used to leave micron specks that polygonal buffers of their holes mistook for necks.
    report = validate_vector(cached(SnowflakeParams(crystal="fern", seed=seed)))
    assert report.ok, str(report)


@pytest.mark.parametrize("crystal", CRYSTALS)
def test_flakes_are_simple_disjoint_and_inside(crystal: Crystal) -> None:
    params = SnowflakeParams(crystal=crystal, **SMALL)
    geoms = np.array(holes(params))
    assert geoms.size > 3
    assert shapely.is_valid(geoms).all()
    assert all(len(h.interiors) == 0 for h in geoms)
    assert shapely.covers(inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(TOL), geoms).all()
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("crystal", CRYSTALS)
def test_every_flake_is_six_fold_but_not_twelve_fold(crystal: Crystal) -> None:
    params = SnowflakeParams(crystal=crystal, **SMALL)
    for hole in holes(params):
        turned = affinity.rotate(hole, 60, origin=hole.centroid)
        assert hole.symmetric_difference(turned).area < 0.01 * hole.area
    big = largest(params)
    assert big.symmetric_difference(affinity.rotate(big, 30, origin=big.centroid)).area > 0.2 * big.area


@pytest.mark.parametrize("crystal", ["stellar", "dendrite", "fern"])
def test_branched_crystals_grow_side_branches_on_every_large_flake(crystal: Crystal) -> None:
    params = SnowflakeParams(crystal=crystal, **LARGE_FLAKES)
    large = [h for h in holes(params) if radius(h) >= 0.35 * params.size_mm]
    assert large
    for hole in large:
        assert hole.length > 1.2 * bare_star(hole, params.arm_mm).length


def test_stellar_plates_have_a_hub_and_dendrites_do_not() -> None:
    arm = SnowflakeParams().arm_mm
    assert centre_clearance(largest(SnowflakeParams(crystal="stellar", **SMALL))) > 1.75 * arm
    for crystal in ("dendrite", "fern"):
        assert centre_clearance(largest(SnowflakeParams(crystal=crystal, **SMALL))) < 1.5 * arm


def test_columns_are_outlined_by_a_hexagonal_ring() -> None:
    params = SnowflakeParams(crystal="column", **SMALL)
    big = largest(params)
    hull = big.convex_hull
    rim = hull.difference(hull.buffer(-params.arm_mm))
    assert big.intersection(rim).area > 0.7 * rim.area
    assert big.area < 0.7 * hull.area


def test_plates_are_solid_hexagons_with_thin_cuts() -> None:
    params = SnowflakeParams(crystal="plate", **SMALL)
    for hole in holes(params):
        assert hole.area > 0.7 * hole.convex_hull.area
        assert hole.area < hole.convex_hull.area - params.min_feature_mm**2


@pytest.mark.parametrize("crystal", CRYSTALS)
def test_seed_is_deterministic_and_changes_the_layout(crystal: Crystal) -> None:
    params = SnowflakeParams(crystal=crystal, seed=5, **SMALL)
    assert generate(params).holes == generate(params).holes
    assert generate(params).holes != generate(SnowflakeParams(crystal=crystal, seed=6, **SMALL)).holes


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("crystal", CRYSTALS)
def test_seed_sweep_stays_valid(crystal: Crystal, seed: int) -> None:
    pattern = generate(SnowflakeParams(crystal=crystal, seed=seed, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"arm_mm": 1.5}, "arm_mm >= 1.55"),
        ({"size_mm": 10.0}, "size_mm >= 11.1"),
        ({"size_mm": 55.0}, "size_mm <= 50"),
        ({"crystal": "needle"}, "unknown crystal"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float | str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(SnowflakeParams(**{**SMALL, **override}))  # type: ignore[arg-type]


def test_meta_reports_effective_params() -> None:
    pattern = cached(SnowflakeParams(crystal="fern", **SMALL))
    assert pattern.name == "snowflake"
    assert pattern.meta == {
        "crystal": "fern",
        "size_mm": 30.0,
        "arm_mm": 2.2,
        "seed": 0,
        "flakes": len(pattern.holes),
    }


def centre(params: SnowflakeParams) -> tuple[float, float]:
    return params.width_mm / 2, params.height_mm / 2


def centred_union(params: SnowflakeParams) -> shapely.Geometry:
    """The centred crystal alone: the snowflake hole, or the plate cells inside its hexagon's incircle."""
    if params.crystal == "centric":
        return largest(params)
    cx, cy = centre(params)
    half = min((params.width_mm / 2 - params.frame_mm) * np.sin(np.pi / 3), params.height_mm / 2 - params.frame_mm)
    disc = shapely.Point(cx, cy).buffer(half - params.min_feature_mm, quad_segs=64)
    return shapely.union_all(holes(params)).intersection(disc)


@pytest.mark.parametrize("crystal", CENTRED)
@pytest.mark.parametrize("size", [SMALL, {}])
def test_centred_crystals_validate(crystal: Crystal, size: dict[str, float]) -> None:
    pattern = cached(SnowflakeParams(crystal=crystal, **size))
    report = validate(rasterize(pattern, 200), 200, **size)
    assert report.ok, str(report)


@pytest.mark.parametrize("crystal", CENTRED)
@pytest.mark.parametrize("size", [SMALL, {}])
def test_centred_crystals_are_six_fold_and_mirror_symmetric(crystal: Crystal, size: dict[str, float]) -> None:
    params = SnowflakeParams(crystal=crystal, **size)
    core = centred_union(params)
    origin = centre(params)
    assert core.area > 0
    for turn in (60, 120):
        assert core.symmetric_difference(affinity.rotate(core, turn, origin=origin)).area < 0.01 * core.area
    assert core.symmetric_difference(affinity.rotate(core, 30, origin=origin)).area > 0.1 * core.area
    every = shapely.union_all(holes(params))
    for sx, sy in ((-1, 1), (1, -1)):
        assert every.symmetric_difference(affinity.scale(every, sx, sy, origin=origin)).area < 0.01 * every.area


def test_centric_snowflake_arms_reach_the_frame_and_branch_recursively() -> None:
    params = SnowflakeParams(crystal="centric")
    flake = largest(params)
    x0, _, x1, _ = flake.bounds
    gap = params.frame_mm + params.min_feature_mm + 0.5
    assert x0 < gap and x1 > params.width_mm - gap
    assert flake.length > 3 * bare_star(flake, params.arm_mm).length
    assert flake.centroid.distance(shapely.Point(centre(params))) < TOL


def test_centric_plate_is_cells_in_concentric_rings() -> None:
    params = SnowflakeParams(crystal="centric_plate")
    cx, cy = centre(params)
    cells = [h for h in holes(params) if h.centroid.distance(shapely.Point(cx, cy)) < 100]
    assert len(cells) > 200
    hub = min(cells, key=lambda h: h.centroid.distance(shapely.Point(cx, cy)))
    assert hub.contains(shapely.Point(cx, cy))
    assert hub.area > 0.9 * hub.convex_hull.area


@pytest.mark.parametrize("crystal", CENTRED)
def test_centred_crystals_are_deterministic(crystal: Crystal) -> None:
    params = SnowflakeParams(crystal=crystal, seed=4, **SMALL)
    assert generate(params).holes == generate(params).holes


def test_centric_seed_changes_the_branches() -> None:
    a, b = (generate(SnowflakeParams(crystal="centric", seed=s)).holes for s in (1, 2))
    assert a != b


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("crystal", CENTRED)
def test_centred_seed_sweep_stays_valid(crystal: Crystal, seed: int) -> None:
    pattern = generate(SnowflakeParams(crystal=crystal, seed=seed, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("crystal", CENTRED)
def test_centred_crystals_reject_thin_arms(crystal: Crystal) -> None:
    with pytest.raises(ValueError, match="arm_mm >= 1.55"):
        generate(SnowflakeParams(crystal=crystal, arm_mm=1.5, **SMALL))
