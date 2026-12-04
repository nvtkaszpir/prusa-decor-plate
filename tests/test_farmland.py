import math
from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.farmland import FarmlandParams, generate
from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0, "field_mm": 20.0}
LANDSCAPES = ("patchwork", "center_pivot", "strip_farming", "terraces", "vineyard")


@cache
def generated(params: FarmlandParams) -> Pattern:
    return generate(params)


def hole_geoms(params: FarmlandParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generated(params).holes])


def material(params: FarmlandParams) -> float:
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    return 1 - shapely.area(hole_geoms(params)).sum() / inner.area


def widths(holes: np.ndarray) -> np.ndarray:
    return 2 * shapely.area(holes) / shapely.length(holes)


def envelopes(holes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Long side, short side and long-side direction (degrees mod 180) of each hole's oriented envelope."""
    corners = shapely.get_coordinates(shapely.oriented_envelope(holes)).reshape(-1, 5, 2)
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 1]
    la, lb = np.hypot(*a.T), np.hypot(*b.T)
    long_edge = np.where((la >= lb)[:, None], a, b)
    angles = np.degrees(np.arctan2(long_edge[:, 1], long_edge[:, 0])) % 180
    return np.maximum(la, lb), np.minimum(la, lb), angles


def small_validation(params: FarmlandParams) -> str:
    report = validate(rasterize(generated(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)
    return str(report)


@pytest.mark.parametrize("landscape", LANDSCAPES)
def test_small_sheet_landscape_passes_validation(landscape: str) -> None:
    small_validation(FarmlandParams(**SMALL, landscape=landscape))


def test_default_sheet_passes_validation() -> None:
    pattern = generate(FarmlandParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("landscape", LANDSCAPES)
def test_holes_are_simple_wide_separated_and_inside_the_frame(landscape: str) -> None:
    params = FarmlandParams(**SMALL, landscape=landscape)
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    radius = params.min_gap_mm / 2 - TOL
    for hole in holes:
        core = hole.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * hole.area


def test_patchwork_fields_are_sown_in_many_directions() -> None:
    params = FarmlandParams(**SMALL, landscape="patchwork")
    holes = hole_geoms(params)
    assert len(holes) >= 30
    long_side, short_side, angles = envelopes(holes)
    rows = long_side / short_side > 3
    assert rows.sum() >= 15
    assert len(np.unique(np.round(angles[rows] / 10) % 18)) >= 3  # each field has its own direction
    assert 0.4 < material(params) < 0.8


def test_center_pivot_hubs_and_arms_stay_black() -> None:
    params = FarmlandParams(**SMALL, landscape="center_pivot")
    holes = hole_geoms(params)
    x0, y0, x1, y1 = inner_box(params.width_mm, params.height_mm, params.frame_mm).bounds
    f = params.field_mm
    nx, ny = math.ceil((x1 - x0) / f) + 1, math.ceil((y1 - y0) / f) + 1
    centres = [
        ((x0 + x1) / 2 + (i - (nx - 1) / 2) * f, (y0 + y1) / 2 + (j - (ny - 1) / 2) * f) for i in range(nx) for j in range(ny)
    ]
    inside = [c for c in centres if x0 < c[0] < x1 and y0 < c[1] < y1]
    assert inside
    holes_union = shapely.union_all(holes)
    # Each circle's pivot (or the road between four small circles) is material.
    assert all(holes_union.distance(shapely.Point(c)) > 0.5 for c in inside)
    # Crop rings opened by the pivot arm wrap around the hub: far from convex.
    assert (shapely.area(shapely.convex_hull(holes)) > 1.5 * shapely.area(holes)).any()


def test_strip_farming_rows_meander_across_the_sheet() -> None:
    params = FarmlandParams(**SMALL, landscape="strip_farming")
    holes = hole_geoms(params)
    long_side, short_side, _ = envelopes(holes)
    across = long_side > 0.5 * (params.width_mm - 2 * params.frame_mm)
    assert across.any()
    # A curved row's envelope is much thicker than the row itself.
    assert (short_side[across] > 1.5 * widths(holes[across])).any()


def test_terraces_are_few_wide_platforms_wrapping_the_hills() -> None:
    params = FarmlandParams(**SMALL, landscape="terraces")
    holes = hole_geoms(params)
    assert (shapely.area(shapely.convex_hull(holes)) > 1.5 * shapely.area(holes)).any()
    assert np.median(widths(holes)) > 2.5
    assert 0.15 < material(params) < 0.5


def test_vineyard_rows_are_narrow_and_at_block_angles() -> None:
    params = FarmlandParams(**SMALL, landscape="vineyard")
    holes = hole_geoms(params)
    assert len(holes) >= 40
    assert np.median(widths(holes)) < params.min_gap_mm + 0.5
    long_side, short_side, angles = envelopes(holes)
    rows = long_side / short_side > 3
    assert rows.sum() >= 20
    off = np.abs((angles[rows] + 7.5) % 15 - 7.5)  # every row direction is a multiple of 15 degrees
    assert (off < 2).all()


def test_landscapes_differ() -> None:
    patterns = {generated(FarmlandParams(**SMALL, landscape=landscape)).holes for landscape in LANDSCAPES}
    assert len(patterns) == len(LANDSCAPES)


def test_meta_reports_effective_parameters() -> None:
    params = FarmlandParams(**SMALL, landscape="vineyard", road_mm=2.5, seed=3)
    pattern = generated(params)
    assert pattern.name == "farmland"
    assert {k: pattern.meta[k] for k in ("landscape", "field_mm", "road_mm", "seed", "holes")} == {
        "landscape": "vineyard",
        "field_mm": 20.0,
        "road_mm": 2.5,
        "seed": 3,
        "holes": len(pattern.holes),
    }
    assert pattern.meta["material"] == pytest.approx(material(params), abs=1e-3)


@pytest.mark.parametrize("landscape", LANDSCAPES)
def test_same_seed_is_deterministic_and_seed_changes_layout(landscape: str) -> None:
    a = generate(FarmlandParams(**SMALL, landscape=landscape, seed=5))
    assert a.holes == generate(FarmlandParams(**SMALL, landscape=landscape, seed=5)).holes
    assert a.holes != generate(FarmlandParams(**SMALL, landscape=landscape, seed=6)).holes


@pytest.mark.parametrize("landscape", LANDSCAPES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_seed_sweep_is_valid_or_raises(landscape: str, seed: int) -> None:
    params = FarmlandParams(**SMALL, landscape=landscape, seed=seed)
    try:
        generated(params)
    except ValueError:
        return
    small_validation(params)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"road_mm": 1.4}, "road_mm >= 1.5"),
        ({"field_mm": 10.0}, "field_mm >= 13.7"),
        ({"field_mm": 30.0}, "field_mm <= 25"),
        ({"road_mm": 6.0}, "road_mm <= 5"),
        ({"width_mm": 10.0}, "inner area"),
        ({"landscape": "desert"}, "unknown landscape"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(FarmlandParams(**{**SMALL, **override}))
