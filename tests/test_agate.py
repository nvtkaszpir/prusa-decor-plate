from typing import get_args

import numpy as np
import pytest
import shapely
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.agate import GEODE_RINGS, GRID_MM, JASPER_SPOT, AgateParams, Field, Stone, _field, generate
from decor_plate.geometry import inner_bounds
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STONES: tuple[str, ...] = get_args(Stone)


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def grid_field(params: AgateParams) -> tuple[np.ndarray, np.ndarray, Field]:
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    x = np.linspace(x0, x1, round((x1 - x0) / GRID_MM) + 1)
    y = np.linspace(y0, y1, round((y1 - y0) / GRID_MM) + 1)
    return x, y, _field(params, x, y)


def field_at(x: np.ndarray, y: np.ndarray, z: np.ndarray, holes: np.ndarray) -> np.ndarray:
    """Field value at the grid point nearest to a point inside each hole."""
    points = shapely.point_on_surface(holes)
    cols = np.clip(np.round((shapely.get_x(points) - x[0]) / GRID_MM).astype(int), 0, len(x) - 1)
    rows = np.clip(np.round((shapely.get_y(points) - y[0]) / GRID_MM).astype(int), 0, len(y) - 1)
    return z[rows, cols]


@pytest.mark.parametrize("stone", STONES)
def test_stone_passes_validation(stone: str) -> None:
    pattern = generate(AgateParams(stone=stone, **SMALL))
    assert pattern.meta["stone"] == stone
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_sheet_passes_validation() -> None:
    pattern = generate(AgateParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


def test_sheet_254x241_passes_vector_validation() -> None:
    # A tight closed band at this size used to curl around black behind a sub-1.5 mm bridge.
    assert validate_vector(generate(AgateParams(width_mm=254.0, height_mm=241.0))).ok


@pytest.mark.parametrize("stone", STONES)
def test_holes_are_simply_connected_separated_and_inside_the_frame(stone: str) -> None:
    params = AgateParams(stone=stone, seed=2, **SMALL)
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(5, 5, 75, 55).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


def test_agate_bands_stay_inside_separate_nodules() -> None:
    params = AgateParams()
    x, y, field = grid_field(params)
    pattern = generate(params)
    _, nodules = ndimage.label(field.z > 0.1)
    assert nodules >= 3
    assert (field.z < 0.1).mean() > 0.1  # black matrix between the nodules
    assert (field_at(x, y, field.z, hole_geoms(pattern)) > 0).all()


def test_malachite_has_bullseye_cores_and_eccentric_flames() -> None:
    params = AgateParams(stone="malachite")
    x, y, field = grid_field(params)
    holes = hole_geoms(generate(params))
    inside_cores = field_at(x, y, field.z, holes) < 0
    assert inside_cores.sum() >= 3
    # The growth bias makes fronts advance faster on one side: band spacing differs by direction.
    gy, gx = np.gradient(field.z, GRID_MM)
    slope = np.hypot(gx, gy)[field.z > 0]
    assert np.percentile(slope, 90) > 1.5 * np.percentile(slope, 10)


def test_onyx_layers_are_nearly_parallel() -> None:
    _, _, field = grid_field(AgateParams(stone="onyx"))
    gy, gx = np.gradient(field.z)
    weight = np.hypot(gx, gy)
    alignment = abs((weight * np.exp(2j * np.arctan2(gy, gx))).sum()) / weight.sum()
    assert alignment > 0.85
    lines = hole_geoms(generate(AgateParams(stone="onyx")))
    assert np.median(shapely.length(lines)) > 30  # long dashes, not loops


def test_geode_cavity_is_one_jagged_hole_ringed_by_bands() -> None:
    pattern = generate(AgateParams(stone="geode"))
    holes = hole_geoms(pattern)
    areas = shapely.area(holes)
    cavities = holes[areas > 300]
    assert len(cavities) == pattern.meta["bodies"]
    for cavity in cavities:
        assert cavity.convex_hull.area > 1.05 * cavity.area  # crystal teeth notch the wall
        rings = holes[(areas <= 300) & shapely.dwithin(holes, cavity, (GEODE_RINGS + 1) * 6.0)]
        assert len(rings) >= GEODE_RINGS


def test_jasper_orbs_have_round_spots() -> None:
    params = AgateParams(stone="jasper")
    pattern = generate(params)
    holes = hole_geoms(pattern)
    roundness = 4 * np.pi * shapely.area(holes) / shapely.length(holes) ** 2
    max_spot = np.pi * (JASPER_SPOT[1] * params.spacing_mm) ** 2
    spots = (roundness > 0.95) & (shapely.area(holes) <= max_spot)
    assert spots.sum() >= 0.7 * pattern.meta["bodies"]


def test_meta_reports_effective_parameters() -> None:
    pattern = generate(AgateParams(**SMALL))
    meta = pattern.meta
    assert pattern.name == "agate"
    assert meta["holes"] == len(pattern.holes)
    assert {k: meta[k] for k in ("stone", "spacing_mm", "band_mm", "bridge_mm", "seed")} == {
        "stone": "agate",
        "spacing_mm": 4.0,
        "band_mm": 1.8,
        "bridge_mm": 2.0,
        "seed": 0,
    }
    assert meta["interval"] >= 4.0


@pytest.mark.parametrize("stone", STONES)
def test_same_seed_is_deterministic_and_seed_changes_layout(stone: str) -> None:
    a = generate(AgateParams(stone=stone, seed=5, **SMALL))
    assert a.holes == generate(AgateParams(stone=stone, seed=5, **SMALL)).holes
    assert a.holes != generate(AgateParams(stone=stone, seed=6, **SMALL)).holes


@pytest.mark.parametrize("stone", STONES)
@pytest.mark.parametrize("seed", [1, 3, 4])
def test_seed_sweep_is_valid_or_raises(stone: str, seed: int) -> None:
    try:
        pattern = generate(AgateParams(stone=stone, seed=seed, **SMALL))
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"band_mm": 1.0}, "min_gap"),
        ({"spacing_mm": 3.0}, "spacing_mm >= 3.3"),
        ({"bridge_mm": 1.0}, "bridge_mm >= 1.5"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(AgateParams(**{**SMALL, **override}))
