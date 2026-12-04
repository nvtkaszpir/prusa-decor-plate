import numpy as np
import pytest
import shapely
from scipy import ndimage
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.topographic import GRID_MM, TopographicParams, _terrain, generate
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}

VARIANTS = [
    TopographicParams(**SMALL, dash_mm=15.0),
    TopographicParams(**SMALL, spacing_mm=4.0, band_mm=2.0, dash_mm=10.0, scale_mm=40.0, seed=3),
    TopographicParams(**SMALL, spacing_mm=3.5, band_mm=1.6, dash_mm=8.0, bridge_mm=1.5, scale_mm=30.0, seed=7),
    TopographicParams(**SMALL, dash_mm=15.0, terrain="ridges"),
    TopographicParams(**SMALL, dash_mm=15.0, terrain="islands"),
    TopographicParams(**SMALL, dash_mm=15.0, terrain="crater"),
]
# Contours cross the sharp crests of ridged terrain at acute V bends, where the band is locally wider.
SMOOTH_VARIANTS = [p for p in VARIANTS if p.terrain != "ridges"]


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def terrain(params: TopographicParams) -> np.ndarray:
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    x = np.linspace(x0, x1, round((x1 - x0) / GRID_MM) + 1)
    y = np.linspace(y0, y1, round((y1 - y0) / GRID_MM) + 1)
    return _terrain(params, x, y, np.random.default_rng(params.seed))


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_simply_connected_and_inside_the_frame(params: TopographicParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f).buffer(TOL), holes).all()


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_separated_by_min_feature(params: TopographicParams) -> None:
    holes = hole_geoms(generate(params))
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", SMOOTH_VARIANTS)
def test_holes_are_dashes_at_least_min_gap_wide_and_at_most_band_wide(params: TopographicParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    period = params.dash_mm + params.bridge_mm
    for hole in hole_geoms(generate(params)):
        core = hole.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * hole.area
        # A disk wider than the band only fits at a sharp bend of the band (<= 0.586 band for a right angle).
        assert hole.buffer(-0.6 * params.band_mm).is_empty
        assert hole.length / 2 <= 1.5 * period + params.band_mm


def test_meta_reports_effective_parameters() -> None:
    params = VARIANTS[0]
    pattern = generate(params)
    meta = pattern.meta
    assert pattern.name == "topographic"
    assert meta["dashes"] == len(pattern.holes)
    assert {k: meta[k] for k in ("spacing_mm", "band_mm", "dash_mm", "bridge_mm", "scale_mm", "seed")} == {
        "spacing_mm": 5.0,
        "band_mm": 1.8,
        "dash_mm": 15.0,
        "bridge_mm": 2.0,
        "scale_mm": 70.0,
        "seed": 0,
    }
    interval, levels = meta["interval"], meta["levels"]
    assert isinstance(interval, float) and isinstance(levels, int)
    assert 0 < interval * levels < 1


def test_same_seed_is_deterministic_and_seed_changes_layout() -> None:
    a = generate(TopographicParams(**SMALL, dash_mm=15.0, seed=5))
    assert a.holes == generate(TopographicParams(**SMALL, dash_mm=15.0, seed=5)).holes
    assert a.holes != generate(TopographicParams(**SMALL, dash_mm=15.0, seed=6)).holes


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"band_mm": 1.0}, "min_gap"),
        ({"spacing_mm": 3.0}, "spacing_mm >= 3.3"),
        ({"bridge_mm": 1.0}, "bridge_mm"),
        ({"dash_mm": 1.0}, "dash_mm >= "),
        ({"scale_mm": 10.0}, "scale_mm >= "),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(TopographicParams(**{**SMALL, **override}))


def test_default_sheet_passes_validation() -> None:
    pattern = generate(TopographicParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    "params",
    [
        TopographicParams(**SMALL, terrain="ridges"),
        TopographicParams(**SMALL, terrain="islands"),
        TopographicParams(**SMALL, terrain="crater"),
    ],
)
def test_terrain_passes_validation(params: TopographicParams) -> None:
    pattern = generate(params)
    assert pattern.meta["terrain"] == params.terrain
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    "params",
    [
        # A dash curled around a small hilltop left the black inside on a neck just under 1.5 mm.
        TopographicParams(terrain="islands", seed=1),
    ],
)
def test_full_sheet_seed_passes_vector_validation(params: TopographicParams) -> None:
    report = validate_vector(generate(params))
    assert report.ok, str(report)


def test_ridges_run_along_one_strike() -> None:
    # Stretched ridges make the slope directions (mod 180 degrees) agree; isotropic hills would not.
    gy, gx = np.gradient(terrain(TopographicParams(**SMALL, terrain="ridges")))
    weight = np.hypot(gx, gy)
    alignment = abs((weight * np.exp(2j * np.arctan2(gy, gx))).sum()) / weight.sum()
    assert alignment > 0.5


def test_islands_rise_from_a_flat_sea() -> None:
    z = terrain(TopographicParams(**SMALL, terrain="islands", scale_mm=25.0, seed=1))
    assert (z == 0).mean() > 0.4
    _, islands = ndimage.label(z > 0)
    assert islands >= 2


def test_crater_rim_encloses_a_caldera() -> None:
    z = terrain(TopographicParams(**SMALL, terrain="crater"))
    low, count = ndimage.label(z < 0.7)
    border = np.unique(np.concatenate([low[0], low[-1], low[:, 0], low[:, -1]]))
    enclosed = np.setdiff1d(np.arange(1, count + 1), border)
    assert enclosed.size
    assert max(np.sum(low == i) for i in enclosed) * GRID_MM**2 > 100.0
