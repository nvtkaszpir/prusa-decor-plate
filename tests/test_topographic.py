import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.topographic import TopographicParams, generate
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}

VARIANTS = [
    TopographicParams(**SMALL, dash_mm=15.0),
    TopographicParams(**SMALL, spacing_mm=4.0, band_mm=2.0, dash_mm=10.0, scale_mm=40.0, seed=3),
    TopographicParams(**SMALL, spacing_mm=3.5, band_mm=1.6, dash_mm=8.0, bridge_mm=1.5, scale_mm=30.0, seed=7),
]


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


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


@pytest.mark.parametrize("params", VARIANTS)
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
