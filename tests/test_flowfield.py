import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.flowfield import STEP_MM, FlowfieldParams, _streamlines, generate
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}

VARIANTS = [
    FlowfieldParams(**SMALL),
    FlowfieldParams(**SMALL, band_mm=2.0, spacing_mm=3.5, scale_mm=30.0, min_length_mm=5.0, seed=3),
    FlowfieldParams(**SMALL, band_mm=1.6, spacing_mm=3.1, scale_mm=40.0, seed=7),
]


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_simply_connected_and_inside_the_frame(params: FlowfieldParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f).buffer(TOL), holes).all()


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_separated_by_min_feature(params: FlowfieldParams) -> None:
    holes = hole_geoms(generate(params))
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_bands_at_least_min_gap_and_at_most_band_wide(params: FlowfieldParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    for hole in hole_geoms(generate(params)):
        core = hole.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * hole.area
        assert hole.buffer(-0.6 * params.band_mm).is_empty


@pytest.mark.parametrize("params", VARIANTS)
def test_streamlines_keep_spacing_from_each_other_and_from_their_own_distant_parts(params: FlowfieldParams) -> None:
    lines = _streamlines(params, np.random.default_rng(params.seed))
    geoms = np.array([shapely.LineString(line) for line in lines])
    assert (shapely.length(geoms) >= params.min_length_mm - TOL).all()
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=params.spacing_mm - TOL)
    assert np.array_equal(left, right)
    # Parts of one line more than two spacings apart along it stay a spacing apart (no curl back).
    far = int(np.ceil(2 * params.spacing_mm / STEP_MM))
    for line in lines:
        points = np.array(line)
        gaps = np.hypot(*(points[:, None, :] - points[None, :, :]).transpose(2, 0, 1))
        i, j = np.triu_indices(len(points), far)
        assert (gaps[i, j] >= params.spacing_mm - TOL).all()


def test_meta_reports_effective_parameters() -> None:
    pattern = generate(VARIANTS[1])
    assert pattern.name == "flowfield"
    assert pattern.meta == {
        "bands": len(pattern.holes),
        "band_mm": 2.0,
        "spacing_mm": 3.5,
        "scale_mm": 30.0,
        "min_length_mm": 5.0,
        "seed": 3,
    }


def test_same_seed_is_deterministic_and_seed_changes_layout() -> None:
    a = generate(FlowfieldParams(**SMALL, seed=5))
    assert a.holes == generate(FlowfieldParams(**SMALL, seed=5)).holes
    assert a.holes != generate(FlowfieldParams(**SMALL, seed=6)).holes


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"band_mm": 1.0}, "min_gap"),
        ({"spacing_mm": 3.0}, "spacing_mm >= 3.3"),
        ({"scale_mm": 20.0}, "scale_mm >= 32"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(FlowfieldParams(**{**SMALL, **override}))


def test_default_sheet_passes_validation() -> None:
    pattern = generate(FlowfieldParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
