import math

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.chainmail import ChainmailParams, generate
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}

VARIANTS = [
    ChainmailParams(**SMALL),
    ChainmailParams(**SMALL, ring_mm=20.0, band_mm=1.6, pitch_mm=21.6, bridge_mm=1.5, corner_mm=0.5),
    ChainmailParams(**SMALL, ring_mm=40.0, band_mm=3.0, pitch_mm=44.0, bridge_mm=2.0, corner_mm=1.0),
]


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes], dtype=object)


@pytest.mark.parametrize("params", VARIANTS)
def test_arcs_are_simply_connected_and_inside_the_frame(params: ChainmailParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f).buffer(TOL), holes).all()


@pytest.mark.parametrize("params", VARIANTS)
def test_arcs_are_separated_by_min_feature(params: ChainmailParams) -> None:
    holes = hole_geoms(generate(params))
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_rings_are_cut_into_band_wide_arcs(params: ChainmailParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    outer = params.ring_mm / 2
    quarter_ring = math.pi * (outer**2 - (outer - params.band_mm) ** 2) / 4
    for hole in hole_geoms(generate(params)):
        core = hole.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * hole.area
        assert hole.buffer(-(params.band_mm / 2 + TOL)).is_empty
        # four under-crossings per ring leave arcs shorter than a quarter ring
        assert hole.area < quarter_ring


def test_weave_is_symmetric_under_half_turn_about_the_sheet_centre() -> None:
    params = VARIANTS[0]
    white = shapely.union_all(hole_geoms(generate(params)))
    turned = affinity.rotate(white, 180, origin=(params.width_mm / 2, params.height_mm / 2))
    assert white.symmetric_difference(turned).area < 0.01 * white.area


def test_meta_reports_effective_parameters() -> None:
    pattern = generate(VARIANTS[0])
    assert pattern.name == "chainmail"
    assert pattern.meta == {
        "ring_mm": 28.0,
        "band_mm": 2.0,
        "pitch_mm": 30.0,
        "bridge_mm": 1.6,
        "corner_mm": 0.6,
        "arcs": len(pattern.holes),
    }


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"bridge_mm": 1.0}, "bridge_mm >= 1.5"),
        ({"band_mm": 1.5}, "band_mm >= 1.6"),
        ({"corner_mm": 1.0}, "band_mm >= 2.1"),
        ({"corner_mm": -1.0}, "corner_mm must be >= 0"),
        ({"ring_mm": 20.0}, "ring_mm >= 22.8"),
        ({"pitch_mm": 29.0}, "pitch_mm >= 29.5"),
        ({"pitch_mm": 32.0}, "pitch_mm <= 31.67"),
        ({"height_mm": 30.0}, "height_mm >= 38"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(ChainmailParams(**{**SMALL, **override}))


def test_default_sheet_passes_validation() -> None:
    pattern = generate(ChainmailParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
