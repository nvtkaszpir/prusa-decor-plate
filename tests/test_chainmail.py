import math

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point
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
NEW_WEAVES = ["japanese6in1", "japanese4in1", "byzantine"]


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
        "weave": "european4in1",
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
        ({"weave": "japanese6in1", "pitch_mm": 29.0}, "pitch_mm >= 29.5"),
        ({"weave": "japanese4in1", "ring_mm": 10.0}, "leaves no room for japanese4in1 large rings"),
        ({"weave": "byzantine", "pitch_mm": 32.0}, "byzantine: linked rings .* too far or too close"),
        ({"weave": "byzantine", "pitch_mm": 29.0}, "byzantine: unlinked rings"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(ChainmailParams(**{**SMALL, **override}))


def test_default_sheet_passes_validation() -> None:
    pattern = generate(ChainmailParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("weave", NEW_WEAVES)
def test_weave_passes_validation(weave: str) -> None:
    pattern = generate(ChainmailParams(weave=weave, width_mm=80.0, height_mm=60.0))
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize("weave", NEW_WEAVES)
def test_weave_arcs_are_separated_band_wide_and_simply_connected(weave: str) -> None:
    params = ChainmailParams(weave=weave, **SMALL)
    holes = hole_geoms(generate(params))
    assert holes.size
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    # an uncut ring would be filled into a disk, far wider than the band
    assert shapely.is_empty(shapely.buffer(holes, -(params.band_mm / 2 + TOL))).all()


def white_share(pattern: Pattern, x: float, y: float, radius: float) -> float:
    """Share of the circle of ``radius`` around ``(x, y)`` that runs through white arcs."""
    circle = Point(x, y).buffer(radius, quad_segs=64).exterior
    return circle.intersection(shapely.union_all(hole_geoms(pattern))).length / circle.length


@pytest.mark.parametrize(("weave", "spokes"), [("japanese6in1", 6), ("japanese4in1", 4)])
def test_japanese_large_ring_holds_a_connector_on_every_spoke(weave: str, spokes: int) -> None:
    params = ChainmailParams(weave=weave, width_mm=130.0, height_mm=130.0)
    pattern = generate(params)
    large = float(pattern.meta["large_ring_mm"])  # type: ignore[arg-type]
    # large rings link connectors pitch away and stay min_feature apart on the 2 * pitch lattice
    assert params.ring_mm < large <= 2 * params.pitch_mm - params.min_feature_mm
    mid, small = params.band_mm / 2, params.ring_mm / 2
    assert white_share(pattern, 65.0, 65.0, large / 2 - mid) > 0.6
    for k in range(2 * spokes):
        angle = math.pi * k / spokes
        x, y = 65.0 + params.pitch_mm * math.cos(angle), 65.0 + params.pitch_mm * math.sin(angle)
        share = white_share(pattern, x, y, small - mid)
        # connectors sit on the spokes only, not between them
        assert share > 0.6 if k % 2 == 0 else share < 0.4, (k, share)


def test_byzantine_rows_of_rosettes_joined_by_connectors() -> None:
    params = ChainmailParams(weave="byzantine", width_mm=200.0, height_mm=200.0)
    pattern = generate(params)
    petal, link = params.pitch_mm / 2, params.pitch_mm / math.sqrt(2)
    period, row = 2 * (petal + link), 1.5 * params.pitch_mm
    mid = params.ring_mm / 2 - params.band_mm / 2
    rings = [
        *[(100.0 + dx, 100.0 + dy) for dx, dy in ((petal, 0), (0, -petal), (-petal, 0), (0, petal))],
        (100.0 + petal + link, 100.0),
        (100.0 - petal - link, 100.0),
        # the next row is offset by half a unit: a connector sits right below the rosette
        (100.0, 100.0 + row),
        (100.0 + period / 2 - petal, 100.0 + row),
    ]
    for x, y in rings:
        assert white_share(pattern, x, y, mid) > 0.6, (x, y)
    # rosette centres of both rows are empty
    for x, y in ((100.0, 100.0), (100.0 + period / 2, 100.0 + row)):
        assert white_share(pattern, x, y, mid) < 0.4, (x, y)
