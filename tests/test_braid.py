from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.braid import BraidParams, Style, bridge_mm, generate, layout, strand_states
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES: tuple[Style, ...] = get_args(Style)
CROSSING_STYLES = tuple(s for s in STYLES if s != "rope_twist")


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def inside_inner(params: BraidParams, xy: np.ndarray, margin: float) -> bool:
    f = params.frame_mm + margin
    return f < xy[0] < params.width_mm - f and f < xy[1] < params.height_mm - f


@pytest.mark.parametrize("style", STYLES)
def test_small_sheet_passes_validation(style: Style) -> None:
    pattern = generate(BraidParams(**SMALL, style=style))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_sheet_passes_validation() -> None:
    pattern = generate(BraidParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_wide_separated_simple_and_inside_their_band(style: Style) -> None:
    params = BraidParams(**SMALL, style=style)
    pattern = generate(params)
    holes = hole_geoms(pattern)
    assert len(holes) > 10
    assert pattern.meta["dropped"] == 0
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    assert not shapely.is_empty(shapely.buffer(holes, -(params.min_gap_mm / 2 - TOL))).any()
    assert all(len(h.interiors) == 0 for h in holes)
    columns = shapely.union_all(
        [shapely.box(b.xc - params.band_mm / 2, 0, b.xc + params.band_mm / 2, params.height_mm) for b in layout(params)]
    )
    f = params.frame_mm
    assert shapely.covers(shapely.box(f, f, params.width_mm - f, params.height_mm - f), holes).all()
    assert shapely.covers(columns.buffer(TOL), holes).all()


@pytest.mark.parametrize("style", CROSSING_STYLES)
def test_every_strand_alternates_over_and_under(style: Style) -> None:
    bands = layout(BraidParams(**SMALL, style=style, seed=3))
    for band in bands:
        assert band.crossings
        for strand, states in zip(band.strands, strand_states(band.strands, band.crossings), strict=True):
            assert all(a != b for a, b in zip(states, states[1:]))
            if strand.closed:
                assert len(states) % 2 == 0
            if strand.tuck and len(states) == 2:
                assert states == [True, False]  # fishtail: over one strand, tuck under the next


@pytest.mark.parametrize("style", CROSSING_STYLES)
def test_crossings_are_white_with_black_bridges_across_the_under_strand(style: Style) -> None:
    params = BraidParams(**SMALL, style=style)
    white = shapely.union_all(hole_geoms(generate(params)))
    gap = params.strand_mm / 2 + bridge_mm(params) / 2  # middle of the bridge along the under-strand
    checked = 0
    for band in layout(params):
        for c in band.crossings:
            under, t = (c.b, c.tb) if c.a_over else (c.a, c.ta)
            strand = band.strands[under]
            centre = strand.point(t)
            if not inside_inner(params, centre, params.band_mm / 2):
                continue
            assert white.contains(Point(centre))
            for side in (-1.0, 1.0):
                bridge = centre + side * gap * strand.tangent(t)
                assert not white.contains(Point(bridge))
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("style", CROSSING_STYLES)
def test_pieces_follow_from_cutting_strands_at_under_crossings(style: Style) -> None:
    meta = generate(BraidParams(**SMALL, style=style)).meta
    # Each crossing inside the sheet cuts one strand; strands crossing the sheet edge add their end pieces.
    assert meta["crossings"] <= meta["pieces"] <= 2 * meta["crossings"]


def test_rope_twist_has_both_lays_and_no_crossings() -> None:
    bands = [b for seed in range(4) for b in layout(BraidParams(style="rope_twist", seed=seed))]
    assert {b.z_twist for b in bands} == {False, True}
    assert all(not b.strands and not b.crossings for b in bands)


def test_styles_differ() -> None:
    holes = {style: generate(BraidParams(**SMALL, style=style)).holes for style in STYLES}
    assert len(set(holes.values())) == len(STYLES)


def test_meta_reports_effective_parameters() -> None:
    pattern = generate(BraidParams(**SMALL))
    assert pattern.name == "braid"
    keys = ("style", "band_mm", "strand_mm", "bridge_mm", "bands", "band_pitch_mm", "seed", "width_mm")
    assert {k: pattern.meta[k] for k in keys} == {
        "style": "three_strand",
        "band_mm": 24.0,
        "strand_mm": 3.0,
        "bridge_mm": 1.75,
        "bands": 2,
        "band_pitch_mm": 35.0,
        "seed": 0,
        "width_mm": 80.0,
    }


@pytest.mark.parametrize("style", STYLES)
def test_same_seed_is_deterministic_and_seed_changes_layout(style: Style) -> None:
    a = generate(BraidParams(**SMALL, style=style, seed=5))
    assert a.holes == generate(BraidParams(**SMALL, style=style, seed=5)).holes
    assert a.holes != generate(BraidParams(**SMALL, style=style, seed=6)).holes


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("seed", range(1, 4))
def test_seed_sweep_stays_valid(style: Style, seed: int) -> None:
    params = BraidParams(**SMALL, style=style, seed=seed, band_mm=20.0, strand_mm=2.4)
    try:
        pattern = generate(params)
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"strand_mm": 1.0}, "strand_mm >= 1.6"),
        ({"band_mm": 10.0}, "band_mm >= 17.3"),
        ({"band_mm": 20.0, "style": "chain_braid"}, "band_mm >= 23"),
        ({"band_mm": 60.0}, "band_mm <= 50"),
        ({"style": "zigzag"}, "style"),
        ({"width_mm": 10.0}, "inner"),
        ({"width_mm": SHEET_WIDTH_MM, "height_mm": SHEET_HEIGHT_MM, "band_mm": 240.0, "strand_mm": 1.6}, "material"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(BraidParams(**{**SMALL, **override}))
