import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.scales import OGIVE_RADIUS, ScalesParams, _scales, generate
from decor_plate.spec import Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ["scallop", "seigaiha", "pointed", "shingle", "nested"]


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def scales_with_centres(params: ScalesParams) -> list[tuple[shapely.Point, shapely.Geometry]]:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    return _scales(params, shapely.box(f, f, w - f, h - f))


def visible_scales(params: ScalesParams) -> list[shapely.Geometry]:
    return [scale for _, scale in scales_with_centres(params)]


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_simple_inside_the_frame_and_min_feature_apart(style: str) -> None:
    params = ScalesParams(**SMALL, style=style)
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(5, 5, 75, 55).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("style", ["scallop", "pointed"])
@pytest.mark.parametrize("radius_mm", [6.0, 12.0])
def test_visible_scales_tile_the_inner_area(radius_mm: float, style: str) -> None:
    scales = visible_scales(ScalesParams(**SMALL, radius_mm=radius_mm, style=style))
    inner_area = 70.0 * 50.0
    assert sum(scale.area for scale in scales) == pytest.approx(inner_area, rel=1e-6)
    assert shapely.union_all(scales).area == pytest.approx(inner_area, rel=1e-6)


def test_scallop_holes_are_scales_minus_outline() -> None:
    params = ScalesParams(**SMALL, style="scallop", radius_mm=10.0)
    holes = hole_geoms(generate(params))
    insets = [scale.buffer(-params.line_mm / 2 + TOL) for scale in visible_scales(params)]
    for hole in holes:
        # every hole sits inside exactly one scale, so neighbouring scales keep the black outline between them
        assert sum(inset.covers(hole) for inset in insets) == 1
    # a full scale has area radius^2; its hole is the scale shrunk by the outline and rounded
    assert shapely.area(holes).max() <= params.radius_mm**2


def test_seigaiha_bands_are_band_wide_arcs_inside_the_scale_outline() -> None:
    params = ScalesParams(**SMALL, radius_mm=15.0)
    pattern = generate(params)
    holes = hole_geoms(pattern)
    insets = shapely.union_all([scale.buffer(-params.line_mm / 2 + TOL) for scale in visible_scales(params)])
    assert shapely.covers(insets, holes).all()
    for hole in holes:
        assert hole.buffer(-(params.band_mm / 2 + TOL)).is_empty
        assert not hole.buffer(-(params.min_gap_mm / 2 - TOL)).is_empty
    # most scales hold several concentric bands
    assert pattern.meta["holes"] > 1.5 * pattern.meta["scales"]


def test_pointed_scales_end_in_an_upward_tip_above_the_centre() -> None:
    params = ScalesParams(**SMALL, style="pointed", radius_mm=10.0)
    r = params.radius_mm
    tip_height = math.sqrt(OGIVE_RADIUS**2 - (OGIVE_RADIUS - 1) ** 2) * r
    full = [(c, s) for c, s in scales_with_centres(params) if s.area == pytest.approx(r**2, rel=1e-6)]
    assert full
    for centre, scale in full:
        x0, y0, x1, _ = scale.bounds
        # the tip is the top of the arch, sqrt(3) radii above the centre (up to the polygon sagitta)
        # and narrower than a scallop's 2r
        assert y0 == pytest.approx(centre.y - tip_height, abs=1e-3 * r)
        assert scale.covers(shapely.Point(centre.x, y0 + TOL))
        assert not scale.covers(shapely.Point(centre.x + 0.1 * r, y0 + TOL))
        assert x1 - x0 < 1.6 * r


def test_shingle_holes_are_offset_rounded_bottom_rectangles() -> None:
    params = ScalesParams(**SMALL, style="shingle", radius_mm=8.0)
    r, line = params.radius_mm, params.line_mm
    holes = hole_geoms(generate(params))
    bounds = shapely.bounds(holes)
    width, height = bounds[:, 2] - bounds[:, 0], bounds[:, 3] - bounds[:, 1]
    # shingles clipped by the frame are smaller; every unclipped one has the full size
    full = holes[np.isclose(width, 2 * r - line, atol=TOL) & np.isclose(height, r - line, atol=TOL)]
    assert full.size >= 6
    for hole in full:
        x0, y0, x1, y1 = hole.bounds
        # small fillet at the top corners, large rounding at the bottom corners
        assert hole.covers(shapely.Point(x0 + 0.5, y0 + 0.5))
        assert hole.covers(shapely.Point(x1 - 0.5, y0 + 0.5))
        assert not hole.covers(shapely.Point(x0 + 0.5, y1 - 0.5))
        assert not hole.covers(shapely.Point(x1 - 0.5, y1 - 0.5))
    # rows are r apart and consecutive rows are shifted by half a shingle
    left_by_row: dict[float, set[float]] = {}
    for x0, y0, _, _ in shapely.bounds(full):
        left_by_row.setdefault(round(y0, 2), set()).add(round(x0 % (2 * r), 2))
    tops = sorted(left_by_row)
    assert len(tops) >= 2
    assert all(len(left_by_row[y]) == 1 for y in tops)
    for above, below in zip(tops, tops[1:], strict=False):
        assert below - above == pytest.approx(r, abs=TOL)
        (left_above,), (left_below,) = left_by_row[above], left_by_row[below]
        assert abs(left_above - left_below) == pytest.approx(r, abs=TOL)


def test_nested_scales_hold_a_bridged_band_and_a_core() -> None:
    params = ScalesParams(**SMALL, style="nested", radius_mm=15.0)
    r, line, band = params.radius_mm, params.line_mm, params.band_mm
    holes = hole_geoms(generate(params))
    full = [(c, s) for c, s in scales_with_centres(params) if s.area == pytest.approx(r**2, rel=1e-6)]
    assert full
    for centre, scale in full:
        inside = [h for h in holes if scale.buffer(-line / 2 + TOL).covers(h)]
        assert len(inside) == 2
        band_hole, core = sorted(inside, key=lambda h: -h.area)
        # the band runs along the top of the scale but the black bridge cuts it at the bottom centre
        assert band_hole.covers(shapely.Point(centre.x, centre.y - r + line / 2 + band / 2))
        assert not band_hole.intersects(shapely.Point(centre.x, centre.y - line / 2 - band / 2))
        # the core sits inside the band's arch, a full inner outline away from it
        assert core.distance(band_hole) >= line - TOL
        assert core.centroid.y < centre.y


def test_meta_reports_effective_params() -> None:
    pattern = generate(ScalesParams(**SMALL, style="scallop"))
    assert pattern.name == "scales"
    assert pattern.meta == {
        "style": "scallop",
        "radius_mm": 12.0,
        "line_mm": 1.8,
        "band_mm": 1.8,
        "corner_mm": 0.8,
        "scales": len(visible_scales(ScalesParams(**SMALL))),
        "holes": len(pattern.holes),
    }


def test_scallop_ignores_band_width() -> None:
    assert generate(ScalesParams(**SMALL, style="scallop", band_mm=1.0)).holes


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "line_mm >= 1.5"),
        ({"corner_mm": -0.5}, "corner_mm"),
        ({"radius_mm": 3.0}, "radius_mm >= 4.1"),
        ({"band_mm": 1.0}, "band_mm >= 1.8"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(ScalesParams(**{**SMALL, **override}))


def test_default_seigaiha_sheet_passes_validation() -> None:
    report = validate(rasterize(generate(ScalesParams()), 200), 200)
    assert report.ok, str(report)


def test_scallop_passes_validation() -> None:
    report = validate(rasterize(generate(ScalesParams(**SMALL, style="scallop")), 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", ["pointed", "shingle", "nested"])
def test_variant_passes_validation(style: str) -> None:
    report = validate(rasterize(generate(ScalesParams(style=style, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)
