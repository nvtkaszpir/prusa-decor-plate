from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.hatching import HatchingParams, generate
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ("spheres", "cross_hatch", "contour_hatch", "stipple_hatch", "engraving")


@cache
def generated(params: HatchingParams) -> Pattern:
    return generate(params)


def hole_geoms(params: HatchingParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generated(params).holes])


def material(params: HatchingParams) -> float:
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    return 1 - shapely.area(hole_geoms(params)).sum() / inner.area


def small_validation(params: HatchingParams) -> str:
    report = validate(rasterize(generated(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)
    return str(report)


@pytest.mark.parametrize("style", STYLES)
def test_small_sheet_style_passes_validation(style: str) -> None:
    small_validation(HatchingParams(**SMALL, style=style))


def test_full_sheet_contour_hatch_passes_vector_validation() -> None:
    # Two feature-size black disks that barely overlap used to leave a 1.37 mm material neck.
    report = validate_vector(generated(HatchingParams(style="contour_hatch")))
    assert report.ok, str(report)


def test_default_sheet_passes_validation() -> None:
    pattern = generate(HatchingParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_simple_wide_separated_and_inside_the_frame(style: str) -> None:
    params = HatchingParams(**SMALL, style=style)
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


def test_spheres_leave_highlights_between_rank_thinned_lines() -> None:
    params = HatchingParams(**SMALL, style="spheres")
    areas = shapely.area(hole_geoms(params))
    assert len(areas) >= 15
    assert areas.max() > 50  # a highlight spanning several hatch lines left out on the lit side
    assert 0.25 < material(params) < 0.5


def test_cross_hatch_crossings_cut_the_paper_into_many_small_cells() -> None:
    params = HatchingParams(**SMALL, style="cross_hatch")
    holes = hole_geoms(params)
    assert len(holes) >= 40
    # The darkest third is cut into small triangles by three crossing layers.
    assert (shapely.area(holes) < 20).sum() >= 20
    assert 0.35 < material(params) < 0.65


def test_contour_hatch_is_open_line_work() -> None:
    params = HatchingParams(**SMALL, style="contour_hatch")
    assert 0.12 < material(params) < 0.4
    assert material(params) < material(HatchingParams(**SMALL, style="cross_hatch"))


def test_stipple_strokes_are_short_white_dashes_one_line_apart() -> None:
    params = HatchingParams(**SMALL, style="stipple_hatch")
    holes = hole_geoms(params)
    assert len(holes) >= 20
    widths = 2 * shapely.area(holes) / shapely.length(holes)
    assert np.median(widths) < params.pitch_mm - params.line_mm + 0.1
    corners = shapely.get_coordinates(shapely.oriented_envelope(holes)).reshape(-1, 5, 2)
    sides = np.linalg.norm(corners[:, 1:3] - corners[:, 0:2], axis=2)
    assert np.median(sides.max(axis=1) / sides.min(axis=1)) > 2
    assert material(params) > 0.6


def test_engraving_lines_run_across_the_sheet() -> None:
    params = HatchingParams(**SMALL, style="engraving")
    holes = hole_geoms(params)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    spans = shapely.bounds(holes)[:, 2] - shapely.bounds(holes)[:, 0]
    across = spans > 0.9 * (inner.bounds[2] - inner.bounds[0])
    assert across.sum() >= 5
    assert 0.35 < material(params) < 0.7


def test_styles_differ() -> None:
    assert len({generated(HatchingParams(**SMALL, style=style)).holes for style in STYLES}) == len(STYLES)


def test_meta_reports_effective_parameters() -> None:
    params = HatchingParams(**SMALL, style="cross_hatch", pitch_mm=4.0, line_mm=1.8, seed=3)
    pattern = generated(params)
    assert pattern.name == "hatching"
    assert {k: pattern.meta[k] for k in ("style", "pitch_mm", "line_mm", "seed", "holes")} == {
        "style": "cross_hatch",
        "pitch_mm": 4.0,
        "line_mm": 1.8,
        "seed": 3,
        "holes": len(pattern.holes),
    }
    assert pattern.meta["material"] == pytest.approx(material(params), abs=1e-3)


@pytest.mark.parametrize("style", ["spheres", "contour_hatch", "stipple_hatch"])
def test_same_seed_is_deterministic_and_seed_changes_layout(style: str) -> None:
    a = generate(HatchingParams(**SMALL, style=style, seed=5))
    assert a.holes == generate(HatchingParams(**SMALL, style=style, seed=5)).holes
    assert a.holes != generate(HatchingParams(**SMALL, style=style, seed=6)).holes


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_seed_sweep_is_valid_or_raises(style: str, seed: int) -> None:
    params = HatchingParams(**SMALL, style=style, seed=seed)
    try:
        generated(params)
    except ValueError:
        return
    small_validation(params)


@pytest.mark.parametrize("style", ["spheres", "engraving"])
def test_coarser_lines_pass_validation(style: str) -> None:
    small_validation(HatchingParams(**SMALL, style=style, pitch_mm=5.0, line_mm=2.2))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.4}, "line_mm >= 1.5"),
        ({"pitch_mm": 3.3}, "pitch_mm >= 3.6"),
        ({"pitch_mm": 6.0}, "pitch_mm <= 5"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(HatchingParams(**{**SMALL, **override}))
