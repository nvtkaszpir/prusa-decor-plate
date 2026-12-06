import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds
from decor_plate.knotwood import KnotwoodParams, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
PUPILS = ["glint", "solid", "none"]


def hole_geoms(params: KnotwoodParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def test_grain_runs_edge_to_edge() -> None:
    params = KnotwoodParams(**SMALL)
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    bounds = shapely.bounds(hole_geoms(params))
    across = (bounds[:, 0] < x0 + 0.5) & (bounds[:, 2] > x1 - 0.5)
    assert across.sum() >= 0.8 * (y1 - y0) / params.pitch_mm


def test_glint_cuts_highlights_into_large_pupils() -> None:
    glint = hole_geoms(KnotwoodParams(pupil="glint"))
    solid = hole_geoms(KnotwoodParams(pupil="solid"))
    extra = len(glint) - len(solid)
    assert extra >= 2
    assert np.sort(shapely.area(glint))[:extra].max() < 10.0


def test_empty_eyes_leave_more_white_than_pupils() -> None:
    none = shapely.area(hole_geoms(KnotwoodParams(**SMALL, pupil="none"))).sum()
    solid = shapely.area(hole_geoms(KnotwoodParams(**SMALL, pupil="solid"))).sum()
    assert none > solid


@pytest.mark.parametrize("pupil", PUPILS)
def test_holes_are_separated_by_line_width(pupil: str) -> None:
    params = KnotwoodParams(**SMALL, pupil=pupil)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"line_mm": 1.0}, "line_mm"),
        ({"pitch_mm": 3.5}, "pitch_mm >= 3.6"),
        ({"knots": -1}, "knots"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(KnotwoodParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(KnotwoodParams(**SMALL, knots=2, pupil="solid", seed=3))
    assert pattern.name == "knotwood"
    assert pattern.meta == {
        "knots": 2,
        "pitch_mm": 4.0,
        "line_mm": 1.5,
        "pupil": "solid",
        "seed": 3,
        "holes": len(pattern.holes),
    }


def test_default_pattern_places_every_knot_and_passes_validation() -> None:
    p = KnotwoodParams()
    pattern = generate(p)
    assert pattern.meta["knots"] == p.knots
    report = validate(rasterize(pattern, 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("overrides", [{"pupil": "solid"}, {"pupil": "none"}, {"seed": 1}, {"pitch_mm": 3.6}])
def test_small_variants_pass_validation(overrides: dict[str, object]) -> None:
    report = validate(rasterize(generate(KnotwoodParams(**SMALL, **overrides)), 200), 200, **SMALL)
    assert report.ok, str(report)
