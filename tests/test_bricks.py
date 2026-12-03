import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.bricks import BricksParams, _cells, _fit_course, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
BONDS = ["running", "stack", "flemish", "english", "basketweave"]


@pytest.mark.parametrize("bond", BONDS)
def test_cells_tile_inner_area_exactly(bond: str) -> None:
    params = BricksParams(**SMALL, bond=bond)
    cells = _cells(params, _fit_course(params))
    inner_area = (80.0 - 10.0) * (60.0 - 10.0)
    assert sum(c.area for c in cells) == pytest.approx(inner_area)
    assert shapely.union_all(cells).area == pytest.approx(inner_area)


def test_course_is_fitted_to_inner_height() -> None:
    params = BricksParams(**SMALL, course_mm=6.0)
    course = _fit_course(params)
    assert course >= 6.0
    assert (50.0 / course) == pytest.approx(round(50.0 / course))


@pytest.mark.parametrize("bond", BONDS)
def test_holes_are_separated_by_mortar(bond: str) -> None:
    params = BricksParams(**SMALL, bond=bond)
    holes = np.array([ShapelyPolygon(h) for h in generate(params).holes])
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


def test_flemish_course_alternates_headers_and_stretchers() -> None:
    params = BricksParams(**SMALL, bond="flemish")
    course = _fit_course(params)
    for row in range(2):
        y = 5.0 + (row + 0.5) * course
        widths = [
            c.bounds[2] - c.bounds[0]
            for c in sorted(_cells(params, course), key=lambda c: c.bounds[0])
            if c.bounds[1] < y < c.bounds[3]
        ][1:-1]  # drop the clipped end cells
        assert len(widths) >= 4
        assert all(w in (pytest.approx(16.0), pytest.approx(8.0)) for w in widths)
        assert all((a > 12.0) != (b > 12.0) for a, b in zip(widths, widths[1:]))


def test_english_courses_alternate_stretchers_and_headers() -> None:
    params = BricksParams(**SMALL, bond="english")
    course = _fit_course(params)
    cells = _cells(params, course)
    for row, expected in enumerate([16.0, 8.0, 16.0]):
        y = 5.0 + (row + 0.5) * course
        widths = sorted(c.bounds[2] - c.bounds[0] for c in cells if c.bounds[1] < y < c.bounds[3])
        assert widths[-1] == pytest.approx(expected)


@pytest.mark.parametrize(
    "overrides",
    [{"line_mm": 1.0}, {"corner_mm": -0.5}, {"course_mm": 2.5}, {"brick_mm": 6.0}],
)
def test_impossible_params_raise(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate(BricksParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(BricksParams(**SMALL))
    assert pattern.name == "bricks"
    assert pattern.meta["bond"] == "flemish"
    assert pattern.meta["course_mm"] == round(_fit_course(BricksParams(**SMALL)), 4)
    assert pattern.meta["bricks"] == len(pattern.holes)


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(BricksParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("bond", [b for b in BONDS if b != "flemish"])
def test_bond_passes_validation(bond: str) -> None:
    report = validate(rasterize(generate(BricksParams(**SMALL, bond=bond)), 200), 200, **SMALL)
    assert report.ok, str(report)
