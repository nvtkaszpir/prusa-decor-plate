import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.halftone import HalftoneParams, generate
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
FIELDS = ("radial", "linear", "wave", "ripple")

VARIANTS = [
    *(HalftoneParams(**SMALL, field=field) for field in FIELDS),
    HalftoneParams(**SMALL, pitch_mm=4.0, line_mm=1.5, min_dot_mm=1.5, field="ripple"),
    HalftoneParams(**SMALL, pitch_mm=9.0, line_mm=3.0, min_dot_mm=2.5, field="linear"),
]


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def split_dots(params: HalftoneParams) -> tuple[np.ndarray, np.ndarray]:
    """(full dots, edge pieces): full dots do not touch the inner rectangle's edge."""
    holes = hole_geoms(generate(params))
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    full = shapely.distance(inner.boundary, holes) > TOL
    return holes[full], holes[~full]


def centres_and_diameters(dots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bounds = shapely.bounds(dots)
    return shapely.get_coordinates(shapely.centroid(dots)), bounds[:, 2] - bounds[:, 0]


def field_dots(field: str) -> tuple[np.ndarray, np.ndarray]:
    return centres_and_diameters(split_dots(HalftoneParams(**SMALL, field=field))[0])


@pytest.mark.parametrize("params", VARIANTS)
def test_dots_are_valid_inside_inner_area_and_separated_by_line_width(params: HalftoneParams) -> None:
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    assert shapely.covers(inner.buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_dots_reach_min_dot_and_edge_pieces_are_opened(params: HalftoneParams) -> None:
    dots, edge = split_dots(params)
    _, diameters = centres_and_diameters(dots)
    assert dots.size
    assert diameters.min() >= params.min_dot_mm - TOL
    assert diameters.max() <= params.pitch_mm - params.line_mm + TOL
    radius = params.min_gap_mm / 2 - TOL
    for piece in edge:
        core = piece.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * piece.area


def test_each_field_yields_different_dot_sizes() -> None:
    sizes = {}
    for field in FIELDS:
        _, diameters = field_dots(field)
        assert np.ptp(diameters) > 1.0
        sizes[field] = tuple(np.round(np.sort(diameters), 3))
    assert len(set(sizes.values())) == len(FIELDS)


def test_radial_dots_shrink_away_from_centre() -> None:
    xy, d = field_dots("radial")
    r = np.hypot(xy[:, 0] - SMALL["width_mm"] / 2, xy[:, 1] - SMALL["height_mm"] / 2)
    assert np.corrcoef(r, d)[0, 1] < -0.99


def test_linear_dots_grow_along_the_diagonal() -> None:
    xy, d = field_dots("linear")
    assert np.corrcoef(xy.sum(axis=1), d)[0, 1] > 0.99


def test_wave_dot_size_depends_only_on_x() -> None:
    xy, d = field_dots("wave")
    columns = np.round(xy[:, 0], 2)
    for x in np.unique(columns):
        assert np.ptp(d[columns == x]) < TOL


def test_ripple_centre_dot_is_largest() -> None:
    params = HalftoneParams(**SMALL, field="ripple")
    xy, d = centres_and_diameters(split_dots(params)[0])
    centre = np.argmin(np.hypot(xy[:, 0] - SMALL["width_mm"] / 2, xy[:, 1] - SMALL["height_mm"] / 2))
    assert math.isclose(d[centre], params.pitch_mm - params.line_mm, abs_tol=TOL)
    assert d[centre] >= d.max() - TOL


@pytest.mark.parametrize("field", FIELDS)
def test_pattern_validates(field: str) -> None:
    params = HalftoneParams() if field == "ripple" else HalftoneParams(**SMALL, field=field)
    report = validate(
        rasterize(generate(params), 200),
        200,
        width_mm=params.width_mm,
        height_mm=params.height_mm,
        frame_mm=params.frame_mm,
    )
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"min_dot_mm": 1.0}, "min_gap"),
        ({"pitch_mm": 3.0}, "pitch_mm >= 3.4"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(HalftoneParams(**{**SMALL, **override}))


def test_default_meta() -> None:
    pattern = generate(HalftoneParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "halftone")
    assert pattern.meta == {"pitch_mm": 6.0, "line_mm": 1.8, "field": "ripple", "dots": len(pattern.holes)}
