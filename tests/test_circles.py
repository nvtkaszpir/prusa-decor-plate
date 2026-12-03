import math
from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.circles import LEVEL_RATIO, CirclesParams, generate
from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ("packing", "apollonian")

VARIANTS = [
    CirclesParams(),
    CirclesParams(style="apollonian"),
    CirclesParams(**SMALL, style="apollonian", max_mm=12.0, min_mm=3.0, line_mm=2.5, seed=3),
    CirclesParams(**SMALL, max_mm=8.0, min_mm=1.6, line_mm=1.5, seed=7),
    CirclesParams(**SMALL, max_mm=100.0),
]


@cache
def cached(params: CirclesParams) -> Pattern:
    return generate(params)


def hole_geoms(params: CirclesParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in cached(params).holes])


def diameters(params: CirclesParams) -> np.ndarray:
    bounds = shapely.bounds(hole_geoms(params))
    return bounds[:, 2] - bounds[:, 0]


@pytest.mark.parametrize("params", VARIANTS)
def test_circles_are_inside_inner_area_and_separated_by_line_width(params: CirclesParams) -> None:
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    assert shapely.covers(inner.buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_diameters_stay_within_min_and_effective_max(params: CirclesParams) -> None:
    d = diameters(params)
    max_mm = cached(params).meta["max_mm"]
    assert max_mm == min(params.max_mm, params.width_mm - 2 * params.frame_mm, params.height_mm - 2 * params.frame_mm)
    assert d.min() >= params.min_mm - TOL
    assert d.max() <= max_mm + TOL


def test_packing_spans_the_size_range_and_covers_most_of_the_area() -> None:
    params = CirclesParams()
    d = diameters(params)
    assert math.isclose(d.max(), params.max_mm, abs_tol=TOL)
    assert d.min() < params.min_mm / LEVEL_RATIO
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    assert shapely.area(hole_geoms(params)).sum() > 0.65 * inner.area


@pytest.mark.parametrize("params", [CirclesParams(style="apollonian"), CirclesParams(**SMALL, style="apollonian")])
def test_apollonian_cells_hold_descartes_gaskets(params: CirclesParams) -> None:
    pattern = cached(params)
    d = diameters(params)
    cell = pattern.meta["cell_mm"]
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    cells = math.floor((x1 - x0) / cell + TOL) * math.floor((y1 - y0) / cell + TOL)
    # Each cell circle of radius R holds two halves (R / 2) and two circles of R / 3, all shrunk by line / 2.
    for unshrunk in (cell / 2, cell / 3):
        assert np.sum(np.abs(d - (unshrunk - params.line_mm)) < TOL) == 2 * cells
    assert math.isclose(d.max(), cell / 2 - params.line_mm, abs_tol=TOL)


@pytest.mark.parametrize("style", STYLES)
def test_seed_is_deterministic_and_changes_the_layout(style: str) -> None:
    params = CirclesParams(**SMALL, style=style)
    assert generate(params) == generate(params)
    assert generate(params).holes != generate(CirclesParams(**SMALL, style=style, seed=1)).holes


@pytest.mark.parametrize("style", STYLES)
def test_pattern_validates(style: str) -> None:
    params = CirclesParams() if style == "packing" else CirclesParams(**SMALL, style=style)
    report = validate(
        rasterize(cached(params), 200),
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
        ({"min_mm": 1.5}, "min_mm >= 1.51"),
        ({"max_mm": 1.8}, "max_mm >= 2"),
        ({"width_mm": 10.0}, "inner area"),
        ({"width_mm": 11.5}, "min_mm <= 1.5"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(CirclesParams(**{**SMALL, **override}))


def test_meta_reports_effective_params() -> None:
    pattern = cached(CirclesParams(**SMALL, max_mm=100.0))
    assert pattern.name == "circles"
    assert pattern.meta == {
        "style": "packing",
        "max_mm": 50.0,
        "min_mm": 2.0,
        "line_mm": 1.6,
        "seed": 0,
        "circles": len(pattern.holes),
    }
