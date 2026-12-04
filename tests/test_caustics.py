from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.caustics import CausticsParams, Style, generate
from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = list(get_args(Style))


@cache
def generated(params: CausticsParams) -> Pattern:
    return generate(params)


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def material_fraction(pattern: Pattern) -> float:
    inner = inner_box(pattern.width_mm, pattern.height_mm, CausticsParams().frame_mm)
    return 1 - shapely.area(hole_geoms(pattern)).sum() / inner.area


def orientation_coherence(pattern: Pattern) -> float:
    """Area-weighted alignment of the holes' long axes: 0 = no common direction, 1 = all parallel."""
    doubled, weights = [], []
    for hole in hole_geoms(pattern):
        ring = np.array(hole.exterior.coords) - np.array(hole.centroid.coords[0])
        xx, yy, xy = (ring[:, 0] ** 2).mean(), (ring[:, 1] ** 2).mean(), (ring[:, 0] * ring[:, 1]).mean()
        doubled.append(complex(xx - yy, 2 * xy) / (xx + yy))
        weights.append(hole.area)
    return float(abs(np.average(doubled, weights=weights)))


def nearest_gaps(pattern: Pattern) -> np.ndarray:
    """Distance from every hole to its nearest neighbour: the width of the black line beside it."""
    holes = hole_geoms(pattern)
    tree = shapely.STRtree(holes)
    gaps = []
    for i, hole in enumerate(holes):
        near = [j for j in tree.query(hole, predicate="dwithin", distance=10.0) if j != i]
        gaps.append(min(shapely.distance(holes[near], hole)))
    return np.array(gaps)


@pytest.mark.parametrize("style", STYLES)
def test_small_sheet_style_passes_validation(style: str) -> None:
    pattern = generated(CausticsParams(style=style, **SMALL))
    report = validate(rasterize(pattern, 200), 200, width_mm=SMALL["width_mm"], height_mm=SMALL["height_mm"])
    assert report.ok, str(report)


def test_default_sheet_passes_validation() -> None:
    pattern = generated(CausticsParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
    assert pattern.name == "caustics"
    assert pattern.meta["style"] == "pool"


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_simple_disjoint_wide_and_inside_the_frame(style: str) -> None:
    params = CausticsParams(style=style)
    holes = hole_geoms(generated(params))
    assert len(holes) > 20
    assert shapely.is_valid(holes).all()
    assert all(len(hole.interiors) == 0 for hole in holes)
    allowed = inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(TOL)
    assert shapely.covers(allowed, holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    radius = params.min_gap_mm / 2 - TOL
    for hole in holes:
        assert hole.buffer(-radius).buffer(radius).area >= 0.99 * hole.area


def test_ripples_cells_share_one_direction_pool_cells_do_not() -> None:
    ripples = orientation_coherence(generated(CausticsParams(style="ripples")))
    pool = orientation_coherence(generated(CausticsParams(style="pool")))
    assert ripples > 0.6
    assert ripples > 2 * pool


def test_sunlit_knots_add_black_beyond_the_plain_web() -> None:
    sunlit = generated(CausticsParams(style="sunlit"))
    assert material_fraction(sunlit) > 1.3 * material_fraction(generated(CausticsParams(style="pool")))


def test_shallow_lines_are_heavier() -> None:
    params = CausticsParams(style="shallow")
    pattern = generated(params)
    stroke = pattern.meta["stroke_mm"]
    assert stroke == pytest.approx(1.5 * params.line_mm)
    # holes of neighbouring cells are a stroke apart; only pieces of one split cell may come closer
    assert np.quantile(nearest_gaps(pattern), 0.1) >= stroke - TOL
    assert np.median(nearest_gaps(generated(CausticsParams(style="pool")))) < stroke - 0.5
    assert material_fraction(pattern) > material_fraction(generated(CausticsParams(style="pool")))


def test_cell_mm_sets_the_cell_density() -> None:
    fine = len(generated(CausticsParams()).holes)
    coarse = len(generated(CausticsParams(cell_mm=30.0)).holes)
    assert 0.3 < coarse / fine < 0.7  # (20 / 30) ** 2 = 0.44


def test_same_seed_is_deterministic_and_seed_changes_layout() -> None:
    a = generate(CausticsParams(seed=5, **SMALL))
    assert a.holes == generate(CausticsParams(seed=5, **SMALL)).holes
    assert a.holes != generate(CausticsParams(seed=6, **SMALL)).holes
    assert a.meta["seed"] == 5


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("seed", range(1, 5))
def test_seed_sweep_is_valid_or_raises(style: str, seed: int) -> None:
    try:
        pattern = generate(CausticsParams(style=style, seed=seed, line_mm=1.5, cell_mm=16.0, **SMALL))
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, width_mm=SMALL["width_mm"], height_mm=SMALL["height_mm"])
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.2}, "use line_mm >= 1.5"),
        ({"cell_mm": 8.0}, "use cell_mm >= 13.4"),
        ({"cell_mm": 8.0, "style": "shallow"}, "use cell_mm >= 17"),
        ({"cell_mm": 30.0}, "use cell_mm <= 25"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(CausticsParams(**{**SMALL, **override}))


@pytest.mark.parametrize(("style", "seed"), [("pool", 2), ("pool", 3), ("pool", 4), ("sunlit", 2)])
def test_closing_leaves_no_white_neck(style: Style, seed: int) -> None:
    """Closing once pinched sub-minimum white necks here (e.g. 1.35 mm); a careless fix left a material peninsula (pool, 4)."""
    assert validate_vector(generated(CausticsParams(style=style, seed=seed))).ok
