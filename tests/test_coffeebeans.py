from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.coffeebeans import (
    ASPECT,
    Bean,
    CoffeebeansParams,
    Layout,
    bean_footprint,
    bean_holes,
    bean_sites,
    generate,
)
from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
LAYOUTS: tuple[str, ...] = get_args(Layout)
BEANS: tuple[str, ...] = get_args(Bean)

VARIANTS = [
    *(CoffeebeansParams(**SMALL, layout=layout, bean=bean) for layout in LAYOUTS for bean in BEANS),
    CoffeebeansParams(**SMALL, layout="rows", angle_deg=30.0, seed=3),
    CoffeebeansParams(**SMALL, layout="basket", bean="outline", angle_deg=45.0, seed=4),
    CoffeebeansParams(**SMALL, size_mm=26.0, line_mm=2.5, gap_mm=1.5, seed=2),
    CoffeebeansParams(**SMALL, size_mm=9.8, seed=1),
    CoffeebeansParams(**SMALL, bean="outline", size_mm=15.2, seed=1),
]

# What `decor-plate all --variants` renders: the defaults and each option changed on its own.
CLI_JOBS = [
    CoffeebeansParams(),
    *(CoffeebeansParams(layout=layout) for layout in LAYOUTS[1:]),
    *(CoffeebeansParams(bean=bean) for bean in BEANS[1:]),
]


@cache
def generated(params: CoffeebeansParams) -> Pattern:
    return generate(params)


def hole_geoms(params: CoffeebeansParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generated(params).holes])


def footprints(params: CoffeebeansParams) -> np.ndarray:
    return np.array(
        [
            affinity.translate(affinity.rotate(bean_footprint(size), angle, origin=(0.0, 0.0)), x, y)
            for x, y, angle, size in bean_sites(params)
        ]
    )


@pytest.mark.parametrize("params", VARIANTS)
def test_variant_passes_contest_validation(params: CoffeebeansParams) -> None:
    pattern = generated(params)
    report = validate(rasterize(pattern, 300), 300, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)
    report = validate_vector(pattern)
    assert report.ok, str(report)


@pytest.mark.parametrize("params", CLI_JOBS)
def test_full_sheet_passes_contest_validation_and_covers_the_whole_area(params: CoffeebeansParams) -> None:
    pattern = generated(params)
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "coffeebeans")
    report = validate(rasterize(pattern, 300), 300)
    assert report.ok, str(report)
    assert not report.warnings, str(report)  # no 4 x 4 tile is left (almost) solid or empty: an all-over pattern
    report = validate_vector(pattern)
    assert report.ok, str(report)


def test_bigger_sheet_passes_vector_validation() -> None:
    params = CoffeebeansParams(width_mm=300.0, height_mm=300.0)
    report = validate_vector(generated(params))
    assert report.ok, str(report)
    assert generated(params).meta["beans"] > generated(CoffeebeansParams()).meta["beans"]


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_simple_inside_the_frame_and_min_feature_apart(params: CoffeebeansParams) -> None:
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    assert shapely.covers(inner.buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_beans_keep_the_gap_and_every_hole_belongs_to_one_bean(params: CoffeebeansParams) -> None:
    feet = footprints(params)
    assert len(feet) == generated(params).meta["beans"]
    left, right = shapely.STRtree(feet).query(feet, predicate="dwithin", distance=params.gap_mm - TOL)
    assert np.array_equal(left, right)
    holes = hole_geoms(params)
    hole_index, _ = shapely.STRtree(shapely.buffer(feet, TOL)).query(holes, predicate="covered_by")
    assert np.array_equal(hole_index, np.arange(len(holes)))


def test_filled_bean_is_two_lobes_split_by_a_line_wide_crease() -> None:
    lobes = bean_holes(18.0, 1.8, "filled")
    assert len(lobes) == 2
    assert lobes[0].distance(lobes[1]) == pytest.approx(1.8, abs=TOL)
    assert lobes[0].area == pytest.approx(lobes[1].area, rel=1e-6)
    x0, y0, x1, y1 = shapely.union_all(lobes).bounds
    assert y1 - y0 == pytest.approx(ASPECT * 18.0, abs=TOL)
    assert 17.5 < x1 - x0 <= 18.0  # the crease band trims the very tips
    # The crease is S-shaped: each lobe bulges across the long axis on one side only.
    for lobe in lobes:
        bx0, by0, bx1, by1 = lobe.bounds
        assert min(abs(by0), abs(by1)) < 0.5
        assert max(abs(by0), abs(by1)) > 6.0


def test_outline_bean_is_two_arcs_and_a_crease_slot_a_line_apart() -> None:
    parts = bean_holes(18.0, 1.8, "outline")
    assert len(parts) == 3
    assert all(not part.interiors for part in parts)
    upper, lower, slot = parts
    assert upper.distance(lower) == pytest.approx(1.8, abs=TOL)  # black bridges at both tips
    assert slot.distance(upper) >= 1.8 - TOL
    assert slot.distance(lower) >= 1.8 - TOL
    assert min(slot.distance(upper), slot.distance(lower)) < 1.8 + 0.01  # the slot is as long as the bridges allow
    sx0, _, sx1, _ = slot.bounds
    assert sx1 - sx0 >= 3 * 1.8 - TOL
    assert bean_footprint(18.0).buffer(TOL).covers(shapely.union_all(parts))


def test_outline_bean_without_room_for_its_crease_is_refused() -> None:
    with pytest.raises(ValueError, match="no room for the crease"):
        bean_holes(8.0, 1.8, "outline")


def site_angles(params: CoffeebeansParams) -> np.ndarray:
    return np.array([angle for _, _, angle, _ in bean_sites(params)])


@pytest.mark.parametrize("angle_deg", [0.0, 30.0])
def test_lattice_layouts_turn_their_beans_as_described(angle_deg: float) -> None:
    rows = site_angles(CoffeebeansParams(layout="rows", angle_deg=angle_deg))
    assert np.allclose(rows, angle_deg)
    herringbone = site_angles(CoffeebeansParams(layout="herringbone", angle_deg=angle_deg))
    assert set(np.round(herringbone - angle_deg, 6)) == {45.0, -45.0}
    assert 0.4 < np.mean(herringbone > angle_deg) < 0.6
    basket = site_angles(CoffeebeansParams(layout="basket", angle_deg=angle_deg))
    assert set(np.round(basket - angle_deg, 6)) == {0.0, 90.0}
    assert 0.4 < np.mean(basket > angle_deg) < 0.6


def test_scatter_turns_beans_every_way_and_fills_in_with_smaller_ones() -> None:
    params = CoffeebeansParams()
    sites = bean_sites(params)
    angles = np.array([angle for _, _, angle, _ in sites])
    assert len(np.unique(angles // 20)) == 9  # all nine 20 degree bins of [0, 180)
    sizes = np.array([size for _, _, _, size in sites])
    assert sizes.max() == pytest.approx(params.size_mm)
    assert len(np.unique(np.round(sizes, 6))) == 3
    assert np.mean(sizes == sizes.max()) > 0.5


def test_outline_scatter_skips_sizes_too_small_for_an_outline_bean() -> None:
    sizes = {round(size, 6) for _, _, _, size in bean_sites(CoffeebeansParams(bean="outline"))}
    assert sizes == {18.0, 15.3}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_generation_is_deterministic_and_seeded(layout: str) -> None:
    params = CoffeebeansParams(layout=layout, **SMALL)
    assert generate(params).holes == generated(params).holes
    assert generate(CoffeebeansParams(layout=layout, seed=1, **SMALL)).holes != generated(params).holes


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("bean", BEANS)
def test_seed_sweep_passes_vector_validation(layout: str, bean: str) -> None:
    for seed in range(1, 5):
        report = validate_vector(generate(CoffeebeansParams(layout=layout, bean=bean, seed=seed, **SMALL)))
        assert report.ok, f"seed {seed}\n{report}"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"size_mm": 8.0}, r"filled bean.*use size_mm >= 9\.8$"),
        ({"size_mm": 0.0}, r"use size_mm >= 9\.8$"),
        ({"bean": "outline", "size_mm": 12.0}, r"outline bean.*use size_mm >= 15\.2$"),
        ({"line_mm": 1.5}, r"use line_mm >= 1\.7$"),
        ({"gap_mm": 1.0}, r"min_feature.*use gap_mm >= 1\.5$"),
        ({"layout": "rows", "gap_mm": 60.0}, "material, outside 5%-95%"),
        ({"layout": "spiral"}, "unknown layout 'spiral'; use scatter, rows, herringbone, basket"),
        ({"bean": "roasted"}, "unknown bean 'roasted'; use filled or outline"),
        ({"width_mm": 10.0, "height_mm": 10.0}, "no inner area"),
    ],
)
def test_invalid_params_raise(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(CoffeebeansParams(**{**SMALL, **kwargs}))


def test_default_meta() -> None:
    pattern = generated(CoffeebeansParams())
    assert pattern.meta == {
        "layout": "scatter",
        "bean": "filled",
        "size_mm": 18.0,
        "line_mm": 1.8,
        "gap_mm": 2.4,
        "angle_deg": 0.0,
        "seed": 0,
        "beans": len(bean_sites(CoffeebeansParams())),
        "material": pattern.meta["material"],
    }
    white = sum(ShapelyPolygon(h).area for h in pattern.holes)
    inner = inner_box(SHEET_WIDTH_MM, SHEET_HEIGHT_MM, 5.0)
    assert pattern.meta["material"] == pytest.approx(1 - white / inner.area, abs=1e-4)
    assert 0.5 < pattern.meta["material"] < 0.8
