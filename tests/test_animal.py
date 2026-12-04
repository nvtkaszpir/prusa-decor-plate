from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.animal import (
    CHEETAH_RADIUS,
    CHEETAH_WOBBLE,
    LEOPARD_SPOT_RADIUS,
    LEOPARD_SPOT_WOBBLE,
    ROSETTE_RADIUS,
    ROSETTE_THICK,
    ROSETTE_THICK_JITTER,
    SNAKE_ASPECT,
    SNAKE_DIAMOND,
    SNAKE_RING,
    SNAKE_SCALE,
    AnimalParams,
    Skin,
    generate,
)
from decor_plate.render import rasterize
from decor_plate.spec import FRAME_MM, SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SKINS: tuple[str, ...] = get_args(Skin)
RANDOM_SKINS = tuple(s for s in SKINS if s != "snake")
INNER_W, INNER_H = SHEET_WIDTH_MM - 2 * FRAME_MM, SHEET_HEIGHT_MM - 2 * FRAME_MM

VARIANTS = [
    *(AnimalParams(skin=skin, **SMALL) for skin in SKINS),
    AnimalParams(skin="giraffe", scale_mm=14.0, line_mm=1.5, seed=3, **SMALL),
    AnimalParams(skin="leopard", scale_mm=30.0, line_mm=3.0, seed=1, **SMALL),
    AnimalParams(skin="zebra", scale_mm=10.0, seed=2, **SMALL),
    AnimalParams(skin="cheetah", scale_mm=15.0, line_mm=1.5, seed=5, **SMALL),
    AnimalParams(skin="cow", scale_mm=12.0, line_mm=1.5, seed=4, **SMALL),
    AnimalParams(skin="cow_spotted", scale_mm=30.0, line_mm=3.0, seed=1, **SMALL),
    AnimalParams(skin="dalmatian", scale_mm=13.0, seed=2, **SMALL),
]


@cache
def generated(params: AnimalParams) -> Pattern:
    return generate(params)


def hole_geoms(params: AnimalParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generated(params).holes])


def interior_holes(params: AnimalParams) -> np.ndarray:
    """Holes that do not touch the inner rectangle's edge (not cut by the frame)."""
    holes = hole_geoms(params)
    f = params.frame_mm
    inner = shapely.box(f, f, params.width_mm - f, params.height_mm - f)
    return holes[shapely.distance(inner.boundary, holes) > TOL]


@pytest.mark.parametrize("skin", SKINS)
def test_skin_passes_contest_validation(skin: str) -> None:
    pattern = generated(AnimalParams(skin=skin, **SMALL))
    assert pattern.meta["skin"] == skin
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_sheet_passes_contest_validation() -> None:
    pattern = generated(AnimalParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "animal")
    assert pattern.meta == {"skin": "giraffe", "scale_mm": 20.0, "line_mm": 2.0, "seed": 0, "holes": len(pattern.holes)}
    report = validate(rasterize(pattern, 150), 150)
    assert report.ok, str(report)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_simple_inside_the_frame_and_separated_by_line_width(params: AnimalParams) -> None:
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_at_least_min_gap_wide(params: AnimalParams) -> None:
    radius = params.min_gap_mm / 2 - TOL
    for hole in hole_geoms(params):
        core = hole.buffer(-radius)
        assert not core.is_empty
        assert core.buffer(radius).area >= 0.99 * hole.area


def test_giraffe_has_one_patch_per_cell_with_irregular_reticulation() -> None:
    params = AnimalParams(skin="giraffe")
    holes = hole_geoms(params)
    cells = round(INNER_W / params.scale_mm) * round(INNER_H / params.scale_mm)
    assert 0.9 * cells <= len(holes) <= 1.05 * cells
    # Neighbouring patches: black between them is never thinner than the line but often much wider.
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=0.3 * params.scale_mm)
    pairs = left < right
    widths = shapely.distance(holes[left[pairs]], holes[right[pairs]])
    assert widths.min() >= params.line_mm - TOL
    assert np.quantile(widths, 0.9) > 1.5 * params.line_mm
    assert np.std(widths) > 0.25 * params.line_mm


def test_leopard_rosettes_are_broken_into_crescents() -> None:
    params = AnimalParams(skin="leopard")
    holes = interior_holes(params)
    areas = shapely.area(holes)
    solidity = areas / shapely.area(shapely.convex_hull(holes))
    assert areas[solidity < 0.85].sum() > 0.3 * areas.sum()
    # An unbroken ring would be filled into a disk of the ring's outer radius; fragments and spots stay thin.
    s = params.scale_mm
    thickest = max(ROSETTE_THICK * ROSETTE_RADIUS[1] * (1 + ROSETTE_THICK_JITTER), 2 * LEOPARD_SPOT_RADIUS[1] * (1 + LEOPARD_SPOT_WOBBLE)) * s
    inscribed = shapely.length(shapely.maximum_inscribed_circle(holes, tolerance=0.05))
    assert inscribed.max() <= thickest / 2 + 0.1


def test_zebra_stripes_run_across_the_sheet_with_even_black_and_white() -> None:
    params = AnimalParams(skin="zebra")
    holes = hole_geoms(params)
    heights = shapely.bounds(holes)[:, 3] - shapely.bounds(holes)[:, 1]
    areas = shapely.area(holes)
    assert areas[heights > 0.8 * INNER_H].sum() > 0.8 * areas.sum()
    assert 0.35 < areas.sum() / (INNER_W * INNER_H) < 0.6
    for y in (0.25, 0.5, 0.75):
        scan = shapely.LineString([(FRAME_MM, FRAME_MM + y * INNER_H), (SHEET_WIDTH_MM - FRAME_MM, FRAME_MM + y * INNER_H)])
        crossings = len(shapely.get_parts(shapely.intersection(scan, shapely.union_all(holes))))
        assert 0.7 * INNER_W / params.scale_mm <= crossings <= 1.4 * INNER_W / params.scale_mm


def test_snake_diamond_rings_are_solid_black_across_the_scale_lattice() -> None:
    params = AnimalParams(skin="snake")
    white = shapely.union_all(hole_geoms(params))
    a = SNAKE_SCALE * params.scale_mm
    b = SNAKE_ASPECT * a
    dw, dh = SNAKE_DIAMOND[0] * a, SNAKE_DIAMOND[1] * b
    i, j = np.meshgrid(np.arange(-12, 13), np.arange(-9, 10))
    lattice = np.concatenate([np.column_stack([i.ravel(), j.ravel()]), np.column_stack([i.ravel() + 0.5, j.ravel() + 0.5])])
    offsets = lattice * (a, b)
    centres = offsets + (SHEET_WIDTH_MM / 2, SHEET_HEIGHT_MM / 2)
    inside = (np.abs(offsets[:, 0]) < INNER_W / 2 - a) & (np.abs(offsets[:, 1]) < INNER_H / 2 - b)
    u, v = offsets[inside, 0] / dw, offsets[inside, 1] / dh
    shade = np.minimum(np.abs(u - np.round(u)) + np.abs(v - np.round(v)), np.abs(u - 0.5 - np.round(u - 0.5)) + np.abs(v - 0.5 - np.round(v - 0.5)))
    is_white = shapely.contains_xy(white, *centres[inside].T)
    margin = 0.04
    in_ring = (shade > SNAKE_RING[0] + margin) & (shade < SNAKE_RING[1] - margin)
    off_ring = (shade < SNAKE_RING[0] - margin) | (shade > SNAKE_RING[1] + margin)
    assert in_ring.any() and off_ring.any()
    assert not is_white[in_ring].any()
    assert is_white[off_ring].all()


def test_cheetah_spots_are_round_and_sized_by_scale() -> None:
    params = AnimalParams(skin="cheetah")
    holes = interior_holes(params)
    roundness = 4 * np.pi * shapely.area(holes) / shapely.length(holes) ** 2
    assert roundness.min() > 0.8
    radius = np.sqrt(shapely.area(holes) / np.pi)
    s = params.scale_mm
    assert radius.max() <= CHEETAH_RADIUS[1] * (1 + CHEETAH_WOBBLE) * s
    assert radius.min() >= 0.5 * CHEETAH_RADIUS[0] * s
    assert len(holes) > 0.6 * INNER_W * INNER_H / s**2


@pytest.mark.parametrize("seed", range(1, 5))
@pytest.mark.parametrize("skin", ["cow", "cow_spotted", "dalmatian"])
def test_scattered_skins_pass_contest_validation_for_any_seed(skin: str, seed: int) -> None:
    report = validate(rasterize(generated(AnimalParams(skin=skin, seed=seed, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_cow_patches_are_far_larger_than_dalmatian_spots() -> None:
    cow, spotted, dalmatian = (shapely.area(hole_geoms(AnimalParams(skin=skin))) for skin in ("cow", "cow_spotted", "dalmatian"))
    assert np.median(cow) > 4 * np.median(dalmatian)
    assert cow.max() > 2 * spotted.max() > 4 * dalmatian.max()
    assert len(cow) < len(spotted) < len(dalmatian)
    # Many sizes: the spread within each skin is wide.
    for areas in (spotted, dalmatian):
        assert np.quantile(areas, 0.9) > 4 * np.quantile(areas, 0.1)


def test_cow_patches_are_ragged_and_dalmatian_spots_round() -> None:
    def roundness(skin: str) -> np.ndarray:
        holes = interior_holes(AnimalParams(skin=skin))
        return 4 * np.pi * shapely.area(holes) / shapely.length(holes) ** 2

    dalmatian = roundness("dalmatian")
    assert dalmatian.min() > 0.85
    for skin in ("cow", "cow_spotted"):
        assert np.median(roundness(skin)) < dalmatian.min()


@pytest.mark.parametrize("skin", RANDOM_SKINS)
def test_same_seed_is_deterministic_and_seed_changes_layout(skin: str) -> None:
    a = generate(AnimalParams(skin=skin, seed=5, **SMALL))
    assert a.holes == generate(AnimalParams(skin=skin, seed=5, **SMALL)).holes
    assert a.holes != generate(AnimalParams(skin=skin, seed=6, **SMALL)).holes


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"scale_mm": 0.0}, "scale_mm must be > 0"),
        ({"skin": "giraffe", "scale_mm": 8.0}, "scale_mm >= "),
        ({"skin": "leopard", "scale_mm": 12.0}, "scale_mm >= "),
        ({"skin": "zebra", "scale_mm": 7.0}, "scale_mm >= "),
        ({"skin": "snake", "scale_mm": 12.0}, "scale_mm >= "),
        ({"skin": "cheetah", "scale_mm": 6.0}, "scale_mm >= "),
        ({"skin": "cow", "scale_mm": 6.0}, "scale_mm >= "),
        ({"skin": "cow_spotted", "scale_mm": 9.0}, "scale_mm >= "),
        ({"skin": "dalmatian", "scale_mm": 12.0}, "scale_mm >= "),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(AnimalParams(**{**SMALL, **override}))
