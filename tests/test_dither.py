from pathlib import Path

import numpy as np
import pytest
import shapely
from PIL import Image
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.dither import DitherParams, generate
from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
METHODS = ("floyd", "bayer", "atkinson")
GRADIENTS = ("radial", "linear", "spiral")


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def cells(pattern: Pattern) -> int:
    return pattern.meta["cols"] * pattern.meta["rows"]


def write_png(path: Path, pixels: np.ndarray) -> str:
    Image.fromarray(pixels.astype(np.uint8)).save(path)
    return str(path)


@pytest.mark.parametrize(
    "params",
    [
        DitherParams(),
        DitherParams(**SMALL, method="atkinson", gradient="spiral"),
        DitherParams(**SMALL, method="bayer", pitch_mm=3.1, dot_mm=1.6),
    ],
)
def test_dots_are_separated_round_and_inside_inner_area(params: DitherParams) -> None:
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    assert (shapely.distance(inner.boundary, holes) >= params.min_feature_mm / 2 - TOL).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    assert not shapely.is_empty(shapely.buffer(holes, -(params.min_gap_mm / 2 - TOL))).any()
    bounds = shapely.bounds(holes)
    assert np.allclose(bounds[:, 2] - bounds[:, 0], params.dot_mm, atol=TOL)


def test_lattice_fits_inner_area_exactly() -> None:
    pattern = generate(DitherParams())
    meta = pattern.meta
    assert (meta["cols"], meta["rows"]) == (67, 66)
    assert meta["pitch_x_mm"] * meta["cols"] == pytest.approx(244.0, abs=1e-2)
    assert meta["pitch_y_mm"] * meta["rows"] == pytest.approx(241.0, abs=1e-2)
    assert min(meta["pitch_x_mm"], meta["pitch_y_mm"]) >= 3.6


@pytest.mark.parametrize("gradient", GRADIENTS)
def test_inverted_tone_fills_the_complementary_cells(gradient: str) -> None:
    plain = generate(DitherParams(**SMALL, gradient=gradient))
    inverted = generate(DitherParams(**SMALL, gradient=gradient, invert_tone=True))
    total = cells(plain)
    assert plain.meta["dots"] + inverted.meta["dots"] == pytest.approx(total, abs=0.03 * total)


@pytest.mark.parametrize("method", METHODS)
def test_linear_gradient_dot_count_follows_mean_tone(method: str) -> None:
    pattern = generate(DitherParams(method=method, gradient="linear"))
    total = cells(pattern)
    assert pattern.meta["dots"] == pytest.approx(total / 2, abs=0.03 * total)
    xs = shapely.get_coordinates(shapely.centroid(hole_geoms(pattern)))[:, 0]
    left, right = (xs < 254 / 3).sum(), (xs > 2 * 254 / 3).sum()
    assert right > 3 * left


def test_radial_gradient_is_brightest_in_the_centre() -> None:
    pattern = generate(DitherParams())
    meta = pattern.meta
    xs = 5 + (np.arange(meta["cols"]) + 0.5) * meta["pitch_x_mm"]
    ys = 5 + (np.arange(meta["rows"]) + 0.5) * meta["pitch_y_mm"]
    grid_x, grid_y = np.meshgrid(xs, ys)
    lattice_r = np.hypot(grid_x - 127, grid_y - 125.5)
    xy = shapely.get_coordinates(shapely.centroid(hole_geoms(pattern)))
    dot_r = np.hypot(xy[:, 0] - 127, xy[:, 1] - 125.5)
    assert (dot_r < 40).sum() / (lattice_r < 40).sum() > 0.7
    assert (dot_r > 120).sum() / (lattice_r > 120).sum() < 0.3


@pytest.mark.parametrize("level", [0.2, 0.5, 0.8])
def test_gray_image_dot_count_is_proportional_to_tone(tmp_path: Path, level: float) -> None:
    image = write_png(tmp_path / "gray.png", np.full((12, 16), round(level * 255)))
    pattern = generate(DitherParams(**SMALL, image=image))
    total = cells(pattern)
    assert pattern.meta["dots"] == pytest.approx(level * total, abs=0.05 * total)


def test_image_is_aspect_filled_without_mirroring(tmp_path: Path) -> None:
    pixels = np.zeros((10, 20))
    pixels[:, 10:] = 255
    params = DitherParams(**SMALL, image=write_png(tmp_path / "split.png", pixels))
    pattern = generate(params)
    cols, rows = pattern.meta["cols"], pattern.meta["rows"]
    step = pattern.meta["pitch_x_mm"]
    column = np.floor((shapely.get_coordinates(shapely.centroid(hole_geoms(pattern)))[:, 0] - 5) / step)
    counts = np.bincount(column.astype(int), minlength=cols)
    assert not counts[:3].any()
    assert (counts[-3:] == rows).all()
    assert pattern.meta["image"] == params.image


def test_each_method_differs() -> None:
    results = {tuple(generate(DitherParams(**SMALL, method=method)).holes) for method in METHODS}
    assert len(results) == len(METHODS)


@pytest.mark.parametrize("method", METHODS)
def test_pattern_validates(method: str) -> None:
    params = DitherParams() if method == "floyd" else DitherParams(**SMALL, method=method)
    report = validate(
        rasterize(generate(params), 200),
        200,
        width_mm=params.width_mm,
        height_mm=params.height_mm,
        frame_mm=params.frame_mm,
    )
    assert report.ok, str(report)


@pytest.mark.parametrize("gradient", ["linear", "spiral"])
def test_gradient_validates(gradient: str) -> None:
    params = DitherParams(**SMALL, gradient=gradient)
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
        ({"dot_mm": 2.5}, "min_feature.*dot_mm <= 2.1"),
        ({"dot_mm": 1.5}, "min_gap.*dot_mm >= 1.51"),
        ({"pitch_mm": 80.0}, "pitch_mm <= 50"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(DitherParams(**{**SMALL, **override}))
