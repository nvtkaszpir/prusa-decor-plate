import dataclasses
import math
import re

import numpy as np
import pytest
import shapely
from scipy import special
from shapely import affinity
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from decor_plate.chladni import (
    CIRCULAR_ORDER,
    CIRCULAR_ZERO,
    MIN_MATERIAL,
    ChladniParams,
    field,
    generate,
    nodal_lines,
    plate_size,
    sand,
)
from decor_plate.geometry import MATERIAL_CORNER_MM, inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SQUARE = {"width_mm": 100.0, "height_mm": 100.0, "tile_mm": 90.0}  # one plate filling the 90 mm inner square
MODES = ["square_3_5", "square_4_7", "square_2_9", "circular", "tiled"]
# Nodal sets symmetric under the whole symmetry group of the square, the rest only under the diagonal mirrors.
FULL_SYMMETRY = {"square_3_5", "circular", "tiled"}
EXTRA = [
    ChladniParams(mode="circular", tile_mm=45.0, **SMALL),
    ChladniParams(mode="square_4_7", tile_mm=40.0, **SMALL),
]


def lines_union(params: ChladniParams) -> BaseGeometry:
    return shapely.union_all(nodal_lines(params))


def band_union(params: ChladniParams) -> BaseGeometry:
    return shapely.union_all(shapely.buffer(np.array(nodal_lines(params), dtype=object), params.band_mm / 2))


def frame_band(params: ChladniParams) -> BaseGeometry:
    sheet = shapely.box(0.0, 0.0, params.width_mm, params.height_mm)
    # The band reaches TOL into the inner area so float noise at the clip line cannot split it.
    return sheet.difference(inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(-TOL, join_style="mitre"))


@pytest.mark.parametrize("mode", MODES)
def test_mode_validates(mode: str) -> None:
    pattern = generate(ChladniParams(mode=mode, width_mm=80.0, height_mm=60.0))
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize("params", EXTRA)
def test_smaller_plates_validate(params: ChladniParams) -> None:
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize("params", [ChladniParams(mode=m, **SMALL) for m in MODES] + EXTRA[1:])
def test_nodal_lines_lie_on_the_zero_set(params: ChladniParams) -> None:
    # First-order distance |f| / |grad f| of every traced vertex from the true nodal line.
    xy = np.concatenate([shapely.get_coordinates(g) for g in nodal_lines(params)])
    x, y, eps = xy[:, 0], xy[:, 1], 1e-3
    gx = (field(params, x + eps, y) - field(params, x - eps, y)) / (2 * eps)
    gy = (field(params, x, y + eps) - field(params, x, y - eps)) / (2 * eps)
    off = np.abs(field(params, x, y)) / np.maximum(np.hypot(gx, gy), 1e-12)
    assert np.quantile(off, 0.99) < 0.05
    assert off.max() < 0.3  # near crossings the first-order estimate overshoots


@pytest.mark.parametrize("params", [ChladniParams(mode=m, **SMALL) for m in MODES] + EXTRA[1:])
def test_every_sign_change_has_a_nodal_line(params: ChladniParams) -> None:
    x0, y0, x1, y1 = inner_box(params.width_mm, params.height_mm, params.frame_mm).bounds
    xs, ys = np.meshgrid(np.arange(x0 + 0.5, x1, 0.5), np.arange(y0 + 0.5, y1, 0.5))
    sign = field(params, xs, ys) > 0
    flips = sign[:, 1:] != sign[:, :-1]
    mids = shapely.points((xs[:, 1:][flips] + xs[:, :-1][flips]) / 2, ys[:, 1:][flips])
    assert len(mids) > 50
    assert shapely.distance(lines_union(params), mids).max() < 0.5


@pytest.mark.parametrize("params", [ChladniParams(mode=m, **SMALL) for m in MODES] + EXTRA)
def test_sand_and_frame_form_one_connected_polygon(params: ChladniParams) -> None:
    strokes, _ = sand(params)
    assert shapely.union_all([frame_band(params), strokes]).geom_type == "Polygon"


def test_closed_loops_get_connectors() -> None:
    params = ChladniParams(mode="square_4_7", **SMALL)
    loose = [g for g in shapely.get_parts(band_union(params)) if not g.intersects(frame_band(params))]
    assert loose  # the two rounded loops around the plate's quarter points
    _, connectors = sand(params)
    assert connectors == generate(params).meta["connectors"] >= len(loose)


@pytest.mark.parametrize("params", [ChladniParams(mode=m, **SMALL) for m in MODES] + EXTRA)
def test_holes_lie_between_strokes(params: ChladniParams) -> None:
    holes = [ShapelyPolygon(h) for h in generate(params).holes]
    assert holes
    assert shapely.is_valid(holes).all()
    strokes, _ = sand(params)
    white = inner_box(params.width_mm, params.height_mm, params.frame_mm).difference(strokes)
    # Holes only round the sharp stroke corners they nestle in, by at most the material corner radius.
    assert shapely.covers(white.buffer(MATERIAL_CORNER_MM + TOL), holes).all()
    assert shapely.union_all(holes).intersection(strokes).area < 1e-3 * shapely.union_all(holes).area


def symmetric(geom: BaseGeometry, image: BaseGeometry) -> bool:
    return geom.symmetric_difference(image).area < 0.02 * geom.area


@pytest.mark.parametrize("tile_mm", [0.0, 90.0])
@pytest.mark.parametrize("mode", MODES)
def test_nodal_set_symmetry(mode: str, tile_mm: float) -> None:
    params = ChladniParams(mode=mode, **{**SQUARE, "tile_mm": tile_mm})
    bands = band_union(params)
    c = SQUARE["width_mm"]
    diagonal = affinity.affine_transform(bands, [0, 1, 1, 0, 0, 0])
    antidiagonal = affinity.affine_transform(bands, [0, -1, -1, 0, c, c])
    half_turn = affinity.rotate(bands, 180.0, origin=(c / 2, c / 2))
    mirror = affinity.scale(bands, xfact=-1.0, origin=(c / 2, c / 2))
    assert symmetric(bands, diagonal)
    assert symmetric(bands, antidiagonal)
    assert symmetric(bands, half_turn)
    assert symmetric(bands, mirror) == (mode in FULL_SYMMETRY)


def near_lines(params: ChladniParams, points: list[tuple[float, float]], within: float = 0.1) -> bool:
    return bool((shapely.distance(lines_union(params), shapely.points(points)) < within).all())


def test_square_3_5_has_diagonals_and_centre_axes() -> None:
    params = ChladniParams(mode="square_3_5", **SQUARE)
    c, t = SQUARE["width_mm"] / 2, np.linspace(-40.0, 40.0, 17)
    assert near_lines(params, [(c + d, c + d) for d in t] + [(c + d, c - d) for d in t])
    assert near_lines(params, [(c + d, c) for d in t] + [(c, c + d) for d in t])


@pytest.mark.parametrize("mode", ["square_4_7", "square_2_9"])
def test_mixed_parity_squares_have_one_nodal_diagonal(mode: str) -> None:
    params = ChladniParams(mode=mode, **SQUARE)
    c, t = SQUARE["width_mm"] / 2, np.linspace(-40.0, 40.0, 17)
    assert near_lines(params, [(c + d, c + d) for d in t])
    assert not near_lines(params, [(c + d, c - d) for d in t])


def test_circular_has_diameters_and_rings_at_bessel_zeros() -> None:
    params = ChladniParams(mode="circular", **SQUARE)
    c, radius = SQUARE["width_mm"] / 2, plate_size(params) / 2
    zeros = special.jn_zeros(CIRCULAR_ORDER, CIRCULAR_ZERO)
    rings = [radius * z / zeros[-1] for z in zeros]
    rays = [math.pi * k / CIRCULAR_ORDER for k in range(2 * CIRCULAR_ORDER)]
    ring_points = [(c + r * math.cos(a), c + r * math.sin(a)) for r in rings for a in np.linspace(0.1, 6.2, 12)]
    ray_points = [(c + r * math.cos(a), c + r * math.sin(a)) for a in rays for r in (8.0, 20.0, 40.0)]
    assert near_lines(params, ring_points)
    assert near_lines(params, ray_points)


def test_tiled_plates_repeat_with_their_diagonals() -> None:
    params = ChladniParams(mode="tiled", tile_mm=40.0, width_mm=200.0, height_mm=200.0)
    lines = lines_union(params)
    window = shapely.box(50.0, 40.0, 130.0, 160.0)
    shifted = affinity.translate(band_union(params), 40.0, 0.0).intersection(window)
    assert symmetric(band_union(params).intersection(window), shifted)
    # Plate corners sit at 100 - 20 + 40 k; both diagonals of every plate are nodal.
    corners = np.arange(40.0, 161.0, 40.0)
    diagonal_points = [(a + d, b + s * d) for a in corners[:-1] for b in corners[1:-1] for s in (-1, 1) for d in (5.0, 15.0)]
    assert shapely.distance(lines, shapely.points(diagonal_points)).max() < 0.1


def test_tiled_circular_plates_sit_in_drawn_cells() -> None:
    params = ChladniParams(mode="circular", tile_mm=50.0, width_mm=160.0, height_mm=160.0)
    lines = lines_union(params)
    window = shapely.box(60.0, 30.0, 110.0, 130.0)
    shifted = affinity.translate(band_union(params), 50.0, 0.0).intersection(window)
    assert symmetric(band_union(params).intersection(window), shifted)
    borders = [LineString([(x, 5.0), (x, 155.0)]) for x in (55.0, 105.0)]
    borders += [LineString([(5.0, y), (155.0, y)]) for y in (55.0, 105.0)]
    assert all(lines.buffer(TOL).covers(b) for b in borders)
    assert Point(80.0, 80.0).distance(lines) < 0.1  # every plate centre is a crossing of diameters


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"band_mm": 1.0}, "min_feature"),
        ({"tile_mm": -1.0}, "tile_mm must be >= 0"),
        ({"width_mm": 10.0}, "inner area"),
        ({"tile_mm": 20.0}, r"tile_mm >= 25"),
        ({"mode": "tiled", "tile_mm": 30.0}, r"tile_mm >= 35 or band_mm <= 1.5"),
        ({"mode": "square_2_9", "width_mm": 40.0, "height_mm": 40.0}, r"tile_mm >= \d+"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(ChladniParams(**{**SMALL, **override}))


@pytest.mark.parametrize("mode", ["tiled", "circular"])
def test_suggested_tile_size_is_feasible(mode: str) -> None:
    with pytest.raises(ValueError, match=r"tile_mm >= (\d+)") as error:
        generate(ChladniParams(**SMALL, mode=mode, tile_mm=15.0))
    suggested = float(re.search(r"tile_mm >= (\d+)", str(error.value)).group(1))
    params = ChladniParams(**SMALL, mode=mode, tile_mm=suggested)
    report = validate(rasterize(generate(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


def material(params: ChladniParams) -> float:
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    return 1 - sum(ShapelyPolygon(h).area for h in generate(params).holes) / inner.area


def test_auto_plate_size_fits_odd_plate_counts() -> None:
    # Three plates across the 241 mm inner height of the default sheet; one when three would be too dense.
    assert plate_size(ChladniParams()) == pytest.approx(241.0 / 3)
    assert plate_size(ChladniParams(mode="square_2_9", **SMALL)) == 50.0
    assert plate_size(ChladniParams(mode="tiled")) == 61.0
    assert plate_size(ChladniParams(tile_mm=241.0)) == 241.0


@pytest.mark.parametrize("mode", MODES)
def test_default_sheets_are_not_sparse(mode: str) -> None:
    assert material(ChladniParams(mode=mode)) >= 0.15


def test_sparse_figure_raises_with_feasible_suggestions() -> None:
    sparse = ChladniParams(tile_mm=241.0)  # one plate with 2 mm lines: about 6 % material
    with pytest.raises(ValueError, match=r"material inside the frame") as error:
        generate(sparse)
    found = re.search(r"band_mm >= ([\d.]+) or tile_mm <= (\d+)", str(error.value))
    assert found
    wider = dataclasses.replace(sparse, band_mm=float(found.group(1)))
    smaller = dataclasses.replace(sparse, tile_mm=float(found.group(2)))
    for params in (wider, smaller):
        assert material(params) >= MIN_MATERIAL
        report = validate(rasterize(generate(params), 200), 200)
        assert report.ok, str(report)


def test_default_sheet_meta_and_validation() -> None:
    pattern = generate(ChladniParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "chladni")
    assert pattern.meta == {
        "mode": "square_3_5",
        "band_mm": 2.0,
        "tile_mm": 0.0,
        "plate_mm": 80.3333,
        "connectors": 0,
        "holes": len(pattern.holes),
    }
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
