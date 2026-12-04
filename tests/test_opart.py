from typing import get_args

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.opart import CAFE_TILE_UNITS, TUNNEL_CORE, Effect, OpartParams, generate
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
EFFECTS: tuple[Effect, ...] = get_args(Effect)

VARIANTS = [
    *(OpartParams(**SMALL, effect=effect) for effect in EFFECTS),
    OpartParams(**SMALL, effect="bulge_grid", unit_mm=5.0, line_mm=1.5),
    OpartParams(**SMALL, effect="vortex_squares", unit_mm=6.0, line_mm=2.5),
    OpartParams(**SMALL, effect="tunnel", unit_mm=4.0),
    OpartParams(**SMALL, effect="shifted_rows", unit_mm=6.0, line_mm=3.0),
    OpartParams(**SMALL, effect="spheres", unit_mm=9.0, line_mm=1.5),
]


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def centre(params: OpartParams) -> tuple[float, float]:
    return params.width_mm / 2, params.height_mm / 2


def inner_side(params: OpartParams) -> float:
    return min(params.width_mm, params.height_mm) - 2 * params.frame_mm


def interior_holes(params: OpartParams) -> np.ndarray:
    """Holes that do not touch the inner rectangle's edge (not clipped by the frame)."""
    holes = hole_geoms(generate(params))
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    return holes[shapely.distance(inner.boundary, holes) > TOL]


def polar(params: OpartParams, holes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hole centroids and their distances from the sheet centre."""
    xy = shapely.get_coordinates(shapely.centroid(holes))
    cx, cy = centre(params)
    return xy, np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)


def aspect(hole: ShapelyPolygon) -> float:
    """Long over short side of the minimum rotated rectangle."""
    xy = np.array(hole.minimum_rotated_rectangle.exterior.coords)
    sides = np.hypot(*np.diff(xy[:3], axis=0).T)
    return float(sides.max() / sides.min())


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_simply_connected_inside_the_frame_and_opened(params: OpartParams) -> None:
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    assert shapely.covers(inner.buffer(TOL), holes).all()
    radius = params.min_gap_mm / 2 - TOL
    for hole in holes:
        assert hole.buffer(-radius).buffer(radius).area >= 0.99 * hole.area


@pytest.mark.parametrize("params", VARIANTS)
def test_holes_are_separated_by_the_line_width(params: OpartParams) -> None:
    holes = hole_geoms(generate(params))
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


def test_bulge_grid_magnifies_the_centre_and_keeps_the_checkerboard_outside() -> None:
    params = OpartParams(effect="bulge_grid")
    u, (cx, cy) = params.unit_mm, centre(params)
    holes = interior_holes(params)
    xy, r = polar(params, holes)
    areas = shapely.area(holes)
    # A unit cell is u^2 before its corners are cut; the lens magnifies the centre 1.3x.
    assert areas[r < u].min() > 1.3 * u**2
    outside = r > 0.48 * inner_side(params) + u  # beyond the lens rim plus a cell
    assert outside.any()
    assert areas[outside].max() < u**2
    # Unlensed white cells keep checkerboard parity on the grid with a vertex at the centre.
    i, j = np.floor((xy[outside, 0] - cx) / u), np.floor((xy[outside, 1] - cy) / u)
    assert ((i + j) % 2 == 0).all()


def test_vortex_squares_are_four_fold_symmetric_and_twisted() -> None:
    params = OpartParams(**SMALL, effect="vortex_squares")
    origin = centre(params)
    core = shapely.union_all(hole_geoms(generate(params))).intersection(shapely.Point(origin).buffer(20.0))
    turned = affinity.rotate(core, 90, origin=origin)
    mirrored = affinity.scale(core, -1.0, 1.0, origin=origin)
    assert core.symmetric_difference(turned).area < 0.01 * core.area
    assert core.symmetric_difference(mirrored).area > 0.1 * core.area


def test_vortex_white_bands_are_bridged_into_four_pieces() -> None:
    params = OpartParams(**SMALL, effect="vortex_squares")
    origin = shapely.Point(centre(params))
    holes = interior_holes(params)
    distance = shapely.distance(origin, holes)
    assert np.count_nonzero(distance < TOL) == 1  # the white centre square
    band = holes[(distance > TOL) & (distance < 10.0)]
    assert len(band) == 4
    assert np.ptp(shapely.area(band)) < 0.01 * shapely.area(band).max()


def test_tunnel_cells_grow_in_proportion_to_their_radius_around_a_black_core() -> None:
    params = OpartParams(effect="tunnel")
    holes = interior_holes(params)
    _, r = polar(params, holes)
    scaled = shapely.area(holes) / r**2
    assert np.ptp(r) > 60.0
    assert scaled.max() < 1.15 * scaled.min()
    core = TUNNEL_CORE * inner_side(params) / 2
    # The core is a polygon inscribed in its circle, so allow 0.1 % sag.
    assert shapely.distance(shapely.Point(centre(params)), hole_geoms(generate(params))).min() >= 0.999 * core


def test_shifted_rows_alternate_by_half_a_tile_with_line_mortar() -> None:
    params = OpartParams(**SMALL, effect="shifted_rows")
    tile, (cx, cy) = CAFE_TILE_UNITS * params.unit_mm, centre(params)
    bounds = shapely.bounds(interior_holes(params))
    rows = np.round((bounds[:, 1] - cy) / tile).astype(int)
    assert len(set(rows % 2)) == 2
    np.testing.assert_allclose(bounds[:, 3] - bounds[:, 1], tile - params.line_mm, atol=TOL)
    np.testing.assert_allclose(bounds[:, 2] - bounds[:, 0], tile, atol=TOL)
    np.testing.assert_allclose(bounds[:, 1] - cy, rows * tile + params.line_mm / 2, atol=TOL)
    phase = (bounds[:, 0] - cx + 3 * tile / 4 - (rows % 2) * tile / 2) % (2 * tile)
    np.testing.assert_allclose(np.minimum(phase, 2 * tile - phase), 0.0, atol=TOL)


def test_spheres_enlarge_dots_at_bulge_centres_and_flatten_them_at_the_rims() -> None:
    params = OpartParams(effect="spheres")
    u, (cx, cy) = params.unit_mm, centre(params)
    holes = interior_holes(params)
    xy, r = polar(params, holes)
    areas = shapely.area(holes)
    radius = 0.28 * inner_side(params)  # central bulge
    rim = (r > 0.85 * radius) & (r < radius)
    # Off every bulge (between the central and the outer ones, along the x axis) dots are plain circles.
    plain = (np.abs(xy[:, 1] - cy) < u) & (np.abs(xy[:, 0] - cx) > radius + u)
    assert rim.any() and plain.any()
    assert areas[r < u].min() > 1.4 * areas[plain].max()
    assert max(aspect(h) for h in holes[plain]) < 1.1
    assert min(aspect(h) for h in holes[rim]) > 1.3


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "min_feature"),
        ({"effect": "bulge_grid", "unit_mm": 4.0}, "unit_mm >= 4.5"),
        ({"effect": "spheres", "unit_mm": 8.0}, "unit_mm >= 8.4"),
        ({"effect": "vortex_squares", "unit_mm": 3.0}, "unit_mm >= 3.6"),
        ({"effect": "tunnel", "width_mm": 22.0, "height_mm": 22.0}, "tunnel core"),
        ({"effect": "spiral"}, "effect"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(OpartParams(**{**SMALL, **override}))


def test_meta_reports_effective_parameters() -> None:
    pattern = generate(OpartParams(**SMALL, effect="tunnel", unit_mm=7.25))
    assert pattern.name == "opart"
    assert pattern.meta == {"effect": "tunnel", "unit_mm": 7.25, "line_mm": 1.8, "holes": len(pattern.holes)}


@pytest.mark.parametrize("effect", EFFECTS)
def test_small_sheet_passes_validation(effect: Effect) -> None:
    pattern = generate(OpartParams(**SMALL, effect=effect))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_sheet_passes_validation() -> None:
    pattern = generate(OpartParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
