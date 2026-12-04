import math
from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds, inner_box
from decor_plate.numbers import (
    DOT_MARGIN_MM,
    GOLDEN_ANGLE,
    INSCRIBED_WIDTH,
    NumbersParams,
    ford_circles,
    generate,
    is_prime,
    pascal_cells,
    pascal_mod,
    sacks_xy,
    ulam_xy,
    vogel_xy,
)
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
PLOTS = ("ulam", "sacks", "phyllotaxis", "ford_circles", "pascal_mod")


@cache
def cached(params: NumbersParams) -> Pattern:
    return generate(params)


def holes(params: NumbersParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in cached(params).holes])


def full_holes(params: NumbersParams) -> np.ndarray:
    """Holes that do not touch the inner rectangle's edge (not clipped)."""
    geoms = holes(params)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    return geoms[shapely.distance(inner.boundary, geoms) > TOL]


def centre(params: NumbersParams) -> tuple[float, float]:
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    return (x0 + x1) / 2, (y0 + y1) / 2


@pytest.mark.parametrize("plot", PLOTS)
def test_pattern_validates(plot: str) -> None:
    params = NumbersParams(plot=plot, **SMALL)
    report = validate(rasterize(cached(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    report = validate(rasterize(generate(NumbersParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("plot", PLOTS)
def test_holes_are_valid_inside_and_separated(plot: str) -> None:
    params = NumbersParams(plot=plot, **SMALL)
    geoms = holes(params)
    assert geoms.size
    assert shapely.is_valid(geoms).all()
    assert shapely.covers(inner_box(80.0, 60.0, params.frame_mm).buffer(TOL), geoms).all()
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


def test_ulam_places_the_first_primes_on_the_spiral() -> None:
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23]
    expected = [(1, 0), (1, 1), (-1, 1), (-1, -1), (2, 0), (2, 2), (-2, 2), (-2, 0), (0, -2)]
    assert ulam_xy(np.array(primes)).tolist() == [list(xy) for xy in expected]
    cells = {tuple(xy) for xy in ulam_xy(np.arange(1, 82)).tolist()}
    assert cells == {(x, y) for x in range(-4, 5) for y in range(-4, 5)}


def test_ulam_windows_are_exactly_the_composite_cells() -> None:
    params = NumbersParams(plot="ulam", **SMALL)
    cx, cy = centre(params)
    xy = shapely.get_coordinates(shapely.centroid(full_holes(params)))
    grid = np.column_stack([(xy[:, 0] - cx) / params.pitch_mm, (cy - xy[:, 1]) / params.pitch_mm])
    assert np.allclose(grid, np.round(grid), atol=TOL)
    windows = {tuple(c) for c in np.round(grid).astype(int).tolist()}
    n = np.arange(1, 400)
    position = {tuple(c): int(k) for k, c in zip(n, ulam_xy(n).tolist(), strict=True)}
    assert all(not is_prime(np.array([position[c]]))[0] for c in windows)
    x0, y0, x1, y1 = inner_bounds(80.0, 60.0, params.frame_mm)
    reach_x, reach_y = ((x1 - x0) / 2 - params.dot_mm) / params.pitch_mm, ((y1 - y0) / 2 - params.dot_mm) / params.pitch_mm
    inside = {c for c, k in position.items() if abs(c[0]) <= reach_x and abs(c[1]) <= reach_y}
    assert {c for c in inside if not is_prime(np.array([position[c]]))[0]} == windows & inside
    assert {(1, 0), (1, 1), (-1, 1), (-1, -1)}.isdisjoint(windows)


def test_sacks_squares_lie_on_the_positive_x_axis_and_dashes_hold_one_prime() -> None:
    k = np.arange(1, 10)
    xy = sacks_xy(k.astype(float), 4.0)
    assert np.allclose(xy[:, 1], 0.0, atol=1e-9)
    assert np.allclose(xy[:, 0], 4.0 * k)
    params = NumbersParams(plot="sacks", **SMALL)
    n = np.arange(1, 200)
    spiral = shapely.points(sacks_xy(np.sqrt(n), params.pitch_mm) + centre(params))
    dashes = full_holes(params)
    assert dashes.size
    for dash in dashes:
        inside = n[shapely.contains(dash, spiral)]
        assert inside.size == 1
        assert is_prime(inside)[0]


def test_phyllotaxis_uses_the_golden_angle_and_dots_grow_outward() -> None:
    xy = vogel_xy(50, 2.0)
    theta = np.arctan2(xy[:, 1], xy[:, 0])
    step = np.mod(np.diff(theta), 2 * math.pi)
    assert np.allclose(step, math.radians(137.50776405), atol=1e-6)
    assert math.isclose(GOLDEN_ANGLE, math.radians(137.50776405), abs_tol=1e-9)
    assert np.allclose(np.hypot(xy[:, 0], xy[:, 1]), 2.0 * np.sqrt(np.arange(1, 51)))
    params = NumbersParams(plot="phyllotaxis", **SMALL)
    dots = full_holes(params)
    cx, cy = centre(params)
    centres = shapely.get_coordinates(shapely.centroid(dots)) - (cx, cy)
    bounds = shapely.bounds(dots)
    diameters = bounds[:, 2] - bounds[:, 0]
    assert diameters.max() <= params.dot_mm + TOL
    assert np.corrcoef(np.hypot(centres[:, 0], centres[:, 1]), diameters)[0, 1] > 0.8


def test_ford_circles_of_farey_neighbours_are_tangent() -> None:
    fractions = ford_circles(6)
    assert (0, 1) in fractions and (1, 2) in fractions and (2, 4) not in fractions
    assert len(fractions) == sum(sum(math.gcd(a, q) == 1 for a in range(q)) for q in range(1, 7))
    circle = {(a, q): (a / q, 1 / (2 * q * q), 1 / (2 * q * q)) for a, q in [*fractions, (1, 1)]}
    for (a, b), (x1, y1, r1) in circle.items():
        for (c, d), (x2, y2, r2) in circle.items():
            if (a, b) >= (c, d):
                continue
            gap = math.hypot(x1 - x2, y1 - y2) - r1 - r2
            if abs(a * d - b * c) == 1:
                assert math.isclose(gap, 0.0, abs_tol=1e-12)
            else:
                assert gap > 1e-9


def test_ford_holes_are_shrunk_circles_with_q_squared_sizes() -> None:
    params = NumbersParams(plot="ford_circles", **SMALL)
    bounds = shapely.bounds(full_holes(params))
    diameters = np.unique(np.round(bounds[:, 2] - bounds[:, 0], 2))
    unit = 50.0  # the inner height holds a single row
    smallest = params.min_gap_mm / INSCRIBED_WIDTH + DOT_MARGIN_MM
    expected = [unit / q**2 - params.min_feature_mm for q in range(1, 9) if unit / q**2 - params.min_feature_mm >= smallest]
    assert len(expected) == 4
    assert np.allclose(sorted(diameters), sorted(expected), atol=0.01)


def test_pascal_mod_rows_match_binomials() -> None:
    assert pascal_mod(5, 3) == [[1], [1, 1], [1, 2, 1], [1, 0, 0, 1], [1, 1, 0, 1, 1]]
    for m in (2, 3, 5, 6):
        for i, row in enumerate(pascal_mod(20, m)):
            assert row == [math.comb(i, j) % m for j in range(i + 1)]
    assert all(r != 0 for r in pascal_mod(27, 3)[26])


def test_pascal_holes_sit_on_nonzero_cells_and_grow_with_residue() -> None:
    params = NumbersParams(plot="pascal_mod", modulus=5, **SMALL)
    bounds = inner_bounds(80.0, 60.0, params.frame_mm)
    xy, residues = pascal_cells(params, bounds)
    cx, cy = centre(params)
    top = np.flatnonzero(np.isclose(xy[:, 1], xy[:, 1].min()))
    apex = top[np.argmin(np.abs(xy[top, 0] - cx))]
    assert math.isclose(xy[apex, 0], cx) and residues[apex] == 1
    left, _ = shapely.STRtree(shapely.points(xy)).query(shapely.points(xy), predicate="dwithin", distance=params.pitch_mm - TOL)
    assert np.array_equal(np.unique(left), np.arange(len(xy))) and len(left) == len(xy)
    dots = full_holes(params)
    tree = shapely.STRtree(dots)
    cells = shapely.points(xy)
    covered = tree.query(cells, predicate="within")[0]
    hit = np.zeros(len(xy), dtype=bool)
    hit[covered] = True
    assert not hit[residues == 0].any()
    assert len(np.unique(covered)) == len(dots)
    sizes = {}
    for cell, dot in zip(*tree.query(cells, predicate="within"), strict=True):
        b = dots[dot].bounds
        sizes.setdefault(int(residues[cell]), set()).add(round(b[2] - b[0], 3))
    assert sorted(sizes) == [1, 2, 3, 4]
    assert all(len(s) == 1 for s in sizes.values())
    widths = [next(iter(sizes[r])) for r in (1, 2, 3, 4)]
    assert all(a < b for a, b in zip(widths, widths[1:]))
    assert math.isclose(widths[-1], params.dot_mm, abs_tol=TOL)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"dot_mm": 1.0}, "min_gap"),
        ({"pitch_mm": 3.0}, "pitch_mm >= 3.9"),
        ({"modulus": 1}, "modulus >= 2"),
        ({"plot": "pascal_mod", "modulus": 50}, "modulus <= 14"),
        ({"plot": "spiral"}, "unknown plot"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(NumbersParams(**{**SMALL, **override}))


def test_meta_reports_effective_params() -> None:
    pattern = cached(NumbersParams(**SMALL))
    assert pattern.name == "numbers"
    assert pattern.meta == {"plot": "phyllotaxis", "pitch_mm": 4.0, "dot_mm": 2.4, "modulus": 3, "dots": len(pattern.holes)}
