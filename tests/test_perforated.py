import math
from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds
from decor_plate.perforated import LOBE_OFFSET, LOBE_RADIUS, SLOT_LENGTH_RATIO, PerforatedParams, generate
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
HOLES = ("round_60", "round_square", "slot_staggered", "square", "hexagon", "cloverleaf", "grecian")
STAGGERED = {"round_60", "slot_staggered", "hexagon", "cloverleaf"}


@cache
def cached(params: PerforatedParams) -> Pattern:
    return generate(params)


def nominal_pitch(hole: str, s: float, b: float) -> tuple[float, float]:
    """Period of the layout before stretching, derived independently from the hole geometry."""
    p = s + b
    if hole in ("round_60", "hexagon"):
        return p, p * math.sqrt(3) / 2
    if hole == "slot_staggered":
        return SLOT_LENGTH_RATIO * s + b, p
    if hole == "cloverleaf":
        r = LOBE_RADIUS * s
        a = LOBE_OFFSET * r + (2 * r + b) / math.sqrt(2)
        return 2 * a, a
    if hole == "grecian":
        cell = s + b * (1 + math.sqrt(2))
        return cell, cell
    return p, p


def hole_geoms(params: PerforatedParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in cached(params).holes])


def whole_holes(params: PerforatedParams) -> np.ndarray:
    """Holes clear of the frame, i.e. not clipped by it."""
    holes = hole_geoms(params)
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    b = shapely.bounds(holes)
    inside = (b[:, 0] > x0 + TOL) & (b[:, 1] > y0 + TOL) & (b[:, 2] < x1 - TOL) & (b[:, 3] < y1 - TOL)
    return holes[inside]


@pytest.mark.parametrize("hole", HOLES)
def test_period_fits_the_inner_area_exactly_and_holes_keep_the_bridge(hole: str) -> None:
    params = PerforatedParams(**SMALL, hole=hole)
    meta = cached(params).meta
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    px0, py0 = nominal_pitch(hole, params.size_mm, params.bridge_mm)
    assert meta["columns"] == math.floor((x1 - x0) / px0)
    assert meta["rows"] == math.floor((y1 - y0) / py0)
    assert meta["columns"] * meta["pitch_x_mm"] == pytest.approx(x1 - x0, abs=1e-3)
    assert meta["rows"] * meta["pitch_y_mm"] == pytest.approx(y1 - y0, abs=1e-3)

    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.bridge_mm - TOL)
    assert np.array_equal(left, right)
    # The narrowest bridge is the nominal one, widened at most by the stretch of the period.
    stretch = meta["pitch_x_mm"] - px0 + meta["pitch_y_mm"] - py0
    slack = params.bridge_mm + stretch + TOL
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=slack)
    assert np.any(left != right)


@pytest.mark.parametrize("hole", sorted(set(HOLES) - {"grecian"}))
def test_rows_are_one_pitch_apart_and_staggered_by_half_a_pitch(hole: str) -> None:
    params = PerforatedParams(**SMALL, hole=hole)
    meta = cached(params).meta
    px, py = meta["pitch_x_mm"], meta["pitch_y_mm"]
    xy = shapely.get_coordinates(shapely.centroid(whole_holes(params)))
    row = np.round((xy[:, 1] - xy[:, 1].min()) / py)
    assert np.allclose(xy[:, 1], xy[:, 1].min() + row * py, atol=0.01)
    firsts = []
    for r in np.unique(row):
        xs = np.sort(xy[row == r, 0])
        assert np.allclose(np.diff(xs), px, atol=0.01)
        firsts.append(xs[0])
    shift = np.mod(np.diff(firsts), px)
    expected = px / 2 if hole in STAGGERED else 0.0
    assert np.allclose(np.minimum(shift, px - shift), expected, atol=0.02)


@pytest.mark.parametrize(
    ("hole", "width", "height"),
    [
        ("round_60", 1.0, 1.0),
        ("round_square", 1.0, 1.0),
        ("slot_staggered", SLOT_LENGTH_RATIO, 1.0),
        ("square", 1.0, 1.0),
        ("hexagon", 1.0, None),
        ("cloverleaf", 1.0, 1.0),
    ],
)
def test_whole_holes_have_the_hole_size(hole: str, width: float, height: float | None) -> None:
    params = PerforatedParams(**SMALL, hole=hole)
    b = shapely.bounds(whole_holes(params))
    s = params.size_mm
    assert np.allclose(b[:, 2] - b[:, 0], width * s, atol=0.02)
    h = b[:, 3] - b[:, 1]
    if height is None:  # hexagon vertices are rounded by the fillet; only the flats keep the exact size
        assert np.all((h > s) & (h < 2 / math.sqrt(3) * s))
    else:
        assert np.allclose(h, height * s, atol=0.02)


def test_square_and_hexagon_holes_are_straight_sided_unlike_round_ones() -> None:
    def fill(hole: str) -> float:
        holes = whole_holes(PerforatedParams(**SMALL, hole=hole))
        d = shapely.bounds(holes)[:, 2] - shapely.bounds(holes)[:, 0]
        return float(np.mean(shapely.area(holes) / d**2))

    assert fill("round_square") == pytest.approx(math.pi / 4, abs=0.01)
    assert fill("square") > 0.97
    assert fill("hexagon") == pytest.approx(math.sqrt(3) / 2, abs=0.01)


def test_cloverleaf_holes_have_four_notched_lobes() -> None:
    params = PerforatedParams(**SMALL, hole="cloverleaf")
    for hole in whole_holes(params):
        c = hole.centroid
        reach = [
            shapely.length(shapely.intersection(hole, shapely.LineString([(c.x, c.y), (c.x + dx, c.y + dy)])))
            for dx, dy in ((10, 0), (0, 10), (-10, 0), (0, -10), (7, 7), (-7, 7), (7, -7), (-7, -7))
        ]
        lobes, notches = np.array(reach[:4]), np.array(reach[4:])
        assert np.allclose(lobes, params.size_mm / 2, atol=0.02)
        assert np.all(notches < 0.85 * lobes.min())
        assert hole.area < 0.97 * hole.convex_hull.area


def test_grecian_cells_hold_four_triangles_split_by_an_x_of_bridge_width() -> None:
    params = PerforatedParams(**SMALL, hole="grecian")
    meta = cached(params).meta
    x0, y0, _, _ = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    triangles = whole_holes(params)
    xy = shapely.get_coordinates(shapely.centroid(triangles))
    cells = np.floor((xy - (x0, y0)) / (meta["pitch_x_mm"], meta["pitch_y_mm"])).astype(int)
    keys, counts = np.unique(cells, axis=0, return_counts=True)
    assert len(keys) == meta["columns"] * meta["rows"]
    assert np.all(counts == 4)
    for key in keys:
        group = triangles[np.all(cells == key, axis=1)]
        centre = (x0 + (key[0] + 0.5) * meta["pitch_x_mm"], y0 + (key[1] + 0.5) * meta["pitch_y_mm"])
        assert np.allclose(shapely.get_coordinates(shapely.centroid(group)).mean(axis=0), centre, atol=0.01)
        gaps = [group[i].distance(group[j]) for i in range(4) for j in range(i + 1, 4)]
        assert min(gaps) == pytest.approx(params.bridge_mm, abs=0.01)
        assert all(abs(g.area - group[0].area) < 0.01 for g in group)


@pytest.mark.parametrize("hole", HOLES)
def test_pattern_validates(hole: str) -> None:
    params = PerforatedParams(**SMALL, hole=hole)
    report = validate(rasterize(cached(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    params = PerforatedParams()
    report = validate(rasterize(cached(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"bridge_mm": 1.0}, "bridge_mm >= 1.5"),
        ({"size_mm": 1.5}, "size_mm >= 1.55"),
        ({"hole": "grecian", "size_mm": 3.0}, "size_mm >= 3.72"),
        ({"hole": "cloverleaf", "size_mm": 2.5}, "size_mm >= 2.93"),
        ({"size_mm": 60.0}, "inner area"),
        ({"size_mm": 1.6, "bridge_mm": 20.0}, "coverage range.*larger size_mm"),
        ({"hole": "square", "size_mm": 60.0, "bridge_mm": 1.5, "width_mm": 71.5, "height_mm": 71.5}, "coverage range.*smaller size_mm"),
        ({"hole": "star"}, "unknown hole"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float | str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(PerforatedParams(**{**SMALL, **override}))


def test_meta_reports_effective_params() -> None:
    pattern = cached(PerforatedParams(**SMALL))
    assert pattern.name == "perforated"
    assert pattern.meta == {
        "hole": "round_60",
        "size_mm": 5.0,
        "bridge_mm": 2.0,
        "pitch_x_mm": 7.0,
        "pitch_y_mm": 6.25,
        "columns": 10,
        "rows": 8,
        "holes": len(pattern.holes),
        "material": pattern.meta["material"],
    }
    assert 0.5 < pattern.meta["material"] < 0.6
