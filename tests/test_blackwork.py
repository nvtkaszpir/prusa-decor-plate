from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.blackwork import FILLS, BlackworkParams, Fill, clearance_units, generate, stitches, tiled_segments
from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.validate import validate

FILL_NAMES = list(get_args(Fill))
SMALL = {"width_mm": 80.0, "height_mm": 60.0}


def hole_geoms(params: BlackworkParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(params).holes]


def test_every_fill_has_a_unit() -> None:
    assert sorted(FILLS) == sorted(FILL_NAMES)
    assert len(FILL_NAMES) >= 4


@pytest.mark.parametrize("fill", FILL_NAMES)
def test_fill_validates(fill: str) -> None:
    pattern = generate(BlackworkParams(fill=fill, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    pattern = generate(BlackworkParams())
    report = validate(rasterize(pattern, 200), 200, width_mm=SHEET_WIDTH_MM, height_mm=SHEET_HEIGHT_MM)
    assert report.ok, str(report)


@pytest.mark.parametrize("fill", FILL_NAMES)
def test_unit_is_counted_and_tiles_into_one_connected_lattice(fill: str) -> None:
    unit = FILLS[fill]
    pts = np.array(unit.segments, dtype=float)
    assert np.array_equal(pts, np.round(pts))  # every stitch ends on a hole of the counted grid
    d = np.abs(pts[:, 1] - pts[:, 0])
    # stitches run along the threads, at 45 degrees, or over 2 x 1 threads
    assert all(dx == 0 or dy == 0 or dx == dy or 2 * min(dx, dy) == max(dx, dy) for dx, dy in d)
    lines = shapely.union_all(shapely.linestrings(tiled_segments(fill, range(-1, 2), range(-1, 2))))
    assert lines.buffer(1e-6).geom_type == "Polygon"
    assert clearance_units(fill) >= 1.0


@pytest.mark.parametrize("fill", FILL_NAMES)
def test_black_lines_and_frame_are_one_piece_and_holes_lie_between_lines(fill: str) -> None:
    params = BlackworkParams(fill=fill, **SMALL)
    sheet = shapely.box(0.0, 0.0, params.width_mm, params.height_mm)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    black = stitches(params)
    assert shapely.union_all([sheet.difference(inner.buffer(-1e-3, join_style="mitre")), black]).geom_type == "Polygon"
    holes = hole_geoms(params)
    assert holes
    assert shapely.is_valid(holes).all()
    white = inner.difference(black)
    assert shapely.covers(white.buffer(0.3), holes).all()  # the corner closing may round line tips by 0.25 mm
    # every hole is separated from the next by at least a line
    tree = shapely.STRtree(holes)
    left, right = tree.query(holes, predicate="dwithin", distance=params.min_feature_mm - 1e-3)
    assert np.all(left == right)


@pytest.mark.parametrize("fill", FILL_NAMES)
def test_holes_repeat_with_the_unit_period(fill: str) -> None:
    params = BlackworkParams(fill=fill, width_mm=180.0, height_mm=180.0)
    period = FILLS[fill].period * params.grid_mm
    holes = hole_geoms(params)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    core = inner.buffer(-(period + 2.0), join_style="mitre")
    tree = shapely.STRtree(shapely.centroid(holes))
    inside = [h for h in holes if core.contains(h)]
    assert len(inside) >= 4
    for hole in inside:
        for dx, dy in ((period, 0.0), (0.0, period), (-period, 0.0), (0.0, -period)):
            target = shapely.Point(hole.centroid.x + dx, hole.centroid.y + dy)
            twin = holes[int(tree.nearest(target))]
            assert twin.centroid.distance(target) < 0.05, (fill, hole.centroid)
            assert twin.area == pytest.approx(hole.area, rel=1e-3)


def test_fills_are_distinct() -> None:
    signatures = set()
    for fill in FILL_NAMES:
        params = BlackworkParams(fill=fill, width_mm=130.0, height_mm=130.0)
        inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
        core = inner.buffer(-20.0, join_style="mitre")
        areas = sorted({round(h.area) for h in hole_geoms(params) if core.contains(h)})
        signatures.add(tuple(areas))
    assert len(signatures) == len(FILL_NAMES)


def test_stars_and_crosses_has_eight_point_stars() -> None:
    params = BlackworkParams(fill="stars_and_crosses", width_mm=130.0, height_mm=130.0)
    cx, cy = params.width_mm / 2, params.height_mm / 2
    star = next(h for h in hole_geoms(params) if h.contains(shapely.Point(cx, cy)))
    # sample the outline radius around the centre: eight tips, alternating with eight notches
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    rays = shapely.linestrings(np.stack([np.full_like(angles, cx), np.full_like(angles, cy), cx + 30 * np.cos(angles), cy + 30 * np.sin(angles)], axis=1).reshape(-1, 2, 2))
    radius = shapely.length(shapely.intersection(rays, star))
    peaks = (radius > np.roll(radius, 1)) & (radius >= np.roll(radius, -1)) & (radius > radius.mean())
    assert peaks.sum() == 8


def test_deterministic() -> None:
    params = BlackworkParams(fill="diamond_vines", **SMALL)
    assert generate(params) == generate(params)


def test_default_meta() -> None:
    meta = generate(BlackworkParams(**SMALL)).meta
    assert meta["fill"] == "octagon_lattice"
    assert meta["grid_mm"] == 3.6
    assert meta["line_mm"] == 1.5
    assert meta["period_mm"] == pytest.approx(6 * 3.6)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"line_mm": 1.0}, "use line_mm >= 1.5"),
        ({"grid_mm": 2.5}, "use grid_mm >= 3"),
        ({"grid_mm": 0.0}, "grid_mm must be > 0"),
        ({"grid_mm": 7.0, "fill": "stepped_diamonds", **SMALL}, "use grid_mm <= 5"),
        ({"fill": "lattice"}, "unknown fill"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(BlackworkParams(**override))  # type: ignore[arg-type]


def test_suggested_grid_is_feasible() -> None:
    generate(BlackworkParams(grid_mm=3.0, **SMALL))
