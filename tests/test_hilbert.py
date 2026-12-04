import math

import pytest
from shapely import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.hilbert import HilbertParams, d2xy, diagonal_path, generate, rounded_corners
from decor_plate.render import rasterize
from decor_plate.validate import validate


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_d2xy_visits_every_cell_once_with_unit_steps(order: int) -> None:
    n = 1 << order
    cells = [d2xy(order, d) for d in range(n * n)]
    assert len(set(cells)) == n * n
    assert all(0 <= x < n and 0 <= y < n for x, y in cells)
    assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(cells, cells[1:]))
    assert cells[0] == (0, 0) and cells[-1] == (n - 1, 0)


def test_auto_order_for_defaults() -> None:
    meta = generate(HilbertParams()).meta
    assert meta["order"] == 6
    assert meta["pitch_x_mm"] == pytest.approx(3.8125)
    assert meta["pitch_y_mm"] == pytest.approx(3.7656)


def test_path_touches_frame() -> None:
    p = HilbertParams(width_mm=80, height_mm=60)
    pattern = generate(p)
    order = pattern.meta["order"]
    pitch_x = pattern.meta["pitch_x_mm"]
    y = p.height_mm - p.frame_mm - 0.05
    ends = [Point(p.frame_mm + pitch_x / 2, y), Point(p.width_mm - p.frame_mm - pitch_x / 2, y)]
    holes = [ShapelyPolygon(h) for h in pattern.holes]
    assert order >= 1
    # both path ends are material right at the inner bottom edge, joining the frame
    assert not any(h.intersects(pt.buffer(0.3)) for h in holes for pt in ends)


def test_explicit_order_too_high_raises() -> None:
    with pytest.raises(ValueError, match="order"):
        generate(HilbertParams(order=8, width_mm=80, height_mm=60))


def test_thin_line_raises() -> None:
    with pytest.raises(ValueError, match="min feature"):
        generate(HilbertParams(line_mm=1.0))


def test_defaults_validate() -> None:
    report = validate(rasterize(generate(HilbertParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", ["rounded", "double", "diagonal"])
def test_style_validates(style: str) -> None:
    pattern = generate(HilbertParams(style=style, width_mm=80.0, height_mm=60.0))
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert pattern.meta["style"] == style
    assert report.ok, str(report)


def test_rounded_corners_cut_inside_the_turn() -> None:
    pts = rounded_corners([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (20.0, 10.0)], 2.0)
    assert pts[0] == (0.0, 0.0) and pts[-1] == (20.0, 10.0)
    # first turn: arc around (8, 2) from (8, 0) to (10, 2); second: around (12, 8) from (10, 8) to (12, 10)
    assert pts[1] == pytest.approx((8.0, 0.0)) and pts[9] == pytest.approx((10.0, 2.0))
    assert pts[10] == pytest.approx((10.0, 8.0)) and pts[18] == pytest.approx((12.0, 10.0))
    assert all(math.dist(p, (8.0, 2.0)) == pytest.approx(2.0) for p in pts[1:10])
    assert all(math.dist(p, (12.0, 8.0)) == pytest.approx(2.0) for p in pts[10:19])
    # the arcs bulge into the turns, never past the original corners
    assert LineString(pts).distance(Point(10.0, 0.0)) == pytest.approx(2.0 * (math.sqrt(2) - 1), abs=0.01)


def test_double_path_ends_are_two_lines_around_an_open_channel() -> None:
    p = HilbertParams(style="double", width_mm=80, height_mm=60)
    pattern = generate(p)
    pitch_x, pitch_y = pattern.meta["pitch_x_mm"], pattern.meta["pitch_y_mm"]
    channel = (min(pitch_x, pitch_y) - 2 * p.line_mm) / 2
    y = p.height_mm - p.frame_mm - 0.05
    holes = [ShapelyPolygon(h) for h in pattern.holes]
    for end_x in (p.frame_mm + pitch_x / 2, p.width_mm - p.frame_mm - pitch_x / 2):
        # the white channel runs into the frame, the two black lines beside it join the frame
        assert any(h.contains(Point(end_x, y)) for h in holes)
        for side in (-1, 1):
            line_mid = Point(end_x + side * (channel + p.line_mm) / 2, y)
            assert not any(h.intersects(line_mid.buffer(0.3)) for h in holes)


def test_diagonal_path_is_rotated_and_covers_the_inner_rect() -> None:
    w, h, order = 70.0, 50.0, 4
    span = (w + h) / math.sqrt(2)
    pitch = span / (1 << order)
    path = diagonal_path(order, span, (40.0, 30.0))
    pts = list(path.coords)
    assert len(pts) == 4**order
    assert all(abs(abs(b[0] - a[0]) - abs(b[1] - a[1])) < 1e-9 for a, b in zip(pts, pts[1:]))
    assert all(math.dist(a, b) == pytest.approx(pitch) for a, b in zip(pts, pts[1:]))
    # every inner-rect corner lies within half a cell diagonal of the curve
    corners = [(5.0, 5.0), (75.0, 5.0), (5.0, 55.0), (75.0, 55.0)]
    assert all(path.distance(Point(c)) <= pitch / math.sqrt(2) + 1e-6 for c in corners)


def test_double_auto_order_splits_pitch_into_two_lines_and_two_gaps() -> None:
    meta = generate(HilbertParams(style="double")).meta
    assert meta["order"] == 5
    assert (min(meta["pitch_x_mm"], meta["pitch_y_mm"]) - 2 * 2.0) / 2 >= 1.5
