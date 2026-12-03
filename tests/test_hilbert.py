import pytest
from shapely import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.hilbert import HilbertParams, d2xy, generate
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
