import math

import pytest
from shapely import box, unary_union

from decor_plate.curves import HEX_DIRS, SQUARE_DIRS, Curve, CurvesParams, curve_points, generate, grid_size, layout
from decor_plate.render import rasterize
from decor_plate.validate import validate


def _steps(points: list[tuple[int, int]]) -> set[tuple[int, int]]:
    return {(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])}


@pytest.mark.parametrize("curve", ["peano", "moore"])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_grid_curves_visit_every_cell_once(curve: Curve, order: int) -> None:
    n = grid_size(curve, order)
    cells = curve_points(curve, order)
    assert sorted(cells) == [(x, y) for x in range(n) for y in range(n)]
    assert _steps(cells) <= set(SQUARE_DIRS)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_moore_curve_is_a_closed_loop(order: int) -> None:
    cells = curve_points("moore", order)
    (ax, ay), (bx, by) = cells[0], cells[-1]
    assert abs(ax - bx) + abs(ay - by) == 1


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_gosper_is_a_self_avoiding_lattice_walk(order: int) -> None:
    points = curve_points("gosper", order)
    assert len(points) == 7**order + 1
    assert len(set(points)) == len(points)
    assert _steps(points) <= set(HEX_DIRS)


@pytest.mark.parametrize("curve", ["peano", "gosper", "moore"])
def test_every_black_piece_touches_frame(curve: Curve) -> None:
    p = CurvesParams(curve=curve, width_mm=80, height_mm=60)
    stroke, _ = layout(p)
    f = p.frame_mm
    band = box(0, 0, p.width_mm, p.height_mm).difference(box(f, f, p.width_mm - f, p.height_mm - f))
    assert unary_union([stroke, band]).geom_type == "Polygon"


def test_auto_order_is_finest_with_enough_spacing() -> None:
    p = CurvesParams(curve="moore")
    meta = layout(p)[1]
    spacing = p.line_mm + p.gap_mm
    pitch = min(meta["pitch_x_mm"], meta["pitch_y_mm"])
    assert pitch >= spacing > pitch / 2


def test_gosper_spacing_and_explicit_order_scale() -> None:
    p = CurvesParams(width_mm=80, height_mm=60)
    auto = layout(p)[1]
    coarse = layout(CurvesParams(order=auto["order"] - 1, width_mm=80, height_mm=60))[1]
    target = (p.line_mm + p.gap_mm) * 2 / math.sqrt(3)
    assert auto["segment_mm"] == pytest.approx(target, abs=1e-4)
    # a coarser explicit order needs a longer segment to still cover the inner area
    assert coarse["segment_mm"] > target


@pytest.mark.parametrize(
    ("params", "match"),
    [
        (CurvesParams(line_mm=1.0), "min feature"),
        (CurvesParams(curve="peano", order=4, width_mm=80, height_mm=60), "order"),
        (CurvesParams(order=1), "order"),
    ],
)
def test_invalid_params_raise(params: CurvesParams, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(params)


def test_defaults_validate() -> None:
    report = validate(rasterize(generate(CurvesParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("curve", ["peano", "moore"])
def test_small_sheet_validates(curve: Curve) -> None:
    p = CurvesParams(curve=curve, width_mm=80, height_mm=60)
    report = validate(rasterize(generate(p), 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)
