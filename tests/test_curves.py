import math

import numpy as np
import pytest
from shapely import Polygon, box, unary_union
from shapely.affinity import rotate
from shapely.geometry import Point

from decor_plate.curves import (
    HEX_DIRS,
    SQUARE_DIRS,
    Curve,
    CurvesParams,
    arrowhead_piece,
    arrowhead_row,
    arrowhead_tile,
    curve_points,
    dragon_curves,
    dragon_paths,
    generate,
    grid_size,
    layout,
)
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


@pytest.mark.parametrize("curve", ["peano", "gosper", "moore", "dragon", "koch", "arrowhead"])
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


@pytest.mark.parametrize("curve", ["peano", "moore", "dragon", "koch", "arrowhead"])
def test_small_sheet_validates(curve: Curve) -> None:
    p = CurvesParams(curve=curve, width_mm=80, height_mm=60)
    report = validate(rasterize(generate(p), 200), 200, width_mm=p.width_mm, height_mm=p.height_mm)
    assert report.ok, str(report)


def test_four_dragons_cover_every_edge_around_the_origin_once() -> None:
    dragons, edges = dragon_curves(10)
    assert len(edges) == 4 * (dragons.shape[1] - 1)  # no lattice edge is walked twice
    r = 8
    assert all(((x, y), (x + 1, y)) in edges and ((x, y), (x, y + 1)) in edges
               for x in range(-r, r) for y in range(-r, r))


def test_dragon_corners_are_cut_through_distinct_edge_midpoints() -> None:
    paths = dragon_paths(dragon_curves(6)[0])
    for path in paths:
        steps = np.hypot(*np.diff(path, axis=0).T)
        # half an edge out of the shared origin, then only diagonals: the dragon never runs straight on
        assert steps[0] == pytest.approx(0.5)
        assert steps[1:] == pytest.approx(math.sqrt(0.5))
    midpoints = [tuple(p) for path in paths for p in path[1:]]
    assert len(set(midpoints)) == len(midpoints)


def test_dragon_starts_at_the_frame_corner() -> None:
    p = CurvesParams(curve="dragon", width_mm=80, height_mm=60)
    stroke, _ = layout(p)
    f = p.frame_mm
    # the four-fold start motif sits in the corner, the inner centre has no 90-degree symmetry
    assert stroke.contains(Point(f + 0.1, f + 0.1))
    disc = Point(p.width_mm / 2, p.height_mm / 2).buffer(12)
    local = stroke.intersection(disc)
    assert rotate(local, 90, origin=disc.centroid).symmetric_difference(local).area > 10


@pytest.mark.parametrize("order", [1, 2, 3])
def test_koch_edge_curve_is_a_self_avoiding_minkowski_sausage(order: int) -> None:
    points = curve_points("koch", order)
    assert len(points) == 8**order + 1
    assert len(set(points)) == len(points)
    assert points[-1] == (4**order, 0)
    assert _steps(points) <= set(SQUARE_DIRS)


def test_koch_grid_nodes_have_no_four_fold_pinwheel() -> None:
    p = CurvesParams(curve="koch", width_mm=80, height_mm=60)
    stroke, meta = layout(p)
    node = Point(p.width_mm / 2, p.height_mm / 2)
    local = stroke.intersection(node.buffer(2.5 * meta["segment_mm"]))
    assert rotate(local, 180, origin=node).symmetric_difference(local).area < 0.5
    assert rotate(local, 90, origin=node).symmetric_difference(local).area > 10


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_arrowhead_tile_spans_its_triangle_side(order: int) -> None:
    tile = arrowhead_tile(order)
    assert len(tile) == 3**order + 1
    assert (tile[0], tile[-1]) == (pytest.approx(0), pytest.approx(1))
    assert np.abs(np.diff(tile)) == pytest.approx(2.0**-order)
    assert len(set(np.round(tile, 9))) == len(tile)


@pytest.mark.parametrize("apex", [complex(0.5, math.sqrt(3) / 2), complex(0.5, -math.sqrt(3) / 2)])
def test_arrowhead_piece_stays_inside_its_triangle(apex: complex) -> None:
    p, q = 1 + 2j, 4 + 3j
    r = p + (q - p) * apex
    piece = arrowhead_piece(arrowhead_tile(3), p, q, r)
    assert (piece[0], piece[-1]) == (pytest.approx(p), pytest.approx(q))
    triangle = Polygon([(z.real, z.imag) for z in (p, q, r)]).buffer(1e-9)
    assert all(triangle.contains(Point(z.real, z.imag)) for z in piece)


def test_arrowhead_row_is_one_continuous_path() -> None:
    row = arrowhead_row(arrowhead_tile(2), [complex(i, 0) for i in range(4)], complex(0.5, -math.sqrt(3) / 2))
    assert (row[0], row[-1]) == (pytest.approx(0), pytest.approx(3))
    assert len(row) == 2 * 3 * 9 + 1
    assert np.abs(np.diff(row)) == pytest.approx(0.25)
