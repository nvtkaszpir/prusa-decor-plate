import math
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely import LineString
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.circuit import (
    CHIP_GAP,
    FANOUT,
    RIM,
    CircuitParams,
    Style,
    _Board,
    _bus_lanes,
    _central_chip,
    _random_chips,
    _route_pins,
    generate,
    pad_diameter,
)
from decor_plate.geometry import inner_bounds, inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES: tuple[str, ...] = get_args(Style)


def holes_of(params: CircuitParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def board_for(params: CircuitParams) -> _Board:
    bounds = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    return _Board(bounds, params.pitch_mm, pad_diameter(params) / 2)


@pytest.mark.parametrize("style", STYLES)
def test_small_pattern_validates(style: str) -> None:
    params = CircuitParams(style=style, **SMALL)
    report = validate(rasterize(generate(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    params = CircuitParams()
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("size", [SMALL, {}], ids=["small", "full"])
def test_holes_are_simple_inside_and_min_feature_apart(style: str, size: dict[str, float]) -> None:
    params = CircuitParams(style=style, **size)
    holes = holes_of(params)
    assert holes.size > 5
    assert shapely.is_valid(holes).all()
    assert all(len(h.interiors) == 0 for h in holes)
    assert shapely.covers(inner_box(params.width_mm, params.height_mm, params.frame_mm), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_at_least_trace_wide(style: str) -> None:
    params = CircuitParams(style=style, **SMALL)
    r = params.trace_mm / 2 - 0.05
    square_corners = 4 * (1 - math.pi / 4) * r**2  # pins and windows have up to four square corners
    for hole in holes_of(params):
        assert hole.area - hole.buffer(-r).buffer(r).area <= square_corners + 0.05


def test_every_random_trace_carries_a_round_pad() -> None:
    params = CircuitParams(style="traces", **SMALL)
    r = pad_diameter(params) / 2 - 0.05
    for hole in holes_of(params):
        assert not hole.buffer(-r).is_empty


@pytest.mark.parametrize("seed", range(20))
def test_bus_lanes_stay_one_pitch_apart_and_turn_by_45_degrees(seed: int) -> None:
    params = CircuitParams(style="bus")
    lanes = _bus_lanes(board_for(params), params, np.random.default_rng(seed))
    assert len(lanes) >= 3
    lines = [LineString(pts) for pts in lanes]
    for a in range(len(lines)):
        assert lines[a].is_simple
        for b in range(a + 1, len(lines)):
            assert lines[a].distance(lines[b]) >= params.pitch_mm - TOL
    for pts in lanes:
        angles = [math.atan2(y1 - y0, x1 - x0) for (x0, y0), (x1, y1) in zip(pts, pts[1:])]
        for a0, a1 in zip(angles, angles[1:]):
            turn = abs((a1 - a0 + math.pi) % (2 * math.pi) - math.pi)
            assert math.isclose(turn, math.pi / 4, abs_tol=1e-9)


def parallel_long_pairs(style: str) -> int:
    """Pairs of long holes running side by side one gap apart along their whole length."""
    params = CircuitParams(style=style)
    holes = holes_of(params)
    holes = holes[shapely.length(holes) / 2 > 12 * params.pitch_mm]
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.pitch_mm - params.trace_mm + TOL)
    pair = left < right
    return int((shapely.hausdorff_distance(holes[left[pair]], holes[right[pair]]) <= 3 * params.pitch_mm).sum())


def test_bus_routes_long_lanes_side_by_side() -> None:
    assert parallel_long_pairs("bus") >= 20
    assert parallel_long_pairs("traces") <= 5


def test_radial_pins_fan_out_from_central_chip() -> None:
    params = CircuitParams(style="radial")
    board = board_for(params)
    chip = _central_chip(board, params)
    assert math.isclose((chip.i0 + chip.i1) / 2, (board.nx - 1) / 2, abs_tol=0.5)
    assert math.isclose((chip.j0 + chip.j1) / 2, (board.ny - 1) / 2, abs_tol=0.5)
    traces = _route_pins(board, chip, params, 2.0, FANOUT, np.random.default_rng(0))
    assert len(traces) == 2 * (chip.i1 - chip.i0 - 1) + 2 * (chip.j1 - chip.j0 - 1)
    ci, cj = chip.centre
    gains = [
        math.hypot(t.nodes[-1][0] - ci, t.nodes[-1][1] - cj) - math.hypot(t.nodes[0][0] - ci, t.nodes[0][1] - cj)
        for t in traces
    ]
    assert np.median(gains) >= 5
    assert min(gains) >= 0


def test_radial_window_sits_at_the_sheet_centre() -> None:
    params = CircuitParams(style="radial")
    holes = holes_of(params)
    window = holes[np.argmax(shapely.area(holes))]
    assert math.isclose(window.centroid.x, params.width_mm / 2, abs_tol=params.pitch_mm)
    assert math.isclose(window.centroid.y, params.height_mm / 2, abs_tol=params.pitch_mm)


def test_chips_footprints_keep_a_passage_and_every_pin_is_cut() -> None:
    params = CircuitParams(style="chip")
    board = board_for(params)
    chips = _random_chips(board, np.random.default_rng(0))
    assert len(chips) >= 4
    for a, chip in enumerate(chips):
        assert chip.i0 - RIM >= 0 and chip.j0 - RIM >= 0
        assert chip.i1 + RIM < board.nx and chip.j1 + RIM < board.ny
        for other in chips[a + 1 :]:
            gap_i = max(other.i0 - chip.i1, chip.i0 - other.i1) - 2 * RIM
            gap_j = max(other.j0 - chip.j1, chip.j0 - other.j1) - 2 * RIM
            assert max(gap_i, gap_j) > CHIP_GAP
    pattern = generate(params)
    pins = sum(len(chip.pins()) for chip in chips)
    assert pattern.meta["chips"] == len(chips)
    assert pattern.meta["traces"] >= pins


def test_deterministic_per_seed() -> None:
    a = generate(CircuitParams(style="chip", **SMALL))
    assert a == generate(CircuitParams(style="chip", **SMALL))
    assert a.holes != generate(CircuitParams(style="chip", seed=1, **SMALL)).holes


def test_styles_differ() -> None:
    patterns = {tuple(generate(CircuitParams(style=s, **SMALL)).holes) for s in STYLES}
    assert len(patterns) == len(STYLES)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"trace_mm": 1.0}, "min_gap"),
        ({"pitch_mm": 3.0}, "min_feature"),
        ({"width_mm": 10.0}, "inner area"),
        ({"style": "radial", "width_mm": 30.0, "height_mm": 30.0}, "central chip"),
        ({"style": "chip", "width_mm": 30.0, "height_mm": 30.0}, "too small for a chip"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(CircuitParams(**{**SMALL, **override}))  # type: ignore[arg-type]


def test_default_meta() -> None:
    pattern = generate(CircuitParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "circuit")
    assert pattern.meta["style"] == "traces"
    assert pattern.meta["pad_mm"] == 3.2
    assert pattern.meta["holes"] == len(pattern.holes)
