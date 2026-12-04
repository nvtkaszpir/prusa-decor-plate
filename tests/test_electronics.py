import math
import re
from collections import Counter
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.electronics import (
    BB_PITCH,
    DIRS,
    PITCH_FACTOR,
    ElectronicsParams,
    Style,
    _lanes,
    _logic,
    _paths,
    _pcb,
    _schematic,
    generate,
)
from decor_plate.geometry import inner_bounds, inner_box
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES: tuple[str, ...] = get_args(Style)


def hole_geoms(params: ElectronicsParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes], dtype=object)


def assert_validates(params: ElectronicsParams, dpi: float = 200) -> None:
    report = validate(rasterize(generate(params), dpi), dpi, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize("symbols", [True, False])
@pytest.mark.parametrize("style", STYLES)
def test_small_pattern_validates(style: str, symbols: bool) -> None:
    assert_validates(ElectronicsParams(style=style, symbols=symbols, **SMALL))


def test_default_full_sheet_validates() -> None:
    assert_validates(ElectronicsParams())


@pytest.mark.parametrize("style", STYLES)
def test_full_sheet_style_validates(style: str) -> None:
    assert_validates(ElectronicsParams(style=style, seed=2))


@pytest.mark.parametrize("seed", range(1, 5))
@pytest.mark.parametrize("symbols", [True, False])
@pytest.mark.parametrize("style", STYLES)
def test_seed_sweep_validates(style: str, symbols: bool, seed: int) -> None:
    assert_validates(ElectronicsParams(style=style, symbols=symbols, seed=seed, **SMALL))


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("size", [SMALL, {}], ids=["small", "full"])
def test_holes_are_simple_inside_and_min_feature_apart(style: str, size: dict[str, float]) -> None:
    params = ElectronicsParams(style=style, **size)
    holes = hole_geoms(params)
    assert holes.size > 3
    assert shapely.is_valid(holes).all()
    assert all(len(h.interiors) == 0 for h in holes)
    assert shapely.covers(inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("style", STYLES)
def test_same_seed_is_deterministic_and_seeds_differ(style: str) -> None:
    a = generate(ElectronicsParams(style=style, seed=3, **SMALL))
    assert a.holes == generate(ElectronicsParams(style=style, seed=3, **SMALL)).holes
    assert a.holes != generate(ElectronicsParams(style=style, seed=4, **SMALL)).holes


def symbol_holes(params: ElectronicsParams) -> np.ndarray:
    """Hole areas; on a breadboard without the plain contact holes (the most common shape)."""
    areas = np.round(shapely.area(hole_geoms(params)), 3)
    if params.style == "breadboard":
        common = Counter(areas.tolist()).most_common(1)[0][0]
        areas = areas[areas != common]
    return areas


@pytest.mark.parametrize("style", STYLES)
def test_symbols_add_more_and_smaller_holes(style: str) -> None:
    drawn = symbol_holes(ElectronicsParams(style=style, symbols=True))
    bare = symbol_holes(ElectronicsParams(style=style, symbols=False))
    assert drawn.size > bare.size
    assert drawn.mean() < bare.mean()


def strokes_survive(params: ElectronicsParams, black: shapely.Geometry) -> None:
    """No black piece was lost inside a hole, i.e. every stroke is joined to the frame.

    Holes may only nibble the sharp convex corners of the black (their concave corners are rounded).
    """
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    holes = shapely.union_all(hole_geoms(params))
    pieces = shapely.get_parts(black.intersection(inner))
    lost = shapely.area(shapely.intersection(pieces, holes))
    assert (lost <= 0.05 * shapely.area(pieces) + 0.05).all()


@pytest.mark.parametrize("symbols", [True, False])
def test_schematic_wires_and_symbols_hang_on_the_frame(symbols: bool) -> None:
    params = ElectronicsParams(style="schematic", symbols=symbols)
    bounds = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    ink, meta = _schematic(params, np.random.default_rng(params.seed), bounds)
    strokes_survive(params, ink.black(params.line_mm))
    if symbols:
        assert meta["components"] >= 30 and meta["terminals"] >= 3 and meta["ics"] >= 1
    else:
        assert meta["components"] == meta["terminals"] == meta["ics"] == 0


@pytest.mark.parametrize("symbols", [True, False])
def test_logic_gates_hang_on_the_frame_in_columns(symbols: bool) -> None:
    params = ElectronicsParams(style="logic", symbols=symbols, seed=1)
    bounds = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    ink, meta = _logic(params, np.random.default_rng(params.seed), bounds)
    strokes_survive(params, ink.black(params.line_mm))
    assert meta["columns"] >= 3
    assert meta["gates"] >= meta["columns"] * meta["rows"] // 2


def test_logic_gate_outlines_enclose_white_bodies() -> None:
    drawn = hole_geoms(ElectronicsParams(style="logic", seed=1))
    bare = hole_geoms(ElectronicsParams(style="logic", seed=1, symbols=False))
    meta = generate(ElectronicsParams(style="logic", seed=1)).meta
    u = ElectronicsParams().pitch_mm
    small = lambda holes: int((shapely.area(holes) < 2 * u * u).sum())  # noqa: E731
    assert small(drawn) - small(bare) >= meta["gates"]


@pytest.mark.parametrize("seed", range(10))
def test_shared_lanes_keep_their_tracks_apart(seed: int) -> None:
    rng = np.random.default_rng(seed)
    spans = {}
    for s in range(20):
        lo = float(rng.integers(0, 40)) * 4
        spans[s] = (lo, lo + float(rng.integers(0, 10)) * 4)
    lanes = _lanes(spans, 4.0)
    assert sorted(lanes) == sorted(spans)
    for a in spans:
        for b in spans:
            if a < b and lanes[a] == lanes[b]:
                (lo_a, hi_a), (lo_b, hi_b) = spans[a], spans[b]
                assert lo_b - hi_a >= 4.0 - TOL or lo_a - hi_b >= 4.0 - TOL
    assert max(lanes.values()) + 1 < len(spans)


@pytest.mark.parametrize("symbols", [True, False])
def test_pcb_copper_hangs_on_the_frame_with_drilled_vias(symbols: bool) -> None:
    params = ElectronicsParams(style="pcb", symbols=symbols)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    black, meta = _pcb(params, np.random.default_rng(params.seed), inner)
    strokes_survive(params, black)
    assert meta["vias"] >= 20
    assert (meta["footprints"] >= 8) == symbols
    holes = hole_geoms(params)
    round_drills = (shapely.area(holes) < 4.0) & (shapely.area(holes) > 2.0)
    assert int(round_drills.sum()) >= meta["vias"]


@pytest.mark.parametrize("seed", range(10))
def test_pcb_trace_paths_bend_by_45_degrees(seed: int) -> None:
    rng = np.random.default_rng(seed)
    for k in range(8):
        for path in _paths((0.0, 0.0), k, 12.0, 10.0, rng):
            headings = [math.atan2(y1 - y0, x1 - x0) for (x0, y0), (x1, y1) in zip(path, path[1:])]
            assert math.isclose(math.cos(headings[0]), DIRS[k][0], abs_tol=1e-9) and math.isclose(math.sin(headings[0]), DIRS[k][1], abs_tol=1e-9)
            for a0, a1 in zip(headings, headings[1:]):
                turn = abs((a1 - a0 + math.pi) % (2 * math.pi) - math.pi)
                assert math.isclose(turn, math.pi / 4, abs_tol=1e-9)


def test_breadboard_contact_holes_sit_on_the_hole_grid() -> None:
    params = ElectronicsParams(style="breadboard")
    holes = hole_geoms(params)
    areas = np.round(shapely.area(holes), 3)
    common = Counter(areas.tolist()).most_common(1)[0][0]
    contacts = holes[areas == common]
    assert contacts.size > 0.8 * holes.size
    pitch = BB_PITCH * params.pitch_mm
    xy = shapely.get_coordinates(shapely.centroid(contacts))
    offsets = (xy - xy[0]) / pitch
    assert np.allclose(offsets, np.round(offsets), atol=1e-3)
    meta = generate(params).meta
    assert meta["jumpers"] > 10 and meta["components"] > 10


def test_breadboard_without_symbols_has_only_jumpers() -> None:
    meta = generate(ElectronicsParams(style="breadboard", symbols=False)).meta
    assert meta["components"] == 0 and meta["jumpers"] > 10


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"style": "wiring"}, "unknown style"),
        ({"line_mm": 1.2}, "line_mm 1.2 is thinner"),
        ({"pitch_mm": 5.0}, "use pitch_mm >="),
        ({"style": "breadboard", "pitch_mm": 8.0}, "use pitch_mm >="),
        ({"style": "schematic", "pitch_mm": 40.0, **SMALL}, "too small"),
        ({"style": "logic", "pitch_mm": 40.0, **SMALL}, "too"),
        ({"style": "pcb", "pitch_mm": 40.0, **SMALL}, "too small"),
        ({"style": "breadboard", "pitch_mm": 40.0, **SMALL}, "too small"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(ElectronicsParams(**override))  # type: ignore[arg-type]


@pytest.mark.parametrize("style", STYLES)
def test_suggested_minimum_pitch_is_feasible(style: str) -> None:
    with pytest.raises(ValueError) as error:
        generate(ElectronicsParams(style=style, pitch_mm=4.0, **SMALL))
    match = re.search(r"use pitch_mm >= ([0-9.]+)", str(error.value))
    assert match
    pitch = float(match.group(1))
    assert pitch * PITCH_FACTOR[style] >= ElectronicsParams().line_mm + ElectronicsParams().min_gap_mm - TOL
    assert_validates(ElectronicsParams(style=style, pitch_mm=pitch, **SMALL))


def test_too_sparse_drawing_raises_with_a_working_line_width() -> None:
    with pytest.raises(ValueError, match="material inside the frame") as error:
        generate(ElectronicsParams(style="schematic", symbols=False, pitch_mm=25.0))
    match = re.search(r"line_mm >= ([0-9.]+)", str(error.value))
    assert match
    assert_validates(ElectronicsParams(style="schematic", symbols=False, pitch_mm=25.0, line_mm=float(match.group(1))))
