import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.leaded import QUARRY_ASPECT, LeadedParams, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate


def holes(params: LeadedParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(params).holes]


def hole_at(hs: list[ShapelyPolygon], x: float, y: float) -> ShapelyPolygon:
    found = [h for h in hs if h.contains(Point(x, y))]
    assert len(found) == 1, f"expected one hole at ({x:.2f}, {y:.2f}), found {len(found)}"
    return found[0]


def min_pair_distance(hs: list[ShapelyPolygon]) -> float:
    geoms = np.array(hs, dtype=object)
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=5.0)
    pairs = [(a, b) for a, b in zip(left, right) if a < b]
    return min(hs[a].distance(hs[b]) for a, b in pairs)


@pytest.mark.parametrize("layout", ["quarries", "rondels", "margin", "geometric_panel", "tiffany_shards"])
def test_layout_passes_validation(layout: str) -> None:
    params = LeadedParams(layout=layout, width_mm=80.0, height_mm=60.0)
    report = validate(rasterize(generate(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize("layout", ["quarries", "rondels", "margin", "geometric_panel", "tiffany_shards"])
def test_neighbouring_panes_are_one_came_apart(layout: str) -> None:
    hs = holes(LeadedParams(layout=layout, came_mm=2.5))
    assert min_pair_distance(hs) >= 2.5 - 0.01


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(LeadedParams()), 200), 200)
    assert report.ok, str(report)


def test_quarry_panes_are_tall_diamonds() -> None:
    p = LeadedParams()
    pane = hole_at(holes(p), p.width_mm / 2, p.height_mm / 2)
    hw, hh = p.pane_mm / 2, QUARRY_ASPECT * p.pane_mm / 2
    diamond = ShapelyPolygon([(-hw, 0), (0, -hh), (hw, 0), (0, hh)]).buffer(-p.came_mm / 2, join_style="mitre")
    assert pane.area == pytest.approx(diamond.area, rel=0.04)
    x0, y0, x1, y1 = pane.bounds
    assert (y1 - y0) / (x1 - x0) == pytest.approx(QUARRY_ASPECT, rel=0.05)


def test_rondels_are_round_with_small_in_between_pieces() -> None:
    p = LeadedParams(layout="rondels")
    hs = holes(p)
    cx, cy = p.width_mm / 2, p.height_mm / 2
    roundel = hole_at(hs, cx, cy)
    assert roundel.area == pytest.approx(math.pi * ((p.pane_mm - p.came_mm) / 2) ** 2, rel=0.02)
    pitch = p.pane_mm + p.came_mm
    filler = hole_at(hs, cx + pitch / 2, cy + pitch * math.sqrt(3) / 6)
    assert filler.area < 0.15 * roundel.area
    assert filler.distance(roundel) == pytest.approx(p.came_mm, abs=0.05)


def test_margin_lights_have_nine_panes_each() -> None:
    p = LeadedParams(layout="margin", width_mm=80.0, height_mm=60.0)
    hs = holes(p)
    assert len(hs) == 9  # one sash light: centre, four strips, four corner squares
    m = p.pane_mm / 3
    corner = hole_at(hs, p.frame_mm + m / 2, p.frame_mm + m / 2)
    x0, y0, x1, y1 = corner.bounds
    assert x1 - x0 == pytest.approx(m - p.came_mm, abs=0.1)
    assert y1 - y0 == pytest.approx(m - p.came_mm, abs=0.1)
    assert len(holes(LeadedParams(layout="margin"))) == 9 * 3 * 2


def test_geometric_panel_has_square_inside_overlapping_circle() -> None:
    side, frame = 72.0, 5.0
    p = LeadedParams(layout="geometric_panel", width_mm=2 * frame + 3 * side, height_mm=2 * frame + 2 * side)
    hs = holes(p)
    mx, my, a = frame + 1.5 * side, frame + side / 2, side / 6
    square = hole_at(hs, mx, my)
    x0, y0, x1, y1 = square.bounds
    assert x1 - x0 == pytest.approx(2 * a - p.came_mm, abs=0.1)
    assert y1 - y0 == pytest.approx(2 * a - p.came_mm, abs=0.1)
    cap = hole_at(hs, mx, my - a - p.came_mm)
    assert cap.bounds[1] == pytest.approx(my - 1.7 * a + p.came_mm / 2, abs=0.1)
    assert cap.bounds[3] == pytest.approx(my - a - p.came_mm / 2, abs=0.1)


def test_tiffany_shards_are_straight_cut() -> None:
    hs = holes(LeadedParams(layout="tiffany_shards"))
    assert len(hs) > 100
    assert all(h.area >= 0.97 * h.convex_hull.area for h in hs)


def test_tiffany_shards_are_deterministic_and_seeded() -> None:
    a = generate(LeadedParams(layout="tiffany_shards", seed=3))
    assert a == generate(LeadedParams(layout="tiffany_shards", seed=3))
    assert a.holes != generate(LeadedParams(layout="tiffany_shards", seed=4)).holes


@pytest.mark.parametrize("seed", range(6))
def test_tiffany_seed_sweep(seed: int) -> None:
    params = LeadedParams(layout="tiffany_shards", pane_mm=12.0, seed=seed, width_mm=80.0, height_mm=60.0)
    report = validate(rasterize(generate(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"came_mm": 1.0}, "came_mm"),
        ({"layout": "margin", "pane_mm": 6.0}, "too small"),
        ({"pane_mm": 30.0, "width_mm": 80.0, "height_mm": 60.0}, "too large"),
        ({"layout": "margin", "pane_mm": 120.0, "came_mm": 1.5}, "lead"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(LeadedParams(**overrides))


def test_meta_reports_effective_params() -> None:
    meta = generate(LeadedParams(layout="rondels", pane_mm=20.0)).meta
    assert meta["layout"] == "rondels"
    assert meta["pane_mm"] == 20.0
    assert meta["came_mm"] == 2.0
