import math
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds, inner_box
from decor_plate.render import rasterize
from decor_plate.sashiko import (
    MIN_ELONGATION,
    SEPARATION_MARGIN_MM,
    SHIPPO_UNITS,
    WORDS,
    SashikoParams,
    Style,
    generate,
)
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES: tuple[str, ...] = get_args(Style)
GRID_STYLES = ("hitomezashi", "jujizashi", "kakinohana")


def holes(params: SashikoParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def long_side(hole: ShapelyPolygon) -> np.ndarray:
    """Long side vector of the hole's minimum rotated rectangle."""
    ring = np.array(shapely.oriented_envelope(hole).exterior.coords)
    return max(np.diff(ring[:3], axis=0), key=np.linalg.norm)


def axis_angle_deg(hole: ShapelyPolygon) -> float:
    dx, dy = long_side(hole)
    return math.degrees(math.atan2(dy, dx)) % 180


def grid(lo: float, hi: float, unit: float) -> np.ndarray:
    n = math.floor((hi - lo) / unit)
    return lo + (hi - lo - n * unit) / 2 + np.arange(n + 1) * unit


def line_units(params: SashikoParams) -> tuple[list[list[int]], list[list[int]]]:
    """Grid units stitched on every vertical and horizontal line, asserting each stitch lies inside one grid edge."""
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    unit = params.stitch_mm
    xs, ys = grid(x0, x1, unit), grid(y0, y1, unit)
    vertical: list[list[int]] = [[] for _ in xs]
    horizontal: list[list[int]] = [[] for _ in ys]
    for hole in holes(params):
        bx0, by0, bx1, by1 = hole.bounds
        if by1 - by0 > bx1 - bx0:
            across, lo, hi, lines, origin, units = (bx0 + bx1) / 2, by0, by1, xs, ys[0], vertical
        else:
            across, lo, hi, lines, origin, units = (by0 + by1) / 2, bx0, bx1, ys, xs[0], horizontal
        k = int(np.argmin(np.abs(lines - across)))
        j = math.floor(((lo + hi) / 2 - origin) / unit)
        assert abs(lines[k] - across) < TOL
        assert origin + j * unit < lo < hi < origin + (j + 1) * unit
        units[k].append(j)
    return vertical, horizontal


def running_stitch_bit(units: list[int], n: int) -> int:
    """The line's first-stitch bit, asserting the line is a complete running stitch (every other unit)."""
    bit = 1 - units[0] % 2
    assert sorted(units) == [j for j in range(n) if (j + bit) % 2]
    return bit


def line_bits(params: SashikoParams) -> tuple[list[int], list[int]]:
    vertical, horizontal = line_units(params)
    return (
        [running_stitch_bit(units, len(horizontal) - 1) for units in vertical],
        [running_stitch_bit(units, len(vertical) - 1) for units in horizontal],
    )


@pytest.mark.parametrize("style", STYLES)
def test_pattern_validates(style: str) -> None:
    params = SashikoParams(style=style, **SMALL)
    report = validate(
        rasterize(generate(params), 200),
        200,
        width_mm=params.width_mm,
        height_mm=params.height_mm,
        frame_mm=params.frame_mm,
    )
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    params = SashikoParams()
    report = validate(rasterize(generate(params), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_stitches_are_separate_thread_wide_dashes_inside_the_frame(style: str) -> None:
    params = SashikoParams(style=style, **SMALL)
    geoms = holes(params)
    assert geoms.size
    assert shapely.is_valid(geoms).all()
    assert shapely.covers(inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(TOL), geoms).all()
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    for hole in geoms:
        assert hole.buffer(-params.min_gap_mm / 2 + TOL).geom_type == "Polygon"
        assert np.linalg.norm(long_side(hole)) >= MIN_ELONGATION * params.thread_mm - TOL


@pytest.mark.parametrize("style", GRID_STYLES)
def test_grid_styles_are_complete_running_stitches_on_axis(style: str) -> None:
    params = SashikoParams(style=style, **SMALL)
    angles = {round(axis_angle_deg(h)) % 180 for h in holes(params)}
    assert angles == {0, 90}
    v, w = line_bits(params)
    if style in WORDS:
        v_word, w_word = WORDS[style]
        assert v == np.resize([int(c) for c in v_word], len(v)).tolist()
        assert w == np.resize([int(c) for c in w_word], len(w)).tolist()


def test_hitomezashi_is_seeded_and_deterministic() -> None:
    base = SashikoParams(**SMALL)
    assert generate(base).holes == generate(base).holes
    bits = {seed: line_bits(SashikoParams(seed=seed, **SMALL)) for seed in range(4)}
    assert len({(tuple(v), tuple(w)) for v, w in bits.values()}) == 4
    for v, w in bits.values():
        assert 0 < sum(v) < len(v) and 0 < sum(w) < len(w)


def test_hitomezashi_corner_ends_keep_a_min_feature_gap() -> None:
    params = SashikoParams(**SMALL)
    geoms = holes(params)
    gaps = shapely.distance(geoms[:, None], geoms[None, :])
    np.fill_diagonal(gaps, np.inf)
    nearest = gaps.min(axis=1)
    assert nearest.min() >= params.min_feature_mm
    # stitches meeting at a grid corner are the closest pairs: their caps sit just past min_feature
    assert nearest.min() < params.min_feature_mm + 0.2


def test_asanoha_has_twelve_rays_around_each_star_and_six_directions() -> None:
    params = SashikoParams(style="asanoha_stitch", **SMALL)
    geoms = holes(params)
    assert {round(axis_angle_deg(h)) % 180 for h in geoms} == {0, 30, 60, 90, 120, 150}
    centre = Point(params.width_mm / 2, params.height_mm / 2)  # a lattice vertex
    dist = shapely.distance(centre, geoms)
    order = np.argsort(dist)
    assert np.ptp(dist[order[:12]]) < TOL
    assert dist[order[12]] > dist[order[0]] + 1.0
    xy = shapely.get_coordinates(shapely.centroid(geoms[order[:12]])) - (centre.x, centre.y)
    rays = np.sort(np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 360)
    assert np.allclose(np.diff(rays), 30.0, atol=0.01)


def test_shippo_stitches_follow_circles_with_eight_around_each_crossing() -> None:
    params = SashikoParams(style="shippo_stitch", width_mm=90.0, height_mm=90.0)
    geoms = holes(params)
    pitch = SHIPPO_UNITS * params.stitch_mm
    radius = pitch / math.sqrt(2) - (params.min_feature_mm + params.thread_mm + SEPARATION_MARGIN_MM) / 2
    centres = np.array([(45 + i * pitch, 45 + j * pitch) for i in range(-2, 3) for j in range(-2, 3)])
    for hole in geoms:
        ring = np.array(hole.exterior.coords)
        r = np.linalg.norm(ring[None, :, :] - centres[:, None, :], axis=2)
        # arcs are polylines: their chords sag inwards by < 0.01 mm
        assert (np.abs(r - radius) <= params.thread_mm / 2 + 0.01).all(axis=1).any()
    corner = Point(45 + pitch / 2, 45 + pitch / 2)
    dist = np.sort(shapely.distance(corner, geoms))
    assert np.ptp(dist[:8]) < TOL
    assert dist[8] > dist[0] + 1.0
    xy = shapely.get_coordinates(shapely.centroid(geoms)) - 45
    rotated = np.column_stack([-xy[:, 1], xy[:, 0]])
    assert len(xy) % 4 == 0
    assert np.linalg.norm(rotated[:, None] - xy[None, :], axis=2).min(axis=1).max() < 0.01


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"thread_mm": 1.4}, "min_gap"),
        ({"stitch_mm": 3.0}, "stitch_mm >= 3.3"),
        ({"thread_mm": 2.5}, "too short for hitomezashi"),
        ({"style": "asanoha_stitch", "stitch_mm": 3.5, "thread_mm": 1.9}, "too short for asanoha_stitch"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(SashikoParams(**{**SMALL, **override}))


def test_default_meta() -> None:
    pattern = generate(SashikoParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "sashiko")
    assert pattern.meta == {
        "style": "hitomezashi",
        "stitch_mm": 6.0,
        "thread_mm": 1.8,
        "seed": 0,
        "stitches": len(pattern.holes),
    }
