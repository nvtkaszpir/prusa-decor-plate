import math
from dataclasses import replace

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.validate import validate
from decor_plate.waves import WavesParams, centerlines, generate

SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES = ("bulge", "ripple", "sine", "zigzag", "interference", "chirp")
TOL = 1e-3


def height_at(line: shapely.LineString, x: float) -> float:
    xy = shapely.get_coordinates(line)
    return float(np.interp(x, xy[:, 0], xy[:, 1]))


@pytest.mark.parametrize("style", STYLES)
def test_every_line_is_material_from_side_frame_to_side_frame(style: str) -> None:
    params = WavesParams(**SMALL, style=style)
    pattern = generate(params)
    white = shapely.union_all([ShapelyPolygon(h) for h in pattern.holes])
    lines = centerlines(params)
    assert pattern.meta["lines"] == len(lines) > 1
    for line in lines:
        x0, _, x1, _ = line.bounds
        assert x0 < params.frame_mm and x1 > params.width_mm - params.frame_mm
        assert not line.intersects(white)


@pytest.mark.parametrize("style", STYLES)
def test_default_neighbouring_lines_stay_line_plus_gap_apart(style: str) -> None:
    params = WavesParams(style=style)
    lines = centerlines(params)
    spacing = min(a.distance(b) for a, b in zip(lines[:-1], lines[1:]))
    assert spacing >= params.line_mm + params.min_gap_mm


@pytest.mark.parametrize("style", STYLES)
def test_displacement_stays_within_amplitude(style: str) -> None:
    params = WavesParams(**SMALL, style=style, amplitude_mm=3.0)
    waved = shapely.get_coordinates(centerlines(params))
    flat = shapely.get_coordinates(centerlines(replace(params, amplitude_mm=0.0)))
    np.testing.assert_allclose(waved[:, 0], flat[:, 0])
    shift = np.abs(waved[:, 1] - flat[:, 1])
    assert shift.max() <= params.amplitude_mm + TOL
    assert shift.max() > 0.5 * params.amplitude_mm


def test_flat_lines_split_inner_height_into_equal_white_gaps() -> None:
    params = WavesParams(**SMALL, pitch_mm=4.5, amplitude_mm=0.0)
    pattern = generate(params)
    span = SMALL["height_mm"] - 2 * params.frame_mm + params.line_mm
    pitch = span / 11
    assert pattern.meta == {
        "lines": 10,
        "pitch_mm": round(pitch, 4),
        "line_mm": 2.0,
        "amplitude_mm": 0.0,
        "wavelength_mm": 80.0,
        "style": "bulge",
    }
    bounds = np.array([ShapelyPolygon(h).bounds for h in pattern.holes])
    assert len(bounds) == 11
    np.testing.assert_allclose(bounds[:, 3] - bounds[:, 1], pitch - params.line_mm, atol=TOL)
    np.testing.assert_allclose(bounds[:, 0], params.frame_mm, atol=TOL)
    np.testing.assert_allclose(bounds[:, 2], params.width_mm - params.frame_mm, atol=TOL)


def test_bulge_spreads_lines_over_the_centre_and_keeps_them_straight_at_the_sides() -> None:
    params = WavesParams()
    lines = centerlines(params)
    flat = centerlines(replace(params, amplitude_mm=0.0))
    mid, cx = len(lines) // 2, params.width_mm / 2
    pitch = height_at(flat[mid + 1], cx) - height_at(flat[mid], cx)
    assert height_at(lines[mid + 1], cx) - height_at(lines[mid], cx) > 1.1 * pitch
    for line, rest in zip(lines, flat):
        for x in (params.frame_mm, params.width_mm - params.frame_mm):
            assert abs(height_at(line, x) - height_at(rest, x)) < 0.01 * params.amplitude_mm


def test_sine_lines_repeat_every_wavelength() -> None:
    params = WavesParams(**SMALL, style="sine", wavelength_mm=30.0)
    xs = np.linspace(params.frame_mm, params.width_mm - params.frame_mm - params.wavelength_mm, 7)
    for line in centerlines(params):
        heights = [height_at(line, x) for x in xs]
        shifted = [height_at(line, x + params.wavelength_mm) for x in xs]
        np.testing.assert_allclose(heights, shifted, atol=0.05)


def test_zigzag_is_straight_chevrons_with_sharp_mitred_apexes() -> None:
    params = WavesParams(**SMALL, style="zigzag", wavelength_mm=40.0)
    lines = centerlines(params)
    flat = centerlines(replace(params, amplitude_mm=0.0))
    slope = 4 * params.amplitude_mm / params.wavelength_mm
    cx = params.width_mm / 2
    for line, rest in zip(lines, flat):
        xy = shapely.get_coordinates(line)
        np.testing.assert_allclose(np.abs(np.diff(xy[:, 1]) / np.diff(xy[:, 0])), slope, atol=TOL)
        assert height_at(line, cx) - height_at(rest, cx) == pytest.approx(params.amplitude_mm)
    white = shapely.union_all([ShapelyPolygon(h) for h in generate(params).holes])
    apex = height_at(lines[len(lines) // 2], cx)
    mitre = params.line_mm / 2 * math.hypot(1, slope)  # a round join reaches only line_mm / 2 below the apex
    assert not white.covers(shapely.Point(cx, apex + (params.line_mm / 2 + mitre) / 2))
    assert white.covers(shapely.Point(cx, apex + mitre + 0.1))


def test_interference_beats_between_calm_and_full_swings() -> None:
    params = WavesParams(style="interference")
    lines = centerlines(params)
    mid = len(lines) // 2
    xy = shapely.get_coordinates(lines[mid])
    shift = np.abs(xy[:, 1] - shapely.get_coordinates(centerlines(replace(params, amplitude_mm=0.0))[mid])[:, 1])
    swings = [shift[np.abs(xy[:, 0] - c) < 20].max() for c in range(25, 240, 40)]
    assert max(swings) > 0.85 * params.amplitude_mm
    assert min(swings) < 0.5 * params.amplitude_mm


def test_chirp_waves_tighten_from_left_to_right() -> None:
    params = WavesParams(style="chirp")
    lines = centerlines(params)
    flat = centerlines(replace(params, amplitude_mm=0.0))
    for line, rest in zip(lines[::10], flat[::10]):
        xy = shapely.get_coordinates(line)
        above = xy[:, 1] > shapely.get_coordinates(rest)[:, 1]
        crossings = xy[np.nonzero(np.diff(above))[0], 0]
        half_waves = np.diff(crossings)
        assert len(half_waves) >= 5
        assert np.all(np.diff(half_waves) < 0)
        assert half_waves[0] > 1.8 * half_waves[-1]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"style": "zigzag", "amplitude_mm": 30.0, "pitch_mm": 3.5}, "amplitude_mm <= "),
        ({"style": "sine", "amplitude_mm": 40.0, "pitch_mm": 3.5}, "amplitude_mm <= "),
        ({"style": "ripple", "amplitude_mm": 40.0, "pitch_mm": 3.5}, "amplitude_mm <= "),
        ({"line_mm": 1.0}, "min_feature"),
        ({"pitch_mm": 3.0}, "pitch_mm >= 3.5"),
        ({"amplitude_mm": -1.0}, "amplitude_mm must be >= 0"),
        ({"wavelength_mm": 0.0}, "wavelength_mm must be > 0"),
        ({"height_mm": 14.0}, "no room"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(WavesParams(**{**SMALL, **override}))


@pytest.mark.parametrize(
    "params",
    [WavesParams(), *(WavesParams(**SMALL, style=style) for style in STYLES[1:])],
    ids=STYLES,
)
def test_pattern_passes_contest_validation(params: WavesParams) -> None:
    report = validate(
        rasterize(generate(params), 200),
        200,
        width_mm=params.width_mm,
        height_mm=params.height_mm,
        frame_mm=params.frame_mm,
    )
    assert report.ok, str(report)
