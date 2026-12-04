import math
from typing import get_args

import numpy as np
import pytest
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds
from decor_plate.marbling import (
    BOUQUET_WAVE,
    CHEVRON_COMB,
    STEP_MM,
    MarblingParams,
    Style,
    _Bath,
    _circle,
    _comb,
    _drop,
    _marble,
    _swirl,
    _wave,
    generate,
)
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES: tuple[Style, ...] = get_args(Style)
S = MarblingParams().spacing_mm


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def shoelace(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def inside(points: np.ndarray, params: MarblingParams) -> np.ndarray:
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    return ((points >= [x0, y0]) & (points <= [x1, y1])).all(axis=1)


def bare_distance(params: MarblingParams) -> float:
    """Largest distance from a point of the inner rectangle to the nearest ink boundary."""
    x0, y0, x1, y1 = inner_bounds(params.width_mm, params.height_mm, params.frame_mm)
    gx, gy = np.meshgrid(np.linspace(x0, x1, 120), np.linspace(y0, y1, 120))
    return float(cKDTree(_marble(params).pts).query(np.column_stack([gx.ravel(), gy.ravel()]))[0].max())


def nearest(sorted_x: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Distance from each ``q`` to the nearest value of ``sorted_x``."""
    i = np.clip(np.searchsorted(sorted_x, q), 1, len(sorted_x) - 1)
    return np.minimum(np.abs(q - sorted_x[i - 1]), np.abs(q - sorted_x[i]))


# --- marbling tools ------------------------------------------------------------------------------

C = np.array([50.0, 50.0])
TOOLS = {
    "drop": _drop(np.array([20.0, 35.0]), 12.0),
    "comb": _comb(np.array([0.0, 47.0]), 0.3, 15.0, 9.0, 4.0),
    "wave": _wave(1.1, 6.0, 30.0, 0.4),
    "swirl": _swirl(np.array([40.0, 60.0]), 15.0, 10.0, 5.0),
}


@pytest.mark.parametrize("name", TOOLS)
def test_tools_preserve_ink_area_and_refine_long_segments(name: str) -> None:
    bath = _Bath(np.array([-100.0, -100.0]), np.array([200.0, 200.0]))
    bath.add(_circle(C, 10.0), closed=True)
    before = shoelace(bath.pts)
    bath.apply(TOOLS[name])
    assert shoelace(bath.pts) == pytest.approx(before, rel=0.005)
    assert np.hypot(*np.diff(bath.pts, axis=0).T).max() <= STEP_MM + TOL


def test_drop_pushes_rings_out_radially_and_refines_them() -> None:
    bath = _Bath(np.array([-100.0, -100.0]), np.array([200.0, 200.0]))
    bath.add(_circle(C, 10.0), closed=True)
    bath.drop_rings(C + [1.0, 0.0], [12.0, 6.0])  # nearly concentric, so the old ring is stretched ~4x
    rings = [pts for pts, _ in bath.curves()]
    assert len(rings) == 3
    newest, inner, old = rings
    assert np.hypot(*(newest - C - [1.0, 0.0]).T) == pytest.approx(12.0)
    assert np.hypot(*(inner - C - [1.0, 0.0]).T) == pytest.approx(6.0)
    assert (np.hypot(*(old - C - [1.0, 0.0]).T) > 12.0).all()
    assert shoelace(old) == pytest.approx(math.pi * (100 + 144), rel=0.005)
    assert np.hypot(*np.diff(old, axis=0).T).max() <= STEP_MM + TOL


def test_comb_moves_points_along_the_tines_by_the_tine_profile() -> None:
    angle, spacing, shift, falloff = 0.0, 20.0, 8.0, 4.0
    y = np.array([0.0, 5.0, 10.0, 20.0, 30.0])
    p = np.column_stack([np.zeros_like(y), y])
    moved = _comb(np.zeros(2), angle, spacing, shift, falloff)(p)
    d = np.minimum(y % spacing, spacing - y % spacing)
    assert np.allclose(moved[:, 1], y)
    assert np.allclose(moved[:, 0], shift * falloff / (d + falloff))


def test_swirl_keeps_distance_to_centre_and_wave_moves_along_its_direction() -> None:
    p = np.random.default_rng(1).uniform(0, 100, (50, 2))
    swirled = _swirl(C, 20.0, 10.0, 5.0)(p)
    assert np.allclose(np.hypot(*(swirled - C).T), np.hypot(*(p - C).T))
    rho = np.hypot(*(p - C).T)
    arc = rho * np.abs(np.angle(np.exp(1j * (np.arctan2(*(swirled - C).T[::-1]) - np.arctan2(*(p - C).T[::-1])))))
    assert np.allclose(arc, 10.0 * 5.0 / (np.abs(rho - 20.0) + 5.0))
    waved = _wave(0.0, 3.0, 40.0, 0.5)(p)
    assert np.allclose(waved[:, 1], p[:, 1])
    assert np.allclose(waved[:, 0] - p[:, 0], 3.0 * np.sin(2 * math.pi * p[:, 1] / 40.0 + 0.5))


# --- styles --------------------------------------------------------------------------------------


@pytest.mark.parametrize("style", ["stone", "suminagashi"])
def test_drop_styles_cover_the_sheet_with_closed_rings(style: Style) -> None:
    params = MarblingParams(style=style)
    assert all(closed for _, closed in _marble(params).curves())
    assert bare_distance(params) < 3 * S


def test_chevron_stripes_zigzag_without_folding() -> None:
    params = MarblingParams(style="chevron")
    stripes = [pts[inside(pts, params)] for pts, _ in _marble(params).curves()]
    stripes = [pts for pts in stripes if len(pts) > 1]
    assert stripes
    for pts in stripes:
        assert (np.diff(pts[:, 0]) > 0).all()
    # Gel-git: up at every other tine and down between, a zigzag of period two tine spacings.
    middle = stripes[len(stripes) // 2]
    assert np.ptp(middle[:, 1]) > CHEVRON_COMB[1] * S
    dy = np.sign(np.diff(middle[:: round(1 / STEP_MM)][:, 1]))
    turns = np.count_nonzero(np.diff(dy[dy != 0]))
    width = np.ptp(middle[:, 0])
    assert turns == pytest.approx(width / (CHEVRON_COMB[0] * S), abs=1.5)


def test_chevron_and_nonpareil_strokes_are_slanted_both_ways() -> None:
    def angles(style: Style) -> np.ndarray:
        result = []
        for hole in hole_geoms(generate(MarblingParams(style=style, **SMALL))):
            corners = np.array(hole.minimum_rotated_rectangle.exterior.coords)[:3]
            edges = np.diff(corners, axis=0)
            e = max(edges, key=lambda v: np.hypot(*v))
            result.append((math.degrees(math.atan2(e[1], e[0])) + 90) % 180 - 90)
        return np.array(result)

    chevron, nonpareil = angles("chevron"), angles("nonpareil")
    assert ((np.abs(chevron) > 20) & (np.abs(chevron) < 60)).all()  # herringbone
    assert (np.abs(nonpareil) > 45).all()  # steep strokes in rows
    for a in (chevron, nonpareil):
        assert 0.15 < np.mean(a > 0) < 0.85


def test_bouquet_is_the_nonpareil_drawn_sideways_by_a_serpentine_comb() -> None:
    """Every row of the nonpareil moves sideways as one, by an amount varying with height."""
    amplitude = BOUQUET_WAVE[0] * S
    nonpareil, bouquet = (_marble(MarblingParams(style=style, seed=2)) for style in ("nonpareil", "bouquet"))
    x0, y0, x1, y1 = inner_bounds(SHEET_WIDTH_MM, SHEET_HEIGHT_MM, MarblingParams().frame_mm)

    def crossings(bath: _Bath, y: float) -> np.ndarray:
        a, b = bath.pts[:-1], bath.pts[1:]
        hit = (bath.ids[:-1] == bath.ids[1:]) & ((a[:, 1] - y) * (b[:, 1] - y) < 0)
        t = (y - a[hit, 1]) / (b[hit, 1] - a[hit, 1])
        return np.sort(a[hit, 0] + t * (b[hit, 0] - a[hit, 0]))

    shifts = []
    for y in np.linspace(y0 + 10, y1 - 10, 9):
        xn, xb = crossings(nonpareil, y), crossings(bouquet, y)
        xb = xb[(xb > x0 + amplitude) & (xb < x1 - amplitude)]
        candidates = np.arange(-amplitude - 1, amplitude + 1, 0.02)
        fits = [np.mean(nearest(xn, xb - d) < 0.05) for d in candidates]
        assert max(fits) > 0.95
        shifts.append(candidates[int(np.argmax(fits))])
    assert np.ptp(shifts) > amplitude


# --- cut pattern ---------------------------------------------------------------------------------


@pytest.mark.parametrize("style", STYLES)
def test_style_passes_validation(style: Style) -> None:
    pattern = generate(MarblingParams(style=style, **SMALL))
    assert pattern.meta["style"] == style
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_separate_simple_bands_inside_the_frame(style: Style) -> None:
    params = MarblingParams(style=style, **SMALL)
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    assert shapely.covers(shapely.box(f, f, w - f, h - f).buffer(TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    radius = params.min_gap_mm / 2 - TOL
    for hole in holes:
        assert hole.buffer(-radius).buffer(radius).area >= 0.99 * hole.area
        assert hole.buffer(-0.6 * params.band_mm).is_empty  # a band, never a blob of merged bands


def test_default_sheet_passes_validation() -> None:
    pattern = generate(MarblingParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


def test_meta_reports_effective_parameters() -> None:
    pattern = generate(MarblingParams(**SMALL))
    assert pattern.name == "marbling"
    assert pattern.meta["dashes"] == len(pattern.holes)
    assert {k: pattern.meta[k] for k in ("style", "spacing_mm", "band_mm", "seed")} == {
        "style": "nonpareil",
        "spacing_mm": 5.0,
        "band_mm": 2.0,
        "seed": 0,
    }


@pytest.mark.parametrize("style", STYLES)
def test_same_seed_is_deterministic_and_seed_changes_layout(style: Style) -> None:
    a = generate(MarblingParams(style=style, seed=5, **SMALL))
    assert a.holes == generate(MarblingParams(style=style, seed=5, **SMALL)).holes
    assert a.holes != generate(MarblingParams(style=style, seed=6, **SMALL)).holes


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("seed", range(1, 5))
def test_seed_sweep_is_valid(style: Style, seed: int) -> None:
    params = MarblingParams(style=style, seed=seed, **SMALL)
    try:
        pattern = generate(params)
    except ValueError:
        return
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"band_mm": 1.0}, "band_mm must be >= 1.6"),
        ({"spacing_mm": 3.0}, "spacing_mm >= 4.3"),
        ({"band_mm": 3.0}, "spacing_mm >= 5.3"),
        ({"width_mm": 25.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(MarblingParams(**{**SMALL, **override}))
