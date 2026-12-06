import math
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_bounds, inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate, validate_vector
from decor_plate.woodgrain import GRID_MM, Cut, WoodgrainParams, _field, _knot_sites, _knots, _pith, generate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
CUTS: tuple[str, ...] = get_args(Cut)


def hole_geoms(pattern: Pattern) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in pattern.holes]


def segments(holes: list[ShapelyPolygon]) -> tuple[np.ndarray, np.ndarray]:
    """Direction vectors and midpoints of every hole outline segment."""
    rings = [np.asarray(h.exterior.coords) for h in holes]
    return np.concatenate([np.diff(r, axis=0) for r in rings]), np.concatenate([(r[:-1] + r[1:]) / 2 for r in rings])


def anisotropy(directions: np.ndarray) -> float:
    """1 when every outline segment is parallel, near 0 when directions are spread evenly."""
    lengths = np.hypot(*directions.T)
    doubled = np.exp(2j * np.arctan2(directions[:, 1], directions[:, 0]))
    return float(abs(np.sum(lengths * doubled)) / lengths.sum())


def curled(holes: list[ShapelyPolygon]) -> int:
    """Holes that bend around (rings, arcs): their convex hull is much larger than they are."""
    return sum(h.convex_hull.area > 2 * h.area for h in holes)


@pytest.mark.parametrize("cut", CUTS)
def test_cut_passes_validation(cut: str) -> None:
    pattern = generate(WoodgrainParams(cut=cut, **SMALL))
    assert pattern.meta["cut"] == cut
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_sheet_passes_validation() -> None:
    pattern = generate(WoodgrainParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


def test_full_sheet_burl_passes_vector_validation() -> None:
    """Tight eyes used to curl a dash round a material tongue with a sub-minimum mouth."""
    report = validate_vector(generate(WoodgrainParams(cut="burl")))
    assert report.ok, str(report)


@pytest.mark.parametrize("cut", CUTS)
def test_holes_are_simply_connected_separated_and_inside_the_frame(cut: str) -> None:
    params = WoodgrainParams(cut=cut, **SMALL)
    holes = hole_geoms(generate(params))
    assert holes
    assert all(h.is_valid and not h.interiors for h in holes)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm).buffer(TOL)
    assert all(inner.covers(h) for h in holes)
    geoms = np.array(holes, dtype=object)
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)


# Knot grain bends sharply where it splits around a knot, so only the smooth cuts get the width bound.
@pytest.mark.parametrize("cut", ["plank", "burl"])
def test_grain_holes_are_band_wide_dashes(cut: str) -> None:
    params = WoodgrainParams(cut=cut, **SMALL, dash_mm=20.0)
    radius = params.min_gap_mm / 2 - TOL
    for hole in hole_geoms(generate(params)):
        assert not hole.buffer(-radius).is_empty
        # A disk wider than the band only fits at a sharp bend of the band.
        assert hole.buffer(-0.6 * params.band_mm).is_empty
        assert hole.length / 2 <= 1.5 * (params.dash_mm + params.bridge_mm) + params.band_mm


def test_plank_grain_runs_along_the_sheet() -> None:
    holes = hole_geoms(generate(WoodgrainParams(cut="plank", **SMALL)))
    directions, _ = segments(holes)
    assert anisotropy(directions) > 0.85
    assert abs(directions[:, 1]).sum() < 0.2 * abs(directions[:, 0]).sum()
    assert curled(holes) == 0


def test_knot_deflects_grain_without_crowding_it() -> None:
    # The Y (1 - b / r) stream function keeps a lone knot's field 1-Lipschitz; Y (1 - b^2 / r^2) would double it.
    bounds = inner_bounds(SMALL["width_mm"], SMALL["height_mm"], 5.0)
    assert len(_knot_sites(bounds, np.random.default_rng(0))) == 1
    step = 0.25
    x = np.arange(bounds[0], bounds[2], step)
    y = np.arange(bounds[1], bounds[3], step)
    X, Y = np.meshgrid(x, y)
    tilt = 0.05
    z = Y * math.cos(tilt) - X * math.sin(tilt) + _knots(X, Y, tilt, bounds, np.random.default_rng(0))
    gy, gx = np.gradient(z, step)
    assert np.hypot(gx, gy).max() <= 1 + 1e-6


@pytest.mark.parametrize("seed", range(3))
def test_knots_show_rings_in_the_grain(seed: int) -> None:
    plank = hole_geoms(generate(WoodgrainParams(cut="plank", seed=seed, **SMALL)))
    knots = hole_geoms(generate(WoodgrainParams(cut="knots", seed=seed, **SMALL)))
    assert curled(knots) >= 2
    assert anisotropy(segments(knots)[0]) < anisotropy(segments(plank)[0])


def test_endgrain_rings_circle_the_pith() -> None:
    params = WoodgrainParams(cut="endgrain", **SMALL)
    holes = hole_geoms(generate(params))
    pith = np.array(_pith(inner_bounds(params.width_mm, params.height_mm, params.frame_mm), np.random.default_rng(0)))
    directions, midpoints = segments(holes)
    radial = midpoints - pith
    lengths = np.hypot(*directions.T)
    alignment = np.abs(np.sum(directions * radial, axis=1)) / lengths / np.hypot(*radial.T)
    # Ring outlines run across the radius; only the checks and the dash ends run along it.
    assert np.sum(alignment * lengths) / lengths.sum() < 0.35


def test_endgrain_cuts_pith_and_checks() -> None:
    params = WoodgrainParams(cut="endgrain", **SMALL)
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    x0, y0, x1, y1 = bounds = inner_bounds(w, h, f)
    # The same grid as generate(), so the seeded noise draws and hence the checks match.
    x = np.linspace(x0, x1, round((x1 - x0) / GRID_MM) + 1)
    y = np.linspace(y0, y1, round((y1 - y0) / GRID_MM) + 1)
    X, Y = np.meshgrid(x, y)
    _, extra = _field(params, X, Y, bounds)
    assert len(extra) >= 4  # pith + at least three checks
    white = shapely.union_all(hole_geoms(generate(params)))
    inner = inner_box(w, h, f)
    for shape in extra:
        # Opening rounds the corners where a check meets the frame at a slant.
        cut = shape.intersection(inner)
        assert white.intersection(cut).area >= 0.9 * cut.area


def test_burl_swirls_in_every_direction() -> None:
    holes = hole_geoms(generate(WoodgrainParams(cut="burl", **SMALL)))
    assert anisotropy(segments(holes)[0]) < 0.5
    assert curled(holes) >= 3


def test_meta_reports_effective_parameters() -> None:
    pattern = generate(WoodgrainParams(**SMALL, cut="knots", seed=2))
    meta = pattern.meta
    assert pattern.name == "woodgrain"
    assert meta["holes"] == len(pattern.holes)
    assert {k: meta[k] for k in ("cut", "spacing_mm", "band_mm", "dash_mm", "bridge_mm", "seed")} == {
        "cut": "knots",
        "spacing_mm": 4.0,
        "band_mm": 1.8,
        "dash_mm": 60.0,
        "bridge_mm": 2.0,
        "seed": 2,
    }
    assert isinstance(meta["interval"], float) and meta["interval"] >= 4.0


@pytest.mark.parametrize("cut", CUTS)
def test_same_seed_is_deterministic_and_seed_changes_layout(cut: str) -> None:
    a = generate(WoodgrainParams(cut=cut, seed=5, **SMALL))
    assert a.holes == generate(WoodgrainParams(cut=cut, seed=5, **SMALL)).holes
    assert a.holes != generate(WoodgrainParams(cut=cut, seed=6, **SMALL)).holes


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"band_mm": 1.0}, "min_gap"),
        ({"spacing_mm": 3.0}, "spacing_mm >= 3.3"),
        ({"bridge_mm": 1.0}, "bridge_mm"),
        ({"dash_mm": 1.0}, "dash_mm >= "),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(WoodgrainParams(**{**SMALL, **override}))


def test_knotty_cuts_every_pupil_and_lid() -> None:
    params = WoodgrainParams(cut="knotty", **SMALL)
    w, h, f = params.width_mm, params.height_mm, params.frame_mm
    x0, y0, x1, y1 = bounds = inner_bounds(w, h, f)
    # The same grid as generate(), so the seeded noise draws and hence the knots match.
    x = np.linspace(x0, x1, round((x1 - x0) / GRID_MM) + 1)
    y = np.linspace(y0, y1, round((y1 - y0) / GRID_MM) + 1)
    X, Y = np.meshgrid(x, y)
    _, eyes = _field(params, X, Y, bounds)
    assert len(eyes) >= 3 and len(eyes) % 3 == 0  # pupil, upper lid, lower lid per knot
    white = shapely.union_all(hole_geoms(generate(params)))
    inner = inner_box(w, h, f)
    for shape in eyes:
        cut = shape.intersection(inner)
        assert white.intersection(cut).area >= 0.9 * cut.area


def test_knotty_scatters_many_small_eyes() -> None:
    def small_round(cut: str) -> int:
        holes = hole_geoms(generate(WoodgrainParams(cut=cut)))
        return sum(1 for h in holes if 4 * math.pi * h.area / h.length**2 > 0.6 and h.area < 30)

    assert small_round("knotty") >= 20
    assert small_round("plank") < 5


def test_knotty_grain_still_runs_along_the_sheet() -> None:
    holes = hole_geoms(generate(WoodgrainParams(cut="knotty", **SMALL)))
    assert anisotropy(segments(holes)[0]) > 0.7
