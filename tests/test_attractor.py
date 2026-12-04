import math
from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate import attractor
from decor_plate.attractor import COEFFICIENTS, FLAME_MAP, FLAMES, AttractorParams, dots, generate, orbit, variation
from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import COVERAGE_RANGE, validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SYSTEMS = (
    "clifford",
    "de_jong",
    "de_jong_swapped",
    "svensson",
    "bedhead",
    "hopalong",
    "flame_sinusoidal",
    "flame_swirl",
    "flame_horseshoe",
    "flame_spherical_julia",
)
FLAME_SYSTEMS = tuple(FLAMES)
CURATED = [(system, index) for system in SYSTEMS for index in range(len(COEFFICIENTS[system]))]


@cache
def generated(params: AttractorParams) -> Pattern:
    return generate(params)


def hole_geoms(params: AttractorParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generated(params).holes])


def cut_fraction(params: AttractorParams) -> float:
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    return float(shapely.area(hole_geoms(params)).sum() / inner.area)


def assert_validates(params: AttractorParams) -> None:
    report = validate(
        rasterize(generated(params), 200),
        200,
        width_mm=params.width_mm,
        height_mm=params.height_mm,
        frame_mm=params.frame_mm,
    )
    assert report.ok, str(report)


def test_system_literal_lists_every_curated_system() -> None:
    assert set(SYSTEMS) == set(COEFFICIENTS)
    assert all(len(sets) >= 4 for sets in COEFFICIENTS.values())


@pytest.mark.parametrize("system", SYSTEMS)
def test_small_sheet_validates(system: str) -> None:
    assert_validates(AttractorParams(**SMALL, system=system))


def test_default_full_sheet_validates() -> None:
    assert_validates(AttractorParams())


@pytest.mark.parametrize("system", SYSTEMS)
def test_dots_are_separated_round_and_inside_the_inner_area(system: str) -> None:
    params = AttractorParams(system=system)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    assert shapely.covers(inner, holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    bounds = shapely.bounds(holes)
    widths = np.minimum(bounds[:, 2] - bounds[:, 0], bounds[:, 3] - bounds[:, 1])
    assert widths.min() >= params.min_gap_mm - TOL
    assert widths.max() <= params.pitch_mm - params.min_feature_mm + TOL
    # every dot is a disk: its area matches the circle of its width
    assert np.allclose(shapely.area(holes), math.pi * widths**2 / 4, rtol=0.03)


@pytest.mark.parametrize(("system", "index"), CURATED)
def test_curated_orbit_is_bounded_and_spread_out(system: str, index: int) -> None:
    x, y = orbit(system, COEFFICIENTS[system][index])
    assert np.isfinite(x).all() and np.isfinite(y).all()
    # spherical inversion flings the rare point that lands near the origin far out; the fit trims those
    reach = np.percentile(np.abs(np.r_[x, y]), 99.9) if system in FLAMES else max(np.abs(x).max(), np.abs(y).max())
    assert reach < 100
    (xl, xh), (yl, yh) = np.percentile(x, [1, 99]), np.percentile(y, [1, 99])
    hist, _, _ = np.histogram2d(x, y, bins=64, range=((xl, xh), (yl, yh)))
    visited = hist > 0
    # a strange attractor spreads over the plane (no fixed point, cycle or single closed curve), but not evenly
    assert visited.mean() > 0.1
    assert hist.max() > 2.5 * hist[visited].mean()


@pytest.mark.parametrize("system", FLAME_SYSTEMS)
def test_curated_flames_are_ifs_of_two_to_four_weighted_maps(system: str) -> None:
    for k in COEFFICIENTS[system]:
        assert len(k) % FLAME_MAP == 0 and 2 <= len(k) // FLAME_MAP <= 4
        maps = np.reshape(k, (-1, FLAME_MAP))
        assert (maps[:, 0] > 0).all()
        assert ((maps[:, -1] >= 0) & (maps[:, -1] <= 1)).all()


def test_flame_variations_follow_the_paper() -> None:
    rng = np.random.default_rng(5)
    x, y = rng.uniform(-2, 2, (2, 1000))
    omega = np.pi * rng.integers(0, 2, 1000)
    r = np.hypot(x, y)
    assert all(np.array_equal(a, b) for a, b in zip(variation("linear", x, y, omega), (x, y), strict=True))
    sx, sy = variation("sinusoidal", x, y, omega)
    assert np.allclose(sx, np.sin(x)) and np.allclose(sy, np.sin(y))
    # swirl rotates by an angle depending on r, horseshoe squares the direction: both keep the radius
    for name in ("swirl", "horseshoe"):
        assert np.allclose(np.hypot(*variation(name, x, y, omega)), r)
    hx, hy = variation("horseshoe", x, y, omega)
    assert np.allclose((hx + 1j * hy) * r, (x + 1j * y) ** 2)
    px, py = variation("spherical", x, y, omega)
    assert np.allclose(np.hypot(px, py), 1 / r) and np.allclose(np.arctan2(py, px), np.arctan2(y, x))
    # julia is a square root (of the point mirrored in the diagonal, theta = arctan(x / y)); omega picks the branch
    jx, jy = variation("julia", x, y, omega)
    assert np.allclose((jx + 1j * jy) ** 2, y + 1j * x)
    kx, ky = variation("julia", x, y, omega + np.pi)
    assert np.allclose((kx, ky), (-jx, -jy))
    with pytest.raises(ValueError, match="unknown variation"):
        variation("bubble", x, y, omega)


@pytest.mark.parametrize("system", FLAME_SYSTEMS)
def test_flame_chaos_game_is_seeded(system: str) -> None:
    k = COEFFICIENTS[system][0]
    x, y = orbit(system, k, 1)
    assert np.array_equal(x, orbit(system, k, 1)[0])
    other = orbit(system, k, 2)[0]
    assert not np.array_equal(x, other)
    # another chaos game samples the same attractor
    deciles = np.percentile(x, [10, 50, 90])
    assert np.allclose(np.percentile(other, [10, 50, 90]), deciles, atol=0.02 * (deciles[2] - deciles[0]))


@pytest.mark.parametrize("system", SYSTEMS)
def test_stipple_follows_a_non_trivial_density(system: str) -> None:
    params = AttractorParams(system=system)
    centres, diameters = dots(params)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    lattice = inner.area / (params.pitch_mm**2 * math.sqrt(3) / 2)
    assert 0.15 < len(centres) / lattice < 0.7
    assert np.ptp(diameters) > 0.3
    # the motif repeats in a 2 x 2 grid (no single centred illustration): every quadrant holds a copy
    x0, y0, x1, y1 = inner.bounds
    quadrant = 2 * (centres[:, 0] >= (x0 + x1) / 2) + (centres[:, 1] >= (y0 + y1) / 2)
    counts = np.bincount(quadrant, minlength=4)
    assert counts.min() > 0.9 * counts.max()


@pytest.mark.parametrize("system", SYSTEMS)
def test_every_curated_set_cuts_enough(system: str) -> None:
    lower = 1 - COVERAGE_RANGE[1]
    for seed in (*range(len(COEFFICIENTS[system])), 7):
        params = AttractorParams(system=system, seed=seed)
        _, diameters = dots(params)
        inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
        assert (math.pi * diameters**2 / 4).sum() / inner.area > lower + 0.02


def test_systems_and_seeds_give_different_patterns() -> None:
    patterns = {generated(AttractorParams(**SMALL, system=system)).holes for system in SYSTEMS}
    assert len(patterns) == len(SYSTEMS)
    seeds = {generated(AttractorParams(**SMALL, seed=seed)).holes for seed in range(4)}
    assert len(seeds) == 4


@pytest.mark.parametrize(("system", "seed"), [("hopalong", 3), ("flame_spherical_julia", 3)])
def test_generation_is_deterministic(system: str, seed: int) -> None:
    params = AttractorParams(**SMALL, system=system, seed=seed)
    assert generate(params) == generate(params)


@pytest.mark.parametrize("system", FLAME_SYSTEMS)
@pytest.mark.parametrize("seed", range(5, 25, 5))
def test_flame_seed_sweep_validates(system: str, seed: int) -> None:
    # every curated set, each mirroring
    for offset in range(len(COEFFICIENTS[system])):
        assert_validates(AttractorParams(**SMALL, system=system, seed=seed + offset))


@pytest.mark.parametrize("seed", range(6))
def test_seed_sweep_is_valid_or_raises(seed: int) -> None:
    params = AttractorParams(**SMALL, system="bedhead", seed=seed)
    try:
        assert_validates(params)
    except ValueError:
        return


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"tiles": 1}, "tiles >= 2"),
        ({"pitch_mm": 2.9}, "pitch_mm >= 3.01"),
        ({"tiles": 12}, "fewer tiles"),
        ({"system": "lorenz"}, "unknown system"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(AttractorParams(**{**SMALL, **override}))


def test_too_sparse_stipple_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(attractor, "TONE_QUANTILES", (99.0, 99.9))
    monkeypatch.setattr(attractor, "TARGET_CUT", 0.0)
    with pytest.raises(ValueError, match="larger pitch_mm"):
        generate(AttractorParams(**SMALL))


def test_default_meta() -> None:
    pattern = generated(AttractorParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "attractor")
    assert pattern.meta == {
        "system": "clifford",
        "pitch_mm": 3.6,
        "tiles": 2,
        "seed": 0,
        "coefficients": (-1.4, 1.6, 1.0, 0.7),
        "dots": len(pattern.holes),
    }
    assert 0.05 < cut_fraction(AttractorParams()) < 0.35
