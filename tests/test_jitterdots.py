import math
from functools import cache

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.geometry import inner_box
from decor_plate.jitterdots import INSCRIBED_WIDTH, JitterdotsParams, generate, lattice_sites
from decor_plate.render import rasterize
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
LATTICES = ("square", "hex", "brick", "diagonal", "gradient")

VARIANTS = [
    *(JitterdotsParams(**SMALL, lattice=lattice) for lattice in LATTICES),
    *(JitterdotsParams(**SMALL, lattice=lattice, size_jitter=0.3, seed=5) for lattice in LATTICES),
    JitterdotsParams(**SMALL, pitch_mm=7.0, dot_mm=3.5, jitter_mm=1.0, seed=2),
    JitterdotsParams(**SMALL, lattice="hex", pitch_mm=13.0, dot_mm=6.0, jitter_mm=2.0, size_jitter=0.3, seed=9),
    JitterdotsParams(lattice="diagonal", seed=1),
]


@cache
def cached(params: JitterdotsParams) -> Pattern:
    return generate(params)


def hole_geoms(params: JitterdotsParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in cached(params).holes])


def centres_and_diameters(params: JitterdotsParams) -> tuple[np.ndarray, np.ndarray]:
    bounds = shapely.bounds(hole_geoms(params))
    return (bounds[:, :2] + bounds[:, 2:]) / 2, bounds[:, 2] - bounds[:, 0]


def assert_rules_hold_by_geometry(params: JitterdotsParams) -> None:
    holes = hole_geoms(params)
    assert holes.size
    assert shapely.is_valid(holes).all()
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    assert shapely.covers(inner.buffer(-params.min_feature_mm + TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    _, d = centres_and_diameters(params)
    assert d.min() * INSCRIBED_WIDTH >= params.min_gap_mm - TOL


@pytest.mark.parametrize("params", VARIANTS)
def test_dots_are_separated_from_each_other_and_the_frame(params: JitterdotsParams) -> None:
    assert_rules_hold_by_geometry(params)


@pytest.mark.parametrize("params", VARIANTS)
def test_each_dot_centre_stays_within_jitter_of_its_site(params: JitterdotsParams) -> None:
    sites, _, _ = lattice_sites(params)
    centres, _ = centres_and_diameters(params)
    assert centres.shape == sites.shape
    offsets = centres - sites
    assert np.abs(offsets).max() <= params.jitter_mm + TOL
    # Uniform displacement reaches close to both bounds on both axes.
    assert offsets.min(axis=0).max() < -0.6 * params.jitter_mm
    assert offsets.max(axis=0).min() > 0.6 * params.jitter_mm


def test_zero_jitter_puts_dots_exactly_on_their_sites() -> None:
    params = JitterdotsParams(**SMALL, lattice="hex", jitter_mm=0.0)
    sites, _, _ = lattice_sites(params)
    centres, _ = centres_and_diameters(params)
    assert np.allclose(centres, sites, atol=TOL)


@pytest.mark.parametrize("lattice", LATTICES)
def test_sites_are_pitch_apart(lattice: str) -> None:
    params = JitterdotsParams(lattice=lattice)
    sites, _, _ = lattice_sites(params)
    tree = shapely.STRtree(shapely.points(sites))
    _, dist = tree.query_nearest(shapely.points(sites), exclusive=True, return_distance=True)
    assert np.allclose(dist, params.pitch_mm, atol=TOL)


def test_square_sites_form_an_axis_aligned_grid_centred_on_the_sheet() -> None:
    params = JitterdotsParams()
    sites, _, _ = lattice_sites(params)
    steps = (sites - (params.width_mm / 2, params.height_mm / 2)) / params.pitch_mm
    assert np.allclose(steps, np.round(steps), atol=TOL)
    assert np.allclose(sites.mean(axis=0), (params.width_mm / 2, params.height_mm / 2), atol=TOL)


def test_hex_rows_alternate_by_half_a_pitch() -> None:
    params = JitterdotsParams(lattice="hex")
    sites, _, _ = lattice_sites(params)
    rows = np.unique(np.round(sites[:, 1], 6))
    assert np.allclose(np.diff(rows), params.pitch_mm * math.sqrt(3) / 2, atol=TOL)
    phase = [sites[np.isclose(sites[:, 1], y), 0].min() % params.pitch_mm for y in rows[:2]]
    assert math.isclose(abs(phase[0] - phase[1]), params.pitch_mm / 2, abs_tol=TOL)


def test_diagonal_neighbours_lie_on_45_degree_lines() -> None:
    params = JitterdotsParams(lattice="diagonal")
    sites, _, _ = lattice_sites(params)
    tree = shapely.STRtree(shapely.points(sites))
    idx = tree.query_nearest(shapely.points(sites), exclusive=True, all_matches=False)
    delta = np.abs(sites[idx[1]] - sites[idx[0]])
    assert np.allclose(delta[:, 0], delta[:, 1], atol=TOL)


@pytest.mark.parametrize("lattice", ("square", "hex", "brick", "diagonal"))
def test_dot_sizes_shrink_by_at_most_size_jitter(lattice: str) -> None:
    fixed = JitterdotsParams(**SMALL, lattice=lattice)
    _, d = centres_and_diameters(fixed)
    assert np.allclose(d, fixed.dot_mm, atol=TOL)
    varied = JitterdotsParams(**SMALL, lattice=lattice, size_jitter=0.3, seed=5)
    _, d = centres_and_diameters(varied)
    assert d.max() <= varied.dot_mm + TOL
    assert d.min() >= varied.dot_mm * (1 - varied.size_jitter) - TOL
    assert d.max() - d.min() > 0.15 * varied.dot_mm


def test_gradient_dots_grow_along_the_diagonal() -> None:
    params = JitterdotsParams(lattice="gradient")
    sites, nominal, _ = lattice_sites(params)
    _, d = centres_and_diameters(params)
    assert np.allclose(d, nominal, atol=TOL)
    along = sites[:, 0] + sites[:, 1]
    assert np.corrcoef(along, d)[0, 1] > 0.99
    assert d.max() <= params.dot_mm + TOL
    assert d.max() > 0.9 * params.dot_mm
    assert d.min() < 0.6 * params.dot_mm


@pytest.mark.parametrize("lattice", LATTICES)
def test_pattern_validates(lattice: str) -> None:
    params = JitterdotsParams(**SMALL, lattice=lattice)
    report = validate(rasterize(cached(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


def test_full_sheet_default_validates() -> None:
    params = JitterdotsParams()
    report = validate(rasterize(cached(params), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("lattice", LATTICES)
def test_seed_is_deterministic_and_changes_the_layout(lattice: str) -> None:
    params = JitterdotsParams(**SMALL, lattice=lattice, size_jitter=0.3)
    assert generate(params).holes == generate(params).holes
    assert generate(params).holes != generate(JitterdotsParams(**SMALL, lattice=lattice, size_jitter=0.3, seed=1)).holes


@pytest.mark.parametrize("lattice", LATTICES)
def test_seed_sweep_keeps_the_rules(lattice: str) -> None:
    for seed in range(8):
        assert_rules_hold_by_geometry(JitterdotsParams(**SMALL, lattice=lattice, size_jitter=0.3, seed=seed))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"jitter_mm": 3.0}, r"bridge.*jitter_mm <= 2\.25"),
        ({"pitch_mm": 8.0}, r"bridge.*pitch_mm >= 9 or dot_mm <= 3"),
        ({"lattice": "diagonal", "pitch_mm": 9.5}, r"diagonal lattice.*jitter_mm <= 1\.23"),
        ({"pitch_mm": 3.0, "dot_mm": 2.0}, r"pitch_mm >= "),
        ({"jitter_mm": -0.5}, "jitter_mm >= 0"),
        ({"pitch_mm": 0.0}, "pitch_mm 0 must be positive"),
        ({"dot_mm": 1.0}, "min_gap"),
        ({"size_jitter": 0.8}, r"size_jitter <= 0\.66"),
        ({"size_jitter": 1.0}, r"0 <= size_jitter < 1"),
        ({"lattice": "spiral"}, "unknown lattice"),
        ({"width_mm": 14.0, "height_mm": 14.0}, "cannot hold"),
        ({"pitch_mm": 30.0}, "material"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(JitterdotsParams(**{**SMALL, **override}))


def test_suggested_bounds_fit() -> None:
    generate(JitterdotsParams(**SMALL, jitter_mm=2.25, seed=4))
    generate(JitterdotsParams(**SMALL, pitch_mm=9.0, seed=4))


def test_default_meta() -> None:
    pattern = cached(JitterdotsParams())
    assert (pattern.width_mm, pattern.height_mm, pattern.name) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM, "jitterdots")
    assert pattern.meta == {
        "lattice": "square",
        "pitch_mm": 10.5,
        "dot_mm": 4.5,
        "jitter_mm": 1.5,
        "size_jitter": 0.0,
        "seed": 0,
        "bridge_mm": 3.0,
        "dots": len(pattern.holes),
    }
