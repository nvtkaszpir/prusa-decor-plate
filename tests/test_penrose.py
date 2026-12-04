import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.penrose import PHI, PenroseParams, generate, tile
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}

VARIANT_SHAPES = {
    "kite_dart": (([72, 72, 72, 144], [1 / PHI, 1 / PHI, 1, 1]), ([36, 36, 72, 216], [1 / PHI, 1 / PHI, 1, 1])),
    "robinson": (([36, 36, 108], [1, 1, PHI]), ([36, 72, 72], [1 / PHI, 1, 1])),
    "ammann_beenker": (([90, 90, 90, 90], [1, 1, 1, 1]), ([45, 45, 135, 135], [1, 1, 1, 1])),
}
"""Per new tiling: (sorted angles in degrees, sorted edges per edge_mm) of the tiles flagged True and False."""


def interior_angles(ring: np.ndarray) -> np.ndarray:
    """Degrees at each vertex of a simple ``(N, 2)`` ring given without its closing point; reflex angles exceed 180."""
    x, y = ring.T
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        ring = ring[::-1]
    prev = np.roll(ring, 1, axis=0) - ring
    nxt = np.roll(ring, -1, axis=0) - ring
    cross = nxt[:, 0] * prev[:, 1] - nxt[:, 1] * prev[:, 0]
    return np.mod(np.degrees(np.arctan2(cross, (nxt * prev).sum(axis=1))), 360)


def test_rhombs_have_exact_edges_and_only_penrose_angles() -> None:
    params = PenroseParams(**SMALL)
    thick, rhombs = tile(params)
    for is_thick, rhomb in zip(thick, rhombs, strict=True):
        ring = shapely.get_coordinates(rhomb)[:-1]
        assert np.allclose(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1), params.edge_mm)
        angles = sorted(np.round(interior_angles(ring)).astype(int).tolist())
        assert angles == ([72, 72, 108, 108] if is_thick else [36, 36, 144, 144])


def test_rhombs_tile_the_inner_rectangle_without_overlap() -> None:
    params = PenroseParams(**SMALL)
    inner = shapely.box(5.0, 5.0, 75.0, 55.0)
    _, rhombs = tile(params)
    assert shapely.union_all(rhombs).buffer(TOL).covers(inner)
    assert shapely.area(shapely.intersection(rhombs, inner)).sum() == pytest.approx(inner.area, rel=1e-6)


def test_thick_to_thin_ratio_is_near_golden() -> None:
    thick, rhombs = tile(PenroseParams())
    inside = shapely.within(shapely.centroid(rhombs), shapely.box(5.0, 5.0, 249.0, 246.0))
    assert abs(np.count_nonzero(thick & inside) / np.count_nonzero(~thick & inside) - PHI) < 0.15


def test_holes_stay_inside_and_are_separated_by_line_width() -> None:
    params = PenroseParams(**SMALL, edge_mm=10.0, line_mm=1.5, corner_mm=0.5)
    holes = np.array([ShapelyPolygon(h) for h in generate(params).holes])
    assert len(holes) > 0
    assert shapely.is_valid(holes).all()
    assert shapely.covers(shapely.box(5.0, 5.0, 75.0, 55.0).buffer(-params.line_mm / 2 + TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


def test_meta_reports_fitted_params_and_rhomb_counts() -> None:
    pattern = generate(PenroseParams(**SMALL))
    meta = pattern.meta
    assert pattern.name == "penrose"
    assert {k: meta[k] for k in ("edge_mm", "line_mm", "corner_mm")} == {"edge_mm": 12.0, "line_mm": 2.0, "corner_mm": 1.0}
    assert meta["thick"] > 0 and meta["thin"] > 0
    assert len(pattern.holes) <= meta["thick"] + meta["thin"]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"edge_mm": 5.0}, "edge_mm >= "),
        ({"edge_mm": 0.0}, "edge_mm must be > 0"),
        ({"line_mm": 1.0}, "min_feature"),
        ({"corner_mm": -1.0}, "corner_mm"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(PenroseParams(**{**SMALL, **override}))


def test_default_pattern_passes_contest_validation() -> None:
    report = validate(rasterize(generate(PenroseParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("tiling", VARIANT_SHAPES)
def test_variant_tiles_have_exact_edges_and_only_their_tiling_angles(tiling: str) -> None:
    params = PenroseParams(tiling=tiling, **SMALL)
    kinds, tiles = tile(params)
    assert kinds.any() and (~kinds).any()
    for kind, polygon in zip(kinds, tiles, strict=True):
        ring = shapely.get_coordinates(polygon)[:-1]
        angles, edges = VARIANT_SHAPES[tiling][0 if kind else 1]
        assert sorted(np.round(interior_angles(ring)).astype(int).tolist()) == angles
        lengths = np.sort(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1))
        assert np.allclose(lengths, np.array(edges) * params.edge_mm)


@pytest.mark.parametrize("tiling", VARIANT_SHAPES)
def test_variant_tiles_cover_the_inner_rectangle_without_overlap(tiling: str) -> None:
    inner = shapely.box(5.0, 5.0, 75.0, 55.0)
    _, tiles = tile(PenroseParams(tiling=tiling, **SMALL))
    assert shapely.union_all(tiles).buffer(TOL).covers(inner)
    assert shapely.area(shapely.intersection(tiles, inner)).sum() == pytest.approx(inner.area, rel=1e-6)


@pytest.mark.parametrize(("tiling", "ratio"), [("kite_dart", PHI), ("robinson", PHI), ("ammann_beenker", 1 / math.sqrt(2))])
def test_variant_tile_ratio_approaches_the_substitution_limit(tiling: str, ratio: float) -> None:
    kinds, tiles = tile(PenroseParams(tiling=tiling))
    inside = shapely.within(shapely.centroid(tiles), shapely.box(5.0, 5.0, 249.0, 246.0))
    assert abs(np.count_nonzero(kinds & inside) / np.count_nonzero(~kinds & inside) - ratio) < 0.1


@pytest.mark.parametrize(
    ("tiling", "names"), [("kite_dart", ("kite", "dart")), ("robinson", ("thick", "thin")), ("ammann_beenker", ("square", "rhomb"))]
)
def test_variant_meta_counts_both_tile_kinds_and_every_whole_tile_is_a_hole(tiling: str, names: tuple[str, str]) -> None:
    params = PenroseParams(tiling=tiling, **SMALL)
    pattern = generate(params)
    _, tiles = tile(params)
    whole = np.count_nonzero(shapely.within(tiles, shapely.box(5.0, 5.0, 75.0, 55.0)))
    assert pattern.meta["tiling"] == tiling
    assert all(pattern.meta[name] > 0 for name in names)
    assert whole <= len(pattern.holes)


@pytest.mark.parametrize(("tiling", "narrowest"), [("kite_dart", "dart"), ("robinson", "thin half-rhomb")])
def test_edge_fitting_rhombs_is_too_small_for_darts_and_half_rhombs(tiling: str, narrowest: str) -> None:
    generate(PenroseParams(**SMALL, edge_mm=8.0))
    with pytest.raises(ValueError, match=f"a {narrowest} is only .* use edge_mm >= 9$"):
        generate(PenroseParams(tiling=tiling, **SMALL, edge_mm=8.0))


@pytest.mark.parametrize("tiling", VARIANT_SHAPES)
def test_variant_passes_contest_validation(tiling: str) -> None:
    params = PenroseParams(tiling=tiling, width_mm=80.0, height_mm=60.0)
    report = validate(rasterize(generate(params), 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)
