import math
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.substitution import (
    PHI,
    SILVER,
    SubstitutionParams,
    Tiling,
    generate,
    proto_areas,
    rule,
    substitution_matrix,
    tile,
)
from decor_plate.validate import validate

TOL = 1e-6
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
TILINGS = get_args(Tiling)

INFLATION = {
    "ammann_a3": PHI,
    "ammann_a4": SILVER,
    "golden_triangle": math.sqrt(PHI),
    "armchair": 2.0,
    "half_hex": 2.0,
    "pentiamond": 2.0,
    "needle_deltoid": 2 * math.cos(math.pi / 9),
    "tuebingen": PHI,
    "domino": 2.0,
    "equithirds": math.sqrt(3),
    "fibonacci_squares": PHI,
    "danzer_7fold": 1 + math.sin(2 * math.pi / 7) / math.sin(math.pi / 7),
}
"""Inflation factors published on the encyclopedia entries."""

PROTOTILE_SHAPES = {
    "ammann_a3": 3,
    "ammann_a4": 2,
    "golden_triangle": 2,
    "armchair": 1,
    "half_hex": 1,
    "pentiamond": 2,
    "needle_deltoid": 7,
    "tuebingen": 2,
    "domino": 1,
    "equithirds": 2,
    "fibonacci_squares": 3,
    "danzer_7fold": 3,
}
"""Number of prototiles up to congruence (mirror images included)."""


def signature(ring: np.ndarray, unit: float) -> tuple[float, ...]:
    """Congruence invariant of a polygon (``(N, 2)`` ring without closing point): sorted edges and angles."""
    edges = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1) / unit
    prev = np.roll(ring, 1, axis=0) - ring
    nxt = np.roll(ring, -1, axis=0) - ring
    cos = (prev * nxt).sum(axis=1) / np.linalg.norm(prev, axis=1) / np.linalg.norm(nxt, axis=1)
    return (len(ring), *np.round(np.sort(edges), 4), *np.round(np.sort(cos), 4))


def kind_signatures(tiling: str) -> dict[str, tuple[float, ...]]:
    r = rule(tiling)
    return {k: signature(np.stack([v.real, v.imag], axis=1), 1.0) for k, v in r.prototiles.items()}


@pytest.mark.parametrize("tiling", TILINGS)
def test_rule_children_dissect_the_inflated_prototile_exactly(tiling: str) -> None:
    r = rule(tiling)
    assert r.inflation == pytest.approx(INFLATION[tiling], rel=1e-12)
    for kind, proto in r.prototiles.items():
        parent = shapely.Polygon(np.stack([proto.real, proto.imag], axis=1) * r.inflation)
        kids = []
        for child in r.children[kind]:
            v = r.prototiles[child.kind]
            w = child.a * (np.conj(v) if child.flip else v) + child.b
            kids.append(shapely.Polygon(np.stack([w.real, w.imag], axis=1)))
        assert sum(k.area for k in kids) == pytest.approx(parent.area, rel=TOL)
        assert shapely.union_all(kids).symmetric_difference(parent).area < TOL


@pytest.mark.parametrize("tiling", TILINGS)
def test_substitution_matrix_eigenvalue_is_the_squared_inflation(tiling: str) -> None:
    r = rule(tiling)
    _, m = substitution_matrix(r)
    assert max(np.linalg.eigvals(m).real) == pytest.approx(r.inflation**2, rel=1e-9)
    # Prototile areas form the left eigenvector: every inflated tile is exactly covered by its children.
    areas = proto_areas(r)
    assert np.allclose(areas @ m, r.inflation**2 * areas)


CHILD_COUNTS = {
    "domino": {"d": {"d": 4}},
    "equithirds": {"e": {"o": 3}, "o": {"o": 2, "e": 1}},
    "fibonacci_squares": {"b": {"b": 1, "r": 2, "s": 1}, "r": {"b": 1, "r": 1}, "s": {"b": 1}},
    "danzer_7fold": {"a": {"a": 2, "b": 1, "c": 2}, "b": {"a": 1, "b": 5, "c": 3}, "c": {"a": 2, "b": 3, "c": 3}},
}
"""Children per prototile as drawn in the encyclopedia's substitution figures."""


@pytest.mark.parametrize("tiling", CHILD_COUNTS)
def test_child_counts_match_the_encyclopedia_figure(tiling: str) -> None:
    r = rule(tiling)
    counts = {k: {c: sum(ch.kind == c for ch in kids) for c in r.prototiles if any(ch.kind == c for ch in kids)} for k, kids in r.children.items()}
    assert counts == CHILD_COUNTS[tiling]


def test_fibonacci_squares_is_the_product_of_two_fibonacci_tilings() -> None:
    _, tiles, _ = tile(SubstitutionParams(tiling="fibonacci_squares", **SMALL))
    assert np.allclose(shapely.area(tiles), shapely.area(shapely.envelope(tiles)), rtol=1e-9)  # axis-parallel rectangles
    bounds = np.round(shapely.bounds(tiles), 6)
    for lo, hi in ((0, 2), (1, 3)):
        # Columns (rows) of the grid: tile intervals never partly overlap and come in two lengths PHI : 1.
        intervals = np.unique(bounds[:, [lo, hi]], axis=0)
        assert (intervals[1:, 0] >= intervals[:-1, 1] - 1e-6).all()
        lengths = intervals[:, 1] - intervals[:, 0]
        assert lengths.max() / lengths.min() == pytest.approx(PHI, rel=1e-5)
        assert np.isclose(lengths, lengths.min(), rtol=1e-5).sum() + np.isclose(lengths, lengths.max(), rtol=1e-5).sum() == len(lengths)


def test_danzer_7fold_needle_follows_the_figure_handedness() -> None:
    # In the figure the needle's tip child is mirrored, the inverted needle below it is not.
    r = rule("danzer_7fold")
    assert [(c.kind, c.flip) for c in r.children["a"]] == [("a", True), ("a", False), ("c", True), ("c", False), ("b", False)]


@pytest.mark.parametrize("tiling", TILINGS)
def test_tiles_cover_a_window_exactly_without_overlap(tiling: str) -> None:
    window = shapely.box(5.0, 5.0, 75.0, 55.0)
    _, tiles, _ = tile(SubstitutionParams(tiling=tiling, **SMALL))
    clipped = shapely.intersection(tiles, window)
    assert shapely.union_all(clipped).area == pytest.approx(window.area, rel=TOL)
    assert shapely.area(clipped).sum() == pytest.approx(window.area, rel=TOL)


@pytest.mark.parametrize("tiling", TILINGS)
def test_every_tile_is_congruent_to_its_prototile_at_one_scale(tiling: str) -> None:
    params = SubstitutionParams(tiling=tiling, tile_mm=5.0, **SMALL)
    kinds, tiles, _ = tile(params)
    expected = kind_signatures(tiling)
    unit = None
    found: set[tuple[float, ...]] = set()
    for kind, poly in zip(kinds, tiles, strict=True):
        ring = shapely.get_coordinates(poly)[:-1]
        if unit is None:
            unit = math.sqrt(poly.area / proto_areas(rule(tiling))[list(expected).index(kind)])
        sig = signature(ring, unit)
        assert sig == expected[kind]
        found.add(sig)
    assert len(set(expected.values())) == PROTOTILE_SHAPES[tiling]
    assert len(found) == PROTOTILE_SHAPES[tiling]


@pytest.mark.parametrize("tiling", TILINGS)
def test_mean_tile_area_matches_tile_mm(tiling: str) -> None:
    params = SubstitutionParams(tiling=tiling, tile_mm=10.0)
    _, tiles, _ = tile(params)
    inner = shapely.box(5.0, 5.0, 249.0, 246.0)
    whole = tiles[shapely.within(tiles, inner)]
    assert math.sqrt(shapely.area(whole).mean()) == pytest.approx(10.0, rel=0.15)


@pytest.mark.parametrize("tiling", TILINGS)
def test_holes_are_separated_by_the_line_width(tiling: str) -> None:
    """Holes of different tiles keep the full border line between them; a tile pinched at a sub-minimum
    neck may split into several holes, which only need the ``min_feature`` bridge between them."""
    params = SubstitutionParams(tiling=tiling, **SMALL)
    holes = np.array([ShapelyPolygon(h) for h in generate(params).holes], dtype=object)
    assert len(holes) > 0
    assert shapely.is_valid(holes).all()
    _, tiles, _ = tile(params)
    hole_idx, tile_idx = shapely.STRtree(tiles).query(shapely.point_on_surface(holes), predicate="within")
    assert np.array_equal(hole_idx, np.arange(len(holes)))  # each hole lies in exactly one tile
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - 1e-3)
    close = left != right
    assert np.array_equal(tile_idx[left[close]], tile_idx[right[close]])
    assert (shapely.distance(holes[left[close]], holes[right[close]]) >= params.min_feature_mm - 1e-6).all()


@pytest.mark.parametrize("tiling", TILINGS)
def test_variant_passes_contest_validation(tiling: str) -> None:
    params = SubstitutionParams(tiling=tiling, **SMALL)
    report = validate(rasterize(generate(params), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_pattern_passes_contest_validation() -> None:
    pattern = generate(SubstitutionParams())
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


def test_meta_reports_params_and_tiles() -> None:
    pattern = generate(SubstitutionParams(tiling="tuebingen", **SMALL))
    assert pattern.name == "substitution"
    meta = pattern.meta
    assert {k: meta[k] for k in ("tiling", "tile_mm", "line_mm", "corner_mm", "inflation")} == {
        "tiling": "tuebingen",
        "tile_mm": 14.0,
        "line_mm": 1.8,
        "corner_mm": 0.8,
        "inflation": round(PHI, 4),
    }
    assert meta["steps"] > 0
    assert meta["tiles"] >= len(pattern.holes) > 0


def test_generation_is_deterministic() -> None:
    params = SubstitutionParams(tiling="needle_deltoid", **SMALL)
    assert generate(params) == generate(params)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"tile_mm": 4.0}, "tile_mm >= "),
        ({"tile_mm": 0.0}, "tile_mm must be > 0"),
        ({"tile_mm": 30.0}, "tile_mm <= "),
        ({"line_mm": 1.0}, "min_feature"),
        ({"corner_mm": -1.0}, "corner_mm"),
        ({"tiling": "cromwell_krt"}, "unknown tiling"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(SubstitutionParams(**{**SMALL, **override}))


def test_too_much_material_raises_with_a_suggestion() -> None:
    with pytest.raises(ValueError, match="raise tile_mm or thin line_mm"):
        generate(SubstitutionParams(tiling="ammann_a4", tile_mm=11.3, line_mm=8.0, **SMALL))
