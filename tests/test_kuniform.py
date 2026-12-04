import math
import re
import typing
from collections import Counter

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box

from decor_plate.kuniform import KuniformParams, _unit_cell, generate, tile
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
# the two vertex configurations (``a.b.c`` -> (a, b, c)) and the ratio of their numbers, in lowest terms
VERTEX_RATIOS: dict[str, dict[tuple[int, ...], int]] = {
    "t36_t3346_1": {(3, 3, 3, 3, 3, 3): 1, (3, 3, 3, 3, 6): 3},
    "t36_t3346_2": {(3, 3, 3, 3, 3, 3): 1, (3, 3, 3, 3, 6): 1},
    "t36_t3366": {(3, 3, 3, 3, 3, 3): 1, (3, 3, 6, 6): 6},
    "t3346_t3366": {(3, 3, 3, 3, 6): 1, (3, 3, 6, 6): 1},
    "t3636_t3366": {(3, 6, 3, 6): 1, (3, 3, 6, 6): 2},
    "t36_t33344_1": {(3, 3, 3, 3, 3, 3): 1, (3, 3, 3, 4, 4): 2},
    "t36_t33344_2": {(3, 3, 3, 3, 3, 3): 1, (3, 3, 3, 4, 4): 1},
    "t44_t33344_1": {(4, 4, 4, 4): 1, (3, 3, 3, 4, 4): 2},
    "t44_t33344_2": {(4, 4, 4, 4): 1, (3, 3, 3, 4, 4): 1},
    "t36_t33434": {(3, 3, 3, 3, 3, 3): 1, (3, 3, 4, 3, 4): 6},
    "t36_t33412": {(3, 3, 3, 3, 3, 3): 1, (3, 3, 4, 12): 6},
    "t3464_t33434": {(3, 4, 6, 4): 1, (3, 3, 4, 3, 4): 1},
    "t3464_t33344": {(3, 4, 6, 4): 1, (3, 3, 3, 4, 4): 1},
    "t3464_t3446": {(3, 4, 6, 4): 1, (3, 4, 4, 6): 2},
    "t4612_t3464": {(4, 6, 12): 2, (3, 4, 6, 4): 1},
    "t31212_t34312": {(3, 12, 12): 1, (3, 4, 3, 12): 1},
}
TILINGS = list(typing.get_args(typing.get_type_hints(KuniformParams)["tiling"]))


def canonical(cycle: tuple[int, ...]) -> tuple[int, ...]:
    """Smallest rotation of the cycle or its reverse, so equal vertex configurations compare equal."""
    turns = [cycle[k:] + cycle[:k] for k in range(len(cycle))]
    return min(turns + [tuple(reversed(t)) for t in turns])


def configuration(x: float, y: float, sides: np.ndarray, polygons: np.ndarray, tree: shapely.STRtree) -> tuple[int, ...]:
    """Canonical cycle of polygon side counts around the vertex ``(x, y)``, ordered by centroid angle."""
    around = tree.query(shapely.Point(x, y), predicate="dwithin", distance=TOL)
    centroids = shapely.get_coordinates(shapely.centroid(polygons[around]))
    order = np.argsort(np.arctan2(centroids[:, 1] - y, centroids[:, 0] - x))
    return canonical(tuple(int(n) for n in sides[around][order]))


def test_every_listed_tiling_is_tested() -> None:
    assert sorted(TILINGS) == sorted(VERTEX_RATIOS)
    assert len({frozenset(v) for v in VERTEX_RATIOS.values()}) >= 12  # distinct vertex-type pairs


@pytest.mark.parametrize("tiling", TILINGS)
def test_unit_cell_has_two_vertex_types_in_the_published_proportion(tiling: str) -> None:
    cell = _unit_cell(tiling)
    rings = [np.stack([p.real, p.imag], axis=-1) for p in cell.polygons]
    area = abs((cell.a1.conjugate() * cell.a2).imag)
    assert sum(ShapelyPolygon(r).area for r in rings) == pytest.approx(area, rel=1e-9)
    shifts = [i * cell.a1 + j * cell.a2 for i in range(-2, 3) for j in range(-2, 3)]
    sides = np.array([len(p) for _ in shifts for p in cell.polygons])
    polygons = np.array([ShapelyPolygon(np.stack([(p + s).real, (p + s).imag], axis=-1)) for s in shifts for p in cell.polygons])
    tree = shapely.STRtree(polygons)
    # each vertex of the cell's own polygons, reduced to lattice coordinates in [0, 1)
    basis = np.array([[cell.a1.real, cell.a2.real], [cell.a1.imag, cell.a2.imag]])
    points = np.concatenate([np.stack([p.real, p.imag], axis=-1) for p in cell.polygons])
    frac = np.linalg.solve(basis, points.T).T
    frac = np.round(frac - np.floor(frac + 1e-9), 6) % 1.0
    reduced = np.unique(frac, axis=0) @ basis.T
    counts = Counter(configuration(x, y, sides, polygons, tree) for x, y in reduced)
    scale = math.gcd(*counts.values())  # supercells hold several primitive cells
    assert counts == {canonical(k): v * scale for k, v in VERTEX_RATIOS[tiling].items()}


@pytest.mark.parametrize("tiling", TILINGS)
def test_polygons_tile_the_inner_area_exactly(tiling: str) -> None:
    _, polygons = tile(KuniformParams(**SMALL, tiling=tiling))
    window = box(5.0, 5.0, 75.0, 55.0)
    pieces = shapely.intersection(polygons, window)
    assert shapely.area(pieces).sum() == pytest.approx(window.area, rel=1e-6)  # no overlaps
    assert shapely.union_all(pieces).area == pytest.approx(window.area, rel=1e-6)  # no gaps


@pytest.mark.parametrize("tiling", TILINGS)
def test_polygons_are_regular_with_edge_length(tiling: str) -> None:
    params = KuniformParams(**SMALL, tiling=tiling)
    sides, polygons = tile(params)
    for n, poly in zip(sides, polygons):
        ring = np.array(poly.exterior.coords)
        assert len(ring) - 1 == n
        np.testing.assert_allclose(np.linalg.norm(np.diff(ring, axis=0), axis=1), params.edge_mm, atol=TOL)
        c = poly.centroid
        radius = params.edge_mm / (2 * math.sin(math.pi / n))
        np.testing.assert_allclose(np.hypot(ring[:, 0] - c.x, ring[:, 1] - c.y), radius, atol=TOL)


@pytest.mark.parametrize("tiling", TILINGS)
def test_interior_vertices_have_the_two_configurations(tiling: str) -> None:
    sides, polygons = tile(KuniformParams(**SMALL, tiling=tiling))
    vertices = np.unique(np.round(shapely.get_coordinates(polygons), 6), axis=0)
    vertices = vertices[(np.abs(vertices[:, 0] - 40.0) < 30.0) & (np.abs(vertices[:, 1] - 30.0) < 20.0)]
    tree = shapely.STRtree(polygons)
    seen = {configuration(x, y, sides, polygons, tree) for x, y in vertices}
    assert seen == {canonical(k) for k in VERTEX_RATIOS[tiling]}


def test_chiral_tiling_differs_from_its_mirror_image() -> None:
    sides, polygons = tile(KuniformParams(**SMALL, tiling="t36_t3346_2"))
    hexagons = shapely.get_coordinates(shapely.centroid(polygons[sides == 6]))
    offsets = hexagons - hexagons[np.argmin(np.hypot(hexagons[:, 0] - 40.0, hexagons[:, 1] - 30.0))]
    angles = np.degrees(np.arctan2(offsets[:, 1], offsets[:, 0]))
    nearest = angles[np.isclose(np.hypot(offsets[:, 0], offsets[:, 1]), math.sqrt(13) * 9.0, atol=TOL)]
    assert len(nearest) >= 3
    # no nearest hexagon on a lattice mirror direction (a multiple of 30 degrees)
    assert np.all(np.abs((nearest + 15.0) % 30.0 - 15.0) > 5.0)


@pytest.mark.parametrize("tiling", TILINGS)
def test_holes_are_separated_by_line_width(tiling: str) -> None:
    params = KuniformParams(**SMALL, tiling=tiling)
    holes = np.array([ShapelyPolygon(h) for h in generate(params).holes])
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize(
    "overrides",
    [
        {"edge_mm": 5.0},
        {"tiling": "t44_t33344_2", "edge_mm": 5.0},
        {"tiling": "t31212_t34312", "edge_mm": 4.0},
        {"line_mm": 1.0},
        {"corner_mm": -0.5},
        {"edge_mm": 0.0},
    ],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        generate(KuniformParams(**SMALL, **overrides))  # type: ignore[arg-type]


def test_suggested_edge_length_is_valid() -> None:
    with pytest.raises(ValueError, match=r"use edge_mm >= ([\d.]+)") as error:
        generate(KuniformParams(**SMALL, tiling="t36_t3366", edge_mm=4.0))
    suggested = float(re.search(r"use edge_mm >= ([\d.]+)", str(error.value)).group(1))  # type: ignore[union-attr]
    params = KuniformParams(**SMALL, tiling="t36_t3366", edge_mm=suggested)
    report = validate(rasterize(generate(params), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_meta_reports_effective_params() -> None:
    pattern = generate(KuniformParams(**SMALL, tiling="t31212_t34312"))
    assert pattern.name == "kuniform"
    assert pattern.meta == {
        "tiling": "t31212_t34312",
        "edge_mm": 9.0,
        "line_mm": 1.8,
        "corner_mm": 0.8,
        "cells": len(pattern.holes),
    }


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(KuniformParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("tiling", TILINGS)
def test_small_pattern_passes_validation(tiling: str) -> None:
    report = validate(rasterize(generate(KuniformParams(**SMALL, tiling=tiling)), 200), 200, **SMALL)
    assert report.ok, str(report)
