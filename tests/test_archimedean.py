import math
import re

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box

from decor_plate.archimedean import ArchimedeanParams, generate, tile
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
CONFIGURATIONS = {
    "triangle": (3, 3, 3, 3, 3, 3),
    "square": (4, 4, 4, 4),
    "trihexagonal": (3, 6, 3, 6),
    "rhombitrihexagonal": (3, 4, 6, 4),
    "truncated_square": (4, 8, 8),
    "snub_square": (3, 3, 4, 3, 4),
    "snub_hexagonal": (3, 3, 3, 3, 6),
    "truncated_hexagonal": (3, 12, 12),
    "truncated_trihexagonal": (4, 6, 12),
    "elongated_triangular": (3, 3, 3, 4, 4),
}
TILINGS = list(CONFIGURATIONS)


def canonical(cycle: tuple[int, ...]) -> tuple[int, ...]:
    """Smallest rotation of the cycle or its reverse, so equal vertex configurations compare equal."""
    turns = [cycle[k:] + cycle[:k] for k in range(len(cycle))]
    return min(turns + [tuple(reversed(t)) for t in turns])


@pytest.mark.parametrize("tiling", TILINGS)
def test_polygons_tile_the_inner_area_exactly(tiling: str) -> None:
    _, polygons = tile(ArchimedeanParams(**SMALL, tiling=tiling))
    window = box(5.0, 5.0, 75.0, 55.0)
    pieces = shapely.intersection(polygons, window)
    assert shapely.area(pieces).sum() == pytest.approx(window.area, rel=1e-6)  # no overlaps
    assert shapely.union_all(pieces).area == pytest.approx(window.area, rel=1e-6)  # no gaps


@pytest.mark.parametrize("tiling", TILINGS)
def test_polygons_are_regular_with_edge_length(tiling: str) -> None:
    params = ArchimedeanParams(**SMALL, tiling=tiling)
    sides, polygons = tile(params)
    for n, poly in zip(sides, polygons):
        ring = np.array(poly.exterior.coords)
        assert len(ring) - 1 == n
        np.testing.assert_allclose(np.linalg.norm(np.diff(ring, axis=0), axis=1), params.edge_mm, atol=TOL)
        c = poly.centroid
        radius = params.edge_mm / (2 * math.sin(math.pi / n))
        np.testing.assert_allclose(np.hypot(ring[:, 0] - c.x, ring[:, 1] - c.y), radius, atol=TOL)


@pytest.mark.parametrize("tiling", TILINGS)
def test_interior_vertices_have_the_tiling_configuration(tiling: str) -> None:
    sides, polygons = tile(ArchimedeanParams(**SMALL, tiling=tiling))
    vertices = np.unique(np.round(shapely.get_coordinates(polygons), 6), axis=0)
    vertices = vertices[(np.abs(vertices[:, 0] - 40.0) < 30.0) & (np.abs(vertices[:, 1] - 30.0) < 20.0)]
    assert len(vertices) >= 5
    tree = shapely.STRtree(polygons)
    centroids = shapely.get_coordinates(shapely.centroid(polygons))
    for x, y in vertices:
        around = tree.query(shapely.Point(x, y), predicate="dwithin", distance=TOL)
        order = np.argsort(np.arctan2(centroids[around, 1] - y, centroids[around, 0] - x))
        cycle = tuple(int(n) for n in sides[around][order])
        assert canonical(cycle) == canonical(CONFIGURATIONS[tiling]), (x, y, cycle)


@pytest.mark.parametrize("tiling", TILINGS)
def test_holes_are_separated_by_line_width(tiling: str) -> None:
    params = ArchimedeanParams(**SMALL, tiling=tiling)
    holes = np.array([ShapelyPolygon(h) for h in generate(params).holes])
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize(
    "overrides",
    [
        {"edge_mm": 5.0},
        {"tiling": "truncated_square", "edge_mm": 3.0},
        {"tiling": "truncated_trihexagonal", "edge_mm": 3.0},
        {"tiling": "elongated_triangular", "edge_mm": 5.0},
        {"line_mm": 1.0},
        {"corner_mm": -0.5},
        {"edge_mm": 0.0},
    ],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        generate(ArchimedeanParams(**SMALL, **overrides))  # type: ignore[arg-type]


def test_suggested_edge_length_is_valid() -> None:
    with pytest.raises(ValueError, match=r"use edge_mm >= ([\d.]+)") as error:
        generate(ArchimedeanParams(**SMALL, tiling="triangle", edge_mm=4.0))
    suggested = float(re.search(r"use edge_mm >= ([\d.]+)", str(error.value)).group(1))  # type: ignore[union-attr]
    params = ArchimedeanParams(**SMALL, tiling="triangle", edge_mm=suggested)
    report = validate(rasterize(generate(params), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_meta_reports_effective_params() -> None:
    pattern = generate(ArchimedeanParams(**SMALL, tiling="snub_square"))
    assert pattern.name == "archimedean"
    assert pattern.meta == {
        "tiling": "snub_square",
        "edge_mm": 9.0,
        "line_mm": 1.8,
        "corner_mm": 0.8,
        "cells": len(pattern.holes),
    }


def test_default_pattern_passes_validation() -> None:
    report = validate(rasterize(generate(ArchimedeanParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("tiling", [t for t in TILINGS if t != "rhombitrihexagonal"])
def test_small_pattern_passes_validation(tiling: str) -> None:
    report = validate(rasterize(generate(ArchimedeanParams(**SMALL, tiling=tiling)), 200), 200, **SMALL)
    assert report.ok, str(report)
