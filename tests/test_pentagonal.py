import math
import re

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box

from decor_plate.pentagonal import PentagonalParams, generate, prototile, tile
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
KINDS = ["prismatic", "type1", "type2", "type3", "type15"]


def sides(ring: np.ndarray) -> np.ndarray:
    """Edge lengths ``AB, BC, CD, DE, EA`` (Wikipedia names ``b, c, d, e, a``) of a complex vertex ring."""
    return np.abs(np.roll(ring, -1) - ring)


def angles(ring: np.ndarray) -> np.ndarray:
    """Interior angles in degrees at each vertex of a convex complex vertex ring."""
    return np.degrees(np.abs(np.angle((np.roll(ring, -1) - ring) / (np.roll(ring, 1) - ring))))


def ring_of(poly: ShapelyPolygon) -> np.ndarray:
    xy = np.array(poly.exterior.coords)[:-1]
    return xy[:, 0] + 1j * xy[:, 1]


# Wikipedia's defining relations per kind as (left sides, right sides), from angles A..E (degrees) and sides a..e
CONDITIONS = {
    "prismatic": lambda A, B, C, D, E, a, b, c, d, e: ((A, B, C, D, E, b, e), (120, 90, 90, 120, 120, d, a)),
    "type1": lambda A, B, C, D, E, a, b, c, d, e: ((B + C, A + D + E), (180, 360)),
    "type2": lambda A, B, C, D, E, a, b, c, d, e: ((B + D, A + C + E, c), (180, 360, e)),
    "type3": lambda A, B, C, D, E, a, b, c, d, e: ((A, C, D, a, d), (120, 120, 120, b, c + e)),
    "type15": lambda A, B, C, D, E, a, b, c, d, e: (
        (A, B, C, D, E, a, b, c, d),
        (150, 60, 135, 105, 90, e, 2 * e, e, e * math.sqrt(2) / (math.sqrt(3) - 1)),
    ),
}


@pytest.mark.parametrize("kind", KINDS)
def test_prototile_meets_its_type_conditions(kind: str) -> None:
    ring = prototile(kind)
    b, c, d, e, a = sides(ring)
    assert max(a, b, c, d, e) == pytest.approx(1.0)
    lhs, rhs = CONDITIONS[kind](*angles(ring), a, b, c, d, e)
    assert lhs == pytest.approx(rhs)


@pytest.mark.parametrize("kind", KINDS)
def test_cells_are_convex_pentagons_congruent_to_the_prototile(kind: str) -> None:
    params = PentagonalParams(**SMALL, kind=kind)
    proto = prototile(kind) * params.size_mm
    polygons = tile(params)
    assert len(polygons) >= 10
    for poly in polygons:
        ring = ring_of(poly)
        assert len(ring) == 5
        assert poly.area == pytest.approx(poly.convex_hull.area)
        assert np.sort(sides(ring)) == pytest.approx(np.sort(sides(proto)), abs=TOL)
        assert np.sort(angles(ring)) == pytest.approx(np.sort(angles(proto)), abs=TOL)


@pytest.mark.parametrize("kind", KINDS)
def test_cells_tile_the_window_exactly(kind: str) -> None:
    window = box(5.0, 5.0, 75.0, 55.0)
    pieces = shapely.intersection(tile(PentagonalParams(**SMALL, kind=kind)), window)
    assert shapely.area(pieces).sum() == pytest.approx(window.area, rel=1e-6)  # no overlaps
    assert shapely.union_all(pieces).area == pytest.approx(window.area, rel=1e-6)  # no gaps


@pytest.mark.parametrize("kind", KINDS)
def test_holes_are_separated_by_line_width(kind: str) -> None:
    params = PentagonalParams(**SMALL, kind=kind)
    holes = np.array([ShapelyPolygon(h) for h in generate(params).holes])
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("kind", KINDS)
def test_too_small_size_raises_with_working_suggestion(kind: str) -> None:
    with pytest.raises(ValueError, match="use size_mm >=") as excinfo:
        generate(PentagonalParams(**SMALL, kind=kind, size_mm=3.0))
    suggested = float(re.search(r"use size_mm >= ([\d.]+)", str(excinfo.value)).group(1))
    params = PentagonalParams(**SMALL, kind=kind, size_mm=suggested)
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize("overrides", [{"line_mm": 1.0}, {"corner_mm": -0.5}])
def test_impossible_params_raise(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate(PentagonalParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(PentagonalParams(**SMALL, kind="type2"))
    assert pattern.name == "pentagonal"
    assert pattern.meta == {
        "kind": "type2",
        "size_mm": 14.0,
        "line_mm": 2.0,
        "corner_mm": 1.0,
        "cells": len(pattern.holes),
    }


def test_default_pattern_passes_validation() -> None:
    params = PentagonalParams()
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)


@pytest.mark.parametrize("kind", ["prismatic", "type1", "type2", "type3"])
def test_kind_passes_validation(kind: str) -> None:
    params = PentagonalParams(**SMALL, kind=kind)
    report = validate(rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm)
    assert report.ok, str(report)
