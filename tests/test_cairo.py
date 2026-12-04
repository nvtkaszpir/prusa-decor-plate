import math

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.cairo import CairoParams, generate, tiles
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
WINDOW = (3.0, -7.0, 61.0, 40.0)
SIZE = 14.0
SHAPES = ["classic", "equilateral", "elongated", "dual"]
PENTAGON_SHAPES = ["classic", "equilateral", "elongated"]
NEW_SHAPES = ["equilateral", "elongated", "dual"]


def hole_geoms(params: CairoParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def window_tiles(shape: str) -> list[ShapelyPolygon]:
    return list(tiles(shape, SIZE, (20.0, 10.0), WINDOW))


def congruence_class(tile: ShapelyPolygon) -> tuple[float, ...]:
    """Edge lengths and corner angles around the ring, canonical under rotation and reflection."""
    ring = np.asarray(tile.exterior.coords[:-1])
    into = ring - np.roll(ring, 1, axis=0)
    out = np.roll(into, -1, axis=0)
    lengths = np.hypot(*into.T)
    angles = np.degrees(np.arccos(np.einsum("ij,ij->i", -into, out) / (lengths * np.roll(lengths, -1))))
    seq = [round(float(v), 6) for pair in zip(lengths, angles) for v in pair]
    return min(tuple(s[k:] + s[:k]) for s in (seq, seq[::-1]) for k in range(len(seq)))


def sides_and_angles(tile: ShapelyPolygon) -> tuple[list[float], list[float]]:
    canonical = congruence_class(tile)
    return sorted(canonical[0::2]), sorted(canonical[1::2])


@pytest.mark.parametrize("shape", PENTAGON_SHAPES)
def test_pentagons_are_congruent_with_half_square_area(shape: str) -> None:
    found = window_tiles(shape)
    assert len(found) >= 20
    assert len({congruence_class(tile) for tile in found}) == 1
    for tile in found:
        assert len(tile.exterior.coords) == 6  # five vertices plus the closing point
        assert tile.area == pytest.approx(SIZE * SIZE / 2)


def test_classic_pentagon_is_snub_square_dual() -> None:
    sides, angles = sides_and_angles(window_tiles("classic")[0])
    assert sides[0] == pytest.approx(SIZE * (1 - 1 / math.sqrt(3)))
    assert sides[1:] == pytest.approx([SIZE / math.sqrt(3)] * 4)
    assert angles == pytest.approx([90, 90, 120, 120, 120])


def test_equilateral_pentagon_has_five_equal_sides() -> None:
    sides, angles = sides_and_angles(window_tiles("equilateral")[0])
    assert sides == pytest.approx([sides[0]] * 5)
    assert angles == pytest.approx([90, 90, 114.3, 114.3, 131.4], abs=0.1)


def test_elongated_pentagon_is_cairo_street_pentagon() -> None:
    street = shapely.affinity.scale(
        ShapelyPolygon([(-2, 0), (2, 0), (3, 3), (0, 4), (-3, 3)]), SIZE / 6, SIZE / 6, origin=(0, 0)
    )
    assert congruence_class(window_tiles("elongated")[0]) == congruence_class(street)


def test_dual_tiles_are_unit_squares_and_triangles() -> None:
    side = SIZE * (math.sqrt(3) - 1)
    square = shapely.box(0, 0, side, side)
    triangle = ShapelyPolygon([(0, 0), (side, 0), (side / 2, side * math.sqrt(3) / 2)])
    classes = [congruence_class(tile) for tile in window_tiles("dual")]
    assert set(classes) == {congruence_class(square), congruence_class(triangle)}


def test_dual_vertices_are_3_3_4_3_4() -> None:
    found = window_tiles("dual")
    tree = shapely.STRtree(found)
    core = shapely.box(*WINDOW).buffer(-1.0)  # every tile around a vertex inside the window is yielded
    vertices = {(round(x, 6), round(y, 6)) for tile in found for x, y in tile.exterior.coords}
    inside = [v for v in vertices if core.contains(shapely.Point(v))]
    assert len(inside) >= 10
    for vx, vy in inside:
        around = tree.query(shapely.Point(vx, vy), predicate="dwithin", distance=1e-6)
        order = sorted(around, key=lambda i: math.atan2(found[i].centroid.y - vy, found[i].centroid.x - vx))
        corners = [len(found[i].exterior.coords) - 1 for i in order]
        assert sorted(corners) == [3, 3, 3, 4, 4]
        assert all(corners[k] + corners[k - 1] < 8 for k in range(5)), corners  # the two squares never share an edge


@pytest.mark.parametrize("shape", SHAPES)
def test_tiles_cover_window_exactly(shape: str) -> None:
    window = shapely.box(*WINDOW)
    clipped = [tile.intersection(window) for tile in window_tiles(shape)]
    assert shapely.union_all(clipped).area == pytest.approx(window.area)
    assert sum(c.area for c in clipped) == pytest.approx(window.area)


@pytest.mark.parametrize("shape", SHAPES)
def test_holes_are_separated_by_line_width(shape: str) -> None:
    params = CairoParams(shape=shape, **SMALL)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("shape", SHAPES)
def test_pattern_is_point_symmetric_about_centre(shape: str) -> None:
    holes = shapely.union_all(hole_geoms(CairoParams(shape=shape, **SMALL)))
    rotated = shapely.affinity.rotate(holes, 180, origin=(40.0, 30.0))
    assert holes.symmetric_difference(rotated).area < 0.01 * holes.area


@pytest.mark.parametrize(
    "overrides",
    [{"size_mm": 4.0}, {"line_mm": 1.0}, {"corner_mm": -0.5}, {"shape": "dual", "size_mm": 9.0}],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        generate(CairoParams(**SMALL, **overrides))


def test_dual_needs_larger_size_than_classic() -> None:
    assert generate(CairoParams(size_mm=9.0, **SMALL)).holes


def test_meta_reports_effective_params() -> None:
    pattern = generate(CairoParams(**SMALL))
    assert pattern.name == "cairo"
    assert pattern.meta == {
        "shape": "classic",
        "size_mm": 14.0,
        "line_mm": 2.0,
        "corner_mm": 1.0,
        "cells": len(pattern.holes),
    }


@pytest.mark.parametrize("shape", NEW_SHAPES)
def test_meta_reports_shape(shape: str) -> None:
    assert generate(CairoParams(shape=shape, **SMALL)).meta["shape"] == shape


@pytest.mark.parametrize("shape", NEW_SHAPES)
def test_shape_passes_validation(shape: str) -> None:
    pattern = generate(CairoParams(shape=shape, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_pattern_passes_validation() -> None:
    params = CairoParams()
    report = validate(
        rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm
    )
    assert report.ok, str(report)
