import math
from collections import Counter

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.floret import FloretParams, generate, kite_spacing, lattice_step, tile
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}


def interior_angles(ring: np.ndarray) -> np.ndarray:
    """Degrees at each vertex of a convex ``(N, 2)`` ring given without its closing point."""
    prev = np.roll(ring, 1, axis=0) - ring
    nxt = np.roll(ring, -1, axis=0) - ring
    cos = (prev * nxt).sum(axis=1) / (np.linalg.norm(prev, axis=1) * np.linalg.norm(nxt, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def test_pentagons_are_floret_pentagons() -> None:
    params = FloretParams(**SMALL)
    step = lattice_step(params.size_mm)
    for cell in tile(params):
        ring = shapely.get_coordinates(cell)[:-1]
        assert len(ring) == 5
        assert sorted(np.round(interior_angles(ring)).astype(int).tolist()) == [60, 120, 120, 120, 120]
        edges = sorted(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1))
        assert np.allclose(edges, [step / math.sqrt(3)] * 3 + [2 * step / math.sqrt(3)] * 2)


def test_pentagons_tile_the_inner_rectangle_without_overlap() -> None:
    inner = shapely.box(5.0, 5.0, 75.0, 55.0)
    cells = np.array(tile(FloretParams(**SMALL)))
    assert shapely.union_all(cells).buffer(TOL).covers(inner)
    assert shapely.area(shapely.intersection(cells, inner)).sum() == pytest.approx(inner.area, rel=1e-9)


def test_six_pentagons_share_each_rosette_centre() -> None:
    params = FloretParams(**SMALL)
    cells = tile(params)
    corners = Counter(
        (round(x, 6), round(y, 6)) for cell in cells for x, y in shapely.get_coordinates(cell)[:-1]
    )
    centres = np.array([xy for xy, count in corners.items() if count == 6])
    assert (40.0, 30.0) in map(tuple, centres)
    assert max(corners.values()) == 6
    # rosette centres form a triangular lattice of spacing sqrt(7) lattice steps
    others = np.hypot(*(centres - (40.0, 30.0)).T)
    assert np.sort(others)[1] == pytest.approx(math.sqrt(7) * lattice_step(params.size_mm))
    rosette = [c for c in cells if c.distance(shapely.Point(40.0, 30.0)) < TOL]
    assert len(rosette) == 6
    reach = shapely.get_coordinates(shapely.union_all(rosette)) - (40.0, 30.0)
    assert 2 * np.hypot(*reach.T).max() == pytest.approx(params.size_mm)


def test_holes_stay_inside_and_are_separated_by_line_width() -> None:
    params = FloretParams(**SMALL, size_mm=18.0, line_mm=1.5, corner_mm=0.5)
    holes = np.array([ShapelyPolygon(h) for h in generate(params).holes])
    assert len(holes) > 0
    assert shapely.is_valid(holes).all()
    assert shapely.covers(shapely.box(5.0, 5.0, 75.0, 55.0).buffer(-params.line_mm / 2 + TOL), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


def test_meta_reports_effective_params() -> None:
    pattern = generate(FloretParams(**SMALL))
    assert pattern.name == "floret"
    assert pattern.meta == {
        "size_mm": 24.0,
        "line_mm": 2.0,
        "corner_mm": 1.0,
        "style": "floret",
        "cells": len(pattern.holes),
    }


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"size_mm": 10.0}, "size_mm >= "),
        ({"line_mm": 1.0}, "min_feature"),
        ({"corner_mm": -1.0}, "corner_mm"),
        ({"width_mm": 10.0}, "inner area"),
    ],
)
def test_infeasible_params_raise(override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(FloretParams(**{**SMALL, **override}))


def test_default_pattern_passes_contest_validation() -> None:
    report = validate(rasterize(generate(FloretParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", ["flower", "snub", "kite"])
def test_style_passes_contest_validation(style: str) -> None:
    pattern = generate(FloretParams(style=style, width_mm=80.0, height_mm=60.0))
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", ["flower", "snub", "kite"])
def test_style_cells_tile_the_inner_rectangle_without_overlap(style: str) -> None:
    inner = shapely.box(5.0, 5.0, 75.0, 55.0)
    cells = np.array(tile(FloretParams(**SMALL, style=style)))
    assert shapely.is_valid(cells).all()
    assert shapely.union_all(cells).buffer(TOL).covers(inner)
    assert shapely.area(shapely.intersection(cells, inner)).sum() == pytest.approx(inner.area, rel=1e-9)


def test_flower_rosettes_are_six_pentagon_outlines_with_parted_petals() -> None:
    params = FloretParams(**SMALL, style="flower")
    centre = shapely.Point(40.0, 30.0)
    rosette = next(c for c in tile(params) if c.contains(centre))
    petals = [c for c in tile(FloretParams(**SMALL)) if c.distance(centre) < TOL]
    assert len(shapely.get_coordinates(rosette)) - 1 == 18
    assert rosette.symmetric_difference(shapely.union_all(petals)).area == pytest.approx(0.0, abs=1e-6)
    assert 2 * shapely.hausdorff_distance(rosette, centre) == pytest.approx(params.size_mm)
    flower = next(h for h in map(ShapelyPolygon, generate(params).holes) if h.contains(centre))
    # one hole spans all six petals; black spokes cover only the outer half of the inner edges
    assert all(flower.contains(p.representative_point()) for p in petals)
    tips = [
        max(shapely.get_coordinates(a.intersection(b)), key=lambda xy: math.dist(xy, (40.0, 30.0)))
        for i, a in enumerate(petals)
        for b in petals[i + 1 :]
        if a.intersection(b).length > TOL
    ]
    assert len(tips) == 6
    for tip in tips:
        assert flower.contains(shapely.Point((40.0, 30.0) + 0.25 * (tip - (40.0, 30.0))))
        spoke = shapely.Point((40.0, 30.0) + 0.75 * (tip - (40.0, 30.0)))
        assert flower.distance(spoke) >= params.line_mm / 2 - TOL


def test_snub_cells_are_regular_triangles_and_hexagons_in_3_3_3_3_6() -> None:
    params = FloretParams(**SMALL, style="snub")
    step = lattice_step(params.size_mm)
    cells = tile(params)
    sides = Counter(len(shapely.get_coordinates(c)) - 1 for c in cells)
    assert set(sides) == {3, 6}
    for cell in cells:
        ring = shapely.get_coordinates(cell)[:-1]
        assert np.allclose(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1), step)
    hexagon = next(c for c in cells if c.contains(shapely.Point(40.0, 30.0)))
    assert len(shapely.get_coordinates(hexagon)) - 1 == 6
    # every vertex near the centre is shared by four triangles and one hexagon
    vertex_cells: dict[tuple[float, float], list[int]] = {}
    for cell in cells:
        for x, y in shapely.get_coordinates(cell)[:-1]:
            vertex_cells.setdefault((round(x, 6), round(y, 6)), []).append(len(shapely.get_coordinates(cell)) - 1)
    near = [sorted(v) for xy, v in vertex_cells.items() if math.dist(xy, (40.0, 30.0)) < 3 * step]
    assert near and all(v == [3, 3, 3, 3, 6] for v in near)


def test_kites_form_six_petal_flowers() -> None:
    params = FloretParams(**SMALL, style="kite")
    a = kite_spacing(params.size_mm)
    cells = tile(params)
    for cell in cells:
        ring = shapely.get_coordinates(cell)[:-1]
        assert sorted(np.round(interior_angles(ring)).astype(int).tolist()) == [60, 90, 90, 120]
        edges = sorted(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1))
        assert np.allclose(edges, [a / (2 * math.sqrt(3))] * 2 + [a / 2] * 2)
    flower = [c for c in cells if c.distance(shapely.Point(40.0, 30.0)) < TOL]
    assert len(flower) == 6
    outline = shapely.union_all(flower).buffer(TOL).buffer(-TOL)
    assert 2 * shapely.hausdorff_distance(outline, shapely.Point(40.0, 30.0)) == pytest.approx(params.size_mm, rel=1e-6)


@pytest.mark.parametrize("style", ["flower", "snub", "kite"])
def test_style_rejects_too_small_size(style: str) -> None:
    with pytest.raises(ValueError, match=f"style {style}"):
        generate(FloretParams(**SMALL, style=style, size_mm=12.0))
