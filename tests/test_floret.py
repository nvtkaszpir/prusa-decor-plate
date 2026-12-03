import math
from collections import Counter

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.floret import FloretParams, generate, lattice_step, tile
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
    assert pattern.meta == {"size_mm": 24.0, "line_mm": 2.0, "corner_mm": 1.0, "cells": len(pattern.holes)}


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
