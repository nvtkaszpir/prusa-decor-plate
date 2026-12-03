import math

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.cairo import CairoParams, generate, pentagons
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
WINDOW = (3.0, -7.0, 61.0, 40.0)


def hole_geoms(params: CairoParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def test_pentagons_have_cairo_shape() -> None:
    size = 14.0
    tiles = list(pentagons(size, (20.0, 10.0), WINDOW))
    assert len(tiles) >= 20
    for tile in tiles:
        ring = list(tile.exterior.coords)
        assert len(ring) == 6  # five vertices plus the closing point
        sides = sorted(math.dist(a, b) for a, b in zip(ring, ring[1:]))
        assert sides[0] == pytest.approx(size * (1 - 1 / math.sqrt(3)))
        assert sides[1:] == pytest.approx([size / math.sqrt(3)] * 4)
        assert tile.area == pytest.approx(size * size / 2)


def test_pentagons_tile_window_exactly() -> None:
    window = shapely.box(*WINDOW)
    clipped = [tile.intersection(window) for tile in pentagons(14.0, (20.0, 10.0), WINDOW)]
    assert shapely.union_all(clipped).area == pytest.approx(window.area)
    assert sum(c.area for c in clipped) == pytest.approx(window.area)


def test_holes_are_separated_by_line_width() -> None:
    params = CairoParams(**SMALL)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


def test_pattern_is_point_symmetric_about_centre() -> None:
    holes = shapely.union_all(hole_geoms(CairoParams(**SMALL)))
    rotated = shapely.affinity.rotate(holes, 180, origin=(40.0, 30.0))
    assert holes.symmetric_difference(rotated).area < 0.01 * holes.area


@pytest.mark.parametrize("overrides", [{"size_mm": 4.0}, {"line_mm": 1.0}, {"corner_mm": -0.5}])
def test_impossible_params_raise(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate(CairoParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(CairoParams(**SMALL))
    assert pattern.name == "cairo"
    assert pattern.meta == {"size_mm": 14.0, "line_mm": 2.0, "corner_mm": 1.0, "cells": len(pattern.holes)}


def test_default_pattern_passes_validation() -> None:
    params = CairoParams()
    report = validate(
        rasterize(generate(params), 200), 200, width_mm=params.width_mm, height_mm=params.height_mm
    )
    assert report.ok, str(report)
