import math

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.honeycomb import HoneycombParams, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
ORIENTATIONS = ["pointy", "flat"]


def hole_geoms(params: HoneycombParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def full_hex_hole_area(p: HoneycombParams) -> float:
    d = p.cell_mm - p.line_mm
    return math.sqrt(3) / 2 * d * d


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_holes_are_separated_by_line_width(orientation: str) -> None:
    params = HoneycombParams(**SMALL, orientation=orientation)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.line_mm - TOL)
    assert np.array_equal(left, right)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_full_holes_are_hexagons_minus_border(orientation: str) -> None:
    params = HoneycombParams(**SMALL, orientation=orientation)
    holes = hole_geoms(params)
    expected = full_hex_hole_area(params)
    areas = shapely.area(holes)
    assert areas.max() <= expected * (1 + TOL)
    full = holes[areas > 0.95 * expected]
    assert len(full) >= 10
    for hole in full:
        # six rounded corners, one per 60 degrees, sit at the same distance from the centre
        c = hole.centroid
        assert hole.hausdorff_distance(c.buffer((params.cell_mm - params.line_mm) / math.sqrt(3))) < 1.5


def test_pattern_is_symmetric_about_centre() -> None:
    params = HoneycombParams(**SMALL)
    holes = shapely.union_all(hole_geoms(params))
    mirrored = shapely.affinity.scale(holes, xfact=-1, yfact=-1, origin=(40.0, 30.0))
    assert holes.symmetric_difference(mirrored).area < 0.01 * holes.area


@pytest.mark.parametrize(
    "overrides",
    [{"line_mm": 1.0}, {"corner_mm": -0.5}, {"cell_mm": 3.0}, {"cell_mm": 5.0, "corner_mm": 2.0}],
)
def test_impossible_params_raise(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate(HoneycombParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(HoneycombParams(**SMALL, orientation="flat"))
    assert pattern.name == "honeycomb"
    assert pattern.meta == {
        "cell_mm": 10.0,
        "line_mm": 2.0,
        "corner_mm": 1.0,
        "orientation": "flat",
        "cells": len(pattern.holes),
    }


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_default_pattern_passes_validation(orientation: str) -> None:
    report = validate(rasterize(generate(HoneycombParams(orientation=orientation)), 200), 200)
    assert report.ok, str(report)
