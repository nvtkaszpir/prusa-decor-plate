import math

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.honeycomb import HoneycombParams, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
ORIENTATIONS = ["pointy", "flat"]
STYLES = ["plain", "graded", "circles", "stars"]
CENTRE = (40.0, 30.0)


def hole_geoms(params: HoneycombParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes])


def full_hex_hole_area(p: HoneycombParams) -> float:
    d = p.cell_mm - p.line_mm
    return math.sqrt(3) / 2 * d * d


def full_circle_hole_area(p: HoneycombParams) -> float:
    return math.pi * ((p.cell_mm - p.line_mm) / 2) ** 2


def central_hole(holes: np.ndarray) -> ShapelyPolygon:
    return holes[int(np.argmin(shapely.distance(shapely.centroid(holes), Point(CENTRE))))]


def min_pair_distance(holes: np.ndarray) -> float:
    return min(holes[i].distance(holes[j]) for i in range(len(holes)) for j in range(i + 1, len(holes)))


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_holes_are_separated_by_line_width(orientation: str, style: str) -> None:
    params = HoneycombParams(**SMALL, orientation=orientation, style=style)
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
    mirrored = shapely.affinity.scale(holes, xfact=-1, yfact=-1, origin=CENTRE)
    assert holes.symmetric_difference(mirrored).area < 0.01 * holes.area


@pytest.mark.parametrize(
    "overrides",
    [{"line_mm": 1.0}, {"corner_mm": -0.5}, {"cell_mm": 3.0}, {"cell_mm": 5.0, "corner_mm": 2.0}],
)
def test_impossible_params_raise(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate(HoneycombParams(**SMALL, **overrides))


def test_stars_need_room_for_their_arms() -> None:
    # a plain hexagon still fits here, but a 2 mm opening would round the star's arms away
    generate(HoneycombParams(**SMALL, cell_mm=6.5, corner_mm=2.0))
    with pytest.raises(ValueError, match="stars"):
        generate(HoneycombParams(**SMALL, cell_mm=6.5, corner_mm=2.0, style="stars"))


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_graded_holes_shrink_away_from_centre_at_fixed_pitch(orientation: str) -> None:
    params = HoneycombParams(**SMALL, orientation=orientation, style="graded")
    holes = hole_geoms(params)
    centre = central_hole(holes)
    assert centre.area == pytest.approx(full_hex_hole_area(params), rel=0.02)
    # pitch stays: the six neighbours of the central hole sit one cell away
    gaps = np.sort(shapely.distance(shapely.centroid(holes), centre.centroid))[1:7]
    assert gaps == pytest.approx([params.cell_mm] * 6, abs=0.05)
    # unclipped holes get smaller the farther (relative to the inner half-extents) they are from the centre
    m = params.frame_mm + params.line_mm / 2 + 0.05
    bounds = shapely.bounds(holes)
    unclipped = (bounds[:, 0] > m) & (bounds[:, 1] > m) & (bounds[:, 2] < 80.0 - m) & (bounds[:, 3] < 60.0 - m)
    c = shapely.get_coordinates(shapely.centroid(holes[unclipped]))
    t = np.minimum(1.0, np.hypot((c[:, 0] - 40.0) / 35.0, (c[:, 1] - 30.0) / 25.0))
    areas = shapely.area(holes[unclipped])[np.argsort(t)]
    assert np.all(np.diff(areas) <= 1e-4)
    assert areas[-1] < 0.25 * areas[0]


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_circle_holes_are_round_and_one_line_apart(orientation: str) -> None:
    params = HoneycombParams(**SMALL, orientation=orientation, style="circles")
    holes = hole_geoms(params)
    expected = full_circle_hole_area(params)
    full = holes[shapely.area(holes) > 0.95 * expected]
    assert len(full) >= 10
    for hole in full:
        assert hole.area == pytest.approx(expected, rel=0.02)
        assert hole.hausdorff_distance(hole.centroid.buffer((params.cell_mm - params.line_mm) / 2)) < 0.1
    assert min_pair_distance(full) == pytest.approx(params.line_mm, abs=0.05)


@pytest.mark.parametrize(("orientation", "tip_deg"), [("pointy", 30.0), ("flat", 0.0)])
def test_star_holes_are_hexagrams_aimed_at_cell_vertices(orientation: str, tip_deg: float) -> None:
    params = HoneycombParams(**SMALL, orientation=orientation, style="stars")
    holes = hole_geoms(params)
    star = central_hole(holes)
    # concave: rounded hexagram arms fill well under the hexagonal hull, unlike a rounded hexagon or circle
    assert star.area < 0.9 * star.convex_hull.area
    c = star.centroid

    def reach(deg: float) -> float:
        a = math.radians(deg)
        ray = shapely.LineString([(c.x, c.y), (c.x + params.cell_mm * math.cos(a), c.y + params.cell_mm * math.sin(a))])
        return c.distance(ray.intersection(star.exterior))

    tips = [reach(tip_deg + 60 * k) for k in range(6)]
    notches = [reach(tip_deg + 30 + 60 * k) for k in range(6)]
    assert min(tips) > 1.3 * max(notches)
    assert max(tips) - min(tips) < 0.05
    # tips reach out as far as the rounding allows: neighbouring stars are exactly one line apart
    full = holes[shapely.area(holes) > 0.95 * star.area]
    assert min_pair_distance(full) == pytest.approx(params.line_mm, abs=0.05)


def test_meta_reports_effective_params() -> None:
    pattern = generate(HoneycombParams(**SMALL, orientation="flat"))
    assert pattern.name == "honeycomb"
    assert pattern.meta == {
        "cell_mm": 10.0,
        "line_mm": 2.0,
        "corner_mm": 1.0,
        "orientation": "flat",
        "style": "plain",
        "cells": len(pattern.holes),
    }


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_default_pattern_passes_validation(orientation: str) -> None:
    report = validate(rasterize(generate(HoneycombParams(orientation=orientation)), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", ["graded", "circles", "stars"])
def test_style_passes_validation(style: str) -> None:
    pattern = generate(HoneycombParams(style=style, width_mm=80.0, height_mm=60.0))
    assert pattern.meta["style"] == style
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert report.ok, str(report)
