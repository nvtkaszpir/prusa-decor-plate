import re
from collections import Counter

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.caning import CaningParams, generate, openings, period_stats
from decor_plate.geometry import inner_box
from decor_plate.render import rasterize
from decor_plate.validate import validate

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
WEAVES = ["viennese", "radio", "square", "blind", "basket"]

# Corner counts of the openings of each weave: octagons and crossing eyes, hexagons, triangles, slits, rectangles.
CORNERS = {"viennese": {8, 4}, "radio": {6}, "square": {3}, "blind": {4}, "basket": {4}}
# Openings per weave period: octagon + eye; two hexagon rows; four triangles per cell; two slit rows; 2 x 2 crossings.
PER_PERIOD = {"viennese": 2, "radio": 2, "square": 4, "blind": 2, "basket": 4}


def hole_geoms(params: CaningParams) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in generate(params).holes], dtype=object)


def full_holes(params: CaningParams) -> list[tuple[ShapelyPolygon, ShapelyPolygon]]:
    """Holes away from the frame, each paired with the ideal opening it was cut from."""
    holes = hole_geoms(params)
    inner = inner_box(params.width_mm, params.height_mm, params.frame_mm)
    x0, y0, x1, y1 = inner.bounds
    ideal = openings(params, params.width_mm / 2, params.height_mm / 2, (x1 - x0) / 2, (y1 - y0) / 2, params.cell_mm)
    ideal = ideal[shapely.contains(inner, ideal)]
    tree = shapely.STRtree(ideal)
    pairs = []
    for hole in holes:
        candidates = tree.query(hole, predicate="intersects")
        if len(candidates) == 1:
            pairs.append((hole, ideal[candidates[0]]))
    return pairs


@pytest.mark.parametrize("weave", WEAVES)
def test_weave_validates(weave: str) -> None:
    pattern = generate(CaningParams(weave=weave, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_validates_on_full_sheet() -> None:
    pattern = generate(CaningParams())
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
    assert pattern.name == "caning"
    assert pattern.meta["weave"] == "viennese"


@pytest.mark.parametrize("weave", WEAVES)
def test_openings_have_the_weave_shapes(weave: str) -> None:
    params = CaningParams(weave=weave, **SMALL)
    pairs = full_holes(params)
    assert len(pairs) >= 10
    corners = Counter(shapely.get_num_coordinates(ideal) - 1 for _, ideal in pairs)
    assert set(corners) == CORNERS[weave]
    for hole, ideal in pairs:
        # The hole is its ideal opening with corners rounded by the min-gap fillet, never larger.
        assert hole.difference(ideal.buffer(TOL)).area < TOL
        assert hole.hausdorff_distance(ideal) < 1.5
    if weave == "viennese":
        octagons = [h.area for h, i in pairs if shapely.get_num_coordinates(i) == 9]
        eyes = [h.area for h, i in pairs if shapely.get_num_coordinates(i) == 5]
        assert abs(len(octagons) - len(eyes)) <= 12
        assert min(octagons) > 5 * max(eyes)


@pytest.mark.parametrize("weave", WEAVES)
def test_openings_per_period(weave: str) -> None:
    kept, black, count = period_stats(CaningParams(weave=weave), 12.0)
    assert count == PER_PERIOD[weave]
    assert kept > 0.85
    assert 0.2 < black < 0.8


def test_basket_alternates_upright_and_lying_strands() -> None:
    params = CaningParams(weave="basket", **SMALL)
    pairs = full_holes(params)
    upright = lying = 0
    for hole, _ in pairs:
        x0, y0, x1, y1 = hole.bounds
        w, h = x1 - x0, y1 - y0
        # band 12 - 2 * 2 = 8 mm wide, stretched by the 2 mm gap on both ends: 8 x 12 mm
        assert sorted([w, h]) == pytest.approx([8.0, 12.0], abs=TOL)
        upright += h > w
        lying += w > h
    assert upright > 0 and lying > 0
    assert abs(upright - lying) <= 2


def test_blind_slits_are_long_and_thin() -> None:
    params = CaningParams(weave="blind", **SMALL)
    for hole, _ in full_holes(params):
        x0, y0, x1, y1 = hole.bounds
        assert (x1 - x0, y1 - y0) == pytest.approx((10.0, 2.0), abs=TOL)


@pytest.mark.parametrize("weave", WEAVES)
def test_holes_are_separated_by_strand_width(weave: str) -> None:
    params = CaningParams(weave=weave, **SMALL)
    holes = hole_geoms(params)
    assert shapely.is_valid(holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.strand_mm - TOL)
    assert np.array_equal(left, right)


def test_deterministic() -> None:
    params = CaningParams(weave="radio", **SMALL)
    assert generate(params) == generate(params)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"strand_mm": 1.0}, "strand_mm >= 1.5"),
        ({"cell_mm": 0.0}, "cell_mm must be > 0"),
        ({"cell_mm": 20.0}, "cell_mm <= 12.5"),
        ({"weave": "square", "cell_mm": 4.0}, "use cell_mm >= "),
        ({"weave": "basket", "cell_mm": 5.0}, "use cell_mm >= "),
        ({"weave": "basket", "cell_mm": 50.0, "strand_mm": 1.5, "width_mm": 254.0, "height_mm": 251.0}, "use cell_mm <= "),
        ({"weave": "viennese", "strand_mm": 10.0, "cell_mm": 12.0}, "use a thinner strand_mm"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=re.escape(match)):
        generate(CaningParams(**{**SMALL, **overrides}))
