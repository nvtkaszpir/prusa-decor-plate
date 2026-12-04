import math
from typing import get_args

import numpy as np
import pytest
import shapely
import shapely.affinity
from scipy import ndimage
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.lace import KAT_EDGE_PINS, MIN_PIN_THREADS, Ground, LaceParams, generate
from decor_plate.render import rasterize
from decor_plate.validate import validate

GROUNDS: tuple[str, ...] = get_args(Ground)
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
MEDIUM = {"width_mm": 150.0, "height_mm": 150.0}
MARGIN_MM = 15.0


def holes(p: LaceParams) -> list[ShapelyPolygon]:
    return [ShapelyPolygon(h) for h in generate(p).holes]


def interior(p: LaceParams) -> list[ShapelyPolygon]:
    """Openings centred away from the frame (complete, and sampled in proportion to their density)."""
    box = shapely.box(MARGIN_MM, MARGIN_MM, p.width_mm - MARGIN_MM, p.height_mm - MARGIN_MM)
    return [h for h in holes(p) if box.contains(h.centroid)]


def size(h: ShapelyPolygon) -> tuple[float, float]:
    x0, y0, x1, y1 = h.bounds
    return x1 - x0, y1 - y0


def classes(found: list[ShapelyPolygon]) -> tuple[list[ShapelyPolygon], list[ShapelyPolygon]]:
    """Split openings into small and large by the gap in their sorted areas."""
    areas = np.array([h.area for h in found])
    cut = np.sqrt(areas.min() * areas.max())
    return [h for h in found if h.area < cut], [h for h in found if h.area >= cut]


def congruent(found: list[ShapelyPolygon]) -> bool:
    areas = np.array([h.area for h in found])
    return bool(np.ptp(areas) < 0.02 * areas.mean())


def centre_hole(p: LaceParams) -> ShapelyPolygon | None:
    centre = Point(p.width_mm / 2, p.height_mm / 2)
    return next((h for h in holes(p) if h.contains(centre)), None)


@pytest.mark.parametrize("ground", GROUNDS)
def test_ground_validates(ground: str) -> None:
    report = validate(rasterize(generate(LaceParams(ground=ground, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_full_sheet_validates() -> None:
    report = validate(rasterize(generate(LaceParams()), 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize("ground", GROUNDS)
def test_smallest_allowed_pin_validates(ground: str) -> None:
    p = LaceParams(ground=ground, pin_mm=MIN_PIN_THREADS[ground] * 1.6, **SMALL)
    report = validate(rasterize(generate(p), 300), 300, **SMALL)
    assert report.ok, str(report)


@pytest.mark.parametrize("ground", GROUNDS)
def test_threads_form_one_black_region_with_the_frame(ground: str) -> None:
    mask = rasterize(generate(LaceParams(ground=ground, **SMALL)), 200)
    _, black = ndimage.label(mask)
    assert black == 1
    _, white = ndimage.label(~mask)
    assert white > 20  # a real mesh, not a few big gaps


@pytest.mark.parametrize("ground", GROUNDS)
def test_openings_stay_a_thread_apart(ground: str) -> None:
    p = LaceParams(ground=ground, **SMALL)
    geoms = np.array(holes(p), dtype=object)
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=p.min_feature_mm - 0.05)
    assert all(a == b for a, b in zip(left, right, strict=True))


def test_torchon_has_one_square_diamond_per_pin() -> None:
    p = LaceParams(ground="torchon", **MEDIUM)
    found = interior(p)
    assert congruent(found)
    w, h = size(found[0])
    assert w == pytest.approx(h, abs=0.05)
    assert w * h > 1.2 * found[0].area  # corners on the axes: a diamond, not an upright square
    expected = (p.width_mm - 2 * MARGIN_MM) * (p.height_mm - 2 * MARGIN_MM) / p.pin_mm**2
    assert len(found) == pytest.approx(expected, rel=0.1)
    # The round nodes at the pins take a bite out of each diamond's corners.
    assert found[0].area < 0.9 * (p.pin_mm - p.thread_mm) ** 2


def test_kat_stitch_has_hexagons_ringed_by_two_triangles_each() -> None:
    p = LaceParams(ground="kat_stitch", **MEDIUM)
    triangles, hexagons = classes(interior(p))
    assert congruent(triangles) and congruent(hexagons)
    # Each hexagon is ringed by six triangles and each triangle touches three hexagons: two per hexagon.
    near = p.thread_mm + 0.5
    everything = holes(p)
    tree = shapely.STRtree([h for h in everything if h.area == pytest.approx(triangles[0].area, rel=0.02)])
    assert all(len(tree.query(hx, predicate="dwithin", distance=near)) == 6 for hx in hexagons)
    tree = shapely.STRtree([h for h in everything if h.area == pytest.approx(hexagons[0].area, rel=0.02)])
    assert all(len(tree.query(tr, predicate="dwithin", distance=near)) == 3 for tr in triangles)
    assert hexagons[0].area > 6 * triangles[0].area
    w, h = size(triangles[0])
    assert h / w == pytest.approx(math.sqrt(3) / 2, rel=0.12)  # equilateral, rounded
    centre = centre_hole(p)
    assert centre is not None and centre.area == pytest.approx(hexagons[0].area, rel=0.02)
    a = KAT_EDGE_PINS * p.pin_mm
    assert size(centre)[1] == pytest.approx(a * math.sqrt(3) - p.thread_mm, abs=0.1)


def test_rose_has_square_unit_centres_and_two_hexagons_per_unit() -> None:
    p = LaceParams(ground="rose", **MEDIUM)
    units, hexagons = classes(interior(p))
    assert congruent(units) and congruent(hexagons)
    w, h = size(units[0])
    assert w == pytest.approx(p.pin_mm - p.thread_mm, abs=0.05)
    assert h == pytest.approx(w, abs=0.05)
    assert len(hexagons) / len(units) == pytest.approx(2, rel=0.15)
    elongations = sorted(max(size(hx)) / min(size(hx)) for hx in hexagons)
    assert elongations[0] > 1.8
    orientations = {size(hx)[0] > size(hx)[1] for hx in hexagons}
    assert orientations == {True, False}  # hexagons lie both across and along between the units
    centre = centre_hole(p)
    assert centre is not None and centre.area == pytest.approx(units[0].area, rel=0.02)


def test_honeycomb_has_flat_topped_hexagons_with_doubled_joins() -> None:
    p = LaceParams(ground="honeycomb", **MEDIUM)
    found = interior(p)
    assert congruent(found)
    hole = found[0]
    assert hole.area > 0.99 * hole.convex_hull.area
    w, h = size(hole)
    # Horizontal joins are two pairs wide, so the opening loses 2 threads top and bottom.
    assert h == pytest.approx(p.pin_mm * math.sqrt(3) - 2 * p.thread_mm, abs=0.05)
    assert w > h
    mirrored = shapely.affinity.scale(hole, -1, 1, origin="centroid")
    assert hole.symmetric_difference(mirrored).area < 0.02 * hole.area


def test_point_ground_has_tall_lozenges() -> None:
    p = LaceParams(ground="point_ground", **MEDIUM)
    found = interior(p)
    assert congruent(found)
    w, h = size(found[0])
    assert h > 2 * w


def test_mayflower_has_cloth_diamonds_with_pinholes_in_the_net() -> None:
    p = LaceParams(ground="mayflower", **MEDIUM)
    pinholes, diamonds = classes(interior(p))
    assert congruent(pinholes) and congruent(diamonds)
    assert 4 <= len(diamonds) / len(pinholes) <= 6  # five net openings per repeat
    w, h = size(pinholes[0])
    assert w == pytest.approx(h, abs=0.05)
    assert w >= p.min_gap_mm
    centre = centre_hole(p)
    assert centre is not None and centre.area == pytest.approx(pinholes[0].area, rel=0.02)
    # Each pinhole sits in a solid cloth-stitch diamond: no other opening within a net cell.
    others = shapely.STRtree(diamonds)
    assert all(len(others.query(ph, predicate="dwithin", distance=p.pin_mm - w)) == 0 for ph in pinholes)


@pytest.mark.parametrize("ground", GROUNDS)
def test_grounds_look_different(ground: str) -> None:
    mine = interior(LaceParams(ground=ground, width_mm=100.0, height_mm=100.0))
    signature = sorted({round(h.area) for h in mine})
    for other in GROUNDS:
        if other != ground:
            theirs = interior(LaceParams(ground=other, width_mm=100.0, height_mm=100.0))
            assert sorted({round(h.area) for h in theirs}) != signature


def test_deterministic() -> None:
    assert generate(LaceParams(ground="rose", **SMALL)) == generate(LaceParams(ground="rose", **SMALL))


def test_meta_reports_effective_params() -> None:
    meta = generate(LaceParams(ground="honeycomb", **SMALL)).meta
    assert meta["ground"] == "honeycomb" and meta["pin_mm"] == 6.0 and meta["thread_mm"] == 1.6
    assert meta["holes"] > 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"thread_mm": 1.0},
        {"pin_mm": 3.0},
        {"ground": "point_ground", "pin_mm": 5.0},
        {"pin_mm": 150.0, "width_mm": 254.0, "height_mm": 251.0},
        {"ground": "spider"},
    ],
)
def test_impossible_params_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="use"):
        generate(LaceParams(**{**SMALL, **overrides}))  # type: ignore[arg-type]
