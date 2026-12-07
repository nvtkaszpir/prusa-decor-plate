from functools import cache
from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, box
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.greatwave import BOAT_BEAM, BOATS, FUJI, VIEW, GreatwaveParams, Scene, generate
from decor_plate.render import rasterize
from decor_plate.spec import Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SCENES = get_args(Scene)
INNER = (5.0, 5.0, 249.0, 246.0)
"""Inner rectangle of the default contest sheet."""

HOLLOW = (0.66, 0.43)
"""A point in the hollow under the arch of the great wave (print heights)."""


@cache
def sheet(scene: str) -> Pattern:
    """The default contest sheet of ``scene`` (seed 0), shared between tests."""
    return generate(GreatwaveParams(scene=scene))


@cache
def sheet_holes(scene: str) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in sheet(scene).holes])


def to_sheet(scene: str, point: tuple[float, float]) -> np.ndarray:
    """A point of the print (print heights) on the default sheet: the scene's view box fitted and centred."""
    scale = sheet(scene).meta["scale_mm"]
    x0, y0, x1, y1 = INNER
    u0, v0, u1, v1 = VIEW[scene]
    return np.array([(x0 + x1 - (u0 + u1) * scale) / 2, (y0 + y1 - (v0 + v1) * scale) / 2]) + np.array(point) * scale


def spray_dots(holes: np.ndarray) -> int:
    """Small round holes: area under 15 mm^2 and isoperimetric quotient over 0.85."""
    area, length = shapely.area(holes), shapely.length(holes)
    return int(((area < 15) & (4 * np.pi * area / length**2 > 0.85)).sum())


def crest(holes: np.ndarray) -> ShapelyPolygon:
    """The hole with the longest outline: the foam band along the great wave's crest with its claws."""
    return holes[np.argmax(shapely.length(holes))]


def white_share(scene: str) -> float:
    return float((~rasterize(sheet(scene), 50)).mean())


def nearest_gaps(holes: np.ndarray) -> np.ndarray:
    tree = shapely.STRtree(holes)
    gaps = np.full(len(holes), np.inf)
    for i, j in zip(*tree.query(holes, predicate="dwithin", distance=5.0), strict=True):
        if i != j:
            gaps[i] = min(gaps[i], holes[i].distance(holes[j]))
    return gaps


def test_crest_foam_curls_over_the_upper_left() -> None:
    foam = crest(sheet_holes("full"))
    x0, y0, x1, y1 = foam.bounds
    assert foam.centroid.y < (INNER[1] + INNER[3]) / 2  # measured 65 mm of 5-246
    assert foam.centroid.x < INNER[0] + 0.55 * (INNER[2] - INNER[0])  # measured 107-108 mm of 5-249
    assert x1 - x0 > 0.4 * (INNER[2] - INNER[0])  # measured 124-126 mm
    assert foam.area / foam.convex_hull.area < 0.35  # measured 0.23: a comb of claws, not a solid band


@pytest.mark.parametrize(("scene", "least"), [("full", 7), ("wave", 12)])
def test_curl_wraps_the_hollow(scene: str, least: int) -> None:
    holes = sheet_holes(scene)
    centre = to_sheet(scene, HOLLOW)
    up = LineString([centre, to_sheet(scene, (HOLLOW[0], 0.0))])
    left = LineString([centre, to_sheet(scene, (0.3, HOLLOW[1]))])
    assert shapely.intersects(holes, up).sum() >= least  # bands over the lip: measured full 9, wave 15-17
    assert shapely.intersects(holes, left).sum() >= least  # bands down the front face: full 10-11, wave 19-21


def test_fuji_snow_cap_is_a_triangle_under_the_arch() -> None:
    holes = sheet_holes("full")
    cx, top, _, height = FUJI
    summit = Point(to_sheet("full", (cx, top + 0.25 * height)))
    (cap,) = [h for h in holes if h.contains(summit)]
    x0, y0, x1, y1 = cap.bounds
    assert cap.centroid.x > INNER[0] + 0.6 * (INNER[2] - INNER[0])  # centre right: measured 171 mm
    assert INNER[1] + 0.4 * (INNER[3] - INNER[1]) < cap.centroid.y < INNER[1] + 0.6 * (INNER[3] - INNER[1])

    def width_at(share: float) -> float:
        y = y0 + share * (y1 - y0)
        left, _, right, _ = cap.intersection(box(x0, y - 0.1, x1, y + 0.1)).bounds
        return right - left

    assert width_at(0.2) < 0.6 * width_at(0.75)  # widening downwards like a cone: measured 0.41


def test_three_boats_ride_the_troughs() -> None:
    holes = sheet_holes("full")
    scale = sheet("full").meta["scale_mm"]
    for bow, handle, stern in BOATS:
        a, b, c = (np.array(q) for q in (bow, handle, stern))
        middle = (a + 2 * b + c) / 4  # the hull's centre line at its middle
        normal = np.array([c[1] - a[1], a[0] - c[0]]) / np.hypot(*(c - a))
        up = normal if normal[1] < 0 else -normal  # towards the sky (y down)
        deck, keel = middle + 0.2 * BOAT_BEAM * up, middle - 0.6 * BOAT_BEAM * up
        across = LineString([to_sheet("full", deck), to_sheet("full", keel)])
        hulls = holes[shapely.intersects(holes, across)]
        assert len(hulls) == 2  # the deck with its rowers and the hull's side, a black gunwale between them
        for hull in hulls:
            corners = np.asarray(hull.minimum_rotated_rectangle.exterior.coords)
            short, long = sorted(np.hypot(*np.diff(corners[:3], axis=0).T))
            assert long > 0.25 * scale  # measured 0.34-0.54 print heights
            assert long > 5 * short  # measured 8.0-12.6


def test_spray_falls_from_the_lip() -> None:
    full, wave, lineart = (spray_dots(sheet_holes(scene)) for scene in SCENES)
    assert full >= 30  # measured 48-52 over seeds 0-3
    assert lineart >= 25  # measured 33-40
    assert wave >= 1.5 * full  # measured 111-119: the close-up shows the spray larger and denser


def test_lineart_draws_outlines_only() -> None:
    assert white_share("lineart") < 0.5 * white_share("full")  # measured 0.146 vs 0.378
    lineart, full = (sum(h.bounds[3] < 45 for h in sheet_holes(scene)) for scene in ("lineart", "full"))
    assert lineart == 0  # no sky hatching above the cloud
    assert full >= 8  # measured 12-13 sky lines


def test_wave_closes_up_on_the_crest() -> None:
    def reach(scene: str) -> float:
        return crest(sheet_holes(scene)).convex_hull.area / ((INNER[2] - INNER[0]) * (INNER[3] - INNER[1]))

    assert reach("wave") > 2.5 * reach("full")  # measured 0.32 vs 0.09


@pytest.mark.parametrize("scene", SCENES)
def test_holes_are_separated(scene: str) -> None:
    holes = np.array([ShapelyPolygon(h) for h in generate(GreatwaveParams(scene=scene, **SMALL)).holes])
    assert shapely.is_valid(holes).all()
    assert nearest_gaps(holes).min() >= 1.5 - TOL


def test_seed_changes_layout() -> None:
    a = generate(GreatwaveParams(seed=1, **SMALL)).holes
    assert generate(GreatwaveParams(seed=1, **SMALL)).holes == a
    assert generate(GreatwaveParams(seed=2, **SMALL)).holes != a


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"line_mm": 1.0}, "line_mm >= 1.5"),
        ({"stroke_mm": 1.5}, "stroke_mm >= 1.9"),
    ],
)
def test_impossible_params_raise(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(GreatwaveParams(**SMALL, **overrides))


def test_meta_reports_effective_params() -> None:
    pattern = generate(GreatwaveParams(**SMALL, scene="wave", seed=3))
    assert pattern.name == "greatwave"
    assert pattern.meta == {
        "scene": "wave",
        "scale_mm": round(min(70.0 / 0.69, 50.0 / 0.56), 4),
        "stroke_mm": 2.0,
        "line_mm": 1.5,
        "seed": 3,
        "holes": len(pattern.holes),
    }


@pytest.mark.parametrize("scene", SCENES)
def test_default_sheet_passes_validation(scene: str) -> None:
    pattern = sheet(scene)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)


@pytest.mark.parametrize("scene", SCENES)
def test_small_scenes_pass_validation(scene: str) -> None:
    pattern = generate(GreatwaveParams(scene=scene, **SMALL))
    report = validate(rasterize(pattern, 200), 200, **SMALL)
    assert report.ok, str(report)
    vector = validate_vector(pattern)
    assert vector.ok, str(vector)
