from typing import get_args

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.render import rasterize
from decor_plate.spaghetti import SpaghettiParams, Style, centerlines, generate
from decor_plate.spec import SHEET_HEIGHT_MM, SHEET_WIDTH_MM, Pattern
from decor_plate.validate import validate, validate_vector

TOL = 1e-3
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
STYLES: tuple[Style, ...] = get_args(Style)


def hole_geoms(pattern: Pattern) -> np.ndarray:
    return np.array([ShapelyPolygon(h) for h in pattern.holes])


def straightness(line: np.ndarray) -> float:
    """Largest distance of a polyline's points from the chord through its ends."""
    a, b = line[0], line[-1]
    u = (b - a) / np.linalg.norm(b - a)
    v = line - a
    return float(np.abs(v[:, 0] * u[1] - v[:, 1] * u[0]).max())


def crossing_points(lines: list[np.ndarray]) -> list[Point]:
    paths = [LineString(line) for line in lines]
    points: list[Point] = []
    for i, a in enumerate(paths):
        for b in paths[i + 1 :]:
            hit = a.intersection(b)
            points += [] if hit.is_empty else list(getattr(hit, "geoms", [hit]))
    return points


@pytest.mark.parametrize("style", STYLES)
def test_small_sheet_passes_validation(style: Style) -> None:
    report = validate(rasterize(generate(SpaghettiParams(style=style, **SMALL)), 200), 200, **SMALL)
    assert report.ok, str(report)


def test_default_sheet_passes_validation() -> None:
    pattern = generate(SpaghettiParams())
    assert (pattern.width_mm, pattern.height_mm) == (SHEET_WIDTH_MM, SHEET_HEIGHT_MM)
    report = validate(rasterize(pattern, 200), 200)
    assert report.ok, str(report)


@pytest.mark.parametrize(("style", "seed"), [("curly", 3)])
def test_full_sheet_seeds_pass_vector_validation(style: Style, seed: int) -> None:
    # curly seed 3: rounding a hole to 0.1 um once swapped two arc vertices into a zero-width spike.
    pattern = generate(SpaghettiParams(style=style, seed=seed))
    assert all(ShapelyPolygon(hole).is_valid for hole in pattern.holes)
    report = validate_vector(pattern)
    assert report.ok, str(report)


@pytest.mark.parametrize("style", STYLES)
def test_holes_are_open_simply_connected_separated_and_inside_the_frame(style: Style) -> None:
    params = SpaghettiParams(style=style, seed=3, **SMALL)
    holes = hole_geoms(generate(params))
    assert holes.size
    assert shapely.is_valid(holes).all()
    assert (shapely.get_num_interior_rings(holes) == 0).all()
    f = params.frame_mm
    assert shapely.covers(shapely.box(f, f, params.width_mm - f, params.height_mm - f), holes).all()
    left, right = shapely.STRtree(holes).query(holes, predicate="dwithin", distance=params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    radius = params.min_gap_mm / 2 - TOL
    for hole in holes:
        assert hole.buffer(-radius).buffer(radius).area >= 0.99 * hole.area


@pytest.mark.parametrize("style", STYLES)
def test_same_seed_is_deterministic_and_seed_changes_layout(style: Style) -> None:
    a = generate(SpaghettiParams(style=style, seed=5, **SMALL))
    assert a.holes == generate(SpaghettiParams(style=style, seed=5, **SMALL)).holes
    assert a.holes != generate(SpaghettiParams(style=style, seed=6, **SMALL)).holes


@pytest.mark.parametrize("style", STYLES)
def test_noodles_sets_the_noodle_count(style: Style) -> None:
    params = SpaghettiParams(style=style, noodles=3, **SMALL)
    assert generate(params).meta["noodles"] == len(centerlines(params)) == 3


@pytest.mark.parametrize("style", ["tangle", "curly"])
def test_black_noodles_hang_from_the_frame_and_stay_uncut(style: Style) -> None:
    params = SpaghettiParams(style=style, **SMALL)
    lines = centerlines(params)
    white = shapely.union_all(hole_geoms(generate(params)))
    inner = shapely.box(5.0, 5.0, 75.0, 55.0)
    assert lines and all(not inner.contains(Point(line[0])) for line in lines)
    strokes = shapely.union_all([LineString(line).buffer(params.noodle_mm / 2 - 0.02) for line in lines])
    assert strokes.intersection(white).area < TOL


def test_tangle_noodles_without_curliness_run_straight_from_the_frame() -> None:
    lines = centerlines(SpaghettiParams(style="tangle", curliness=0.0, **SMALL))
    assert max(straightness(line[1:]) for line in lines) < TOL  # line[0] is the stub inside the frame
    assert max(straightness(line) for line in centerlines(SpaghettiParams(style="tangle", **SMALL))) > 5.0


def test_curly_noodles_coil_into_loops_with_white_eyes() -> None:
    params = SpaghettiParams(style="curly", **SMALL)
    lines = centerlines(params)
    assert all(not LineString(line).is_simple for line in lines)
    assert len(generate(params).holes) > 2 * len(lines)


@pytest.mark.parametrize("seed", range(3))
def test_woven_crossings_show_only_the_over_noodle(seed: int) -> None:
    params = SpaghettiParams(seed=seed, **SMALL)
    pattern = generate(params)
    holes = hole_geoms(pattern)
    tree = shapely.STRtree(holes)
    crossings = crossing_points(centerlines(params))
    assert pattern.meta["crossings"] >= len(crossings) > 0
    # The under-noodle stops min_feature short of the over-noodle: no two white pieces meet at a crossing.
    assert max(len(tree.query(q, predicate="dwithin", distance=params.min_feature_mm)) for q in crossings) == 1
    # Most crossings stay visible as a white over-noodle.
    white = shapely.union_all(holes)
    assert np.mean([white.contains(q) for q in crossings]) > 0.6
    # Bands are cut at crossings, so no white blob is wider than a noodle.
    assert all(hole.buffer(-0.6 * params.noodle_mm).is_empty for hole in holes)


@pytest.mark.parametrize("curliness", [0.0, 0.5])
def test_strands_never_come_closer_than_noodle_plus_min_feature(curliness: float) -> None:
    params = SpaghettiParams(style="strands", curliness=curliness, **SMALL)
    rods = np.array([LineString(rod) for rod in centerlines(params)])
    left, right = shapely.STRtree(rods).query(rods, predicate="dwithin", distance=params.noodle_mm + params.min_feature_mm - TOL)
    assert np.array_equal(left, right)
    assert len(generate(params).holes) == len(rods)


def test_strands_without_curliness_are_straight_and_parallel() -> None:
    rods = centerlines(SpaghettiParams(style="strands", curliness=0.0, **SMALL))
    assert max(straightness(rod) for rod in rods) < TOL
    headings = [np.arctan2(*(rod[-1] - rod[0])[::-1]) % np.pi for rod in rods]
    assert np.ptp(headings) < TOL
    bent = centerlines(SpaghettiParams(style="strands", curliness=1.0, **SMALL))
    assert max(straightness(rod) for rod in bent) > 2.0


def test_meta_reports_effective_parameters() -> None:
    pattern = generate(SpaghettiParams(**SMALL))
    assert pattern.name == "spaghetti"
    keys = ("style", "noodle_mm", "curliness", "seed")
    assert {k: pattern.meta[k] for k in keys} == {"style": "woven", "noodle_mm": 2.4, "curliness": 0.5, "seed": 0}
    assert pattern.meta["holes"] == len(pattern.holes)
    assert isinstance(pattern.meta["noodles"], int) and pattern.meta["noodles"] > 0


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"noodle_mm": 1.0}, "noodle_mm >= 1.6"),
        ({"noodles": -1}, "noodles"),
        ({"curliness": 1.5}, "curliness"),
        ({"curliness": -0.1}, "curliness"),
        ({"width_mm": 25.0}, "width_mm and height_mm >= 25.6"),
        ({"width_mm": 10.0}, "frame"),
    ],
)
def test_infeasible_params_raise(style: Style, override: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(SpaghettiParams(**{**SMALL, "style": style, **override}))


def test_unknown_style_raises() -> None:
    with pytest.raises(ValueError, match="style"):
        generate(SpaghettiParams(style="boiled", **SMALL))  # type: ignore[arg-type]
