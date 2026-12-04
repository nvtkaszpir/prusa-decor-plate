import math
from collections import Counter

import pytest
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon

from decor_plate.labyrinth import DESIGNS, SPIRAL_ENTRY, LabyrinthParams, centreline, generate, layout
from decor_plate.render import rasterize
from decor_plate.validate import validate, validate_vector

KINDS = ["cretan", "chartres", "roman", "baltic"]
SMALL = {"width_mm": 80.0, "height_mm": 60.0}
SHEET_CENTRE = (127.0, 125.5)  # centre of the inner area of the default sheet

LANES = {
    "cretan": (3, 2, 1, 4, 7, 6, 5),
    "chartres": (5, 6, 11, 10, 9, 8, 7, 8, 9, 10, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 2, 3, 4, 5, 4, 3, 2, 1, 6, 7),
    "roman": (1, 6, 5, 4, 3, 2, 7, 2, 3, 4, 5, 6, 1, 6, 5, 4, 3, 2, 7, 2, 3, 4, 5, 6, 1),
    "baltic": (5, 2, 3, 4, 1, 6, 11, 8, 9, 10, 7),
}


@pytest.mark.parametrize("kind", KINDS)
def test_kind_validates(kind: str) -> None:
    pattern = generate(LabyrinthParams(kind=kind, **SMALL))
    report = validate(rasterize(pattern, 200), 200, width_mm=80.0, height_mm=60.0)
    assert pattern.meta["kind"] == kind
    assert report.ok, str(report)


def test_defaults_validate() -> None:
    report = validate(rasterize(generate(LabyrinthParams()), 200), 200)
    assert report.ok, str(report)


def test_baltic_has_no_sub_minimum_neck_or_tongue() -> None:
    # spiral-entry corridor: the neighbouring connector's corner and the lane joining it at a slant
    # used to leave a 1.49 mm neck and an acute wall tip
    report = validate_vector(generate(LabyrinthParams(kind="baltic")))
    assert report.ok, str(report)


@pytest.mark.parametrize("kind", KINDS)
def test_every_lane_is_walked_exactly_once_around(kind: str) -> None:
    quarters = Counter()
    for lane, length in DESIGNS[kind].path:
        quarters[lane] += length
    assert quarters == {lane: 4 for lane in range(1, DESIGNS[kind].lanes + 1)}


@pytest.mark.parametrize("kind", KINDS)
def test_centreline_visits_lanes_in_signature_order(kind: str) -> None:
    lay = layout(kind)
    n = lay.design.lanes
    norm = (lambda p: max(abs(p[0]), abs(p[1]))) if lay.design.shape == "square" else (lambda p: math.hypot(*p))
    visited: list[int] = []
    for p in centreline(lay):
        r = norm(p)
        lane = 0 if r > lay.radius(1) + 0.5 else n + 1 if r < lay.centre else round(lay.centre + n + 0.5 - r)
        on_corridor = lay.design.spiral and math.isclose(p[0], SPIRAL_ENTRY)  # square-on end of the lane
        assert lane in (0, n + 1) or on_corridor or abs(r - lay.radius(lane)) < 1e-9  # vertices sit on lanes
        if not visited or visited[-1] != lane:
            visited.append(lane)
    exit_ = (0,) if kind == "baltic" else ()
    assert tuple(visited) == (0, *LANES[kind], n + 1, *exit_)


@pytest.mark.parametrize("kind", KINDS)
def test_path_is_one_white_region_from_entrance_to_centre(kind: str) -> None:
    pattern = generate(LabyrinthParams(kind=kind, repeat=1))
    lay = layout(kind)
    pitch = pattern.meta["pitch_mm"]
    pts = [(SHEET_CENTRE[0] + x * pitch, SHEET_CENTRE[1] + y * pitch) for x, y in centreline(lay)]
    # unicursal: the whole path, centre included, is a single hole
    assert len(pattern.holes) == 1
    hole = ShapelyPolygon(pattern.holes[0])
    assert hole.contains(LineString(pts[:2]).interpolate(0.5, normalized=True))
    assert hole.contains(LineString(pts[-2:]).interpolate(0.5, normalized=True))
    # only the entrance (and the Baltic exit) leave the outer lane
    edge = (lay.radius(1) + 0.75) * pitch
    if lay.design.shape == "square":
        inside = Point(SHEET_CENTRE).buffer(edge, cap_style="square")
    else:
        inside = Point(SHEET_CENTRE).buffer(edge, quad_segs=64)
    outside = hole.difference(inside)
    assert len(getattr(outside, "geoms", [outside])) == (2 if kind == "baltic" else 1)


def test_tiled_labyrinths_are_separate_paths() -> None:
    pattern = generate(LabyrinthParams(kind="cretan", repeat=2))
    assert pattern.meta["rows"] == 2
    assert len(pattern.holes) == 4


def test_labyrinth_grows_to_fill_its_cell() -> None:
    meta = generate(LabyrinthParams(kind="chartres", repeat=1)).meta
    assert meta["pitch_mm"] > 2 * (1.8 + 1.5)
    assert meta["path_effective_mm"] / meta["wall_effective_mm"] == pytest.approx(1.2, abs=1e-3)


@pytest.mark.parametrize("kind, repeat", [("cretan", 3), ("chartres", 2), ("roman", 3), ("baltic", 2)])
def test_default_tiles_the_sheet_with_whole_labyrinths(kind: str, repeat: int) -> None:
    pattern = generate(LabyrinthParams(kind=kind))
    assert (pattern.meta["repeat"], pattern.meta["rows"]) == (repeat, repeat)
    # every labyrinth fits its cell whole, so each one is a single unclipped path
    assert len(pattern.holes) == repeat * repeat


@pytest.mark.parametrize(
    "changes, match",
    [({"path_mm": 1.5}, "path_mm"), ({"wall_mm": 1.0}, "wall_mm"), ({"repeat": -1}, "repeat")],
)
def test_impossible_params_raise(changes: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate(LabyrinthParams(**changes))
